# src/predict.py
import os
import json
import pandas as pd
import numpy as np
from catboost import CatBoostClassifier, Pool
from dotenv import load_dotenv
import psycopg2

load_dotenv()

MODEL_PATH = os.path.join(os.path.dirname(__file__), "training.cbm")

# -----------------------------
# Load CatBoost model
# -----------------------------
model = CatBoostClassifier()
model.load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# -----------------------------
# DB helpers to derive training artifacts (medians, top interaction categories)
# -----------------------------
DB_CONN_PARAMS = {
    "host": os.getenv("POSTGRES_HOST", "localhost"),
    "dbname": os.getenv("POSTGRES_DB", "atlas_db"),
    "user": os.getenv("POSTGRES_USER", "postgres"),
    "password": os.getenv("POSTGRES_PASSWORD", ""),
    "port": os.getenv("POSTGRES_PORT", "5432"),
}

def _get_conn():
    return psycopg2.connect(
        host=DB_CONN_PARAMS["host"],
        dbname=DB_CONN_PARAMS["dbname"],
        user=DB_CONN_PARAMS["user"],
        password=DB_CONN_PARAMS["password"],
        port=DB_CONN_PARAMS["port"],
    )

def compute_medians_from_db():
    """
    Compute medians for numeric features from the same join used in training.
    Returns a dict of medians for numeric_features.
    """
    numeric_features = ["age", "weight_kg", "duration_days",
                        "weight_age_ratio", "duration_log",
                        "weight_duration", "age_duration",
                        "weight_per_day", "age_per_day",
                        "weight_age_duration", "age_sq",
                        "weight_sq", "duration_sq",
                        "weight_log", "age_log"]
    try:
        conn = _get_conn()
        query = """
            SELECT
              p.age::numeric as age,
              p.weight_kg::numeric as weight_kg,
              t.duration_days::numeric as duration_days,
              (p.weight_kg / NULLIF(p.age + 1,0))::numeric as weight_age_ratio,
              (ln(t.duration_days + 1))::numeric as duration_log,
              (p.weight_kg * t.duration_days)::numeric as weight_duration,
              (p.age * t.duration_days)::numeric as age_duration,
              (p.weight_kg / NULLIF(t.duration_days + 1,0))::numeric as weight_per_day,
              (p.age / NULLIF(t.duration_days + 1,0))::numeric as age_per_day,
              (p.weight_kg * p.age * t.duration_days)::numeric as weight_age_duration,
              (p.age * p.age)::numeric as age_sq,
              (p.weight_kg * p.weight_kg)::numeric as weight_sq,
              (t.duration_days * t.duration_days)::numeric as duration_sq,
              ln(p.weight_kg + 1)::numeric as weight_log,
              ln(p.age + 1)::numeric as age_log
            FROM treatments t
            JOIN patients p ON t.patient_id = p.patient_id
            WHERE t.resistant IS NOT NULL
            LIMIT 200000; -- safety limit to avoid huge scans
        """
        df = pd.read_sql_query(query, conn)
        conn.close()
        if df.shape[0] == 0:
            raise ValueError("No rows returned when computing medians")
        medians = df.median(numeric_only=True).to_dict()
        # make sure all numeric_features present; if not, fallback to 0
        return {k: float(medians.get(k, 0.0)) for k in numeric_features}
    except Exception as e:
        # If DB unavailable or query fails, fallback to conservative medians:
        print("⚠️ Warning: failed to compute medians from DB:", e)
        fallback = {
            "age": 50.0, "weight_kg": 70.0, "duration_days": 7.0,
            "weight_age_ratio": 70.0 / (50.0 + 1),
            "duration_log": float(np.log1p(7.0)),
            "weight_duration": 70.0 * 7.0,
            "age_duration": 50.0 * 7.0,
            "weight_per_day": 70.0 / (7.0 + 1),
            "age_per_day": 50.0 / (7.0 + 1),
            "weight_age_duration": 70.0 * 50.0 * 7.0,
            "age_sq": 50.0 ** 2,
            "weight_sq": 70.0 ** 2,
            "duration_sq": 7.0 ** 2,
            "weight_log": float(np.log1p(70.0)),
            "age_log": float(np.log1p(50.0)),
        }
        return fallback

def compute_top_interaction_values(col_name: str, limit: int = 5000):
    """
    Return set of top 'limit' category values for the given column
    column should be composed the same way as in training (e.g. cancer_type || '_' || pathogen_id)
    We'll reconstruct from DB the string identical to training and pick top N values.
    """
    try:
        conn = _get_conn()
        cur = conn.cursor()
        if col_name == "cancer_pathogen":
            # same as training: cancer_type + "_" + pathogen_id
            sql = """
                SELECT cancer_type || '_' || pathogen_id AS val, COUNT(*) AS cnt
                FROM treatments t
                JOIN patients p ON t.patient_id = p.patient_id
                GROUP BY val
                ORDER BY cnt DESC
                LIMIT %s;
            """
        elif col_name == "antibiotic_pathogen":
            # same as training: antibiotic_id || '_' || pathogen_id
            sql = """
                SELECT antibiotic_id::text || '_' || pathogen_id::text AS val, COUNT(*) AS cnt
                FROM treatments
                GROUP BY val
                ORDER BY cnt DESC
                LIMIT %s;
            """
        else:
            return set()
        cur.execute(sql, (limit,))
        rows = cur.fetchall()
        conn.close()
        return set([r[0] for r in rows])
    except Exception as e:
        print(f"⚠️ Warning: failed to compute top categories for {col_name} from DB:", e)
        return set()  # empty set => treat everything as unknown -> map to 'other'

# Precompute medians and top categories on import
MEDIANS = compute_medians_from_db()
TOP_CANCER_PATHOGEN = compute_top_interaction_values("cancer_pathogen", limit=5000)
TOP_ANTIBIOTIC_PATHOGEN = compute_top_interaction_values("antibiotic_pathogen", limit=5000)

# -----------------------------
# Feature configuration (must match training)
# -----------------------------
interaction_cols = ["cancer_pathogen", "antibiotic_pathogen"]
features = [
    "age", "weight_kg", "duration_days", "gender", "cancer_type"
] + interaction_cols + [
    "weight_age_ratio", "duration_log", "weight_duration", "age_duration",
    "weight_per_day", "age_per_day", "weight_age_duration",
    "age_bin", "age_sq", "weight_sq", "duration_sq", "weight_log", "age_log"
]
categorical_cols = ["gender", "cancer_type"] + interaction_cols + ["age_bin"]

# -----------------------------
# Predict function
# -----------------------------
def _clamp_age_for_bins(age: float) -> float:
    # Ensure age falls into [0,119] similar to training bins [0,20,40,60,80,120]
    if age < 0:
        return 0.0
    if age >= 120:
        return 119.0
    return age

def _map_interaction(val: str, top_set: set) -> str:
    # If we have a top_set, keep only if present, otherwise return 'other'
    if not top_set:
        # no information from DB: best-effort keep passed value
        return val
    return val if val in top_set else "other"

def predict_resistance(age, weight_kg, gender, cancer_type,
                       pathogen_id, antibiotic_id, duration_days):
    """
    Predicts resistant (1) / not-resistant (0) using the saved CatBoost model.
    Preprocessing mirrors the training script.
    """

    # --- sanitise / clamp ---
    age = float(age)
    weight_kg = float(weight_kg)
    duration_days = float(duration_days)

    age = _clamp_age_for_bins(age)

    # --- interaction features (strings, like training) ---
    # training constructed:
    # cancer_pathogen = cancer_type + "_" + pathogen_id.astype(str)
    # antibiotic_pathogen = antibiotic_id.astype(str) + "_" + pathogen_id.astype(str)
    cancer_pathogen = f"{str(cancer_type)}_{int(pathogen_id)}"
    antibiotic_pathogen = f"{int(antibiotic_id)}_{int(pathogen_id)}"

    # Map to top categories or 'other' exactly like training truncation
    cancer_pathogen = _map_interaction(cancer_pathogen, TOP_CANCER_PATHOGEN)
    antibiotic_pathogen = _map_interaction(antibiotic_pathogen, TOP_ANTIBIOTIC_PATHOGEN)

    # --- numeric engineered features ---
    weight_age_ratio = weight_kg / (age + 1)
    duration_log = float(np.log1p(duration_days))
    weight_duration = weight_kg * duration_days
    age_duration = age * duration_days
    weight_per_day = weight_kg / (duration_days + 1)
    age_per_day = age / (duration_days + 1)
    weight_age_duration = weight_kg * age * duration_days
    age_bin_val = pd.cut([age], bins=[0,20,40,60,80,120], labels=False)[0]
    age_bin = str(int(age_bin_val)) if not pd.isna(age_bin_val) else "0"
    age_sq = age ** 2
    weight_sq = weight_kg ** 2
    duration_sq = duration_days ** 2
    weight_log = float(np.log1p(weight_kg))
    age_log = float(np.log1p(age))

    # --- build DataFrame in exact order ---
    df = pd.DataFrame([{
        "age": age,
        "weight_kg": weight_kg,
        "duration_days": duration_days,
        "gender": str(gender),
        "cancer_type": str(cancer_type),
        "cancer_pathogen": cancer_pathogen,
        "antibiotic_pathogen": antibiotic_pathogen,
        "weight_age_ratio": weight_age_ratio,
        "duration_log": duration_log,
        "weight_duration": weight_duration,
        "age_duration": age_duration,
        "weight_per_day": weight_per_day,
        "age_per_day": age_per_day,
        "weight_age_duration": weight_age_duration,
        "age_bin": age_bin,
        "age_sq": age_sq,
        "weight_sq": weight_sq,
        "duration_sq": duration_sq,
        "weight_log": weight_log,
        "age_log": age_log
    }], columns=features)

    # --- ensure string categories exactly like training ---
    for col in ["gender", "cancer_type", "cancer_pathogen", "antibiotic_pathogen", "age_bin"]:
        df[col] = df[col].astype(str)

    # --- fill any numeric NaNs with medians (precomputed) ---
    numeric_features = [
        "age", "weight_kg", "duration_days", "weight_age_ratio", "duration_log",
        "weight_duration", "age_duration", "weight_per_day", "age_per_day",
        "weight_age_duration", "age_sq", "weight_sq", "duration_sq", "weight_log", "age_log"
    ]
    for col in numeric_features:
        if pd.isna(df.at[0, col]):
            df.at[0, col] = MEDIANS.get(col, 0.0)

    # --- prepare Pool and predict ---
    # cat_features can be names since we're passing a pandas DataFrame
    cat_features = ["gender", "cancer_type", "cancer_pathogen", "antibiotic_pathogen", "age_bin"]

    pool = Pool(data=df, cat_features=cat_features)

    pred = model.predict(pool)[0]
    prob = None
    try:
        # model.predict_proba returns shape (n, 2) for binary
        prob = float(model.predict_proba(pool)[0][1])
    except Exception:
        # older catboost models sometimes only support predict; set conservative prob
        prob = 0.0 if pred == 0 else 1.0

    return {"resistant": int(pred), "probability": float(prob)}

# Example usage when running this file directly
if __name__ == "__main__":
    r = predict_resistance(
        age=34,
        weight_kg=120,
        gender="M",
        cancer_type="Lung",
        pathogen_id=1,
        antibiotic_id=1,
        duration_days=7
    )
    print(r)
