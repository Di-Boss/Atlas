# src/predict.py
import os
import pandas as pd
import numpy as np
from catboost import CatBoostClassifier, Pool
from dotenv import load_dotenv
import psycopg2

# -----------------------------
# Load environment variables
# -----------------------------
load_dotenv()

# -----------------------------
# Load trained model
# -----------------------------
MODEL_PATH = "training.cbm"
model = CatBoostClassifier()
model.load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# -----------------------------
# Get target encoding dictionaries
# -----------------------------
def get_target_encoding(col_name):
    conn = psycopg2.connect(
        host=os.getenv("POSTGRES_HOST", "localhost"),
        dbname=os.getenv("POSTGRES_DB", "atlas_db"),
        user=os.getenv("POSTGRES_USER", "postgres"),
        password=os.getenv("POSTGRES_PASSWORD", ""),
        port=os.getenv("POSTGRES_PORT", "5432")
    )
    query = f"""
        SELECT {col_name}, AVG(resistant) AS mean_resistant
        FROM treatments
        GROUP BY {col_name};
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    return dict(zip(df[col_name], df["mean_resistant"]))

pathogen_encoding = get_target_encoding("pathogen_id")
antibiotic_encoding = get_target_encoding("antibiotic_id")

# -----------------------------
# Column order and categorical features (from training)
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
# Prediction function
# -----------------------------
def predict_resistance(age, weight_kg, gender, cancer_type,
                       pathogen_id, antibiotic_id, duration_days):

    # Apply target encoding for integer ID features
    pathogen_val = pathogen_encoding.get(pathogen_id, 0.0)
    antibiotic_val = antibiotic_encoding.get(antibiotic_id, 0.0)

    # Interaction features
    cancer_pathogen = f"{cancer_type}_{pathogen_val}"
    antibiotic_pathogen = f"{antibiotic_val}_{pathogen_val}"

    # Engineered numeric features
    weight_age_ratio = weight_kg / (age + 1)
    duration_log = np.log1p(duration_days)
    weight_duration = weight_kg * duration_days
    age_duration = age * duration_days
    weight_per_day = weight_kg / (duration_days + 1)
    age_per_day = age / (duration_days + 1)
    weight_age_duration = weight_kg * age * duration_days
    age_bin = str(pd.cut([age], bins=[0,20,40,60,80,120], labels=False)[0])
    age_sq = age ** 2
    weight_sq = weight_kg ** 2
    duration_sq = duration_days ** 2
    weight_log = np.log1p(weight_kg)
    age_log = np.log1p(age)

    # Build DataFrame in correct column order
    df = pd.DataFrame([{
        "age": age,
        "weight_kg": weight_kg,
        "duration_days": duration_days,
        "gender": gender,
        "cancer_type": cancer_type,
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

    # Convert categorical columns
    for col in categorical_cols:
        df[col] = df[col].astype("category")

    # Create CatBoost Pool
    pool = Pool(data=df, cat_features=categorical_cols)

    # Predict
    prediction = model.predict(pool)[0]
    probability = model.predict_proba(pool)[0][1]

    return {"resistant": int(prediction), "probability": float(probability)}

# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    result = predict_resistance(
        age=86,
        weight_kg=90,
        gender="M",
        cancer_type="leukemia",
        pathogen_id=12,
        antibiotic_id=5,
        duration_days=7
    )
    print(result)
