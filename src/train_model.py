# src/train_model_final_v5_gpu_no_smote.py
import os
import psycopg2
import pandas as pd
from dotenv import load_dotenv
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
import numpy as np

# -----------------------------
# Load environment variables
# -----------------------------
load_dotenv()
DB_HOST = os.getenv("POSTGRES_HOST", "localhost")
DB_NAME = os.getenv("POSTGRES_DB", "atlas_db")
DB_USER = os.getenv("POSTGRES_USER", "postgres")
DB_PASS = os.getenv("POSTGRES_PASSWORD", "")
DB_PORT = os.getenv("POSTGRES_PORT", "5432")

# -----------------------------
# Connect to PostgreSQL
# -----------------------------
print("Connecting to database...")
conn = psycopg2.connect(
    host=DB_HOST,
    dbname=DB_NAME,
    user=DB_USER,
    password=DB_PASS,
    port=DB_PORT
)

# -----------------------------
# Load data
# -----------------------------
query = """
SELECT 
    t.resistant,
    p.age,
    p.weight_kg,
    p.gender,
    p.cancer_type,
    t.pathogen_id,
    t.antibiotic_id,
    t.duration_days
FROM treatments t
JOIN patients p ON t.patient_id = p.patient_id
WHERE t.resistant IS NOT NULL;
"""
print("Loading data...")
df = pd.read_sql_query(query, conn)
conn.close()
print(f"Loaded {len(df):,} records")

# -----------------------------
# Clean numeric data
# -----------------------------
df = df.dropna(subset=["age", "weight_kg", "duration_days", "resistant"])
numeric_cols = ["age", "weight_kg", "duration_days"]
df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce")

# -----------------------------
# Encode categorical features
# -----------------------------
categorical_cols = ["gender", "cancer_type"]
for col in categorical_cols:
    df[col] = df[col].astype(str).fillna("missing")

# -----------------------------
# Interaction categorical features
# -----------------------------
df["cancer_pathogen"] = df["cancer_type"] + "_" + df["pathogen_id"].astype(str)
df["antibiotic_pathogen"] = df["antibiotic_id"].astype(str) + "_" + df["pathogen_id"].astype(str)
interaction_cols = ["cancer_pathogen", "antibiotic_pathogen"]
for col in interaction_cols:
    top_categories = df[col].value_counts().nlargest(5000).index
    df[col] = df[col].where(df[col].isin(top_categories), 'other').astype(str)

# -----------------------------
# Feature engineering
# -----------------------------
df["weight_age_ratio"] = df["weight_kg"] / (df["age"] + 1)
df["duration_log"] = np.log1p(df["duration_days"])
df["weight_duration"] = df["weight_kg"] * df["duration_days"]
df["age_duration"] = df["age"] * df["duration_days"]
df["weight_per_day"] = df["weight_kg"] / (df["duration_days"] + 1)
df["age_per_day"] = df["age"] / (df["duration_days"] + 1)
df["weight_age_duration"] = df["weight_kg"] * df["age"] * df["duration_days"]
df["age_bin"] = pd.cut(df["age"], bins=[0,20,40,60,80,120], labels=False).astype(str)
df["age_sq"] = df["age"] ** 2
df["weight_sq"] = df["weight_kg"] ** 2
df["duration_sq"] = df["duration_days"] ** 2
df["weight_log"] = np.log1p(df["weight_kg"])
df["age_log"] = np.log1p(df["age"])

# -----------------------------
# Prepare features and target
# -----------------------------
features = [
    "age", "weight_kg", "duration_days", "gender", "cancer_type"
] + interaction_cols + [
    "weight_age_ratio", "duration_log", "weight_duration", "age_duration",
    "weight_per_day", "age_per_day", "weight_age_duration",
    "age_bin", "age_sq", "weight_sq", "duration_sq", "weight_log", "age_log"
]

X = df[features]
y = df["resistant"].astype(int)

# -----------------------------
# Train/test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -----------------------------
# Fill numeric NaNs
# -----------------------------
numeric_features = [
    "age", "weight_kg", "duration_days", "weight_age_ratio", "duration_log",
    "weight_duration", "age_duration", "weight_per_day", "age_per_day",
    "weight_age_duration", "age_sq", "weight_sq", "duration_sq", "weight_log", "age_log"
]
X_train[numeric_features] = X_train[numeric_features].fillna(X_train[numeric_features].median())
X_test[numeric_features] = X_test[numeric_features].fillna(X_train[numeric_features].median())

# -----------------------------
# Train CatBoost directly (no SMOTE)
# -----------------------------
cat_cols_for_cb = categorical_cols + interaction_cols + ["age_bin"]

model = CatBoostClassifier(
    iterations=4000,
    depth=8,
    learning_rate=0.03,
    loss_function='Logloss',
    eval_metric='F1',
    cat_features=cat_cols_for_cb,
    verbose=100,
    random_seed=42,
    task_type='GPU',
    devices='0',
    auto_class_weights='Balanced',
    l2_leaf_reg=7
)
print("Training model...")
model.fit(X_train[features], y_train, eval_set=(X_test[features], y_test), use_best_model=True)

# -----------------------------
# Evaluate
# -----------------------------
y_pred = model.predict(X_test[features])
acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n✅ Model trained successfully!")
print(f"Accuracy: {acc:.4f}")
print(f"F1 Score: {f1:.4f}")

# -----------------------------
# Save model
# -----------------------------
model.save_model("training.cbm")
print("\n📦 Model saved as training.cbm")

