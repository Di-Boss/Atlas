# src/api.py
from fastapi import FastAPI
from pydantic import BaseModel
from predict import predict_resistance

# -----------------------------
# FastAPI app
# -----------------------------
app = FastAPI(title="Antibiotic Resistance Predictor")

# -----------------------------
# Request body model
# -----------------------------
class PredictionRequest(BaseModel):
    age: int
    weight_kg: float
    gender: str
    cancer_type: str
    pathogen_id: int
    antibiotic_id: int
    duration_days: int

# -----------------------------
# Prediction endpoint
# -----------------------------
@app.post("/predict")
def predict(req: PredictionRequest):
    result = predict_resistance(
        age=req.age,
        weight_kg=req.weight_kg,
        gender=req.gender,
        cancer_type=req.cancer_type,
        pathogen_id=req.pathogen_id,
        antibiotic_id=req.antibiotic_id,
        duration_days=req.duration_days
    )
    return result

# -----------------------------
# Health check
# -----------------------------
@app.get("/")
def root():
    return {"status": "API is running"}
