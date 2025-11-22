# src/api.py
import os
import json
import logging
from datetime import datetime, timedelta
from typing import Optional, Generator

import bcrypt
import jwt  # PyJWT
import psycopg2
from psycopg2 import pool
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from src.predict import predict_resistance

# === Load env ===
load_dotenv()

# === Config / env validation ===
DB_NAME = os.getenv("POSTGRES_DB")
DB_USER = os.getenv("POSTGRES_USER")
DB_PASSWORD = os.getenv("POSTGRES_PASSWORD")
DB_HOST = os.getenv("POSTGRES_HOST", "localhost")
DB_PORT = os.getenv("POSTGRES_PORT", "5432")

JWT_SECRET = os.getenv("JWT_SECRET")
JWT_ALGORITHM = os.getenv("JWT_ALGORITHM", "HS256")
ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "60"))
REFRESH_TOKEN_EXPIRE_DAYS = int(os.getenv("REFRESH_TOKEN_EXPIRE_DAYS", "7"))
POOL_MINCONN = int(os.getenv("DB_POOL_MIN", "1"))
POOL_MAXCONN = int(os.getenv("DB_POOL_MAX", "10"))

REQUIRED = {
    "POSTGRES_DB": DB_NAME,
    "POSTGRES_USER": DB_USER,
    "POSTGRES_PASSWORD": DB_PASSWORD,
    "JWT_SECRET": JWT_SECRET,
}
missing = [k for k, v in REQUIRED.items() if not v]
if missing:
    raise RuntimeError(f"Missing required env vars: {missing}")

# === Logging ===
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("medportal-api")

# === FastAPI app ===
app = FastAPI(title="MedPortal API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# === DB pool (global) ===
_db_pool: Optional[pool.SimpleConnectionPool] = None

def get_db_conn() -> Generator:
    conn = None
    try:
        conn = _db_pool.getconn()
        yield conn
    finally:
        if conn:
            _db_pool.putconn(conn)

# === JWT helpers ===
def create_access_token(subject: str, expires_delta: Optional[timedelta] = None) -> str:
    expire = datetime.utcnow() + (expires_delta or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES))
    payload = {"sub": subject, "exp": expire, "type": "access"}
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)

def create_refresh_token(subject: str, expires_delta: Optional[timedelta] = None) -> str:
    expire = datetime.utcnow() + (expires_delta or timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS))
    payload = {"sub": subject, "exp": expire, "type": "refresh"}
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)

def decode_token(token: str) -> dict:
    try:
        return jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token")

# === Pydantic models ===
class LoginRequest(BaseModel):
    doctor_id: str = Field(..., min_length=6, max_length=6, pattern=r"^\d{6}$")
    password: str = Field(..., min_length=1)

class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in: int
    refresh_token: Optional[str] = None

class ValidateResponse(BaseModel):
    valid: bool
    doctor_id: Optional[str] = None
    expires_at: Optional[datetime] = None

class RefreshRequest(BaseModel):
    refresh_token: str

class PredictionRequest(BaseModel):
    age: int
    weight_kg: float
    gender: str
    cancer_type: str
    pathogen_id: int
    antibiotic_id: int
    duration_days: int

# === App lifecycle events ===
@app.on_event("startup")
def startup():
    global _db_pool
    logger.info("Starting app and creating DB pool...")
    _db_pool = psycopg2.pool.SimpleConnectionPool(
        POOL_MINCONN, POOL_MAXCONN,
        host=DB_HOST, dbname=DB_NAME, user=DB_USER, password=DB_PASSWORD, port=DB_PORT
    )
    if not _db_pool:
        raise RuntimeError("Failed to create DB pool")

@app.on_event("shutdown")
def shutdown():
    global _db_pool
    if _db_pool:
        logger.info("Closing DB pool...")
        _db_pool.closeall()

# === Utility: write audit record ===
def write_audit(conn, doctor_id: Optional[str], ip: str, user_agent: str, action: str, success: bool, reason: Optional[str] = None):
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO medportal.auth_audit (doctor_id, ip_address, user_agent, action, success, reason)
            VALUES (%s, %s, %s, %s, %s, %s)
            """,
            (doctor_id, ip, user_agent, action, success, reason)
        )
        conn.commit()

# === Health endpoint ===
@app.get("/health")
def health():
    return {"status": "ok", "timestamp": datetime.utcnow().isoformat()}

@app.get("/")
def root():
    return {"status": "API is running"}

# ============================
# AUTH ENDPOINTS
# ============================
@app.post("/login", response_model=TokenResponse)
def login(request_data: LoginRequest, request: Request, conn=Depends(get_db_conn)):
    client_ip = request.client.host if request.client else "unknown"
    user_agent = request.headers.get("user-agent", "")

    # fetch user
    with conn.cursor() as cur:
        cur.execute("SELECT password_hash FROM medportal.doctors WHERE doctor_id = %s LIMIT 1", (request_data.doctor_id,))
        row = cur.fetchone()
    if not row:
        write_audit(conn, request_data.doctor_id, client_ip, user_agent, "login_attempt", False, "doctor_not_found")
        raise HTTPException(status_code=401, detail="Invalid ID or password")
    stored_hash = row[0]

    if not bcrypt.checkpw(request_data.password.encode(), stored_hash.encode()):
        write_audit(conn, request_data.doctor_id, client_ip, user_agent, "login_attempt", False, "wrong_password")
        raise HTTPException(status_code=401, detail="Invalid ID or password")

    # success
    access_token = create_access_token(request_data.doctor_id)
    refresh_token = create_refresh_token(request_data.doctor_id)
    access_expires_in = ACCESS_TOKEN_EXPIRE_MINUTES * 60

    # store refresh token in sessions table
    refresh_expires_at = datetime.utcnow() + timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS)
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO medportal.sessions (doctor_id, refresh_token, expires_at) VALUES (%s, %s, %s)",
            (request_data.doctor_id, refresh_token, refresh_expires_at)
        )
        conn.commit()

    write_audit(conn, request_data.doctor_id, client_ip, user_agent, "login_success", True, None)

    return {
        "access_token": access_token,
        "token_type": "bearer",
        "expires_in": access_expires_in,
        "refresh_token": refresh_token
    }

@app.post("/session/validate", response_model=ValidateResponse)
def validate_session(token: str):
    payload = decode_token(token)
    doctor_id = payload.get("sub")
    exp_ts = payload.get("exp")
    expires_at = datetime.utcfromtimestamp(exp_ts) if exp_ts else None
    return {"valid": True, "doctor_id": doctor_id, "expires_at": expires_at}

@app.post("/token/refresh", response_model=TokenResponse)
def refresh_token_endpoint(body: RefreshRequest, request: Request, conn=Depends(get_db_conn)):
    client_ip = request.client.host if request.client else "unknown"
    user_agent = request.headers.get("user-agent", "")

    payload = decode_token(body.refresh_token)
    if payload.get("type") != "refresh":
        raise HTTPException(status_code=401, detail="Token is not a refresh token")

    doctor_id = payload.get("sub")
    with conn.cursor() as cur:
        cur.execute(
            "SELECT id, expires_at FROM medportal.sessions WHERE doctor_id = %s AND refresh_token = %s LIMIT 1",
            (doctor_id, body.refresh_token)
        )
        row = cur.fetchone()

    if not row:
        write_audit(conn, doctor_id, client_ip, user_agent, "refresh_failure", False, "session_not_found")
        raise HTTPException(status_code=401, detail="Refresh token not found")

    session_id, expires_at = row
    if expires_at and expires_at < datetime.utcnow():
        write_audit(conn, doctor_id, client_ip, user_agent, "refresh_failure", False, "expired")
        raise HTTPException(status_code=401, detail="Refresh token expired")

    access_token = create_access_token(doctor_id)
    refresh_token_new = create_refresh_token(doctor_id)
    new_expires_at = datetime.utcnow() + timedelta(days=REFRESH_TOKEN_EXPIRE_DAYS)
    with conn.cursor() as cur:
        cur.execute(
            "UPDATE medportal.sessions SET refresh_token = %s, expires_at = %s WHERE id = %s",
            (refresh_token_new, new_expires_at, session_id)
        )
        conn.commit()
    write_audit(conn, doctor_id, client_ip, user_agent, "refresh_success", True, None)

    return {
        "access_token": access_token,
        "token_type": "bearer",
        "expires_in": ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        "refresh_token": refresh_token_new
    }

# ============================
# PREDICTION ENDPOINT
# ============================
def log_prediction(req: dict, prediction: dict, doctor_id: str = "D00001"):
    try:
        conn = psycopg2.connect(dbname=DB_NAME, user=DB_USER, password=DB_PASSWORD, host=DB_HOST, port=DB_PORT)
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO public.prediction_logs 
            (doctor_id, age, weight_kg, gender, cancer_type, pathogen_id, antibiotic_id, duration_days, result)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s);
            """,
            (doctor_id[:6], req["age"], req["weight_kg"], req["gender"], req["cancer_type"],
             req["pathogen_id"], req["antibiotic_id"], req["duration_days"], json.dumps(prediction))
        )
        conn.commit()
        cur.close()
        conn.close()
    except Exception as e:
        logger.exception("Error saving prediction log: %s", e)

@app.post("/predict")
def predict(req: PredictionRequest):
    result = predict_resistance(
        age=req.age, weight_kg=req.weight_kg, gender=req.gender,
        cancer_type=req.cancer_type, pathogen_id=req.pathogen_id,
        antibiotic_id=req.antibiotic_id, duration_days=req.duration_days
    )
    log_prediction(req=req.dict(), prediction=result)
    return result

# ============================
# DASHBOARD ENDPOINT
# ============================
@app.get("/dashboard-stats")
def dashboard_stats():
    try:
        conn = psycopg2.connect(dbname=DB_NAME, user=DB_USER, password=DB_PASSWORD, host=DB_HOST, port=DB_PORT)
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM prediction_logs WHERE created_at >= NOW() - INTERVAL '7 days';")
        checks_this_week = cur.fetchone()[0]
        cur.execute("SELECT SUM((result->>'resistant')::int), SUM(CASE WHEN (result->>'resistant')::int=0 THEN 1 ELSE 0 END) FROM prediction_logs;")
        row = cur.fetchone()
        resistant_count = row[0] if row[0] is not None else 0
        not_resistant_count = row[1] if row[1] is not None else 0
        cur.execute("SELECT antibiotic_id, COUNT(*) FROM prediction_logs GROUP BY antibiotic_id ORDER BY COUNT(*) DESC LIMIT 5;")
        antibiotic_rows = cur.fetchall()
        antibiotic_names = {1:"Ceftriaxone",2:"Amoxicillin",3:"Levofloxacin",4:"Meropenem",5:"Vancomycin",6:"Piperacillin-Tazobactam",7:"Nitrofurantoin",8:"Ciprofloxacin"}
        top_antibiotics = [{"name": antibiotic_names.get(aid,f"Antibiotic {aid}"), "count": count} for aid,count in antibiotic_rows]
        cur.execute("SELECT AVG(age) FROM prediction_logs;")
        avg_age = cur.fetchone()[0]
        avg_age = float(avg_age) if avg_age is not None else 0.0
        conn.close()
        return {
            "checks_this_week": checks_this_week,
            "resistant_count": resistant_count,
            "not_resistant_count": not_resistant_count,
            "top_antibiotics": top_antibiotics,
            "average_age": avg_age
        }
    except Exception as e:
        logger.exception("Error fetching dashboard stats: %s", e)
        return {"checks_this_week":0,"resistant_count":0,"not_resistant_count":0,"top_antibiotics":[],"average_age":0.0}
