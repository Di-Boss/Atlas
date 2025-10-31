from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import os
import psycopg2
import bcrypt
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="MedPortal Login API")

# Database configuration
DB_HOST = os.getenv("POSTGRES_HOST", "localhost")
DB_NAME = os.getenv("POSTGRES_DB", "atlas_db")
DB_USER = os.getenv("POSTGRES_USER", "postgres")
DB_PASS = os.getenv("POSTGRES_PASSWORD", "")
DB_PORT = os.getenv("POSTGRES_PORT", "5432")

# Request model
class LoginRequest(BaseModel):
    doctor_id: str
    password: str

# Database helper
def get_connection():
    return psycopg2.connect(
        host=DB_HOST,
        dbname=DB_NAME,
        user=DB_USER,
        password=DB_PASS,
        port=DB_PORT
    )

@app.post("/login")
def login(request: LoginRequest):
    try:
        conn = get_connection()
        cursor = conn.cursor()
        cursor.execute(
            "SELECT password_hash FROM medportal.doctors WHERE doctor_id = %s",
            (request.doctor_id,)
        )
        result = cursor.fetchone()

        if not result:
            raise HTTPException(status_code=401, detail="Invalid ID or password")

        stored_hash = result[0]

        if not bcrypt.checkpw(request.password.encode('utf-8'), stored_hash.encode('utf-8')):
            raise HTTPException(status_code=401, detail="Invalid ID or password")

        return {"message": "✅ Login successful", "doctor_id": request.doctor_id}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)}")

    finally:
        if 'cursor' in locals():
            cursor.close()
        if 'conn' in locals():
            conn.close()
