import os
import random
import bcrypt
import psycopg2
from dotenv import load_dotenv
import getpass

# === LOAD ENV VARIABLES ===
load_dotenv()

DB_NAME = os.getenv("DB_NAME")
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = os.getenv("DB_PORT", "5432")

def create_doctor(password: str):
    """Creates a new doctor profile with random 6-digit ID and hashed password."""

    global cursor, conn
    doctor_id = str(random.randint(100000, 999999))
    password_hash = bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()

    try:
        conn = psycopg2.connect(
            dbname=DB_NAME,
            user=DB_USER,
            password=DB_PASSWORD,
            host=DB_HOST,
            port=DB_PORT
        )
        cursor = conn.cursor()

        cursor.execute(
            "INSERT INTO doctors (doctor_id, password_hash) VALUES (%s, %s) RETURNING id;",
            (doctor_id, password_hash)
        )
        conn.commit()
        print("✅ Doctor profile created successfully!")
        print(f"Doctor ID: {doctor_id}")
        print(f"Password: {password}")

    except Exception as e:
        print("❌ Error creating doctor:", e)

    finally:
        cursor.close()
        conn.close()

if __name__ == "__main__":
    password = getpass.getpass("Enter doctor password: ")
    create_doctor(password)
