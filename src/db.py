
"""Database connection configuration."""

import os
from pathlib import Path
from dotenv import load_dotenv
from sqlalchemy import create_engine, URL

# Load .env from the project root
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# Database configuration
connection_url = URL.create(
    drivername="mysql+pymysql",
    username=os.getenv("DB_USER"),
    password=os.getenv("DB_PASSWORD"),
    host=os.getenv("DB_HOST"),
    port=int(os.getenv("DB_PORT", "3306")),
    database=os.getenv("DB_NAME"),
)

# Create SQLAlchemy engine
engine = create_engine(
    connection_url,
    pool_pre_ping=True,
)

def get_engine():
    return engine
