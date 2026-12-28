import sqlite3
from pathlib import Path
import pandas as pd

DB_DIR = Path(__file__).parent / "database"
DB_DIR.mkdir(exist_ok=True)
DB_PATH = DB_DIR / "healthcare_classification.db"

def save_dataset(df):
    with sqlite3.connect(DB_PATH) as conn:
        if df is None or df.empty:
            conn.execute("DROP TABLE IF EXISTS heart_disease")
        else:
            df.to_sql("heart_disease", conn, if_exists="replace", index=False)

def load_dataset():
    with sqlite3.connect(DB_PATH) as conn:
        try:
            return pd.read_sql_query("SELECT * FROM heart_disease", conn)
        except Exception:
            return pd.DataFrame()
