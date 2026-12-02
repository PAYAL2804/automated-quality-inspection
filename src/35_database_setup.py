
import sqlite3
from pathlib import Path

# Save the database in the project results folder
PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

DB_PATH = RESULTS_DIR / "inspection_history.db"

def create_database():
    connection = sqlite3.connect(DB_PATH)

    connection.execute("""
        CREATE TABLE IF NOT EXISTS inspections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            inspected_at TEXT NOT NULL DEFAULT
                (datetime('now', 'localtime')),
            product_name TEXT NOT NULL,
            width_cm REAL,
            height_cm REAL,
            circularity REAL,
            label_brightness REAL,
            label_variation REAL,
            edge_density REAL,
            abnormal_regions INTEGER,
            size_status TEXT,
            shape_status TEXT,
            label_status TEXT,
            defect_status TEXT,
            final_decision TEXT NOT NULL
                CHECK (final_decision IN ('ACCEPT', 'REJECT'))
        )
    """)

    connection.commit()
    connection.close()

    print("Database created successfully.")
    print(f"Location: {DB_PATH}")

if __name__ == "__main__":
    create_database()
