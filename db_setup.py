import sqlite3

conn = sqlite3.connect("carenet.db")
cur = conn.cursor()

cur.execute("""
CREATE TABLE autism_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    child_name TEXT,
    parent_name TEXT,
    age TEXT,
    gender TEXT,
    survey_score REAL,
    routine_score REAL,
    facial_score REAL,
    final_risk REAL,
    risk_level TEXT,
    explanation TEXT,
    recommendation TEXT,
    date TEXT
)
""")

conn.commit()
conn.close()

print("Database created successfully with correct columns")
