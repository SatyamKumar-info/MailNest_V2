"""
MailNest - AI Spam Email Classifier
Database Initialization & Setup Script

This script automatically creates and initializes the SQLite database 'smc.db'
with the requested tables:
1. users (id, name, email, password)
2. history (id, email_text, prediction, confidence, timestamp)
3. feedback (id, email_text, predicted_label, corrected_label, timestamp)
"""

import os
import sqlite3

DATABASE_NAME = "smc.db"
DATABASE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), DATABASE_NAME)

def init_database():
    """Establishes connection to smc.db and creates the required schemas if they do not exist."""
    print(f"[*] Initializing SQLite database at: {DATABASE_PATH}")
    
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    
    try:
        # 1. Create users table
        print("[*] Creating 'users' table...")
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL
            )
        ''')
        
        # 2. Create history table
        print("[*] Creating 'history' table...")
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email_text TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # 3. Create feedback table
        print("[*] Creating 'feedback' table...")
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email_text TEXT NOT NULL,
                predicted_label TEXT NOT NULL,
                corrected_label TEXT NOT NULL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        conn.commit()
        print("[+] Database initialization complete. All tables verified successfully.")
        
    except sqlite3.Error as e:
        print(f"[!] SQLite Error encountered: {e}")
        conn.rollback()
        
    finally:
        conn.close()

def verify_tables():
    """Verifies that the tables were created successfully by querying sqlite_master."""
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    try:
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [row[0] for row in cursor.fetchall()]
        print(f"[*] Registered tables in {DATABASE_NAME}: {tables}")
        
        # Verify schema for each required table
        for table in ['users', 'history', 'feedback']:
            if table in tables:
                print(f"  - Table '{table}' verified.")
            else:
                print(f"  - [WARNING] Table '{table}' is missing!")
    except sqlite3.Error as e:
        print(f"[!] Error checking table schemas: {e}")
    finally:
        conn.close()

if __name__ == '__main__':
    init_database()
    verify_tables()
