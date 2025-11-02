# migrate_database.py
import sqlite3
import uuid
from datetime import datetime

def migrate_database():
    """Migrate existing database to new schema with authentication."""
    conn = sqlite3.connect("multi_agent_ai.db")
    cursor = conn.cursor()
    
    try:
        # Check if username column exists
        cursor.execute("PRAGMA table_info(users)")
        columns = [column[1] for column in cursor.fetchall()]
        
        if 'username' not in columns:
            print("Migrating database to new schema...")
            
            # Create temporary table with new schema
            cursor.execute('''
                CREATE TABLE users_new (
                    user_id TEXT PRIMARY KEY,
                    username TEXT UNIQUE NOT NULL,
                    password_hash TEXT NOT NULL,
                    email TEXT,
                    session_id TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # For existing users, create default accounts
            cursor.execute("SELECT user_id, session_id, created_at FROM users")
            old_users = cursor.fetchall()
            
            import bcrypt
            default_password = bcrypt.hashpw("changeme123".encode('utf-8'), bcrypt.gensalt()).decode('utf-8')
            
            for i, (user_id, session_id, created_at) in enumerate(old_users):
                username = f"user_{i+1}"
                cursor.execute(
                    """INSERT INTO users_new (user_id, username, password_hash, email, session_id, created_at)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (user_id, username, default_password, None, session_id, created_at)
                )
                print(f"Created account: {username} / Password: changeme123")
            
            # Drop old table and rename new one
            cursor.execute("DROP TABLE users")
            cursor.execute("ALTER TABLE users_new RENAME TO users")
            
            conn.commit()
            print("Migration completed successfully!")
            print("\nDEFAULT CREDENTIALS:")
            for i in range(len(old_users)):
                print(f"  Username: user_{i+1}")
                print(f"  Password: changeme123")
                print()
        else:
            print("Database already migrated.")
    
    except Exception as e:
        print(f"Migration error: {e}")
        conn.rollback()
    finally:
        conn.close()

if __name__ == "__main__":
    migrate_database()