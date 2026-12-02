import sqlite3
import hashlib


DATABASE = "users.db"


def create_database():
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL
        )
    """)

    conn.commit()
    conn.close()


def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()


def register_user(name, username, password):
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()

    try:
        cursor.execute(
            "INSERT INTO users (name, username, password) VALUES (?, ?, ?)",
            (name, username, hash_password(password))
        )

        conn.commit()
        return True, "Registration successful!"

    except sqlite3.IntegrityError:
        return False, "Username already exists."

    finally:
        conn.close()


def login_user(username, password):
    conn = sqlite3.connect(DATABASE)
    cursor = conn.cursor()

    cursor.execute(
        "SELECT name FROM users WHERE username = ? AND password = ?",
        (username, hash_password(password))
    )

    user = cursor.fetchone()

    conn.close()

    if user:
        return True, user[0]

    return False, None


create_database()