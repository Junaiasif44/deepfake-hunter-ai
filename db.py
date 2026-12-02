# db.py - Secure version
import math
import os
import re
import sqlite3
import time

import bcrypt

DB_FILE = "app.db"

MAX_FAILS = 5
LOCK_SECONDS = 15 * 60
GENERIC_LOGIN_ERROR = "The Gmail address or password is incorrect."

EMAIL_RE = re.compile(r"^[a-z0-9._%+\-]+@(gmail|googlemail)\.com$")
USERNAME_RE = re.compile(r"^[A-Za-z0-9_]{3,20}$")

_DUMMY_HASH = bcrypt.hashpw(b"dummy-password-for-timing", bcrypt.gensalt())


def conn():
    c = sqlite3.connect(DB_FILE)
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys = ON")
    return c


def normalize_email(email):
    e = (email or "").strip().lower()
    if not EMAIL_RE.match(e):
        return None
    local = e.split("@")[0].split("+")[0].replace(".", "")
    if not local:
        return None
    return local + "@gmail.com"


def password_problem(pw):
    if len(pw) < 8:
        return "The password must contain at least 8 characters."
    if len(pw.encode()) > 72:
        return "The password is too long; the maximum is 72 characters."
    if not re.search(r"[a-z]", pw):
        return "The password must contain at least one lowercase letter."
    if not re.search(r"[A-Z]", pw):
        return "The password must contain at least one uppercase letter."
    if not re.search(r"[0-9]", pw):
        return "The password must contain at least one number."
    return None


def clean_filename(name):
    name = os.path.basename(name or "unknown")
    name = re.sub(r"[\x00-\x1f\x7f]", "", name)
    return name[:100] or "unknown"


def init_db():
    with conn() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            pw_hash BLOB NOT NULL)""")
        c.execute("""CREATE TABLE IF NOT EXISTS history(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            filename TEXT, result TEXT, score REAL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(user_id) REFERENCES users(id))""")
        c.execute("""CREATE TABLE IF NOT EXISTS login_fails(
            email TEXT NOT NULL, ts INTEGER NOT NULL)""")
        c.execute("""CREATE TABLE IF NOT EXISTS usage(
            user_id INTEGER NOT NULL, action TEXT NOT NULL, ts INTEGER NOT NULL)""")


def signup(username, email_raw, password):
    username = (username or "").strip()
    if not USERNAME_RE.match(username):
        return False, "The username must contain 3 to 20 characters: letters, numbers, or underscores only."
    email = normalize_email(email_raw)
    if not email:
        return False, "Enter a valid Gmail address."
    problem = password_problem(password)
    if problem:
        return False, problem
    h = bcrypt.hashpw(password.encode(), bcrypt.gensalt(rounds=12))
    try:
        with conn() as c:
            c.execute(
                "INSERT INTO users(username, email, pw_hash) VALUES(?,?,?)",
                (username, email, h),
            )
        return True, "Your account was created successfully. Please sign in."
    except sqlite3.IntegrityError:
        return False, "This username or Gmail address is already registered."


def _lock_remaining(email):
    now = int(time.time())
    with conn() as c:
        rows = c.execute(
            "SELECT ts FROM login_fails WHERE email=? AND ts>? ORDER BY ts DESC",
            (email, now - LOCK_SECONDS),
        ).fetchall()
    if len(rows) >= MAX_FAILS:
        return max(0, rows[0]["ts"] + LOCK_SECONDS - now)
    return 0


def login(email_raw, password):
    email = normalize_email(email_raw)
    pw = (password or "").encode()

    if not email:
        bcrypt.checkpw(b"x", _DUMMY_HASH)
        return None, GENERIC_LOGIN_ERROR

    wait = _lock_remaining(email)
    if wait > 0:
        mins = math.ceil(wait / 60)
        return None, f"Too many unsuccessful attempts. Please try again in {mins} minutes."

    with conn() as c:
        u = c.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()

    ok = False
    if len(pw) <= 72:
        ok = bcrypt.checkpw(pw, u["pw_hash"] if u else _DUMMY_HASH) and u is not None

    if ok:
        with conn() as c:
            c.execute("DELETE FROM login_fails WHERE email=?", (email,))
        return {"id": u["id"], "username": u["username"], "email": u["email"]}, None

    with conn() as c:
        c.execute("INSERT INTO login_fails(email, ts) VALUES(?,?)", (email, int(time.time())))
    return None, GENERIC_LOGIN_ERROR


def set_password(user_id, new_password):
    problem = password_problem(new_password)
    if problem:
        return False, problem
    h = bcrypt.hashpw(new_password.encode(), bcrypt.gensalt(rounds=12))
    with conn() as c:
        c.execute("UPDATE users SET pw_hash=? WHERE id=?", (h, user_id))
    return True, "Your password was changed successfully."


def delete_account(user_id):
    with conn() as c:
        c.execute("DELETE FROM history WHERE user_id=?", (user_id,))
        c.execute("DELETE FROM usage WHERE user_id=?", (user_id,))
        c.execute("DELETE FROM users WHERE id=?", (user_id,))


def add_history(user_id, filename, result, score):
    with conn() as c:
        c.execute(
            "INSERT INTO history(user_id, filename, result, score) VALUES(?,?,?,?)",
            (user_id, clean_filename(filename), str(result)[:50], score),
        )


def get_history(user_id):
    with conn() as c:
        rows = c.execute(
            "SELECT created_at, filename, result, score FROM history "
            "WHERE user_id=? ORDER BY id DESC",
            (user_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def delete_history(user_id):
    with conn() as c:
        c.execute("DELETE FROM history WHERE user_id=?", (user_id,))


def count_usage(user_id, action, window_seconds=3600):
    with conn() as c:
        r = c.execute(
            "SELECT COUNT(*) AS n FROM usage WHERE user_id=? AND action=? AND ts>?",
            (user_id, action, int(time.time()) - window_seconds),
        ).fetchone()
    return r["n"]


def log_usage(user_id, action):
    with conn() as c:
        c.execute(
            "INSERT INTO usage(user_id, action, ts) VALUES(?,?,?)",
            (user_id, action, int(time.time())),
        )