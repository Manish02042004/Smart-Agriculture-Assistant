"""
demo_auth.py - the local login accounts, kept in the website's database.

Why this file exists
    The proper login uses Firebase, but Firebase needs you to create a Google
    project first. So that sign up, log in, the dashboard and the history page
    can still be shown (and shown offline), this file manages its own small set
    of accounts inside the website's SQLite database
    (data/agriculture.db, table "accounts").

Passwords are NEVER stored as plain text.
    Each password is turned into a one-way hash with Werkzeug's
    generate_password_hash. When you log in, the typed password is hashed the
    same way and the two hashes are compared. So even if somebody opens the
    database they cannot read anybody's password.

What this is not
    This is meant for a college demonstration on one machine, not for the open
    internet. It is not a replacement for Firebase; it only takes over when
    Firebase has not been configured. No OTP is used, because a real SMS
    provider would be required for that.
"""

import re
import uuid
from datetime import datetime, timezone

from werkzeug.security import check_password_hash, generate_password_hash

from modules import database

MIN_PASSWORD_LENGTH = 6

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean_email(email: str) -> str:
    return (email or "").strip().lower()


def count_accounts() -> int:
    """How many accounts exist. Used to decide whether to offer a hint."""
    try:
        with database.connect() as connection:
            row = connection.execute("SELECT COUNT(*) AS total FROM accounts").fetchone()
        return int(row["total"])
    except Exception:
        return 0


def sign_up(name: str, email: str, password: str) -> tuple:
    """
    Create a local account.

    Returns (user, error). Exactly one of the two is None.
    The returned user dict is the safe one we put in the session: it has no
    password and no hash in it, so it can never leak by accident.
    """
    name = (name or "").strip()
    email = _clean_email(email)
    password = password or ""

    if not name:
        return None, "Please enter your name."
    if not EMAIL_PATTERN.match(email):
        return None, "That email address does not look right."
    if len(password) < MIN_PASSWORD_LENGTH:
        return None, f"Please use a password with at least {MIN_PASSWORD_LENGTH} characters."

    user = {
        "uid": "demo-" + uuid.uuid4().hex[:12],
        "name": name,
        "email": email,
        "mode": "demo",
    }

    try:
        with database.connect() as connection:
            existing = connection.execute(
                "SELECT 1 FROM accounts WHERE email = ?", (email,)
            ).fetchone()
            if existing:
                return None, "That email is already registered. Try logging in instead."
            connection.execute(
                "INSERT INTO accounts (uid, email, name, password_hash, mode, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    user["uid"],
                    email,
                    name,
                    generate_password_hash(password),
                    "demo",
                    _now_utc(),
                ),
            )
    except Exception as error:
        print(f"[demo_auth] sign_up failed: {error}")
        return None, "Could not create the account. Please try again."

    return user, None


def log_in(email: str, password: str) -> tuple:
    """
    Check a local account. Returns (user, error).

    The same message is used for a wrong email and a wrong password, so the
    page cannot be used to find out which email addresses exist.
    """
    email = _clean_email(email)
    password = password or ""

    if not email or not password:
        return None, "Please enter both your email and your password."

    try:
        with database.connect() as connection:
            row = connection.execute(
                "SELECT uid, name, email, password_hash FROM accounts WHERE email = ?",
                (email,),
            ).fetchone()
    except Exception as error:
        print(f"[demo_auth] log_in failed: {error}")
        return None, "Could not log you in right now. Please try again."

    if row is None or not check_password_hash(row["password_hash"], password):
        return None, "That email and password do not match."

    return (
        {
            "uid": row["uid"],
            "name": row["name"] or email.split("@")[0],
            "email": email,
            "mode": "demo",
        },
        None,
    )
