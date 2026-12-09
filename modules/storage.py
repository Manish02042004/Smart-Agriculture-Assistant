"""
storage.py - save and read a user's own data.

All of it lives in the website's own SQLite database (data/agriculture.db),
reached through modules/database.py. There is no separate cloud service and no
loose JSON file on the side: the farm profile and the prediction history are
ordinary rows in the database.

    profiles     one row per user    -> the farmer's saved details
    predictions  one row per result  -> the crop / disease history

Nothing is ever faked. If the database cannot be opened we return an empty
value (or a failure message) rather than showing made-up records.
"""

import json
from datetime import datetime, timezone

from modules import database


def _now_utc() -> str:
    """Current time as a readable UTC string, e.g. 2026-10-22T09:15:00Z."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def save_farm_profile(uid: str, profile: dict) -> tuple[bool, str]:
    """
    Store the farmer profile form. Returns (worked, message).

    A profile is small (a few text fields), so we simply overwrite it each
    time the user presses Save.
    """
    data = dict(profile)
    data["updated_at_utc"] = _now_utc()

    try:
        with database.connect() as connection:
            connection.execute(
                "INSERT INTO profiles (uid, profile, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(uid) DO UPDATE SET "
                "profile = excluded.profile, updated_at = excluded.updated_at",
                (uid, json.dumps(data), data["updated_at_utc"]),
            )
        return True, "Farm details saved."
    except Exception as error:
        print(f"[storage] save_farm_profile failed: {error}")
        return False, "Could not save your farm details. Please try again."


def get_farm_profile(uid: str) -> dict | None:
    """Return the saved profile, or None when there is nothing saved yet."""
    try:
        with database.connect() as connection:
            row = connection.execute(
                "SELECT profile FROM profiles WHERE uid = ?", (uid,)
            ).fetchone()
    except Exception as error:
        print(f"[storage] get_farm_profile failed: {error}")
        return None

    if row is None:
        return None
    try:
        return json.loads(row["profile"]) or None
    except (json.JSONDecodeError, TypeError):
        return None


def save_prediction(uid: str, kind: str, title: str, summary: str, payload: dict) -> bool:
    """
    Save one crop or disease result so it appears later on the History page.

    kind is "crop" or "disease". payload keeps the detail (the inputs used,
    the confidence, and so on) so the history page can show more than a title.
    """
    try:
        with database.connect() as connection:
            connection.execute(
                "INSERT INTO predictions (uid, kind, title, summary, payload, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (uid, kind, title, summary, json.dumps(payload), _now_utc()),
            )
        return True
    except Exception as error:
        print(f"[storage] save_prediction failed: {error}")
        return False


def get_predictions(uid: str, limit: int = 10, kind: str = "all") -> list[dict]:
    """
    Return the newest predictions first.

    kind can be "all", "crop" or "disease".
    """
    query = (
        "SELECT id, kind, title, summary, payload, created_at "
        "FROM predictions WHERE uid = ?"
    )
    parameters: list = [uid]
    if kind not in ("all", None):
        query += " AND kind = ?"
        parameters.append(kind)
    query += " ORDER BY created_at DESC, id DESC LIMIT ?"
    parameters.append(limit)

    try:
        with database.connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
    except Exception as error:
        print(f"[storage] get_predictions failed: {error}")
        return []

    records = []
    for row in rows:
        try:
            payload = json.loads(row["payload"] or "{}")
        except (json.JSONDecodeError, TypeError):
            payload = {}
        records.append(
            {
                "id": row["id"],
                "kind": row["kind"],
                "title": row["title"],
                "summary": row["summary"],
                "payload": payload,
                "created_at": row["created_at"],
            }
        )
    return records


def count_predictions(uid: str) -> int:
    """How many predictions this user has saved in total."""
    try:
        with database.connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS total FROM predictions WHERE uid = ?", (uid,)
            ).fetchone()
        return int(row["total"])
    except Exception as error:
        print(f"[storage] count_predictions failed: {error}")
        return 0
