"""Mémoire des conversations (messages + résumés) dans SQLite."""
import sqlite3
from datetime import datetime
from typing import List, Dict, Optional

from backend.config import settings


def _connect():
    return sqlite3.connect(settings.CONVERSATIONS_DB)


def init_db():
    with _connect() as con:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                ts TEXT NOT NULL
            )
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS summaries (
                session_id TEXT PRIMARY KEY,
                summary TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        con.commit()


def save_message(session_id: str, role: str, content: str):
    init_db()
    with _connect() as con:
        con.execute(
            "INSERT INTO messages(session_id, role, content, ts) VALUES (?, ?, ?, ?)",
            (session_id, role, content, datetime.utcnow().isoformat()),
        )
        con.commit()


def get_recent_messages(session_id: str, limit: int = 6) -> List[Dict]:
    init_db()
    with _connect() as con:
        cur = con.execute(
            "SELECT role, content FROM messages WHERE session_id=? ORDER BY id DESC LIMIT ?",
            (session_id, limit),
        )
        rows = cur.fetchall()

    # on inverse pour retrouver l'ordre chrono
    rows.reverse()
    return [{"role": r, "content": c} for (r, c) in rows]


def count_messages(session_id: str) -> int:
    init_db()
    with _connect() as con:
        return con.execute(
            "SELECT COUNT(*) FROM messages WHERE session_id=?", (session_id,)
        ).fetchone()[0]


def get_summary(session_id: str) -> Optional[str]:
    init_db()
    with _connect() as con:
        cur = con.execute(
            "SELECT summary FROM summaries WHERE session_id=?",
            (session_id,),
        )
        row = cur.fetchone()
    return row[0] if row else None


def set_summary(session_id: str, summary: str):
    init_db()
    with _connect() as con:
        con.execute(
            """
            INSERT INTO summaries(session_id, summary, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
              summary=excluded.summary,
              updated_at=excluded.updated_at
            """,
            (session_id, summary, datetime.utcnow().isoformat()),
        )
        con.commit()
