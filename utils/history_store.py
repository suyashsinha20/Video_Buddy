import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


HISTORY_DB_PATH = Path(__file__).resolve().parents[1] / "video_assistant_history.sqlite3"


@contextmanager
def _connection():
    connection = sqlite3.connect(HISTORY_DB_PATH, timeout=5)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS saved_meetings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                saved_at TEXT NOT NULL,
                summary TEXT NOT NULL,
                action_items TEXT NOT NULL,
                key_decisions TEXT NOT NULL,
                open_questions TEXT NOT NULL,
                transcript TEXT NOT NULL,
                notes TEXT NOT NULL
            )
            """
        )
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def save_meeting(record: dict[str, str]) -> int:
    with _connection() as connection:
        cursor = connection.execute(
            """
            INSERT INTO saved_meetings (
                title, saved_at, summary, action_items, key_decisions,
                open_questions, transcript, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["title"],
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                record["summary"],
                record["action_items"],
                record["key_decisions"],
                record["open_questions"],
                record["transcript"],
                record["notes"],
            ),
        )
        return int(cursor.lastrowid)


def update_saved_meeting(meeting_id: int, record: dict[str, str]) -> bool:
    with _connection() as connection:
        cursor = connection.execute(
            """
            UPDATE saved_meetings
            SET title = ?, saved_at = ?, summary = ?, action_items = ?,
                key_decisions = ?, open_questions = ?, transcript = ?, notes = ?
            WHERE id = ?
            """,
            (
                record["title"],
                datetime.now(timezone.utc).isoformat(timespec="seconds"),
                record["summary"],
                record["action_items"],
                record["key_decisions"],
                record["open_questions"],
                record["transcript"],
                record["notes"],
                meeting_id,
            ),
        )
        return cursor.rowcount == 1


def list_saved_meetings() -> list[dict[str, str | int]]:
    with _connection() as connection:
        rows = connection.execute(
            "SELECT id, title, saved_at FROM saved_meetings ORDER BY id DESC"
        ).fetchall()
        return [dict(row) for row in rows]


def get_saved_meeting(meeting_id: int) -> dict[str, str | int] | None:
    with _connection() as connection:
        row = connection.execute(
            "SELECT * FROM saved_meetings WHERE id = ?",
            (meeting_id,),
        ).fetchone()
        return dict(row) if row is not None else None
