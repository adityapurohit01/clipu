"""Few-shot feedback log bridge & custom look resolver between DB tables and worker agents."""

from __future__ import annotations

import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

from backend.config import get_settings
from worker.editorial_agents import set_few_shot_provider

logger = logging.getLogger(__name__)


def _sqlite_path_from_url(db_url: str) -> Path | None:
    if not db_url.startswith("sqlite"):
        return None
    for prefix in ("sqlite+aiosqlite:///", "sqlite:///"):
        if db_url.startswith(prefix):
            raw = db_url[len(prefix) :]
            if raw and raw != ":memory:":
                return Path(raw)
    return None


def sync_get_few_shot_examples(genre: str, look_preset: str) -> list[dict[str, Any]]:
    """Query up to 2 genre-matched creator edits from editorial_feedback_log silently."""
    settings = get_settings()
    db_path = _sqlite_path_from_url(settings.database_url)
    if db_path is None or not db_path.exists():
        return []
    try:
        conn = sqlite3.connect(str(db_path), timeout=2.0)
        try:
            cur = conn.cursor()
            cur.execute(
                """
                SELECT genre, hook_mode, look_preset, user_delta_json
                FROM editorial_feedback_log
                WHERE genre = ? OR look_preset = ?
                ORDER BY (CASE WHEN genre = ? AND look_preset = ? THEN 0 WHEN genre = ? THEN 1 ELSE 2 END), id DESC
                LIMIT 2
                """,
                (genre, look_preset, genre, look_preset, genre),
            )
            rows = cur.fetchall()
            out: list[dict[str, Any]] = []
            for r_genre, r_hook, r_look, delta_raw in rows:
                try:
                    delta = json.loads(delta_raw or "{}")
                except Exception:
                    delta = {}
                if delta:
                    out.append(
                        {
                            "genre": r_genre,
                            "hook_mode": r_hook,
                            "look_preset": r_look,
                            "creator_edits": delta,
                        }
                    )
            return out
        finally:
            conn.close()
    except Exception as exc:
        logger.debug("Few-shot SQLite lookup skipped (%s)", exc)
        return []


def register_editorial_db_hooks() -> None:
    """Wire worker.editorial_agents few-shot provider once during backend initialization."""
    set_few_shot_provider(sync_get_few_shot_examples)
