"""Strictly read-only SQLite access helper for dashboard counts & exact cache checks."""

from __future__ import annotations

import sqlite3
from pathlib import Path


class ReadOnlyDatabaseService:
    """Thread-safe per-call read-only SQLite reader (never alters schema or rows)."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path.resolve()

    def _connect_ro(self) -> sqlite3.Connection:
        if not self._db_path.is_file():
            raise FileNotFoundError("Configured SQLite database file is unavailable.")
        uri = f"file:{self._db_path.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def is_available(self) -> bool:
        try:
            conn = self._connect_ro()
            try:
                conn.execute("SELECT 1").fetchone()
                return True
            finally:
                conn.close()
        except Exception:
            return False

    def get_dashboard_counts(self) -> dict[str, int]:
        """Return safe aggregate cache/ledger counts only (zero keys or raw rows)."""
        conn = self._connect_ro()
        try:
            gen_cache = int(conn.execute("SELECT COUNT(*) FROM generation_cache").fetchone()[0])
            judge_cache = int(conn.execute("SELECT COUNT(*) FROM judge_cache").fetchone()[0])
            gemini_calls = int(
                conn.execute(
                    "SELECT COUNT(*) FROM api_usage_ledger WHERE provider = ?",
                    ("google_genai",),
                ).fetchone()[0]
            )
            groq_calls = int(
                conn.execute(
                    "SELECT COUNT(*) FROM api_usage_ledger WHERE provider = ?",
                    ("groq",),
                ).fetchone()[0]
            )
            return {
                "generation_cache_count": gen_cache,
                "judge_cache_count": judge_cache,
                "gemini_api_attempts": gemini_calls,
                "groq_api_attempts": groq_calls,
            }
        finally:
            conn.close()
