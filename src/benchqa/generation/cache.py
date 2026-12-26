"""SQLite-backed generation cache and persistent API usage/request ledger."""

from __future__ import annotations

import json
import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path

from benchqa.config import canonical_json, sha256_text
from benchqa.db import connect_db, init_db
from benchqa.generation.schemas import (
    GenerationConfig,
    GenerationResult,
    PackedContext,
)

GENERATION_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS generation_cache (
    cache_key TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    configured_model TEXT NOT NULL,
    returned_model_version TEXT,
    prompt_version TEXT NOT NULL,
    prompt_hash TEXT NOT NULL,
    question_id TEXT NOT NULL,
    paper_id TEXT NOT NULL,
    context_content_hash TEXT NOT NULL,
    included_chunk_ids_json TEXT NOT NULL,
    excluded_chunk_ids_json TEXT NOT NULL,
    response_schema_version TEXT NOT NULL,
    generation_version TEXT NOT NULL,
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_gen_cache_question ON generation_cache(question_id);

CREATE TABLE IF NOT EXISTS api_usage_ledger (
    ledger_id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp_epoch REAL NOT NULL,
    utc_date TEXT NOT NULL,
    provider TEXT NOT NULL,
    model_id TEXT NOT NULL,
    question_id TEXT NOT NULL,
    attempt_number INTEGER NOT NULL,
    status TEXT NOT NULL,
    http_status INTEGER,
    input_tokens INTEGER,
    output_tokens INTEGER,
    total_tokens INTEGER,
    latency_ms REAL,
    error_summary TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_usage_date_provider ON api_usage_ledger(utc_date, provider);
CREATE INDEX IF NOT EXISTS idx_usage_epoch_provider ON api_usage_ledger(timestamp_epoch, provider);
"""


def init_generation_tables(db_path: Path) -> None:
    """Ensure BenchQA base schema and Phase 5 generation cache/ledger tables exist."""
    init_db(db_path)
    conn = connect_db(db_path)
    try:
        conn.executescript(GENERATION_SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()


def compute_generation_cache_key(
    gen_config: GenerationConfig,
    prompt_hash: str,
    question_id: str,
    question_text: str,
    packed: PackedContext,
) -> str:
    """Compute a deterministic cache key covering every reproducibility-relevant input."""
    payload = {
        "generation_version": gen_config.generation_version,
        "response_schema_version": gen_config.response_schema_version,
        "provider": gen_config.provider,
        "configured_model": gen_config.model,
        "prompt_version": gen_config.prompt_version,
        "prompt_hash": prompt_hash,
        "question_id": question_id,
        "question_text_hash": sha256_text(question_text),
        "ordered_included_chunk_ids": packed.included_chunk_ids,
        "excluded_chunk_ids": packed.excluded_chunk_ids,
        "context_content_hash": packed.context_content_hash,
        "packing_policy": gen_config.packing_policy,
        "max_input_context_tokens": gen_config.max_input_context_tokens,
        "generation_params": {
            "temperature": gen_config.temperature,
            "top_p": gen_config.top_p,
            "max_output_tokens": gen_config.max_output_tokens,
            "thinking_level": gen_config.thinking_level,
            "thinking_budget": gen_config.thinking_budget,
        },
    }
    return sha256_text(canonical_json(payload))


class GenerationStore:
    """Persistent SQLite store for cached successful generations and API usage accounting."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        init_generation_tables(db_path)

    def _conn(self) -> sqlite3.Connection:
        return connect_db(self.db_path)

    def get_cached_success(self, cache_key: str) -> GenerationResult | None:
        """Return a validated cached successful `GenerationResult` with `cache_hit=True`.

        Invalid, corrupted, non-success, or structurally incomplete cache entries are
        never returned as valid hits.
        """
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT result_json FROM generation_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if row is None:
                return None
            try:
                parsed = GenerationResult.model_validate_json(row["result_json"])
            except Exception:
                return None
            if parsed.status != "success" or parsed.structured_answer is None:
                return None
            return parsed.model_copy(update={"cache_hit": True})
        finally:
            conn.close()

    def save_success(self, result: GenerationResult) -> None:
        """Persist ONLY successful responses into `generation_cache`."""
        if result.status != "success":
            raise ValueError("Refusing to cache non-successful generation response.")
        conn = self._conn()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO generation_cache (
                        cache_key, provider, configured_model, returned_model_version,
                        prompt_version, prompt_hash, question_id, paper_id,
                        context_content_hash, included_chunk_ids_json, excluded_chunk_ids_json,
                        response_schema_version, generation_version, result_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        result.cache_key,
                        result.provider,
                        result.configured_model,
                        result.returned_model_version,
                        result.prompt_version,
                        result.prompt_hash,
                        result.question_id,
                        result.paper_id,
                        result.context_content_hash,
                        json.dumps(result.included_chunk_ids),
                        json.dumps(result.excluded_chunk_ids),
                        result.response_schema_version,
                        result.generation_version,
                        result.model_dump_json(),
                        result.created_at,
                    ),
                )
        finally:
            conn.close()

    def invalidate_cache_key(self, cache_key: str) -> int:
        """Explicitly remove a cached generation entry."""
        conn = self._conn()
        try:
            with conn:
                cur = conn.execute("DELETE FROM generation_cache WHERE cache_key = ?", (cache_key,))
                return int(cur.rowcount)
        finally:
            conn.close()

    def reserve_api_attempt(
        self,
        provider: str,
        model_id: str,
        question_id: str,
        attempt_number: int,
        reserved_tokens: int,
        error_summary: str | None = None,
        timestamp_epoch: float | None = None,
    ) -> int:
        """Durably insert an `in_flight` attempt row BEFORE calling an external provider.

        Ensures interrupted requests with uncertain remote consumption remain counted
        toward daily quota (RPD), rolling TPM, and cumulative run budgets.
        """
        now_epoch = time.time() if timestamp_epoch is None else timestamp_epoch
        now_dt = datetime.fromtimestamp(now_epoch, tz=UTC)
        conn = self._conn()
        try:
            with conn:
                cur = conn.execute(
                    """
                    INSERT INTO api_usage_ledger (
                        timestamp_epoch, utc_date, provider, model_id, question_id,
                        attempt_number, status, http_status, input_tokens, output_tokens,
                        total_tokens, latency_ms, error_summary, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'in_flight', NULL, NULL, NULL, ?, NULL, ?, ?)
                    """,
                    (
                        now_epoch,
                        now_dt.strftime("%Y-%m-%d"),
                        provider,
                        model_id,
                        question_id,
                        attempt_number,
                        reserved_tokens,
                        error_summary,
                        now_dt.isoformat(),
                    ),
                )
                return int(cur.lastrowid or 0)
        finally:
            conn.close()

    def finalize_api_attempt(
        self,
        ledger_id: int,
        status: str,
        http_status: int | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        total_tokens: int | None = None,
        latency_ms: float | None = None,
        error_summary: str | None = None,
    ) -> None:
        """Update a previously reserved `in_flight` ledger row after provider return."""
        conn = self._conn()
        try:
            with conn:
                conn.execute(
                    """
                    UPDATE api_usage_ledger
                    SET status = ?,
                        http_status = ?,
                        input_tokens = ?,
                        output_tokens = ?,
                        total_tokens = COALESCE(?, total_tokens),
                        latency_ms = ?,
                        error_summary = ?
                    WHERE ledger_id = ?
                    """,
                    (
                        status,
                        http_status,
                        input_tokens,
                        output_tokens,
                        total_tokens,
                        latency_ms,
                        error_summary,
                        ledger_id,
                    ),
                )
        finally:
            conn.close()

    def record_api_attempt(
        self,
        provider: str,
        model_id: str,
        question_id: str,
        attempt_number: int,
        status: str,
        http_status: int | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        total_tokens: int | None = None,
        latency_ms: float | None = None,
        error_summary: str | None = None,
        timestamp_epoch: float | None = None,
    ) -> None:
        """Append one live external API attempt (including retries/errors) to the ledger."""
        now_epoch = time.time() if timestamp_epoch is None else timestamp_epoch
        now_dt = datetime.fromtimestamp(now_epoch, tz=UTC)
        conn = self._conn()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO api_usage_ledger (
                        timestamp_epoch, utc_date, provider, model_id, question_id,
                        attempt_number, status, http_status, input_tokens, output_tokens,
                        total_tokens, latency_ms, error_summary, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        now_epoch,
                        now_dt.strftime("%Y-%m-%d"),
                        provider,
                        model_id,
                        question_id,
                        attempt_number,
                        status,
                        http_status,
                        input_tokens,
                        output_tokens,
                        total_tokens,
                        latency_ms,
                        error_summary,
                        now_dt.isoformat(),
                    ),
                )
        finally:
            conn.close()

    def get_usage_summary(
        self, provider: str | None = None, utc_date: str | None = None
    ) -> dict[str, object]:
        """Aggregate actual recorded API attempts and token usage from SQLite."""
        conn = self._conn()
        try:
            clauses: list[str] = []
            params: list[object] = []
            if provider is not None:
                clauses.append("provider = ?")
                params.append(provider)
            if utc_date is not None:
                clauses.append("utc_date = ?")
                params.append(utc_date)
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            row = conn.execute(
                f"""
                SELECT
                    COUNT(*) AS total_attempts,
                    SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) AS successful_attempts,
                    SUM(CASE WHEN status != 'success' THEN 1 ELSE 0 END) AS failed_attempts,
                    COALESCE(SUM(input_tokens), 0) AS total_input_tokens,
                    COALESCE(SUM(output_tokens), 0) AS total_output_tokens,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    AVG(CASE WHEN latency_ms IS NOT NULL THEN latency_ms END) AS avg_latency_ms
                FROM api_usage_ledger
                {where}
                """,
                params,
            ).fetchone()
            cached_count = conn.execute("SELECT COUNT(*) AS n FROM generation_cache").fetchone()
            return {
                "provider_filter": provider,
                "utc_date_filter": utc_date,
                "total_attempts": int(row["total_attempts"] or 0),
                "successful_attempts": int(row["successful_attempts"] or 0),
                "failed_attempts": int(row["failed_attempts"] or 0),
                "total_input_tokens": int(row["total_input_tokens"] or 0),
                "total_output_tokens": int(row["total_output_tokens"] or 0),
                "total_tokens": int(row["total_tokens"] or 0),
                "avg_latency_ms": (
                    round(float(row["avg_latency_ms"]), 2)
                    if row["avg_latency_ms"] is not None
                    else None
                ),
                "cached_success_entries": int(cached_count["n"] or 0),
            }
        finally:
            conn.close()

    def count_requests_since(self, provider: str, since_epoch: float) -> int:
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM api_usage_ledger "
                "WHERE provider = ? AND timestamp_epoch >= ?",
                (provider, since_epoch),
            ).fetchone()
            return int(row["n"] or 0)
        finally:
            conn.close()

    def count_tokens_since(self, provider: str, since_epoch: float) -> int:
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT COALESCE(SUM(total_tokens), 0) AS t FROM api_usage_ledger "
                "WHERE provider = ? AND timestamp_epoch >= ?",
                (provider, since_epoch),
            ).fetchone()
            return int(row["t"] or 0)
        finally:
            conn.close()

    def count_requests_on_date(self, provider: str, utc_date: str) -> int:
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM api_usage_ledger WHERE provider = ? AND utc_date = ?",
                (provider, utc_date),
            ).fetchone()
            return int(row["n"] or 0)
        finally:
            conn.close()
