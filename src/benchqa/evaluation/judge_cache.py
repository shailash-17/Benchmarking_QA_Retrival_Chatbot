"""Separate SQLite-backed cache for independent faithfulness judge evaluations.

Keeps `judge_cache` completely isolated from `generation_cache` while reusing the shared
persistent `api_usage_ledger` (keyed by `provider='groq'`) for rate-limit & quota accounting.
"""

from __future__ import annotations

import sqlite3
import time
from datetime import UTC, datetime
from pathlib import Path

from benchqa.config import canonical_json, sha256_text
from benchqa.db import connect_db, init_db
from benchqa.evaluation.judge_prompts import compute_supplied_context_hash
from benchqa.evaluation.judge_schemas import JudgeConfig, JudgeInput, JudgeResult
from benchqa.generation.cache import GENERATION_SCHEMA_SQL

JUDGE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS judge_cache (
    cache_key TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    configured_model TEXT NOT NULL,
    returned_model_version TEXT,
    prompt_version TEXT NOT NULL,
    prompt_hash TEXT NOT NULL,
    rubric_version TEXT NOT NULL,
    question_id TEXT NOT NULL,
    paper_id TEXT NOT NULL,
    supplied_context_hash TEXT NOT NULL,
    generated_answer_hash TEXT NOT NULL,
    input_abstained INTEGER NOT NULL,
    response_schema_version TEXT NOT NULL,
    judge_implementation_version TEXT NOT NULL,
    result_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_judge_cache_question ON judge_cache(question_id);
"""


def init_judge_tables(db_path: Path) -> None:
    """Ensure base, usage-ledger, and isolated `judge_cache` SQLite tables exist."""
    init_db(db_path)
    conn = connect_db(db_path)
    try:
        conn.executescript(GENERATION_SCHEMA_SQL)
        conn.executescript(JUDGE_SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()


def compute_judge_cache_key(
    judge_config: JudgeConfig,
    prompt_hash: str,
    judge_input: JudgeInput,
) -> str:
    """Compute a deterministic cache key covering every judge reproducibility variable."""
    payload = {
        "judge_implementation_version": judge_config.judge_implementation_version,
        "rubric_version": judge_config.rubric_version,
        "response_schema_version": judge_config.response_schema_version,
        "provider": judge_config.provider,
        "configured_model": judge_config.model,
        "prompt_version": judge_config.prompt_version,
        "prompt_hash": prompt_hash,
        "question_id": judge_input.question_id,
        "question_text_hash": sha256_text(judge_input.question_text),
        "ordered_supplied_chunk_ids": [c.chunk_id for c in judge_input.supplied_chunks],
        "supplied_context_hash": compute_supplied_context_hash(judge_input),
        "generated_answer_hash": sha256_text(judge_input.generated_answer),
        "cited_chunk_ids": judge_input.cited_chunk_ids,
        "abstained": judge_input.abstained,
        "judge_params": {
            "temperature": judge_config.temperature,
            "max_output_tokens": judge_config.max_output_tokens,
            "reasoning_effort": judge_config.reasoning_effort,
            "response_format": judge_config.response_format,
        },
    }
    return sha256_text(canonical_json(payload))


class JudgeStore:
    """Persistent SQLite store for cached judge evaluations + shared API ledger queries."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        init_judge_tables(db_path)

    def _conn(self) -> sqlite3.Connection:
        return connect_db(self.db_path)

    def get_cached_success(self, cache_key: str) -> JudgeResult | None:
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT result_json FROM judge_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if row is None:
                return None
            parsed = JudgeResult.model_validate_json(row["result_json"])
            if parsed.status != "success":
                return None
            return parsed.model_copy(update={"cache_hit": True})
        finally:
            conn.close()

    def save_success(self, result: JudgeResult) -> None:
        if result.status != "success":
            raise ValueError("Refusing to cache non-successful judge evaluation.")
        conn = self._conn()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO judge_cache (
                        cache_key, provider, configured_model, returned_model_version,
                        prompt_version, prompt_hash, rubric_version, question_id, paper_id,
                        supplied_context_hash, generated_answer_hash, input_abstained,
                        response_schema_version, judge_implementation_version,
                        result_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        result.cache_key,
                        result.provider,
                        result.configured_model,
                        result.returned_model_version,
                        result.prompt_version,
                        result.prompt_hash,
                        result.rubric_version,
                        result.question_id,
                        result.paper_id,
                        result.supplied_context_hash,
                        result.generated_answer_hash,
                        1 if result.input_abstained else 0,
                        result.response_schema_version,
                        result.judge_implementation_version,
                        result.model_dump_json(),
                        result.created_at,
                    ),
                )
        finally:
            conn.close()

    def invalidate_cache_key(self, cache_key: str) -> int:
        conn = self._conn()
        try:
            with conn:
                cur = conn.execute("DELETE FROM judge_cache WHERE cache_key = ?", (cache_key,))
                return int(cur.rowcount)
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

    def count_tokens_on_date(self, provider: str, utc_date: str) -> int:
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT COALESCE(SUM(total_tokens), 0) AS t FROM api_usage_ledger "
                "WHERE provider = ? AND utc_date = ?",
                (provider, utc_date),
            ).fetchone()
            return int(row["t"] or 0)
        finally:
            conn.close()

    def get_judge_usage_summary(
        self, provider: str = "groq", utc_date: str | None = None
    ) -> dict[str, object]:
        conn = self._conn()
        try:
            clauses = ["provider = ?"]
            params: list[object] = [provider]
            if utc_date is not None:
                clauses.append("utc_date = ?")
                params.append(utc_date)
            where = f"WHERE {' AND '.join(clauses)}"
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
            cached = conn.execute("SELECT COUNT(*) AS n FROM judge_cache").fetchone()
            return {
                "provider": provider,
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
                "cached_judge_entries": int(cached["n"] or 0),
            }
        finally:
            conn.close()

    def load_all_cached_by_question(
        self,
        configured_model: str | None = None,
        prompt_version: str | None = None,
    ) -> dict[str, JudgeResult]:
        conn = self._conn()
        try:
            clauses: list[str] = []
            params: list[object] = []
            if configured_model is not None:
                clauses.append("configured_model = ?")
                params.append(configured_model)
            if prompt_version is not None:
                clauses.append("prompt_version = ?")
                params.append(prompt_version)
            where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = conn.execute(
                f"SELECT question_id, result_json FROM judge_cache {where} ORDER BY created_at",
                params,
            ).fetchall()
            out: dict[str, JudgeResult] = {}
            for r in rows:
                out[str(r["question_id"])] = JudgeResult.model_validate_json(r["result_json"])
            return out
        finally:
            conn.close()
