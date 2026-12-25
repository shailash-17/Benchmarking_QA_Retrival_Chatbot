"""SQLite storage layer for BenchQA corpus, frozen benchmark, and future experiment tracking.

Maintains strict logical table separation between runtime `questions` (Zone 1)
and evaluation-only `gold_answers` / `gold_evidence` (Zone 2).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from benchqa.schemas import (
    BenchmarkManifest,
    GoldReference,
    PaperRecord,
    QuestionInput,
)

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS benchmarks (
    benchmark_id TEXT PRIMARY KEY,
    benchmark_version TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    dataset_name TEXT NOT NULL,
    dataset_revision TEXT NOT NULL,
    source_splits_json TEXT NOT NULL,
    sampling_seed INTEGER NOT NULL,
    retrieval_scope TEXT NOT NULL,
    manifest_sha256 TEXT NOT NULL,
    manifest_json TEXT NOT NULL,
    dev_paper_count INTEGER NOT NULL,
    eval_paper_count INTEGER NOT NULL,
    dev_question_count INTEGER NOT NULL,
    eval_question_count INTEGER NOT NULL,
    frozen INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS papers (
    paper_id TEXT PRIMARY KEY,
    source_split TEXT NOT NULL,
    split TEXT NOT NULL CHECK (split IN ('dev', 'eval')),
    title TEXT NOT NULL,
    abstract TEXT NOT NULL,
    sections_json TEXT NOT NULL,
    raw_record_sha256 TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS paragraphs (
    paragraph_id TEXT PRIMARY KEY,
    paper_id TEXT NOT NULL REFERENCES papers(paper_id) ON DELETE CASCADE,
    section_index INTEGER NOT NULL,
    section_name TEXT NOT NULL,
    paragraph_index INTEGER NOT NULL,
    is_abstract INTEGER NOT NULL DEFAULT 0,
    text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_paragraphs_paper ON paragraphs(paper_id);

-- Zone 1: Runtime-safe questions table (NO gold answers or gold evidence columns).
CREATE TABLE IF NOT EXISTS questions (
    question_id TEXT PRIMARY KEY,
    paper_id TEXT NOT NULL REFERENCES papers(paper_id) ON DELETE CASCADE,
    split TEXT NOT NULL CHECK (split IN ('dev', 'eval')),
    question_text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_questions_split ON questions(split);
CREATE INDEX IF NOT EXISTS idx_questions_paper ON questions(paper_id);

-- Zone 2: Evaluation-only gold annotations and evidence mappings.
CREATE TABLE IF NOT EXISTS gold_references (
    question_id TEXT PRIMARY KEY REFERENCES questions(question_id) ON DELETE CASCADE,
    paper_id TEXT NOT NULL REFERENCES papers(paper_id) ON DELETE CASCADE,
    split TEXT NOT NULL CHECK (split IN ('dev', 'eval')),
    primary_answer_type TEXT NOT NULL,
    answer_types_json TEXT NOT NULL,
    is_unanswerable INTEGER NOT NULL,
    has_non_empty_gold_evidence INTEGER NOT NULL,
    has_matched_gold_paragraphs INTEGER NOT NULL,
    is_primary_eval_eligible INTEGER NOT NULL,
    gold_paragraph_ids_json TEXT NOT NULL,
    gold_evidence_texts_json TEXT NOT NULL,
    annotations_json TEXT NOT NULL,
    evidence_mappings_json TEXT NOT NULL
);

-- Persistent API cache reserved for Phase 2 (unused in Phase 1).
CREATE TABLE IF NOT EXISTS llm_cache (
    cache_key TEXT PRIMARY KEY,
    provider TEXT NOT NULL,
    model_id TEXT NOT NULL,
    response_json TEXT NOT NULL,
    usage_json TEXT,
    created_at TEXT NOT NULL
);
"""


def connect_db(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys enabled and dict-like rows."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path) -> None:
    """Initialize the BenchQA SQLite schema idempotently."""
    conn = connect_db(db_path)
    try:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()


def persist_benchmark(
    db_path: Path,
    manifest: BenchmarkManifest,
    manifest_sha256: str,
    papers: list[PaperRecord],
    paper_splits: dict[str, str],
    question_inputs: list[QuestionInput],
    gold_references: list[GoldReference],
) -> None:
    """Write a complete frozen benchmark snapshot atomically into SQLite."""
    init_db(db_path)
    conn = connect_db(db_path)
    try:
        existing = conn.execute(
            "SELECT manifest_sha256 FROM benchmarks WHERE benchmark_id = ?",
            (manifest.benchmark_id,),
        ).fetchone()
        if existing is not None:
            if existing["manifest_sha256"] == manifest_sha256:
                return
            raise ValueError(
                f"Benchmark '{manifest.benchmark_id}' already exists in {db_path} with a "
                "different manifest hash. Bump benchmark_version/benchmark_id to modify."
            )

        with conn:
            conn.execute(
                """
                INSERT INTO benchmarks (
                    benchmark_id, benchmark_version, schema_version, dataset_name,
                    dataset_revision, source_splits_json, sampling_seed, retrieval_scope,
                    manifest_sha256, manifest_json, dev_paper_count, eval_paper_count,
                    dev_question_count, eval_question_count, frozen, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    manifest.benchmark_id,
                    manifest.benchmark_version,
                    manifest.schema_version,
                    manifest.dataset_name,
                    manifest.dataset_revision,
                    json.dumps(manifest.source_splits),
                    manifest.sampling_seed,
                    manifest.retrieval_scope,
                    manifest_sha256,
                    manifest.model_dump_json(),
                    manifest.dev_paper_count,
                    manifest.eval_paper_count,
                    manifest.dev_question_count,
                    manifest.eval_question_count,
                    1 if manifest.frozen else 0,
                    manifest.created_at,
                ),
            )

            conn.executemany(
                """
                INSERT OR REPLACE INTO papers (
                    paper_id, source_split, split, title, abstract, sections_json, raw_record_sha256
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        p.paper_id,
                        p.source_split,
                        paper_splits[p.paper_id],
                        p.title,
                        p.abstract,
                        json.dumps([s.model_dump() for s in p.sections], ensure_ascii=False),
                        p.raw_record_sha256,
                    )
                    for p in papers
                ],
            )

            paragraph_rows = [
                (
                    par.paragraph_id,
                    par.paper_id,
                    par.section_index,
                    par.section_name,
                    par.paragraph_index,
                    1 if par.is_abstract else 0,
                    par.text,
                )
                for p in papers
                for par in p.paragraphs
            ]
            conn.executemany(
                """
                INSERT OR REPLACE INTO paragraphs (
                    paragraph_id, paper_id, section_index, section_name,
                    paragraph_index, is_abstract, text
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                paragraph_rows,
            )

            conn.executemany(
                """
                INSERT OR REPLACE INTO questions (question_id, paper_id, split, question_text)
                VALUES (?, ?, ?, ?)
                """,
                [(q.question_id, q.paper_id, q.split, q.question_text) for q in question_inputs],
            )

            conn.executemany(
                """
                INSERT OR REPLACE INTO gold_references (
                    question_id, paper_id, split, primary_answer_type, answer_types_json,
                    is_unanswerable, has_non_empty_gold_evidence, has_matched_gold_paragraphs,
                    is_primary_eval_eligible, gold_paragraph_ids_json, gold_evidence_texts_json,
                    annotations_json, evidence_mappings_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        g.question_id,
                        g.paper_id,
                        g.split,
                        g.primary_answer_type,
                        json.dumps(g.answer_types),
                        1 if g.is_unanswerable else 0,
                        1 if g.has_non_empty_gold_evidence else 0,
                        1 if g.has_matched_gold_paragraphs else 0,
                        1 if g.is_primary_eval_eligible else 0,
                        json.dumps(g.gold_paragraph_ids),
                        json.dumps(g.gold_evidence_texts, ensure_ascii=False),
                        json.dumps([a.model_dump() for a in g.annotations], ensure_ascii=False),
                        json.dumps(
                            [m.model_dump() for m in g.evidence_mappings], ensure_ascii=False
                        ),
                    )
                    for g in gold_references
                ],
            )
    finally:
        conn.close()


def fetch_question_inputs(db_path: Path, split: str | None = None) -> list[QuestionInput]:
    """Read Zone 1 runtime QuestionInput rows only (never touches gold_references)."""
    conn = connect_db(db_path)
    try:
        if split is None:
            rows = conn.execute(
                "SELECT question_id, paper_id, split, question_text "
                "FROM questions ORDER BY question_id"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT question_id, paper_id, split, question_text FROM questions "
                "WHERE split = ? ORDER BY question_id",
                (split,),
            ).fetchall()
        return [
            QuestionInput(
                question_id=row["question_id"],
                paper_id=row["paper_id"],
                split=row["split"],
                question_text=row["question_text"],
            )
            for row in rows
        ]
    finally:
        conn.close()
