"""Phase 7C-C (Option C): Objective End-to-End Evaluation over Frozen QASPER Subset.

Scope & safeguards:
- Option C evaluates frozen retrieval + objective answer quality (EM, Token F1, Yes/No
  accuracy, abstention behavior, citation integrity, efficiency) WITHOUT automated
  faithfulness judging (Groq / judge v1/v2/v3 are strictly disabled).
- Stage 1 (`preflight`, `dry-run`) is 100% offline: zero API calls, zero spend.
- Stage 2 (`run`) requires BOTH explicit `--authorize-live` AND documented faculty
  approval JSON (`faculty_approval_status == "APPROVED"`, `selected_option == "Option_C"`).
- Preserves all prior judge caches, validation reports, and frozen benchmark artifacts.
"""

from __future__ import annotations

import json
import random
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from benchqa.benchmark.builder import benchmark_content_hash, validate_frozen_benchmark
from benchqa.chunking.schemas import ChunkRecord
from benchqa.chunking.tokenizers import TokenCounter
from benchqa.config import sha256_file
from benchqa.evaluation.metrics import (
    evaluate_answer_against_annotations,
    normalize_text,
)
from benchqa.generation.cache import GenerationStore, compute_generation_cache_key
from benchqa.generation.context import pack_context_for_generation
from benchqa.generation.prompts import compute_prompt_hash
from benchqa.generation.provider import (
    GeminiProvider,
    GenerationService,
    load_api_key,
)
from benchqa.generation.rate_limiter import RateLimiter
from benchqa.generation.schemas import (
    ABSTENTION_TEXT,
    GenerationConfig,
    GenerationInput,
    GenerationResult,
    PackedContext,
    SuppliedChunk,
)
from benchqa.schemas import BenchmarkManifest, GoldReference

EXPECTED_BENCHMARK_ID = "qasper_en_180_v1"
EXPECTED_BENCHMARK_SHA256 = "06da352d2885251ec09f62c10fff9b7ce0d8a82966d95f2d754117a3dc98082a"
EXPECTED_SUBSET_SHA256 = "2f70800fd1b5696eb19f16a06d2d1cf1ddf6178eeb885b28dea7ac60ca875fcf"
EXPECTED_PROMPT_VERSION = "qa_grounded_v1"
EXPECTED_PROMPT_HASH = "65d6e41d53645071dd58bb2e7a020d1e4316ab401cfd97ec0ce0ffbe0a721b2d"
EXPECTED_GENERATOR_MODEL = "gemini-3.5-flash-lite"
EXPECTED_SUBSET_COUNTS = {
    "extractive": 36,
    "abstractive": 24,
    "yes_no": 20,
    "unanswerable": 16,
}

MAX_LIVE_ATTEMPTS_BUDGET = 332
CONSERVATIVE_RPM = 10
CONSERVATIVE_TPM = 200_000
CONSERVATIVE_RPD = 450
EST_OUTPUT_TOKENS_PER_ITEM = 110
GAP_HIGH_F1_THRESHOLD = 0.50
GAP_RETRIEVED_RECALL_THRESHOLD = 1.0

DEFAULT_OUTPUT_DIR = Path("artifacts/frozen_generation_phase7c_option_c")


@dataclass(frozen=True)
class OptionCConfigSpec:
    config_id: str
    label: str
    strategy: str
    method: Literal["bm25", "dense", "hybrid"]
    embedding: str | None
    top_k: int
    ranked_top10_filename: str
    per_question_filename: str


OPTION_C_CONFIGS: tuple[OptionCConfigSpec, ...] = (
    OptionCConfigSpec(
        config_id="C1_bm25_k8",
        label="BM25 (Sparse, K=8)",
        strategy="fixed_size",
        method="bm25",
        embedding=None,
        top_k=8,
        ranked_top10_filename="fixed_size__minilm_l6_v2__bm25_ranked_top10.jsonl",
        per_question_filename="fixed_size__minilm_l6_v2__bm25_per_question.jsonl",
    ),
    OptionCConfigSpec(
        config_id="C2_dense_minilm_k8",
        label="MiniLM-L6-v2 Dense (FAISS, K=8)",
        strategy="fixed_size",
        method="dense",
        embedding="minilm_l6_v2",
        top_k=8,
        ranked_top10_filename="fixed_size__minilm_l6_v2__dense_ranked_top10.jsonl",
        per_question_filename="fixed_size__minilm_l6_v2__dense_per_question.jsonl",
    ),
    OptionCConfigSpec(
        config_id="C3_hybrid_rrf_k8",
        label="Hybrid RRF (BM25 + MiniLM, K=8)",
        strategy="fixed_size",
        method="hybrid",
        embedding="minilm_l6_v2",
        top_k=8,
        ranked_top10_filename="fixed_size__minilm_l6_v2__hybrid_rrf_ranked_top10.jsonl",
        per_question_filename="fixed_size__minilm_l6_v2__hybrid_rrf_per_question.jsonl",
    ),
)


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _resolve_benchmark_dir(repo_root: Path) -> Path:
    bmk_dir = repo_root / "data" / "benchmark" / EXPECTED_BENCHMARK_ID
    if not bmk_dir.is_dir():
        bmk_dir = repo_root / "data" / "benchmarks" / EXPECTED_BENCHMARK_ID
    return bmk_dir


def build_locked_generation_config(
    *,
    requests_per_minute: int = CONSERVATIVE_RPM,
    requests_per_day: int = CONSERVATIVE_RPD,
    tokens_per_minute: int = CONSERVATIVE_TPM,
    max_total_requests_budget: int = MAX_LIVE_ATTEMPTS_BUDGET,
) -> GenerationConfig:
    """Return the immutable locked Phase 7C-C Gemini generator configuration."""
    return GenerationConfig(
        provider="google_genai",
        model=EXPECTED_GENERATOR_MODEL,
        prompt_version=EXPECTED_PROMPT_VERSION,
        temperature=0.0,
        max_output_tokens=512,
        max_input_context_tokens=4096,
        packing_policy="drop_tail_chunks",
        thinking_level="MINIMAL",
        requests_per_minute=requests_per_minute,
        requests_per_day=requests_per_day,
        tokens_per_minute=tokens_per_minute,
        max_total_requests_budget=max_total_requests_budget,
        allow_fallback=False,
    )


_PLACEHOLDER_VALUES = {"", "pending", "tbd", "n/a", "na", "none", "null", "todo"}
_REQUIRED_APPROVAL_FIELDS = (
    "approved_by",
    "approval_date",
    "approval_evidence_reference",
    "approved_research_scope",
    "recorded_by",
)


def _is_non_placeholder(value: object) -> bool:
    s = str(value or "").strip()
    return bool(s) and s.lower() not in _PLACEHOLDER_VALUES


def verify_live_execution_authorization(
    authorize_live: bool,
    faculty_approval_path: Path | None,
) -> dict[str, object]:
    """Fail-closed dual authorization gate for Stage 2 live Gemini generation."""
    if not authorize_live:
        raise PermissionError(
            "Stage 2 live generation is BLOCKED: explicit --authorize-live flag is required."
        )
    if faculty_approval_path is None or not faculty_approval_path.is_file():
        raise PermissionError(
            "Stage 2 live generation is BLOCKED: documented faculty approval JSON file is required."
        )
    payload = json.loads(faculty_approval_path.read_text(encoding="utf-8"))
    if payload.get("faculty_approval_status") != "APPROVED":
        raise PermissionError(
            "Stage 2 live generation is BLOCKED: faculty_approval_status must be 'APPROVED', "
            f"got '{payload.get('faculty_approval_status')}'."
        )
    if payload.get("selected_option") != "Option_C":
        raise PermissionError(
            "Stage 2 live generation is BLOCKED: faculty approval selected_option must be "
            "'Option_C'."
        )
    missing = [k for k in _REQUIRED_APPROVAL_FIELDS if not _is_non_placeholder(payload.get(k))]
    if missing:
        raise PermissionError(
            "Stage 2 live generation is BLOCKED: missing or placeholder approval fields: "
            + ", ".join(missing)
        )
    return payload


def _read_cumulative_budget_state(
    state_path: Path,
    store: GenerationStore,
    provider: str,
) -> tuple[int, float]:
    """Fail-closed reader returning `(cumulative_attempts_used, run_started_epoch)`.

    Takes the conservative maximum between durable `attempt_budget_state.json` and
    SQLite `api_usage_ledger` rows created at/after `run_started_epoch` (counting
    `in_flight`, `success`, `error`, `invalid_response`, and any other attempt status).
    """
    import time

    if not state_path.is_file():
        return 0, time.time()
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        recorded_attempts = int(raw["cumulative_attempts_used"])
        run_started_epoch = float(raw["run_started_epoch"])
        if recorded_attempts < 0:
            raise ValueError("negative cumulative_attempts_used")
    except Exception as exc:
        raise RuntimeError(
            f"Fail-closed: unable to parse persistent attempt budget state at {state_path}: {exc}"
        ) from exc

    try:
        ledger_attempts = store.count_requests_since(provider, run_started_epoch)
    except Exception as exc:
        raise RuntimeError(
            f"Fail-closed: unable to read SQLite api_usage_ledger for '{provider}': {exc}"
        ) from exc

    return max(recorded_attempts, ledger_attempts), run_started_epoch


def _write_budget_state_atomic(
    state_path: Path,
    *,
    run_started_epoch: float,
    max_attempts: int,
    cumulative_attempts_used: int,
    last_question_id: str | None,
    last_config_id: str | None,
    stopped_reason: str | None,
) -> None:
    payload = {
        "phase": "phase7c_option_c",
        "run_started_epoch": run_started_epoch,
        "max_attempts_budget": max_attempts,
        "cumulative_attempts_used": cumulative_attempts_used,
        "remaining_attempts_budget": max(0, max_attempts - cumulative_attempts_used),
        "last_question_id": last_question_id,
        "last_config_id": last_config_id,
        "stopped_reason": stopped_reason,
        "remote_execution_guarantee": (
            "bounded_budget_at_least_once_not_guaranteed_exactly_once_on_crash"
        ),
        "updated_at": datetime.now(UTC).isoformat(),
    }
    tmp = state_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(state_path)


def _extract_ranked_chunk_ids(rank_rec: dict, top_k: int) -> list[str]:
    if "chunk_ids" in rank_rec:
        return [str(cid) for cid in rank_rec["chunk_ids"][:top_k]]
    if "ranked_chunk_ids" in rank_rec:
        return [str(cid) for cid in rank_rec["ranked_chunk_ids"][:top_k]]
    if "results" in rank_rec:
        return [str(h["chunk_id"]) for h in rank_rec["results"][:top_k]]
    raise KeyError(f"Unrecognized ranked JSONL schema keys: {sorted(rank_rec.keys())}")


def verify_and_prepare_contexts(
    repo_root: Path,
    ref_tokenizer: TokenCounter,
    db_path: Path | None = None,
) -> tuple[dict[str, list[dict[str, object]]], dict[str, object]]:
    """Verify benchmark hash, 96-Q subset hash, prompt hash, and all 288 ordered K=8 contexts."""
    subset_path = repo_root / "artifacts" / "phase7_plan" / "frozen_eval_96_subset_manifest.json"
    subset_sha = sha256_file(subset_path)
    if subset_sha != EXPECTED_SUBSET_SHA256:
        raise ValueError(f"Subset manifest hash mismatch: {subset_sha} != {EXPECTED_SUBSET_SHA256}")
    subset = json.loads(subset_path.read_text(encoding="utf-8"))
    qids = list(subset["selected_question_ids"])
    dist = dict(subset["answer_type_distribution"])
    if len(qids) != 96 or int(subset["unique_papers"]) != 96:
        raise ValueError("Locked subset must contain 96 questions across 96 unique papers.")
    for k, exp_n in EXPECTED_SUBSET_COUNTS.items():
        if int(dist.get(k, -1)) != exp_n:
            raise ValueError(f"Subset answer type count mismatch for {k}: {dist.get(k)} != {exp_n}")

    prompt_hash = compute_prompt_hash(EXPECTED_PROMPT_VERSION)
    if prompt_hash != EXPECTED_PROMPT_HASH:
        raise ValueError(f"Prompt hash mismatch: {prompt_hash} != {EXPECTED_PROMPT_HASH}")

    bmk_dir = _resolve_benchmark_dir(repo_root)
    bmk_manifest_path = bmk_dir / "benchmark_manifest.json"
    bmk_manifest = BenchmarkManifest.model_validate_json(
        bmk_manifest_path.read_text(encoding="utf-8")
    )
    bmk_sha = benchmark_content_hash(bmk_manifest)
    if bmk_sha != EXPECTED_BENCHMARK_SHA256:
        raise ValueError(
            f"Benchmark content hash mismatch: {bmk_sha} != {EXPECTED_BENCHMARK_SHA256}"
        )
    bmk_val = validate_frozen_benchmark(bmk_dir)
    if not bmk_val.get("valid"):
        raise ValueError(f"Frozen benchmark validation failed: {bmk_val.get('errors')}")

    eval_qs = {r["question_id"]: r for r in _load_jsonl(bmk_dir / "eval_questions.jsonl")}
    eval_gold_raw = {
        r["question_id"]: r for r in _load_jsonl(bmk_dir / "eval_gold_references.jsonl")
    }

    chunk_files = (repo_root / "artifacts" / "chunking_eval_v1_1").glob("fixed_size_*_chunks.jsonl")
    cfile = sorted(chunk_files)[0]
    chunks_by_id: dict[str, ChunkRecord] = {}
    with cfile.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                cr = ChunkRecord.model_validate_json(line)
                chunks_by_id[cr.chunk_id] = cr

    gen_cfg = build_locked_generation_config()
    cache_keys_existing: set[str] = set()
    resolved_db = db_path or (repo_root / "data" / "benchqa.db")
    if resolved_db.is_file():
        conn = sqlite3.connect(f"file:{resolved_db}?mode=ro", uri=True)
        try:
            cache_keys_existing = {
                r[0] for r in conn.execute("SELECT cache_key FROM generation_cache").fetchall()
            }
        finally:
            conn.close()

    prepared_by_cfg: dict[str, list[dict[str, object]]] = {}
    unique_ctx_hashes: set[str] = set()
    cross_paper_violations = 0
    packing_exclusions_total = 0
    missing_chunk_errors = 0
    gold_leak_violations = 0
    total_prompt_tokens = 0
    max_prompt_tokens = 0
    cache_hits = 0
    per_cfg_stats: dict[str, dict[str, object]] = {}

    for spec in OPTION_C_CONFIGS:
        rank_path = repo_root / "cache" / "retrieval_eval" / spec.ranked_top10_filename
        ranked_by_qid = {r["question_id"]: r for r in _load_jsonl(rank_path)}
        jobs: list[dict[str, object]] = []
        cfg_tokens = 0
        cfg_excl = 0
        cfg_hits = 0
        cfg_max_tok = 0

        for qid in qids:
            q_rec = eval_qs[qid]
            pid = str(q_rec["paper_id"])
            q_text = str(q_rec["question_text"])
            rank_rec = ranked_by_qid[qid]
            if "paper_id" in rank_rec and str(rank_rec["paper_id"]) != pid:
                cross_paper_violations += 1
            raw_cids = _extract_ranked_chunk_ids(rank_rec, spec.top_k)
            ret_latency_ms = (
                float(rank_rec["latency_ms"]) if rank_rec.get("latency_ms") is not None else None
            )

            supplied: list[SuppliedChunk] = []
            for rank_i, cid in enumerate(raw_cids, start=1):
                cr = chunks_by_id.get(cid)
                if cr is None:
                    missing_chunk_errors += 1
                    continue
                if cr.paper_id != pid:
                    cross_paper_violations += 1
                supplied.append(
                    SuppliedChunk(
                        chunk_id=cid,
                        paper_id=cr.paper_id,
                        rank=rank_i,
                        text=cr.text,
                        token_count=cr.token_count,
                        source_paragraph_ids=list(cr.source_paragraph_ids),
                        source_spans=list(cr.source_spans),
                    )
                )
            gen_inp = GenerationInput(
                question_id=qid,
                paper_id=pid,
                question_text=q_text,
                retrieved_chunks=supplied,
            )
            packed: PackedContext = pack_context_for_generation(gen_inp, gen_cfg, ref_tokenizer)
            for forbidden in ("reference_answers", "gold_evidence", "is_unanswerable"):
                if forbidden in packed.user_prompt or forbidden in packed.system_instruction:
                    gold_leak_violations += 1
            unique_ctx_hashes.add(packed.context_content_hash)
            cfg_tokens += packed.reference_prompt_tokens
            cfg_max_tok = max(cfg_max_tok, packed.reference_prompt_tokens)
            total_prompt_tokens += packed.reference_prompt_tokens
            max_prompt_tokens = max(max_prompt_tokens, packed.reference_prompt_tokens)
            cfg_excl += len(packed.excluded_chunk_ids)
            packing_exclusions_total += len(packed.excluded_chunk_ids)

            ck = compute_generation_cache_key(gen_cfg, prompt_hash, qid, q_text, packed)
            hit = ck in cache_keys_existing
            if hit:
                cache_hits += 1
                cfg_hits += 1

            jobs.append(
                {
                    "config_id": spec.config_id,
                    "question_id": qid,
                    "paper_id": pid,
                    "question_text": q_text,
                    "retrieval_latency_ms": ret_latency_ms,
                    "primary_answer_type": str(eval_gold_raw[qid].get("primary_answer_type") or ""),
                    "is_unanswerable": bool(eval_gold_raw[qid].get("is_unanswerable", False)),
                    "included_chunk_ids": packed.included_chunk_ids,
                    "excluded_chunk_ids": packed.excluded_chunk_ids,
                    "context_content_hash": packed.context_content_hash,
                    "reference_prompt_tokens": packed.reference_prompt_tokens,
                    "cache_key": ck,
                    "cache_hit": hit,
                    "packed_context": packed,
                }
            )
        prepared_by_cfg[spec.config_id] = jobs
        per_cfg_stats[spec.config_id] = {
            "job_count": len(jobs),
            "sum_prompt_tokens": cfg_tokens,
            "mean_prompt_tokens": round(cfg_tokens / len(jobs), 2),
            "max_prompt_tokens": cfg_max_tok,
            "packing_exclusions": cfg_excl,
            "cache_hits": cfg_hits,
        }

    total_jobs = sum(len(v) for v in prepared_by_cfg.values())
    verdict = {
        "verified": (
            total_jobs == 288
            and cross_paper_violations == 0
            and missing_chunk_errors == 0
            and gold_leak_violations == 0
            and packing_exclusions_total == 0
        ),
        "total_jobs": total_jobs,
        "unique_context_hashes": len(unique_ctx_hashes),
        "cross_paper_violations": cross_paper_violations,
        "missing_chunk_errors": missing_chunk_errors,
        "gold_leak_violations": gold_leak_violations,
        "packing_exclusions_total": packing_exclusions_total,
        "total_reference_prompt_tokens": total_prompt_tokens,
        "mean_reference_prompt_tokens": round(total_prompt_tokens / total_jobs, 2),
        "max_reference_prompt_tokens": max_prompt_tokens,
        "existing_cache_hits": cache_hits,
        "cache_misses_requiring_live_calls": total_jobs - cache_hits,
        "per_configuration": per_cfg_stats,
    }
    return prepared_by_cfg, verdict


def run_stage1_preflight(
    repo_root: Path,
    ref_tokenizer: TokenCounter,
    output_dir: Path | None = None,
) -> dict[str, object]:
    """Generate the 7 legitimate Stage 1 offline preparation artifacts (zero live API calls)."""
    out = output_dir or (repo_root / DEFAULT_OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    _, ctx_ver = verify_and_prepare_contexts(repo_root, ref_tokenizer)

    est_in_tok = int(ctx_ver["total_reference_prompt_tokens"])  # type: ignore[arg-type]
    est_misses = int(ctx_ver["cache_misses_requiring_live_calls"])  # type: ignore[arg-type]
    est_out_tok = est_misses * EST_OUTPUT_TOKENS_PER_ITEM
    est_total_tok = est_in_tok + est_out_tok
    now = datetime.now(UTC).isoformat()

    protocol_manifest = {
        "phase": "phase7c_option_c",
        "selected_option": "Option_C_objective_end_to_end_no_automated_judge",
        "amendment_classification": "prospective_methodological_amendment_pre_execution",
        "benchmark_id": EXPECTED_BENCHMARK_ID,
        "benchmark_manifest_sha256": EXPECTED_BENCHMARK_SHA256,
        "subset_manifest_path": "artifacts/phase7_plan/frozen_eval_96_subset_manifest.json",
        "subset_manifest_sha256": EXPECTED_SUBSET_SHA256,
        "subset_composition": EXPECTED_SUBSET_COUNTS,
        "judge_enabled": False,
        "faithfulness_metrics_status": "NOT_EVALUATED",
        "historical_judge_v1_status": "INCONCLUSIVE_PROVISIONAL",
        "gap_analysis_thresholds": {
            "high_token_f1_threshold": GAP_HIGH_F1_THRESHOLD,
            "evidence_retrieved_recall_threshold": GAP_RETRIEVED_RECALL_THRESHOLD,
        },
        "bootstrap": {"method": "paper_clustered_bootstrap", "resamples": 2000, "seed": 42},
        "created_at": now,
    }
    config_manifest = {
        "generator": build_locked_generation_config().model_dump(mode="json"),
        "prompt_hash": EXPECTED_PROMPT_HASH,
        "abstention_canonical_text": ABSTENTION_TEXT,
        "retrieval_configurations": [
            {
                "config_id": c.config_id,
                "label": c.label,
                "strategy": c.strategy,
                "method": c.method,
                "embedding": c.embedding,
                "top_k": c.top_k,
            }
            for c in OPTION_C_CONFIGS
        ],
        "single_varied_factor": "retrieval_method",
        "judge_configuration": None,
    }
    execution_plan = {
        "stage": "stage_1_offline_preparation",
        "total_logical_jobs": 288,
        "expected_unique_contexts": ctx_ver["unique_context_hashes"],
        "cache_hits": ctx_ver["existing_cache_hits"],
        "live_jobs_needed": est_misses,
        "max_live_attempts_including_retries": MAX_LIVE_ATTEMPTS_BUDGET,
        "execution_mode": "sequential_single_request",
        "judge_calls_planned": 0,
        "groq_calls_planned": 0,
    }
    budget_estimate = {
        "provider": "google_genai",
        "model": EXPECTED_GENERATOR_MODEL,
        "estimated_input_tokens": est_in_tok,
        "estimated_output_tokens": est_out_tok,
        "estimated_total_tokens": est_total_tok,
        "estimated_with_15pct_retry_tokens": int(round(est_total_tok * 1.15)),
        "historical_provider_limits_unreverified": {"rpm": 15, "tpm": 250_000, "rpd": 500},
        "local_conservative_limits": {
            "rpm": CONSERVATIVE_RPM,
            "tpm": CONSERVATIVE_TPM,
            "rpd": CONSERVATIVE_RPD,
        },
        "estimated_utc_days_gemini_only": max(
            1, (MAX_LIVE_ATTEMPTS_BUDGET + CONSERVATIVE_RPD - 1) // CONSERVATIVE_RPD
        ),
        "estimated_monetary_cost_usd": 0.0,
        "note": (
            "Estimate only; re-verify live free-tier quotas in Google AI Studio before Stage 2."
        ),
    }
    approval_status = {
        "faculty_approval_status": "PENDING",
        "faculty_approval_document": None,
        "owner_live_execution_authorized": False,
        "live_api_quota_reverified": False,
        "stage_2_blocked_until_both_approved": True,
        "updated_at": now,
    }
    preflight_report = {
        "status": "READY_OFFLINE_AWAITING_APPROVAL" if ctx_ver["verified"] else "PREFLIGHT_FAILED",
        "context_verification_passed": ctx_ver["verified"],
        "live_api_calls_made": 0,
        "groq_calls_made": 0,
        "api_expenditure_usd": 0.0,
        "created_at": now,
    }

    artifacts = {
        "protocol_manifest.json": protocol_manifest,
        "execution_plan.json": execution_plan,
        "configuration_manifest.json": config_manifest,
        "context_verification.json": ctx_ver,
        "budget_estimate.json": budget_estimate,
        "approval_status.json": approval_status,
        "preflight_report.json": preflight_report,
    }
    for name, payload in artifacts.items():
        (out / name).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return {
        "output_dir": str(out),
        "artifacts_written": list(artifacts.keys()),
        **preflight_report,
        "budget_estimate": budget_estimate,
        "context_verification": ctx_ver,
    }


def run_option_c_dry_run(
    repo_root: Path,
    ref_tokenizer: TokenCounter,
    output_dir: Path | None = None,
) -> dict[str, object]:
    """Perform a 100% offline dry run verifying all 288 jobs without opening network/API."""
    _, ctx_ver = verify_and_prepare_contexts(repo_root, ref_tokenizer)
    est_in = int(ctx_ver["total_reference_prompt_tokens"])  # type: ignore[arg-type]
    misses = int(ctx_ver["cache_misses_requiring_live_calls"])  # type: ignore[arg-type]
    out_summary = {
        "mode": "dry-run",
        "dry_run_passed": bool(ctx_ver["verified"]),
        "total_jobs": ctx_ver["total_jobs"],
        "unique_context_hashes": ctx_ver["unique_context_hashes"],
        "existing_cache_hits": ctx_ver["existing_cache_hits"],
        "cache_misses_requiring_live_calls": misses,
        "estimated_input_tokens": est_in,
        "estimated_output_tokens": misses * EST_OUTPUT_TOKENS_PER_ITEM,
        "max_live_attempts_budget": MAX_LIVE_ATTEMPTS_BUDGET,
        "judge_enabled": False,
        "live_api_calls_made": 0,
        "groq_calls_made": 0,
        "api_expenditure_usd": 0.0,
        "per_configuration": ctx_ver["per_configuration"],
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "dry_run_report.json").write_text(
            json.dumps(out_summary, indent=2) + "\n", encoding="utf-8"
        )
    return out_summary


def run_option_c_live(
    *,
    repo_root: Path,
    ref_tokenizer: TokenCounter,
    authorize_live: bool,
    faculty_approval_path: Path | None,
    output_dir: Path | None = None,
    db_path: Path | None = None,
    max_attempts: int = MAX_LIVE_ATTEMPTS_BUDGET,
    rpd_limit: int = CONSERVATIVE_RPD,
    provider_override=None,
) -> dict[str, object]:
    """Execute Stage 2 live Gemini generation behind the fail-closed dual authorization gate.

    `provider_override` is intended exclusively for isolated unit tests in `tests/`.
    """
    approval = verify_live_execution_authorization(authorize_live, faculty_approval_path)
    out = output_dir or (repo_root / DEFAULT_OUTPUT_DIR)
    pred_dir = out / "raw_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    resolved_db = db_path or (repo_root / "data" / "benchqa.db")
    prepared_by_cfg, ctx_ver = verify_and_prepare_contexts(
        repo_root, ref_tokenizer, db_path=resolved_db
    )
    if not ctx_ver["verified"]:
        raise RuntimeError(f"Context verification failed before live run: {ctx_ver}")

    gen_cfg = build_locked_generation_config(
        requests_per_day=rpd_limit,
        max_total_requests_budget=max_attempts,
    )
    store = GenerationStore(resolved_db)
    limiter = RateLimiter(
        store=store,
        provider=gen_cfg.provider,
        requests_per_minute=gen_cfg.requests_per_minute,
        requests_per_day=rpd_limit,
        tokens_per_minute=gen_cfg.tokens_per_minute,
    )

    if provider_override is not None:
        provider = provider_override
        secrets: list[str] = []
    else:
        api_key = load_api_key(gen_cfg.api_key_env)
        if not api_key:
            raise RuntimeError(f"Missing required environment key: {gen_cfg.api_key_env}")
        provider = GeminiProvider(api_key=api_key)
        secrets = [api_key]

    service = GenerationService(
        gen_config=gen_cfg,
        store=store,
        provider=provider,
        rate_limiter=limiter,
        secret_values=secrets,
    )

    budget_state_path = out / "attempt_budget_state.json"
    cumulative_attempts_used, run_started_epoch = _read_cumulative_budget_state(
        budget_state_path, store, gen_cfg.provider
    )
    remaining_budget = max(0, max_attempts - cumulative_attempts_used)
    live_attempts_in_invocation = 0
    cache_hits_total = 0
    stopped_reason: str | None = None
    per_cfg_counts: dict[str, dict[str, int]] = {}

    _write_budget_state_atomic(
        budget_state_path,
        run_started_epoch=run_started_epoch,
        max_attempts=max_attempts,
        cumulative_attempts_used=cumulative_attempts_used,
        last_question_id=None,
        last_config_id=None,
        stopped_reason=None,
    )

    for spec in OPTION_C_CONFIGS:
        ckpt_path = pred_dir / f"{spec.config_id}_predictions.jsonl"
        completed_by_qid: dict[str, GenerationResult] = {}
        if ckpt_path.is_file():
            for line in ckpt_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = GenerationResult.model_validate_json(line)
                except Exception:
                    continue
                if rec.status == "success" and rec.structured_answer is not None:
                    completed_by_qid[rec.question_id] = rec

        counts = {"success": 0, "failed": 0, "cache_hit": 0, "live_attempts": 0}
        ordered_results: list[GenerationResult] = []
        for job in prepared_by_cfg[spec.config_id]:
            qid = str(job["question_id"])
            if qid in completed_by_qid:
                res = completed_by_qid[qid]
                counts["success"] += 1
                counts["cache_hit"] += 1
                cache_hits_total += 1
                ordered_results.append(res)
                continue

            if remaining_budget <= 0 and store.get_cached_success(str(job["cache_key"])) is None:
                stopped_reason = "budget_exhausted"
                break

            res = service.generate(
                question_id=qid,
                paper_id=str(job["paper_id"]),
                question_text=str(job["question_text"]),
                packed=job["packed_context"],  # type: ignore[arg-type]
                retrieval_latency_ms=job["retrieval_latency_ms"],  # type: ignore[arg-type]
                use_cache=True,
                remaining_run_budget=remaining_budget,
            )
            cumulative_attempts_used += res.live_attempts_in_run
            live_attempts_in_invocation += res.live_attempts_in_run
            remaining_budget = max(0, max_attempts - cumulative_attempts_used)
            counts["live_attempts"] += res.live_attempts_in_run
            if res.cache_hit:
                counts["cache_hit"] += 1
                cache_hits_total += 1
            if res.status == "success":
                counts["success"] += 1
            else:
                counts["failed"] += 1
            ordered_results.append(res)

            # Atomic checkpoint rewrite preserving all completed records (never truncating tail)
            merged_by_qid: dict[str, GenerationResult] = dict(completed_by_qid)
            for item in ordered_results:
                merged_by_qid[item.question_id] = item
            job_order = [str(j["question_id"]) for j in prepared_by_cfg[spec.config_id]]
            full_rows = [merged_by_qid[q] for q in job_order if q in merged_by_qid]
            tmp_path = ckpt_path.with_suffix(".jsonl.tmp")
            tmp_path.write_text(
                "\n".join(r.model_dump_json() for r in full_rows) + "\n",
                encoding="utf-8",
            )
            tmp_path.replace(ckpt_path)

            if res.status in ("quota_stopped", "skipped_budget"):
                stopped_reason = res.status
            elif res.error_type and res.error_type.startswith("FatalHTTP"):
                stopped_reason = f"fatal_auth_or_config_error:{res.error_type}"
            elif remaining_budget <= 0 and res.live_attempts_in_run > 0:
                stopped_reason = "budget_exhausted"

            _write_budget_state_atomic(
                budget_state_path,
                run_started_epoch=run_started_epoch,
                max_attempts=max_attempts,
                cumulative_attempts_used=cumulative_attempts_used,
                last_question_id=qid,
                last_config_id=spec.config_id,
                stopped_reason=stopped_reason,
            )
            if stopped_reason is not None:
                break

        per_cfg_counts[spec.config_id] = counts
        if stopped_reason is not None:
            break

    summary = {
        "mode": "run",
        "approved_by": approval.get("approved_by"),
        "judge_enabled": False,
        "groq_calls_made": 0,
        "live_attempts_in_invocation": live_attempts_in_invocation,
        "cumulative_attempts_used": cumulative_attempts_used,
        "remaining_attempts_budget": remaining_budget,
        "max_attempts_budget": max_attempts,
        "cache_hits_total": cache_hits_total,
        "stopped_reason": stopped_reason,
        "remote_execution_guarantee": (
            "bounded_budget_at_least_once_not_guaranteed_exactly_once_on_crash"
        ),
        "per_configuration": per_cfg_counts,
        "updated_at": datetime.now(UTC).isoformat(),
    }
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def classify_retrieval_answer_gap(
    *,
    is_unanswerable: bool,
    abstained: bool,
    recall_at_8: float | None,
    token_f1: float | None,
) -> str:
    """Assign each question deterministically into one of the 7 predefined gap categories."""
    if is_unanswerable:
        return "unanswerable_abstained" if abstained else "unanswerable_substantive_answer"
    retrieved = recall_at_8 is not None and recall_at_8 >= GAP_RETRIEVED_RECALL_THRESHOLD
    if abstained:
        return "evidence_retrieved_abstained" if retrieved else "evidence_missed_abstained"
    high_overlap = token_f1 is not None and token_f1 >= GAP_HIGH_F1_THRESHOLD
    if retrieved:
        return (
            "evidence_retrieved_high_overlap"
            if high_overlap
            else "evidence_retrieved_low_overlap"
        )
    return "evidence_missed_low_overlap"


def score_objective_prediction(
    *,
    gold: GoldReference,
    generated_answer: str,
    abstained: bool,
    cited_chunk_ids: list[str],
    included_chunk_ids: list[str],
    recall_at_8: float | None,
    status: str,
) -> dict[str, object]:
    """Compute objective metrics for a single prediction without touching any judge."""
    valid_set = set(included_chunk_ids)
    valid_cites = [c for c in cited_chunk_ids if c in valid_set]
    invalid_cites = [c for c in cited_chunk_ids if c not in valid_set]
    citation_valid = len(invalid_cites) == 0 if cited_chunk_ids else abstained
    citation_complete = (not abstained and len(valid_cites) >= 1) or (
        abstained and len(cited_chunk_ids) == 0
    )

    if status != "success":
        return {
            "status": status,
            "exact_match": None,
            "token_f1": None,
            "yes_no_correct": None,
            "citation_valid": None,
            "citation_complete": None,
            "invalid_citation_count": None,
            "missing_citation": None,
            "has_valid_citation": None,
            "gap_category": "failed_generation",
        }

    em: float | None = None
    f1: float | None = None
    yn_correct: bool | None = None
    if not gold.is_unanswerable:
        ann_groups = [a.reference_strings for a in gold.annotations]
        m = evaluate_answer_against_annotations(
            prediction="" if abstained else generated_answer,
            annotation_reference_groups=ann_groups,
            is_unanswerable=False,
        )
        em = m["exact_match"].value
        f1 = m["token_f1"].value
        if gold.primary_answer_type == "yes_no":
            if abstained:
                yn_correct = False
            else:
                norm_pred = normalize_text(generated_answer)
                yn_pred = (
                    "yes"
                    if norm_pred.startswith("yes")
                    else ("no" if norm_pred.startswith("no") else None)
                )
                norm_refs = {
                    normalize_text(s)
                    for grp in ann_groups
                    for s in grp
                    if s and normalize_text(s)
                }
                yn_correct = (yn_pred in norm_refs) if yn_pred is not None else False

    return {
        "status": status,
        "exact_match": em,
        "token_f1": f1,
        "yes_no_correct": yn_correct,
        "citation_valid": citation_valid,
        "citation_complete": citation_complete,
        "invalid_citation_count": len(invalid_cites),
        "missing_citation": (not abstained and len(cited_chunk_ids) == 0),
        "has_valid_citation": len(valid_cites) >= 1,
        "gap_category": classify_retrieval_answer_gap(
            is_unanswerable=gold.is_unanswerable,
            abstained=abstained,
            recall_at_8=recall_at_8,
            token_f1=f1,
        ),
    }


def paired_paper_bootstrap_diff(
    rows_a: list[dict[str, object]],
    rows_b: list[dict[str, object]],
    metric_key: str,
    resamples: int = 2000,
    seed: int = 42,
) -> dict[str, object]:
    """Paired paper-clustered bootstrap CI for `metric(B) - metric(A)` (seed=42, 2000 resamples)."""
    map_a = {str(r["question_id"]): r for r in rows_a}
    map_b = {str(r["question_id"]): r for r in rows_b}
    common = sorted(set(map_a) & set(map_b))
    by_paper: dict[str, list[float]] = defaultdict(list)
    for qid in common:
        va = map_a[qid].get(metric_key)
        vb = map_b[qid].get(metric_key)
        if va is None or vb is None:
            continue
        by_paper[str(map_a[qid]["paper_id"])].append(float(vb) - float(va))
    papers = sorted(by_paper.keys())
    n_pairs = sum(len(v) for v in by_paper.values())
    if n_pairs == 0 or len(papers) < 2:
        return {"defined": False, "n_pairs": n_pairs, "n_papers": len(papers)}
    rng = random.Random(seed)
    diffs: list[float] = []
    obs_mean = sum(sum(v) for v in by_paper.values()) / n_pairs
    for _ in range(resamples):
        tot = 0.0
        cnt = 0
        for _ in range(len(papers)):
            arr = by_paper[papers[rng.randrange(len(papers))]]
            tot += sum(arr)
            cnt += len(arr)
        diffs.append(tot / cnt if cnt else 0.0)
    diffs.sort()
    return {
        "defined": True,
        "n_pairs": n_pairs,
        "n_papers": len(papers),
        "resamples": resamples,
        "seed": seed,
        "mean_diff_b_minus_a": round(obs_mean, 4),
        "ci_low": round(diffs[int(0.025 * resamples)], 4),
        "ci_high": round(diffs[min(resamples - 1, int(0.975 * resamples))], 4),
    }


def summarize_faithfulness_placeholder() -> dict[str, object]:
    """Explicit null / NOT_EVALUATED faithfulness block for Option C outputs."""
    return {
        "status": "NOT_EVALUATED",
        "automated_substantive_faithfulness": None,
        "supported_answer_coverage": None,
        "judge_based_abstention_appropriateness": None,
        "human_validated_faithfulness": None,
        "judge_calls_made": 0,
    }


def summarize_counts(items: list[dict[str, object]]) -> dict[str, int]:
    return dict(sorted(Counter(str(x.get("gap_category", "unknown")) for x in items).items()))


def evaluate_option_c_artifacts(
    repo_root: Path,
    output_dir: Path | None = None,
) -> dict[str, object]:
    """Offline evaluation of persisted Option C predictions (zero API calls, no judge)."""
    out = output_dir or (repo_root / DEFAULT_OUTPUT_DIR)
    pred_dir = out / "raw_predictions"
    eval_dir = out / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)

    bmk_dir = _resolve_benchmark_dir(repo_root)
    golds = {
        r.question_id: r
        for line in (bmk_dir / "eval_gold_references.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
        for r in [GoldReference.model_validate_json(line)]
    }

    per_cfg_rows: dict[str, list[dict[str, object]]] = {}
    per_cfg_summary: dict[str, dict[str, object]] = {}

    for spec in OPTION_C_CONFIGS:
        ckpt_path = pred_dir / f"{spec.config_id}_predictions.jsonl"
        if not ckpt_path.is_file():
            raise FileNotFoundError(
                f"Predictions file missing for {spec.config_id}: {ckpt_path}. "
                "Execute Stage 2 only after faculty approval."
            )
        ret_path = (
            repo_root
            / "artifacts"
            / "frozen_retrieval_phase7a"
            / "per_question"
            / spec.per_question_filename
        )
        ret_by_qid = {r["question_id"]: r for r in _load_jsonl(ret_path)}

        rows: list[dict[str, object]] = []
        em_vals: list[float] = []
        f1_vals: list[float] = []
        yn_vals: list[float] = []
        ans_abs = 0
        ans_tot = 0
        unans_abs = 0
        unans_tot = 0
        sub_cit_valid = 0
        sub_cit_complete = 0
        sub_tot = 0
        failed_tot = 0

        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            res = GenerationResult.model_validate_json(line)
            gold = golds[res.question_id]
            k8 = (ret_by_qid.get(res.question_id) or {}).get("metrics_by_k", {}).get("8", {})
            rec8 = k8.get("recall_at_k") if k8.get("defined") else None
            sa = res.structured_answer
            scored = score_objective_prediction(
                gold=gold,
                generated_answer=sa.answer if sa else "",
                abstained=sa.abstained if sa else False,
                cited_chunk_ids=list(sa.cited_chunk_ids) if sa else [],
                included_chunk_ids=res.included_chunk_ids,
                recall_at_8=float(rec8) if rec8 is not None else None,
                status=res.status,
            )
            if res.status != "success" or sa is None:
                failed_tot += 1
            else:
                if gold.is_unanswerable:
                    unans_tot += 1
                    if sa.abstained:
                        unans_abs += 1
                else:
                    ans_tot += 1
                    if sa.abstained:
                        ans_abs += 1
                    else:
                        sub_tot += 1
                        if scored["citation_valid"]:
                            sub_cit_valid += 1
                        if scored["citation_complete"]:
                            sub_cit_complete += 1
                if scored["exact_match"] is not None:
                    em_vals.append(float(scored["exact_match"]))  # type: ignore[arg-type]
                if scored["token_f1"] is not None:
                    f1_vals.append(float(scored["token_f1"]))  # type: ignore[arg-type]
                if scored["yes_no_correct"] is not None:
                    yn_vals.append(1.0 if scored["yes_no_correct"] else 0.0)

            rows.append(
                {
                    "config_id": spec.config_id,
                    "question_id": res.question_id,
                    "paper_id": res.paper_id,
                    "primary_answer_type": gold.primary_answer_type,
                    "is_unanswerable": gold.is_unanswerable,
                    "recall_at_8": rec8,
                    "abstained": sa.abstained if sa else None,
                    "api_latency_ms": res.api_latency_ms,
                    "input_tokens": res.provider_usage.input_tokens,
                    "output_tokens": res.provider_usage.output_tokens,
                    **scored,
                }
            )

        per_cfg_rows[spec.config_id] = rows
        expected_answerable = 80
        missing_count = max(0, 96 - len(rows))
        non_success_answerable = sum(
            1 for r in rows if (not r["is_unanswerable"]) and r["status"] != "success"
        )
        obs_em = round(sum(em_vals) / len(em_vals), 4) if em_vals else None
        obs_f1 = round(sum(f1_vals) / len(f1_vals), 4) if f1_vals else None
        by_type: dict[str, dict[str, object]] = {}
        for atype in ("extractive", "abstractive", "yes_no", "unanswerable"):
            t_rows = [r for r in rows if r["primary_answer_type"] == atype]
            t_ok = [r for r in t_rows if r["status"] == "success"]
            t_em = [float(r["exact_match"]) for r in t_ok if r["exact_match"] is not None]
            t_f1 = [float(r["token_f1"]) for r in t_ok if r["token_f1"] is not None]
            t_abs = [r for r in t_ok if r["abstained"] is True]
            by_type[atype] = {
                "total": len(t_rows),
                "success": len(t_ok),
                "failed": len(t_rows) - len(t_ok),
                "abstained": len(t_abs),
                "exact_match_mean": round(sum(t_em) / len(t_em), 4) if t_em else None,
                "token_f1_mean": round(sum(t_f1) / len(t_f1), 4) if t_f1 else None,
            }

        sens_denom = len(em_vals) + non_success_answerable
        per_cfg_summary[spec.config_id] = {
            "total_records": len(rows),
            "success_count": len(rows) - failed_tot,
            "failed_count": failed_tot,
            "missing_count": missing_count,
            "exact_match_mean": obs_em,
            "token_f1_mean": obs_f1,
            "yes_no_accuracy": round(sum(yn_vals) / len(yn_vals), 4) if yn_vals else None,
            "yes_no_correct": int(sum(yn_vals)),
            "yes_no_total": len(yn_vals),
            "answerable_abstention_rate": round(ans_abs / ans_tot, 4) if ans_tot else None,
            "answerable_abstention": {
                "abstained": ans_abs,
                "total": ans_tot,
                "rate": round(ans_abs / ans_tot, 4) if ans_tot else None,
            },
            "unanswerable_abstention_rate": round(unans_abs / unans_tot, 4) if unans_tot else None,
            "unanswerable_abstention": {
                "abstained": unans_abs,
                "total": unans_tot,
                "rate": round(unans_abs / unans_tot, 4) if unans_tot else None,
            },
            "substantive_citation_validity": round(sub_cit_valid / sub_tot, 4) if sub_tot else None,
            "substantive_citation_completeness": (
                round(sub_cit_complete / sub_tot, 4) if sub_tot else None
            ),
            "citation_validity_note": (
                "Citation ID validity checks chunk membership in the supplied prompt only; "
                "it does NOT establish factual entailment or faithfulness."
            ),
            "failure_sensitivity_bounds": {
                "expected_answerable_subset": expected_answerable,
                "observed_defined_answerable": len(em_vals),
                "failed_answerable_records": non_success_answerable,
                "em_worst_case_failed_as_0": (
                    round(sum(em_vals) / sens_denom, 4) if sens_denom else None
                ),
                "em_best_case_failed_as_1": (
                    round((sum(em_vals) + non_success_answerable) / sens_denom, 4)
                    if sens_denom
                    else None
                ),
                "f1_worst_case_failed_as_0": (
                    round(sum(f1_vals) / sens_denom, 4) if sens_denom else None
                ),
                "f1_best_case_failed_as_1": (
                    round((sum(f1_vals) + non_success_answerable) / sens_denom, 4)
                    if sens_denom
                    else None
                ),
            },
            "answer_type_breakdown": by_type,
            "gap_counts": summarize_counts(rows),
            "faithfulness": summarize_faithfulness_placeholder(),
        }

    comparisons = {}
    complete_case_comparisons = {}
    for a_id, b_id in (
        ("C1_bm25_k8", "C2_dense_minilm_k8"),
        ("C1_bm25_k8", "C3_hybrid_rrf_k8"),
        ("C2_dense_minilm_k8", "C3_hybrid_rrf_k8"),
    ):
        key = f"{b_id}_minus_{a_id}"
        comparisons[key] = {
            "token_f1": paired_paper_bootstrap_diff(
                per_cfg_rows[a_id], per_cfg_rows[b_id], "token_f1"
            ),
            "exact_match": paired_paper_bootstrap_diff(
                per_cfg_rows[a_id], per_cfg_rows[b_id], "exact_match"
            ),
        }
        ok_a = {str(r["question_id"]) for r in per_cfg_rows[a_id] if r["status"] == "success"}
        ok_b = {str(r["question_id"]) for r in per_cfg_rows[b_id] if r["status"] == "success"}
        common_ok = ok_a & ok_b
        cc_a = [r for r in per_cfg_rows[a_id] if str(r["question_id"]) in common_ok]
        cc_b = [r for r in per_cfg_rows[b_id] if str(r["question_id"]) in common_ok]
        complete_case_comparisons[key] = {
            "aligned_complete_case_questions": len(common_ok),
            "token_f1": paired_paper_bootstrap_diff(cc_a, cc_b, "token_f1"),
            "exact_match": paired_paper_bootstrap_diff(cc_a, cc_b, "exact_match"),
        }

    report = {
        "phase": "phase7c_option_c",
        "judge_enabled": False,
        "faithfulness": summarize_faithfulness_placeholder(),
        "configurations": per_cfg_summary,
        "paired_bootstrap_comparisons": comparisons,
        "complete_case_comparisons": complete_case_comparisons,
        "evaluated_at": datetime.now(UTC).isoformat(),
    }
    (eval_dir / "option_c_evaluation_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report
