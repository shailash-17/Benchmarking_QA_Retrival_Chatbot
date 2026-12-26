"""Artifact discovery, schema validation, and SHA-256 integrity checks for Phase 8A.

Never hardcodes research scores or mixes `dev` and `eval` splits. Raises actionable errors
when required persisted experiment artifacts are missing or fail hash/schema validation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from benchqa.config import sha256_file

ANALYSIS_SCHEMA_VERSION = "1.0.0"

EXPECTED_PHASE7A_FILES: tuple[str, ...] = (
    "primary_10_comparison.json",
    "extended_28_comparison.json",
    "matched_token_budget.json",
    "bootstrap_comparisons.json",
    "answer_type_breakdowns_k8.json",
    "run_manifest.json",
    "protocol_snapshot.json",
)

EXPECTED_PHASE7A1_FILES: tuple[str, ...] = (
    "corrected_matched_token_budget.json",
    "corrected_bootstrap.json",
    "amendment_manifest.json",
    "frozen_index_deep_validation.json",
)


class ArtifactIntegrityError(ValueError):
    """Raised when a required experiment artifact is missing, malformed, or hash-mismatched."""


@dataclass(frozen=True)
class LoadedAnalysisArtifacts:
    """Strongly typed bundle of genuine persisted artifacts across dev and frozen eval splits."""

    repo_root: Path
    source_hashes: dict[str, str]
    # Frozen eval (Phase 7A + 7A.1)
    primary_10: list[dict[str, object]]
    extended_28: list[dict[str, object]]
    matched_budget_historical_top10: list[dict[str, object]]
    matched_budget_authoritative: list[dict[str, object]]
    bootstrap_primary: dict[str, dict[str, dict[str, object]]]
    bootstrap_matched_budget: dict[str, dict[str, dict[str, object]]]
    answer_type_breakdowns_k8: dict[str, dict[str, dict[str, object]]]
    phase7a_manifest: dict[str, object]
    phase7a1_manifest: dict[str, object]
    frozen_index_validation: dict[str, object]
    # Development retrieval & pilots (strictly separated from frozen eval)
    dev_retrieval_matrix: dict[str, object] | None
    phase7b2_gen_summary: dict[str, object] | None
    phase7b2_judge_summary: dict[str, object] | None
    # Chunking stats (eval)
    eval_chunk_stats: dict[str, dict[str, object]]
    # Human validation (K=5 v3 and K=8 v1 kept separate)
    k5_v3_hj: dict[str, dict[str, dict[str, object]]]
    k5_v3_hh: dict[str, dict[str, object]]
    k5_v3_review: dict[str, object]
    k8_v1_hj: dict[str, dict[str, object]]
    k8_v1_hh: dict[str, dict[str, object]]
    k8_v1_independence: dict[str, object]
    k8_v1_policy: dict[str, object]
    k8_v1_macro_f1_sensitivity: dict[str, object]
    # Pre-registered Phase 7C subset manifest (pending execution)
    phase7c_subset_manifest: dict[str, object]


def _require_json(path: Path, hashes: dict[str, str], repo_root: Path) -> object:
    if not path.is_file():
        raise ArtifactIntegrityError(
            f"Required Phase 8A input artifact not found: {path}. "
            "Ensure Phase 7A, 7A.1, and 7B.3 artifacts exist before running analysis."
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ArtifactIntegrityError(f"Malformed JSON in {path}: {exc}") from exc
    rel = str(path.resolve().relative_to(repo_root.resolve())).replace("\\", "/")
    hashes[rel] = sha256_file(path)
    return payload


def _optional_json(path: Path, hashes: dict[str, str], repo_root: Path) -> object | None:
    if not path.is_file():
        return None
    return _require_json(path, hashes, repo_root)


def verify_hash_match(path: Path, expected_sha256: str) -> None:
    """Raise `ArtifactIntegrityError` if `path` SHA-256 differs from `expected_sha256`."""
    if not path.is_file():
        raise ArtifactIntegrityError(f"Cannot verify hash; file missing: {path}")
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ArtifactIntegrityError(
            f"SHA-256 mismatch for {path.name}: actual={actual}, expected={expected_sha256}"
        )


def load_analysis_artifacts(repo_root: Path) -> LoadedAnalysisArtifacts:
    """Discover, validate schemas & hashes, and load all Phase 8A input artifacts."""
    root = repo_root.resolve()
    hashes: dict[str, str] = {}

    p7a = root / "artifacts" / "frozen_retrieval_phase7a"
    for fn in EXPECTED_PHASE7A_FILES:
        if not (p7a / fn).is_file():
            raise ArtifactIntegrityError(f"Missing Phase 7A artifact: {p7a / fn}")

    p7a1 = root / "artifacts" / "frozen_retrieval_phase7a1_matched_budget"
    for fn in EXPECTED_PHASE7A1_FILES:
        if not (p7a1 / fn).is_file():
            raise ArtifactIntegrityError(f"Missing Phase 7A.1 artifact: {p7a1 / fn}")

    primary_10 = _require_json(p7a / "primary_10_comparison.json", hashes, root)
    extended_28 = _require_json(p7a / "extended_28_comparison.json", hashes, root)
    matched_hist = _require_json(p7a / "matched_token_budget.json", hashes, root)
    bs_primary = _require_json(p7a / "bootstrap_comparisons.json", hashes, root)
    ans_k8 = _require_json(p7a / "answer_type_breakdowns_k8.json", hashes, root)
    m7a = _require_json(p7a / "run_manifest.json", hashes, root)

    matched_auth = _require_json(p7a1 / "corrected_matched_token_budget.json", hashes, root)
    bs_matched = _require_json(p7a1 / "corrected_bootstrap.json", hashes, root)
    m7a1 = _require_json(p7a1 / "amendment_manifest.json", hashes, root)
    idx_val = _require_json(p7a1 / "frozen_index_deep_validation.json", hashes, root)

    # Verify recorded internal artifact hashes match persisted CSV/JSON outputs
    p7a_hashes = dict(m7a.get("artifact_hashes", {}))  # type: ignore[union-attr]
    if "bootstrap_json" in p7a_hashes:
        verify_hash_match(p7a / "bootstrap_comparisons.json", str(p7a_hashes["bootstrap_json"]))
    p7a1_hashes = dict(m7a1.get("artifact_hashes", {}))  # type: ignore[union-attr]
    if "corrected_bootstrap_json" in p7a1_hashes:
        verify_hash_match(
            p7a1 / "corrected_bootstrap.json", str(p7a1_hashes["corrected_bootstrap_json"])
        )

    # Strict split check on Phase 7A manifest
    if m7a.get("split") != "eval":  # type: ignore[union-attr]
        raise ArtifactIntegrityError(
            f"Expected frozen Phase 7A split='eval', got {m7a.get('split')!r}."  # type: ignore[union-attr]
        )

    # Load eval chunking summary stats
    eval_chunk_stats: dict[str, dict[str, object]] = {}
    c_dir = root / "artifacts" / "chunking_eval_v1_1"
    if c_dir.is_dir():
        for sp in sorted(c_dir.glob("*_summary.json")):
            raw = _require_json(sp, hashes, root)
            strat = str(raw["strategy"])  # type: ignore[index]
            eval_chunk_stats[strat] = {
                "config_hash": raw.get("config_hash"),  # type: ignore[union-attr]
                "stats": raw.get("stats", {}),  # type: ignore[union-attr]
                "runtime": raw.get("runtime", {}),  # type: ignore[union-attr]
            }

    # Optional dev retrieval matrix (strictly separated; check split=='dev')
    dev_mat = _optional_json(
        root / "artifacts" / "retrieval_dev" / "retrieval_matrix_summary.json", hashes, root
    )
    if dev_mat is not None and dev_mat.get("split") != "dev":  # type: ignore[union-attr]
        raise ArtifactIntegrityError(
            f"Split leakage detected: dev retrieval matrix has split={dev_mat.get('split')!r}."  # type: ignore[union-attr]
        )

    p7b2_gen = _optional_json(
        root / "artifacts" / "phase7b2_k8_dev_pilot" / "generation_summary.json", hashes, root
    )
    p7b2_jdg = _optional_json(
        root / "artifacts" / "phase7b2_k8_dev_pilot" / "judge_summary.json", hashes, root
    )

    # Human validation K=5 (v3) and K=8 (v1) kept strictly separate
    hv_v3 = root / "artifacts" / "human_validation_results_v3"
    k5_hj = _require_json(hv_v3 / "human_judge_agreement_corrected.json", hashes, root)
    k5_hh = _require_json(hv_v3 / "human_human_agreement_corrected.json", hashes, root)
    k5_rev = _require_json(hv_v3 / "final_review_report.json", hashes, root)

    hv_k8 = root / "artifacts" / "human_validation_k8_results_v1"
    k8_hj = _require_json(hv_k8 / "human_judge_agreement.json", hashes, root)
    k8_hh = _require_json(hv_k8 / "human_human_agreement.json", hashes, root)
    k8_ind = _require_json(hv_k8 / "independence_audit.json", hashes, root)
    k8_pol = _require_json(hv_k8 / "acceptance_policy_evaluation.json", hashes, root)
    k8_sens = _require_json(hv_k8 / "macro_f1_sensitivity.json", hashes, root)

    p7c_sub = _require_json(
        root / "artifacts" / "phase7_plan" / "frozen_eval_96_subset_manifest.json", hashes, root
    )

    return LoadedAnalysisArtifacts(
        repo_root=root,
        source_hashes=dict(sorted(hashes.items())),
        primary_10=list(primary_10),  # type: ignore[arg-type]
        extended_28=list(extended_28),  # type: ignore[arg-type]
        matched_budget_historical_top10=list(matched_hist),  # type: ignore[arg-type]
        matched_budget_authoritative=list(matched_auth),  # type: ignore[arg-type]
        bootstrap_primary=dict(bs_primary),  # type: ignore[arg-type]
        bootstrap_matched_budget=dict(bs_matched),  # type: ignore[arg-type]
        answer_type_breakdowns_k8=dict(ans_k8),  # type: ignore[arg-type]
        phase7a_manifest=dict(m7a),  # type: ignore[arg-type]
        phase7a1_manifest=dict(m7a1),  # type: ignore[arg-type]
        frozen_index_validation=dict(idx_val),  # type: ignore[arg-type]
        dev_retrieval_matrix=dict(dev_mat) if dev_mat is not None else None,  # type: ignore[arg-type]
        phase7b2_gen_summary=dict(p7b2_gen) if p7b2_gen is not None else None,  # type: ignore[arg-type]
        phase7b2_judge_summary=dict(p7b2_jdg) if p7b2_jdg is not None else None,  # type: ignore[arg-type]
        eval_chunk_stats=eval_chunk_stats,
        k5_v3_hj=dict(k5_hj),  # type: ignore[arg-type]
        k5_v3_hh=dict(k5_hh),  # type: ignore[arg-type]
        k5_v3_review=dict(k5_rev),  # type: ignore[arg-type]
        k8_v1_hj=dict(k8_hj),  # type: ignore[arg-type]
        k8_v1_hh=dict(k8_hh),  # type: ignore[arg-type]
        k8_v1_independence=dict(k8_ind),  # type: ignore[arg-type]
        k8_v1_policy=dict(k8_pol),  # type: ignore[arg-type]
        k8_v1_macro_f1_sensitivity=dict(k8_sens),  # type: ignore[arg-type]
        phase7c_subset_manifest=dict(p7c_sub),  # type: ignore[arg-type]
    )
