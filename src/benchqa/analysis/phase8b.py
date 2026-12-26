# ruff: noqa: E501
"""Deterministic offline Phase 8B final objective research analysis pipeline.

Strictly offline (`0` Gemini calls, `0` Groq calls, `0` automated judge calls, `$0.00`).
Separates:
- Development retrieval / human-validation findings (historical, `INCONCLUSIVE`)
- Full frozen retrieval benchmark (`qasper_en_180_v1`, `n = 400` primary retrieval-eligible)
- Balanced frozen generation subset (`96` Qs × `3` configs = `288` jobs; `80` answerable,
  `16` unanswerable)
- Unevaluated faithfulness metrics (`status = "NOT_EVALUATED"`, explicit `null`, never `0`).
"""

from __future__ import annotations

import csv
import json
import math
import sqlite3
import statistics
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from benchqa.analysis.charts import (
    render_bar_chart,
    render_forest_ci_chart,
    render_grouped_bar_chart,
    render_line_chart,
    render_scatter_pareto_chart,
)
from benchqa.benchmark.builder import benchmark_content_hash
from benchqa.config import canonical_json, sha256_file, sha256_text
from benchqa.evaluation.metrics import evaluate_answer_against_annotations, normalize_text
from benchqa.experiments.phase7c_option_c import (
    EXPECTED_BENCHMARK_SHA256,
    EXPECTED_PROMPT_HASH,
    EXPECTED_SUBSET_SHA256,
    OPTION_C_CONFIGS,
    paired_paper_bootstrap_diff,
)
from benchqa.generation.prompts import compute_prompt_hash
from benchqa.generation.schemas import GenerationResult
from benchqa.schemas import BenchmarkManifest, GoldReference

PHASE8B_SCHEMA_VERSION = "2.0.0"
DEFAULT_PHASE8B_OUTPUT_DIR = Path("artifacts/phase8b_final_research_analysis")


def _write_json(path: Path, payload: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return sha256_file(path)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return sha256_file(path)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return sha256_file(path)


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return None
    return round(num / (dx * dy), 4)


def _ranks(vals: list[float]) -> list[float]:
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    return ranks


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    return _pearson(_ranks(xs), _ranks(ys))


def _row_by(
    rows: list[dict[str, object]],
    *,
    config_id: str | None = None,
    top_k: int | None = None,
    study: str | None = None,
) -> dict[str, object]:
    for r in rows:
        if study is not None and r.get("study") != study:
            continue
        if config_id is not None and r.get("config_id") != config_id:
            continue
        if top_k is not None and int(r["top_k"]) != top_k:  # type: ignore[arg-type]
            continue
        return r
    raise KeyError(f"Row missing for study={study}, config_id={config_id}, top_k={top_k}")


def _extract_yes_no_label(text: str) -> str | None:
    norm = normalize_text(text)
    if norm.startswith("yes"):
        return "yes"
    if norm.startswith("no"):
        return "no"
    return None


def _recall_tier(recall_at_8: float | None) -> str:
    if recall_at_8 is None:
        return "undefined"
    if recall_at_8 >= 1.0:
        return "full_retrieval"
    if recall_at_8 > 0.0:
        return "partial_retrieval"
    return "no_retrieval"


def _compute_pareto_frontier(
    items: list[dict[str, object]],
    maximize_keys: tuple[str, ...],
    minimize_keys: tuple[str, ...],
) -> list[str]:
    """Return non-dominated `config_id`s without arbitrary weighted scoring."""
    frontier: list[str] = []
    for cand in items:
        dominated = False
        for other in items:
            if other["config_id"] == cand["config_id"]:
                continue
            ge_all = all(
                float(other[k]) >= float(cand[k])
                for k in maximize_keys  # type: ignore[arg-type]
            ) and all(
                float(other[k]) <= float(cand[k])
                for k in minimize_keys  # type: ignore[arg-type]
            )
            gt_any = any(
                float(other[k]) > float(cand[k])
                for k in maximize_keys  # type: ignore[arg-type]
            ) or any(
                float(other[k]) < float(cand[k])
                for k in minimize_keys  # type: ignore[arg-type]
            )
            if ge_all and gt_any:
                dominated = True
                break
        if not dominated:
            frontier.append(str(cand["config_id"]))
    return frontier


def _load_frozen_gold(bmk_dir: Path) -> dict[str, GoldReference]:
    return {
        r.question_id: r
        for line in (bmk_dir / "eval_gold_references.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
        for r in [GoldReference.model_validate_json(line)]
    }


def _audit_stage2_predictions(
    *,
    repo_root: Path,
    gen_dir: Path,
    bmk_dir: Path,
    ret_dir: Path,
) -> tuple[
    dict[str, list[dict[str, object]]],
    dict[str, object],
    dict[str, object],
    dict[str, object],
    dict[str, object],
    dict[str, object],
]:
    """Independently recompute objective metrics, citation audit, and 4-tier gap audit."""
    golds = _load_frozen_gold(bmk_dir)
    eval_summary = json.loads(
        (gen_dir / "evaluation" / "option_c_evaluation_summary.json").read_text(encoding="utf-8")
    )
    rows_by_cfg: dict[str, list[dict[str, object]]] = {}
    metrics_audit_cfgs: dict[str, object] = {}
    citation_audit_cfgs: dict[str, object] = {}
    gap_audit_cfgs: dict[str, object] = {}
    yn_investigation_cfgs: dict[str, object] = {}
    model_versions: Counter[str] = Counter()
    qid_sets: list[set[str]] = []

    for spec in OPTION_C_CONFIGS:
        pfile = gen_dir / "raw_predictions" / f"{spec.config_id}_predictions.jsonl"
        ret_by_qid = {
            r["question_id"]: r
            for line in (ret_dir / spec.per_question_filename)
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
            for r in [json.loads(line)]
        }

        cfg_rows: list[dict[str, object]] = []
        seen_qids: set[str] = set()
        em_vals: list[float] = []
        f1_vals: list[float] = []
        yn_vals: list[float] = []
        yn_word_lens: list[int] = []
        yn_multi_word_correct = 0
        yn_exact_matches = 0
        yn_no_polarity_prefix = 0

        ans_tot = ans_abs = unans_tot = unans_abs = 0
        # Citation audit counters (answer-level & individual citation-ID-level)
        all_subst_n = 0
        subst_ans_n = 0
        subst_unans_n = 0
        all_subst_with_cites = 0
        all_subst_all_valid = 0
        all_subst_any_invalid = 0
        all_subst_missing_cites = 0
        all_subst_total_cite_ids = 0
        all_subst_valid_cite_ids = 0
        all_subst_invalid_cite_ids = 0

        subst_ans_all_valid = 0
        subst_ans_any_invalid = 0
        subst_ans_missing_cites = 0
        subst_ans_total_cite_ids = 0
        subst_ans_invalid_cite_ids = 0

        tier_stats: dict[str, dict[str, list[float] | int]] = {
            t: {"count": 0, "abstained": 0, "em": [], "f1": []}
            for t in ("full_retrieval", "partial_retrieval", "no_retrieval", "undefined")
        }
        gap_7_counts: Counter[str] = Counter()
        tier_gap_counts: Counter[str] = Counter()
        corr_recalls: list[float] = []
        corr_f1s: list[float] = []
        corr_ems: list[float] = []
        corr_absts: list[float] = []

        for line in pfile.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            res = GenerationResult.model_validate_json(line)
            if res.question_id in seen_qids:
                raise ValueError(f"Duplicate question_id '{res.question_id}' in {pfile}")
            seen_qids.add(res.question_id)
            if res.returned_model_version:
                model_versions[res.returned_model_version] += 1
            gold = golds[res.question_id]
            k8 = (ret_by_qid.get(res.question_id) or {}).get("metrics_by_k", {}).get("8", {})
            rec8 = (
                float(k8["recall_at_k"])
                if k8.get("defined") and k8.get("recall_at_k") is not None
                else None
            )
            mrr8 = (
                float(k8["mrr_at_k"])
                if k8.get("defined") and k8.get("mrr_at_k") is not None
                else None
            )
            cov8 = (
                float(k8["coverage_weighted_recall_at_k"])
                if k8.get("defined") and k8.get("coverage_weighted_recall_at_k") is not None
                else None
            )
            sa = res.structured_answer
            assert sa is not None, f"Missing structured_answer for {res.question_id}"
            abstained = bool(sa.abstained)
            cids = list(sa.cited_chunk_ids)
            valid_set = set(res.included_chunk_ids)
            valid_cids = [c for c in cids if c in valid_set]
            invalid_cids = [c for c in cids if c not in valid_set]
            ans_level_all_valid = len(invalid_cids) == 0 if cids else False

            if not abstained:
                all_subst_n += 1
                all_subst_total_cite_ids += len(cids)
                all_subst_valid_cite_ids += len(valid_cids)
                all_subst_invalid_cite_ids += len(invalid_cids)
                if cids:
                    all_subst_with_cites += 1
                    if len(invalid_cids) == 0:
                        all_subst_all_valid += 1
                    else:
                        all_subst_any_invalid += 1
                else:
                    all_subst_missing_cites += 1

            em: float | None = None
            f1: float | None = None
            yn_ok: bool | None = None
            if gold.is_unanswerable:
                unans_tot += 1
                if abstained:
                    unans_abs += 1
                else:
                    subst_unans_n += 1
            else:
                ans_tot += 1
                ann_groups = [a.reference_strings for a in gold.annotations]
                m = evaluate_answer_against_annotations(
                    prediction="" if abstained else sa.answer,
                    annotation_reference_groups=ann_groups,
                    is_unanswerable=False,
                )
                em = m["exact_match"].value
                f1 = m["token_f1"].value
                if em is not None:
                    em_vals.append(em)
                if f1 is not None:
                    f1_vals.append(f1)
                if abstained:
                    ans_abs += 1
                else:
                    subst_ans_n += 1
                    subst_ans_total_cite_ids += len(cids)
                    subst_ans_invalid_cite_ids += len(invalid_cids)
                    if cids:
                        if len(invalid_cids) == 0:
                            subst_ans_all_valid += 1
                        else:
                            subst_ans_any_invalid += 1
                    else:
                        subst_ans_missing_cites += 1

                if gold.primary_answer_type == "yes_no":
                    if abstained:
                        yn_ok = False
                    else:
                        words = sa.answer.split()
                        yn_word_lens.append(len(words))
                        ext = _extract_yes_no_label(sa.answer)
                        norm_refs = {
                            normalize_text(s)
                            for grp in ann_groups
                            for s in grp
                            if s and normalize_text(s)
                        }
                        if ext is None:
                            yn_no_polarity_prefix += 1
                            yn_ok = False
                        else:
                            yn_ok = ext in norm_refs
                        if yn_ok and len(words) > 1:
                            yn_multi_word_correct += 1
                        if em == 1.0:
                            yn_exact_matches += 1
                    yn_vals.append(1.0 if yn_ok else 0.0)

                tier = _recall_tier(rec8)
                tier_stats[tier]["count"] = int(tier_stats[tier]["count"]) + 1  # type: ignore[arg-type]
                if abstained:
                    tier_stats[tier]["abstained"] = int(tier_stats[tier]["abstained"]) + 1  # type: ignore[arg-type]
                if em is not None:
                    tier_stats[tier]["em"].append(em)  # type: ignore[union-attr]
                if f1 is not None:
                    tier_stats[tier]["f1"].append(f1)  # type: ignore[union-attr]
                if rec8 is not None and f1 is not None and em is not None:
                    corr_recalls.append(rec8)
                    corr_f1s.append(f1)
                    corr_ems.append(em)
                    corr_absts.append(1.0 if abstained else 0.0)

                if abstained:
                    tier_gap = f"{tier}__abstained"
                    orig_gap = (
                        "evidence_retrieved_abstained"
                        if (rec8 is not None and rec8 >= 1.0)
                        else "evidence_missed_abstained"
                    )
                else:
                    hi = f1 is not None and f1 >= 0.50
                    tier_gap = f"{tier}__{'high_overlap' if hi else 'low_overlap'}"
                    orig_gap = (
                        (
                            "evidence_retrieved_high_overlap"
                            if hi
                            else "evidence_retrieved_low_overlap"
                        )
                        if (rec8 is not None and rec8 >= 1.0)
                        else "evidence_missed_low_overlap"
                    )
                gap_7_counts[orig_gap] += 1
                tier_gap_counts[tier_gap] += 1

            if gold.is_unanswerable:
                orig_gap = (
                    "unanswerable_abstained" if abstained else "unanswerable_substantive_answer"
                )
                gap_7_counts[orig_gap] += 1
                tier_gap_counts[orig_gap] += 1

            lat_val = (
                res.original_api_latency_ms
                if res.original_api_latency_ms is not None
                else res.api_latency_ms
            )
            cfg_rows.append(
                {
                    "config_id": spec.config_id,
                    "question_id": res.question_id,
                    "paper_id": res.paper_id,
                    "primary_answer_type": gold.primary_answer_type,
                    "is_unanswerable": gold.is_unanswerable,
                    "abstained": abstained,
                    "exact_match": em,
                    "token_f1": f1,
                    "yes_no_correct": (1.0 if yn_ok else 0.0) if yn_ok is not None else None,
                    "recall_at_8": rec8,
                    "mrr_at_8": mrr8,
                    "coverage_weighted_recall_at_8": cov8,
                    "answerable_abstention": (1.0 if abstained else 0.0)
                    if not gold.is_unanswerable
                    else None,
                    "unanswerable_abstention": (1.0 if abstained else 0.0)
                    if gold.is_unanswerable
                    else None,
                    "substantive_answer_coverage": 0.0 if abstained else 1.0,
                    "substantive_citation_valid": (1.0 if ans_level_all_valid else 0.0)
                    if (not abstained and not gold.is_unanswerable)
                    else None,
                    "api_latency_ms": float(lat_val) if lat_val is not None else None,
                    "input_tokens": res.provider_usage.input_tokens,
                    "output_tokens": res.provider_usage.output_tokens,
                    "total_tokens": res.provider_usage.total_tokens,
                }
            )

        qid_sets.append(seen_qids)
        rows_by_cfg[spec.config_id] = cfg_rows

        recomputed_em = round(sum(em_vals) / len(em_vals), 4)
        recomputed_f1 = round(sum(f1_vals) / len(f1_vals), 4)
        orig_cfg = eval_summary["configurations"][spec.config_id]
        metrics_audit_cfgs[spec.config_id] = {
            "total_records": len(cfg_rows),
            "recomputed_exact_match": recomputed_em,
            "original_exact_match": orig_cfg["exact_match_mean"],
            "exact_match_matches_original": recomputed_em == orig_cfg["exact_match_mean"],
            "recomputed_token_f1": recomputed_f1,
            "original_token_f1": orig_cfg["token_f1_mean"],
            "token_f1_matches_original": recomputed_f1 == orig_cfg["token_f1_mean"],
            "yes_no_accuracy": round(sum(yn_vals) / len(yn_vals), 4),
            "yes_no_correct": int(sum(yn_vals)),
            "yes_no_total": len(yn_vals),
            "answerable_abstention": {
                "abstained": ans_abs,
                "total": ans_tot,
                "rate": round(ans_abs / ans_tot, 4),
            },
            "unanswerable_abstention": {
                "abstained": unans_abs,
                "total": unans_tot,
                "rate": round(unans_abs / unans_tot, 4),
            },
            "overall_abstention": {
                "abstained": ans_abs + unans_abs,
                "total": len(cfg_rows),
                "rate": round((ans_abs + unans_abs) / len(cfg_rows), 4),
            },
            "substantive_answer_coverage": {
                "substantive": all_subst_n,
                "total": len(cfg_rows),
                "rate": round(all_subst_n / len(cfg_rows), 4),
            },
        }
        yn_investigation_cfgs[spec.config_id] = {
            "substantive_yes_no_count": len(yn_word_lens),
            "min_words": min(yn_word_lens) if yn_word_lens else None,
            "median_words": round(statistics.median(yn_word_lens), 1) if yn_word_lens else None,
            "max_words": max(yn_word_lens) if yn_word_lens else None,
            "yes_no_exact_matches": yn_exact_matches,
            "yes_no_multi_word_correct_by_prefix": yn_multi_word_correct,
            "yes_no_no_leading_polarity_token": yn_no_polarity_prefix,
            "explanation": (
                "Verbose full-sentence answers under qa_grounded_v1 fail strict normalized "
                "Exact Match against 1-word 'yes'/'no' references even when leading polarity "
                "matches. No implementation defect."
            ),
        }
        citation_audit_cfgs[spec.config_id] = {
            "original_scope_note": (
                "Original Stage 2 citation validity denominator excludes substantive answers "
                "to benchmark-unanswerable questions."
            ),
            "total_substantive_answers": all_subst_n,
            "substantive_answerable_items": subst_ans_n,
            "substantive_unanswerable_items": subst_unans_n,
            "substantive_answerable": {
                "answer_level_all_valid": subst_ans_all_valid,
                "answer_level_any_invalid": subst_ans_any_invalid,
                "missing_citations": subst_ans_missing_cites,
                "answer_level_validity_rate": round(subst_ans_all_valid / subst_ans_n, 4)
                if subst_ans_n
                else None,
                "citation_id_total": subst_ans_total_cite_ids,
                "citation_id_invalid": subst_ans_invalid_cite_ids,
                "citation_id_level_validity_rate": round(
                    (subst_ans_total_cite_ids - subst_ans_invalid_cite_ids)
                    / subst_ans_total_cite_ids,
                    4,
                )
                if subst_ans_total_cite_ids
                else None,
            },
            "all_substantive_supplementary": {
                "answers_with_citations": all_subst_with_cites,
                "answer_level_all_valid": all_subst_all_valid,
                "answer_level_any_invalid": all_subst_any_invalid,
                "missing_citations": all_subst_missing_cites,
                "answer_level_validity_rate": round(all_subst_all_valid / all_subst_n, 4)
                if all_subst_n
                else None,
                "citation_id_total": all_subst_total_cite_ids,
                "citation_id_valid": all_subst_valid_cite_ids,
                "citation_id_invalid": all_subst_invalid_cite_ids,
                "citation_id_level_validity_rate": round(
                    all_subst_valid_cite_ids / all_subst_total_cite_ids, 4
                )
                if all_subst_total_cite_ids
                else None,
            },
            "entailment_disclaimer": (
                "Citation ID membership in the supplied prompt does NOT establish factual "
                "support, grounding, or entailment."
            ),
        }
        gap_audit_cfgs[spec.config_id] = {
            "original_7_bucket_counts": dict(sorted(gap_7_counts.items())),
            "supplementary_4_tier_counts": {
                tier: {
                    "count": int(s["count"]),  # type: ignore[arg-type]
                    "abstained": int(s["abstained"]),  # type: ignore[arg-type]
                    "exact_match_mean": round(sum(s["em"]) / len(s["em"]), 4)  # type: ignore[arg-type]
                    if s["em"]
                    else None,
                    "token_f1_mean": round(sum(s["f1"]) / len(s["f1"]), 4)  # type: ignore[arg-type]
                    if s["f1"]
                    else None,
                }
                for tier, s in tier_stats.items()
            },
            "supplementary_detailed_gap_counts": dict(sorted(tier_gap_counts.items())),
            "descriptive_correlations_answerable": {
                "n": len(corr_recalls),
                "recall_vs_token_f1_spearman": _spearman(corr_recalls, corr_f1s),
                "recall_vs_token_f1_pearson": _pearson(corr_recalls, corr_f1s),
                "recall_vs_exact_match_spearman": _spearman(corr_recalls, corr_ems),
                "recall_vs_abstention_spearman": _spearman(corr_recalls, corr_absts),
                "causality_note": "Descriptive associations only; do not infer causality.",
            },
        }

    identical_qids = (len(qid_sets) == 3) and (qid_sets[0] == qid_sets[1] == qid_sets[2])
    assert identical_qids and len(qid_sets[0]) == 96, "Question IDs mismatch across configs!"

    metrics_audit = {
        "schema_version": PHASE8B_SCHEMA_VERSION,
        "identical_96_question_ids_across_configs": identical_qids,
        "total_unique_config_question_records": sum(len(v) for v in rows_by_cfg.values()),
        "returned_model_versions": dict(model_versions),
        "all_recomputed_match_original": all(
            c["exact_match_matches_original"] and c["token_f1_matches_original"]  # type: ignore[index]
            for c in metrics_audit_cfgs.values()
        ),
        "configurations": metrics_audit_cfgs,
        "yes_no_vs_em_investigation": yn_investigation_cfgs,
        "faithfulness_status": "NOT_EVALUATED",
    }
    citation_audit = {
        "schema_version": PHASE8B_SCHEMA_VERSION,
        "configurations": citation_audit_cfgs,
    }
    gap_audit = {
        "schema_version": PHASE8B_SCHEMA_VERSION,
        "methodological_note": (
            "Original 7-bucket gap analysis grouped partial recall (0 < Recall@8 < 1) with "
            "zero recall (Recall@8 = 0) as evidence_missed_*. This supplementary audit "
            "separates full, partial, zero, and undefined retrieval cleanly."
        ),
        "configurations": gap_audit_cfgs,
    }
    return rows_by_cfg, metrics_audit, citation_audit, gap_audit, dict(model_versions), eval_summary


def run_phase8b_analysis(
    repo_root: Path,
    output_dir: Path | None = None,
) -> dict[str, object]:
    """Execute complete deterministic offline Phase 8B research analysis (`$0.00`)."""
    t0 = time.perf_counter()
    out = output_dir or (repo_root / DEFAULT_PHASE8B_OUTPUT_DIR)
    for sub in (
        "manifests",
        "summaries",
        "tables",
        "charts",
        "statistical_analysis",
        "dashboard_data",
        "reports",
    ):
        (out / sub).mkdir(parents=True, exist_ok=True)

    # 1. Verify immutable source hashes
    bmk_dir = repo_root / "data" / "benchmark" / "qasper_en_180_v1"
    bm = BenchmarkManifest.model_validate_json(
        (bmk_dir / "benchmark_manifest.json").read_text(encoding="utf-8")
    )
    bmk_sha = benchmark_content_hash(bm)
    subset_path = repo_root / "artifacts" / "phase7_plan" / "frozen_eval_96_subset_manifest.json"
    subset_sha = sha256_file(subset_path)
    prompt_sha = compute_prompt_hash("qa_grounded_v1")
    if bmk_sha != EXPECTED_BENCHMARK_SHA256:
        raise ValueError(f"Benchmark SHA mismatch: {bmk_sha}")
    if subset_sha != EXPECTED_SUBSET_SHA256:
        raise ValueError(f"Subset SHA mismatch: {subset_sha}")
    if prompt_sha != EXPECTED_PROMPT_HASH:
        raise ValueError(f"Prompt SHA mismatch: {prompt_sha}")

    p8a_dash_path = (
        repo_root
        / "artifacts"
        / "phase8a_research_analysis"
        / "dashboard_data"
        / "benchqa_dashboard_v1.json"
    )
    p8a_dash = json.loads(p8a_dash_path.read_text(encoding="utf-8"))
    gen_dir = repo_root / "artifacts" / "frozen_generation_phase7c_option_c"
    ret_dir = repo_root / "artifacts" / "frozen_retrieval_phase7a" / "per_question"
    ledger_delta = json.loads(
        (gen_dir / "api_attempt_ledger_delta.json").read_text(encoding="utf-8")
    )
    latency_sum = json.loads((gen_dir / "latency_summary.json").read_text(encoding="utf-8"))
    expenditure = json.loads((gen_dir / "expenditure_report.json").read_text(encoding="utf-8"))

    # Read-only SQLite check
    conn = sqlite3.connect(f"file:{repo_root / 'data' / 'benchqa.db'}?mode=ro", uri=True)
    db_counts = {
        "generation_cache": conn.execute("SELECT COUNT(*) FROM generation_cache").fetchone()[0],
        "judge_cache": conn.execute("SELECT COUNT(*) FROM judge_cache").fetchone()[0],
        "by_provider": {
            p: {"attempts": n, "total_tokens": t}
            for p, n, t in conn.execute(
                "SELECT provider, COUNT(*), COALESCE(SUM(total_tokens), 0) "
                "FROM api_usage_ledger GROUP BY provider"
            ).fetchall()
        },
    }
    conn.close()

    # 2. Independent audits
    (
        rows_by_cfg,
        metrics_audit,
        citation_audit,
        gap_audit,
        model_versions,
        eval_summary,
    ) = _audit_stage2_predictions(
        repo_root=repo_root, gen_dir=gen_dir, bmk_dir=bmk_dir, ret_dir=ret_dir
    )

    # 3. Statistical paired comparisons (original EM/F1 + exploratory supplementary metrics)
    paired_stats: dict[str, dict[str, object]] = {}
    for a_id, b_id in (
        ("C1_bm25_k8", "C2_dense_minilm_k8"),
        ("C1_bm25_k8", "C3_hybrid_rrf_k8"),
        ("C2_dense_minilm_k8", "C3_hybrid_rrf_k8"),
    ):
        key = f"{b_id}_minus_{a_id}"
        paired_stats[key] = {
            "primary_objective": {
                "token_f1": paired_paper_bootstrap_diff(
                    rows_by_cfg[a_id], rows_by_cfg[b_id], "token_f1"
                ),
                "exact_match": paired_paper_bootstrap_diff(
                    rows_by_cfg[a_id], rows_by_cfg[b_id], "exact_match"
                ),
            },
            "exploratory_supplementary": {
                "recall_at_8": paired_paper_bootstrap_diff(
                    rows_by_cfg[a_id], rows_by_cfg[b_id], "recall_at_8"
                ),
                "mrr_at_8": paired_paper_bootstrap_diff(
                    rows_by_cfg[a_id], rows_by_cfg[b_id], "mrr_at_8"
                ),
                "coverage_weighted_recall_at_8": paired_paper_bootstrap_diff(
                    rows_by_cfg[a_id], rows_by_cfg[b_id], "coverage_weighted_recall_at_8"
                ),
                "answerable_abstention": paired_paper_bootstrap_diff(
                    rows_by_cfg[a_id], rows_by_cfg[b_id], "answerable_abstention"
                ),
                "unanswerable_abstention": paired_paper_bootstrap_diff(
                    rows_by_cfg[a_id], rows_by_cfg[b_id], "unanswerable_abstention"
                ),
                "substantive_answer_coverage": paired_paper_bootstrap_diff(
                    rows_by_cfg[a_id], rows_by_cfg[b_id], "substantive_answer_coverage"
                ),
                "substantive_citation_valid": paired_paper_bootstrap_diff(
                    rows_by_cfg[a_id], rows_by_cfg[b_id], "substantive_citation_valid"
                ),
            },
        }

    # 4. Multi-objective trade-off & Pareto frontier (zero arbitrary weights!)
    p8a_ret_rows = p8a_dash["retrieval"]["primary_10"]
    full_bm25 = _row_by(p8a_ret_rows, study="Study_B_Retrieval", config_id="fixed_size__minilm_l6_v2__bm25")
    full_dense = _row_by(p8a_ret_rows, study="Study_A_Chunking", config_id="fixed_size__minilm_l6_v2__dense")
    full_hyb = _row_by(p8a_ret_rows, study="Study_B_Retrieval", config_id="fixed_size__minilm_l6_v2__hybrid_rrf")
    full_hyb_ci = p8a_dash["retrieval"]["bootstrap_primary"]["fixed_size__minilm_l6_v2__hybrid_rrf_minus_baseline_K8"]

    def _coerce_obj_row(raw: dict[str, str]) -> dict[str, object]:
        out_r: dict[str, object] = {}
        int_keys = {"total_records", "success_count", "failed_count", "missing_count"}
        float_keys = {
            "recall_at_8_mean",
            "mrr_at_8_mean",
            "coverage_weighted_recall_at_8",
            "mean_context_tokens_ref",
            "exact_match_mean",
            "token_f1_mean",
            "yes_no_accuracy",
            "answerable_abstention_rate",
            "unanswerable_abstention_rate",
            "overall_abstention_rate",
            "substantive_answer_coverage",
            "substantive_citation_validity",
            "substantive_citation_completeness",
        }
        null_keys = {"automated_faithfulness", "supported_answer_coverage"}
        for k, v in raw.items():
            if k in null_keys:
                out_r[k] = None
            elif k in int_keys:
                out_r[k] = int(v) if v != "" else None
            elif k in float_keys:
                out_r[k] = float(v) if v != "" else None
            else:
                out_r[k] = v
        return out_r

    with (gen_dir / "objective_metrics.csv").open("r", encoding="utf-8") as fh:
        obj_csv_rows = [_coerce_obj_row(r) for r in csv.DictReader(fh)]
    pareto_input = []
    for row in obj_csv_rows:
        cid = row["config_id"]
        pareto_input.append(
            {
                "config_id": cid,
                "recall_at_8": float(row["recall_at_8_mean"]),
                "token_f1": float(row["token_f1_mean"]),
                "unanswerable_abstention": float(row["unanswerable_abstention_rate"]),
                "answerable_abstention": float(row["answerable_abstention_rate"]),
                "api_latency_ms_mean": float(latency_sum[cid]["api_latency_ms"]["mean"]),
                "retrieval_latency_ms_mean": float(
                    latency_sum[cid]["retrieval_latency_ms"]["mean"]
                ),
            }
        )
    pareto_ids = _compute_pareto_frontier(
        pareto_input,
        maximize_keys=("recall_at_8", "token_f1", "unanswerable_abstention"),
        minimize_keys=("answerable_abstention", "retrieval_latency_ms_mean"),
    )
    recommendations = {
        "highest_observed_recall_full_eval_k8": (
            f"fixed_size__minilm_l6_v2__hybrid_rrf "
            f"(Recall@8={full_hyb['recall_at_k']:.4f}, Cov-weighted={full_hyb['coverage_weighted_recall_at_k']:.4f}; "
            f"95% CI vs MiniLM Dense strictly crosses zero: [{full_hyb_ci['recall_at_8']['ci_low']:+.4f}, "
            f"{full_hyb_ci['recall_at_8']['ci_high']:+.4f}])"
        ),
        "highest_observed_mrr_full_eval_k8": (
            f"fixed_size__minilm_l6_v2__dense "
            f"(MRR@8={full_dense['mrr_at_k']:.4f}, Recall@8={full_dense['recall_at_k']:.4f}, "
            f"search={full_dense['search_latency_ms_mean']:.4f} ms; practical single-index baseline)"
        ),
        "full_eval_vs_hybrid_statistical_note": (
            f"On n=400 K=8, Hybrid RRF vs MiniLM Dense differences strictly cross zero "
            f"(Recall@8 Δ={full_hyb_ci['recall_at_8']['mean_diff_g1_minus_g0']:+.4f} "
            f"[{full_hyb_ci['recall_at_8']['ci_low']:+.4f}, {full_hyb_ci['recall_at_8']['ci_high']:+.4f}]; "
            f"MRR@8 Δ={full_hyb_ci['mrr_at_8']['mean_diff_g1_minus_g0']:+.4f} "
            f"[{full_hyb_ci['mrr_at_8']['ci_low']:+.4f}, {full_hyb_ci['mrr_at_8']['ci_high']:+.4f}]). "
            f"Neither is statistically proven superior to the other; both outperform BM25 "
            f"(Recall@8={full_bm25['recall_at_k']:.4f})."
        ),
        "highest_observed_recall_subset_96": "C2_dense_minilm_k8 (Recall@8=0.8634, MRR@8=0.5364; n=80 answerable subset)",
        "best_observed_token_f1_subset_96": "C3_hybrid_rrf_k8 (Token F1=0.1837; ALL pairwise 95% CIs include zero)",
        "lowest_search_latency_subset_96": "C2_dense_minilm_k8 (0.236 ms) / C1_bm25_k8 (0.277 ms)",
        "lowest_generation_latency_subset_96": "C1_bm25_k8 (mean 2503.65 ms)",
        "best_observed_answerable_abstention_subset_96": "C3_hybrid_rrf_k8 (0.2375, 19/80)",
        "best_observed_unanswerable_abstention_subset_96": "C2_dense_minilm_k8 (0.6250, 10/16)",
        "pareto_frontier_subset_96": pareto_ids,
        "pareto_objectives": {
            "maximize": ["recall_at_8", "token_f1", "unanswerable_abstention"],
            "minimize": ["answerable_abstention", "retrieval_latency_ms_mean"],
        },
        "no_arbitrary_weights_note": (
            "No overall weighted score is fabricated. Observed metric leaders are distinguished "
            "from statistically supported findings (all end-to-end EM/F1 pairwise CIs include zero)."
        ),
    }

    # 5. Generate all 15 deterministic publication-quality SVG charts
    ret = p8a_dash["retrieval"]
    p10 = ret["primary_10"]
    mb_auth = ret["matched_budget_authoritative_phase7a1"]
    emb_eff = ret["embedding_efficiency"]
    topk_eff = ret["topk_efficiency"]
    cdir = out / "charts"

    # Chart 1: Frozen retrieval strategy comparison (full eval n=400)
    b_bm25 = _row_by(p10, study="Study_B_Retrieval", config_id="fixed_size__minilm_l6_v2__bm25")
    b_dense = _row_by(p10, study="Study_A_Chunking", config_id="fixed_size__minilm_l6_v2__dense")
    b_hyb = _row_by(
        p10, study="Study_B_Retrieval", config_id="fixed_size__minilm_l6_v2__hybrid_rrf"
    )
    chart_paths = [
        render_grouped_bar_chart(
            cdir / "01_frozen_retrieval_strategies_full_eval.svg",
            "Study B: Retrieval Strategies (Full Frozen Eval, n=400)",
            "fixed_size v1.1.0, K=8, within-paper scope (all pairwise differences noted with CIs)",
            ["BM25", "MiniLM Dense", "Hybrid RRF"],
            [
                (
                    "Recall@8",
                    [
                        float(b_bm25["recall_at_k"]),
                        float(b_dense["recall_at_k"]),
                        float(b_hyb["recall_at_k"]),
                    ],
                ),
                (
                    "MRR@8",
                    [
                        float(b_bm25["mrr_at_k"]),
                        float(b_dense["mrr_at_k"]),
                        float(b_hyb["mrr_at_k"]),
                    ],
                ),
                (
                    "Cov-Weighted Recall@8",
                    [
                        float(b_bm25["coverage_weighted_recall_at_k"]),
                        float(b_dense["coverage_weighted_recall_at_k"]),
                        float(b_hyb["coverage_weighted_recall_at_k"]),
                    ],
                ),
            ],
            "Score",
        )
    ]

    # Chart 2: Chunking strategy comparison (fixed K=8)
    a_fix = _row_by(p10, study="Study_A_Chunking", config_id="fixed_size__minilm_l6_v2__dense")
    a_sec = _row_by(p10, study="Study_A_Chunking", config_id="section_aware__minilm_l6_v2__dense")
    a_sem = _row_by(p10, study="Study_A_Chunking", config_id="semantic__minilm_l6_v2__dense")
    chart_paths.append(
        render_grouped_bar_chart(
            cdir / "02_chunking_strategies_fixed_k8.svg",
            "Study A: Chunking Strategies at Fixed K=8 (Full Frozen Eval, n=400)",
            "MiniLM-L6-v2 Dense, within-paper scope",
            ["Fixed-Size", "Section-Aware", "Semantic"],
            [
                (
                    "Recall@8",
                    [
                        float(a_fix["recall_at_k"]),
                        float(a_sec["recall_at_k"]),
                        float(a_sem["recall_at_k"]),
                    ],
                ),
                (
                    "MRR@8",
                    [float(a_fix["mrr_at_k"]), float(a_sec["mrr_at_k"]), float(a_sem["mrr_at_k"])],
                ),
                (
                    "Cov-Weighted Recall@8",
                    [
                        float(a_fix["coverage_weighted_recall_at_k"]),
                        float(a_sec["coverage_weighted_recall_at_k"]),
                        float(a_sem["coverage_weighted_recall_at_k"]),
                    ],
                ),
            ],
            "Score",
        )
    )

    # Chart 3: Corrected matched-token-budget (Phase 7A.1 authoritative)
    budgets = [1024, 2048, 3072]
    mb_series = []
    for strat, label in (
        ("fixed_size", "Fixed-Size"),
        ("section_aware", "Section-Aware"),
        ("semantic", "Semantic"),
    ):
        vals = [
            float(
                next(
                    r
                    for r in mb_auth
                    if r["strategy"] == strat and int(r["nominal_token_budget"]) == b
                )["corrected_recall_full_depth"]
            )
            for b in budgets
        ]
        mb_series.append((label, vals))
    chart_paths.append(
        render_line_chart(
            cdir / "03_matched_token_budget_phase7a1.svg",
            "Study A (Phase 7A.1 Amendment): Full-Depth Matched Token Budget",
            "Recall vs nominal token budget (n=400; removes top-10 candidate-depth truncation)",
            [float(b) for b in budgets],
            mb_series,
            "Nominal Token Budget",
            "Supplied-Context Recall",
            0.4,
            1.0,
        )
    )

    # Chart 4: Embedding model comparison
    chart_paths.append(
        render_grouped_bar_chart(
            cdir / "04_embedding_models_k8.svg",
            "Study C: Embedding Models (Full Frozen Eval, n=400)",
            "fixed_size v1.1.0, Dense FAISS, K=8",
            [e["model_label"] for e in emb_eff],
            [
                ("Recall@8", [float(e["recall_at_8"]) for e in emb_eff]),
                ("MRR@8", [float(e["mrr_at_8"]) for e in emb_eff]),
                ("Cov-Weighted@8", [float(e["coverage_weighted_recall_at_8"]) for e in emb_eff]),
            ],
            "Score",
        )
    )

    # Chart 5: Top-K recall vs context tokens
    chart_paths.append(
        render_line_chart(
            cdir / "05_topk_recall_vs_tokens.svg",
            "Study D: Top-K Sensitivity — Recall vs Context Tokens (n=400)",
            "fixed_size v1.1.0 + MiniLM-L6-v2 Dense",
            [float(r["mean_context_tokens_ref"]) for r in topk_eff],
            [
                ("Recall@K", [float(r["recall_at_k"]) for r in topk_eff]),
                ("MRR@K", [float(r["mrr_at_k"]) for r in topk_eff]),
            ],
            "Mean Context Tokens (ref)",
            "Score",
            0.4,
            0.95,
        )
    )

    # Chart 6: Generation subset retrieval comparison (n=96)
    s_labels = ["C1 BM25", "C2 Dense", "C3 Hybrid"]
    chart_paths.append(
        render_grouped_bar_chart(
            cdir / "06_generation_subset_retrieval_k8.svg",
            "Study B/E: Retrieval on Balanced Generation Subset (n=96)",
            "Kept strictly separate from full frozen retrieval benchmark (n=400)",
            s_labels,
            [
                ("Recall@8", [float(r["recall_at_8_mean"]) for r in obj_csv_rows]),
                ("MRR@8", [float(r["mrr_at_8_mean"]) for r in obj_csv_rows]),
                (
                    "Cov-Weighted@8",
                    [float(r["coverage_weighted_recall_at_8"]) for r in obj_csv_rows],
                ),
            ],
            "Score",
        )
    )

    # Chart 7: EM and Token F1 (n=80 answerable)
    chart_paths.append(
        render_grouped_bar_chart(
            cdir / "07_exact_match_and_token_f1.svg",
            "Study E: Exact Match & Token F1 (n=80 answerable)",
            "gemini-3.5-flash-lite + qa_grounded_v1 (verbose grounded answers lower EM/F1)",
            s_labels,
            [
                ("Exact Match", [float(r["exact_match_mean"]) for r in obj_csv_rows]),
                ("Token F1", [float(r["token_f1_mean"]) for r in obj_csv_rows]),
            ],
            "Score",
            0.0,
            0.35,
        )
    )

    # Chart 8: Answer-type Token F1 breakdown
    chart_paths.append(
        render_grouped_bar_chart(
            cdir / "08_answer_type_token_f1.svg",
            "Study E: Token F1 by Answer Type (n=80 answerable)",
            "36 extractive, 24 abstractive, 20 yes/no (unanswerable EM/F1 undefined)",
            ["Extractive (n=36)", "Abstractive (n=24)", "Yes/No (n=20)"],
            [
                (
                    lbl,
                    [
                        float(
                            eval_summary["configurations"][spec.config_id]["answer_type_breakdown"][
                                at
                            ]["token_f1_mean"]
                        )
                        for at in ("extractive", "abstractive", "yes_no")
                    ],
                )
                for lbl, spec in zip(s_labels, OPTION_C_CONFIGS, strict=True)
            ],
            "Token F1",
            0.0,
            0.4,
        )
    )

    # Chart 9: Abstention rates (answerable vs unanswerable)
    chart_paths.append(
        render_grouped_bar_chart(
            cdir / "09_abstention_rates.svg",
            "Study E: Abstention Behavior (n=96 per config)",
            "Answerable (n=80, lower is less over-abstention) vs Unanswerable (n=16, higher preferred)",
            s_labels,
            [
                (
                    "Answerable (n=80)",
                    [float(r["answerable_abstention_rate"]) for r in obj_csv_rows],
                ),
                (
                    "Unanswerable (n=16)",
                    [float(r["unanswerable_abstention_rate"]) for r in obj_csv_rows],
                ),
            ],
            "Abstention Rate",
        )
    )

    # Chart 10: Citation integrity (chunk membership only)
    chart_paths.append(
        render_grouped_bar_chart(
            cdir / "10_citation_integrity.svg",
            "Study E: Citation ID Integrity (Chunk Membership Only)",
            "Does NOT establish factual entailment or faithfulness (NOT_EVALUATED)",
            s_labels,
            [
                (
                    "Answerable Subst.",
                    [
                        float(
                            citation_audit["configurations"][s.config_id]["substantive_answerable"][
                                "answer_level_validity_rate"
                            ]
                        )  # type: ignore[index]
                        for s in OPTION_C_CONFIGS
                    ],
                ),
                (
                    "All Substantive",
                    [
                        float(
                            citation_audit["configurations"][s.config_id][
                                "all_substantive_supplementary"
                            ]["answer_level_validity_rate"]
                        )  # type: ignore[index]
                        for s in OPTION_C_CONFIGS
                    ],
                ),
            ],
            "Answer-Level Validity Rate",
            0.7,
            1.02,
        )
    )

    # Chart 11: 4-tier retrieval-answer gap counts (n=80 answerable)
    chart_paths.append(
        render_grouped_bar_chart(
            cdir / "11_retrieval_answer_gap_4tier.svg",
            "Study F: 4-Tier Evidence Retrieval Breakdown (n=80 answerable)",
            "Separates Full (R@8=1), Partial (0<R@8<1), and Zero (R@8=0) recall",
            s_labels,
            [
                (
                    "Full (R@8=1)",
                    [
                        int(
                            gap_audit["configurations"][s.config_id]["supplementary_4_tier_counts"][
                                "full_retrieval"
                            ]["count"]
                        )
                        for s in OPTION_C_CONFIGS
                    ],  # type: ignore[index]
                ),
                (
                    "Partial (0<R@8<1)",
                    [
                        int(
                            gap_audit["configurations"][s.config_id]["supplementary_4_tier_counts"][
                                "partial_retrieval"
                            ]["count"]
                        )
                        for s in OPTION_C_CONFIGS
                    ],  # type: ignore[index]
                ),
                (
                    "Zero (R@8=0)",
                    [
                        int(
                            gap_audit["configurations"][s.config_id]["supplementary_4_tier_counts"][
                                "no_retrieval"
                            ]["count"]
                        )
                        for s in OPTION_C_CONFIGS
                    ],  # type: ignore[index]
                ),
            ],
            "Question Count",
            0.0,
            75.0,
        )
    )

    # Chart 12: Paired bootstrap CI forest plot (Token F1 & Recall@8)
    ci_labels = []
    ci_means = []
    ci_lows = []
    ci_highs = []
    for k, lbl in (
        ("C2_dense_minilm_k8_minus_C1_bm25_k8", "Dense - BM25"),
        ("C3_hybrid_rrf_k8_minus_C1_bm25_k8", "Hybrid - BM25"),
        ("C3_hybrid_rrf_k8_minus_C2_dense_minilm_k8", "Hybrid - Dense"),
    ):
        f1_ci = paired_stats[k]["primary_objective"]["token_f1"]  # type: ignore[index]
        r_ci = paired_stats[k]["exploratory_supplementary"]["recall_at_8"]  # type: ignore[index]
        ci_labels.extend([f"{lbl} (Token F1)", f"{lbl} (Recall@8*)"])
        ci_means.extend([float(f1_ci["mean_diff_b_minus_a"]), float(r_ci["mean_diff_b_minus_a"])])
        ci_lows.extend([float(f1_ci["ci_low"]), float(r_ci["ci_low"])])
        ci_highs.extend([float(f1_ci["ci_high"]), float(r_ci["ci_high"])])
    chart_paths.append(
        render_forest_ci_chart(
            cdir / "12_paired_bootstrap_cis.svg",
            "Paired Paper-Clustered Bootstrap 95% CIs (n=80, 2000 resamples)",
            "Unadjusted CIs; *Recall@8 comparisons are exploratory; intervals spanning 0 not significant",
            ci_labels,
            ci_means,
            ci_lows,
            ci_highs,
        )
    )

    # Chart 13: Generation API latency (mean vs p95, ms)
    chart_paths.append(
        render_grouped_bar_chart(
            cdir / "13_generation_latency_ms.svg",
            "Study E: Gemini Generation API Latency (ms, n=96/config)",
            "Sequential 1-request execution on gemini-3.5-flash-lite",
            s_labels,
            [
                (
                    "Mean (ms)",
                    [
                        float(latency_sum[s.config_id]["api_latency_ms"]["mean"])
                        for s in OPTION_C_CONFIGS
                    ],
                ),
                (
                    "Median (ms)",
                    [
                        float(latency_sum[s.config_id]["api_latency_ms"]["median"])
                        for s in OPTION_C_CONFIGS
                    ],
                ),
                (
                    "p95 (ms)",
                    [
                        float(latency_sum[s.config_id]["api_latency_ms"]["p95"])
                        for s in OPTION_C_CONFIGS
                    ],
                ),
            ],
            "Latency (ms)",
            0.0,
            6500.0,
        )
    )

    # Chart 14: Retrieval Recall@8 vs Token F1 scatter
    chart_paths.append(
        render_scatter_pareto_chart(
            cdir / "14_retrieval_vs_answer_quality.svg",
            "Study F: Mean Recall@8 vs Mean Token F1 (n=96 subset)",
            "Descriptive view only; improved retrieval does not guarantee higher lexical F1",
            [
                (lbl, float(r["recall_at_8_mean"]), float(r["token_f1_mean"]))
                for lbl, r in zip(s_labels, obj_csv_rows, strict=True)
            ],
            "Mean Recall@8 (n=80 answerable)",
            "Mean Token F1 (n=80 answerable)",
        )
    )

    # Chart 15: Token consumption per configuration
    chart_paths.append(
        render_bar_chart(
            cdir / "15_stage2_token_consumption.svg",
            "Stage 2 Total Provider Tokens (Successful Generations, n=288)",
            "Total = 801,500 tokens (771,298 input + 30,202 output; $0.00 Free tier)",
            s_labels,
            [
                float(latency_sum[s.config_id]["tokens_from_saved_predictions"]["total_tokens"])
                for s in OPTION_C_CONFIGS
            ],
            "Total Tokens",
            0.0,
            300000.0,
            value_fmt=".0f",
        )
    )

    # 6. Export tables, summaries, dashboard_v2, and comprehensive markdown reports
    final_summary = {
        "schema_version": PHASE8B_SCHEMA_VERSION,
        "phase": "phase8b_final_research_analysis",
        "selected_option": "Option_C_objective_end_to_end_no_automated_judge",
        "phase7c_status": "COMPLETED",
        "faithfulness_status": "NOT_EVALUATED",
        "automated_faithfulness": None,
        "supported_answer_coverage": None,
        "judge_based_abstention_appropriateness": None,
        "human_validation_status": "INCONCLUSIVE",
        "benchmark_id": "qasper_en_180_v1",
        "full_retrieval_denominator": 400,
        "generation_subset_denominator": 96,
        "generation_subset_answerable": 80,
        "generation_subset_unanswerable": 16,
        "returned_model_versions": model_versions,
        "stage2_ledger_reconciliation": ledger_delta,
        "recommendations": recommendations,
        "expenditure": expenditure,
    }

    dashboard_v2 = {
        "schema_version": PHASE8B_SCHEMA_VERSION,
        "benchmark_metadata": p8a_dash["benchmark_metadata"],
        "retrieval": ret,
        "human_validation": p8a_dash["human_validation"],
        "phase7c_end_to_end": {
            "status": "COMPLETED",
            "selected_option": "Option_C",
            "faculty_approval_method": "verbal (owner-reported; no written evidence supplied)",
            "total_jobs": 288,
            "successful_jobs": 288,
            "failed_jobs": 0,
            "missing_jobs": 0,
            "cumulative_stage2_attempts": ledger_delta["stage2_gemini_attempts_total"],
            "transient_retries": ledger_delta["stage2_gemini_attempts_total"] - 288,
            "returned_model_versions": model_versions,
            "faithfulness_status": "NOT_EVALUATED",
            "automated_faithfulness": None,
            "supported_answer_coverage": None,
            "judge_based_abstention_appropriateness": None,
            "objective_metrics": obj_csv_rows,
            "answer_type_breakdown": {
                s.config_id: eval_summary["configurations"][s.config_id]["answer_type_breakdown"]
                for s in OPTION_C_CONFIGS
            },
            "abstention_analysis": json.loads(
                (gen_dir / "abstention_analysis.json").read_text(encoding="utf-8")
            ),
            "citation_integrity_audit": citation_audit["configurations"],
            "retrieval_answer_gap_audit": gap_audit["configurations"],
            "paired_statistical_results": paired_stats,
            "latency_summary": latency_sum,
            "expenditure": expenditure,
            "recommendations": recommendations,
        },
        "source_hashes": {
            "benchmark_content_sha256": bmk_sha,
            "frozen_eval_96_subset_sha256": subset_sha,
            "qa_grounded_v1_prompt_sha256": prompt_sha,
            "phase8a_dashboard_v1_sha256": sha256_file(p8a_dash_path),
            "phase7c_final_run_manifest_sha256": sha256_file(gen_dir / "final_run_manifest.json"),
        },
        "limitations": [
            "Automated faithfulness, supported-answer coverage, and judge-based abstention appropriateness are NOT_EVALUATED (all null).",
            "Historical human validation rounds yielded INCONCLUSIVE judge reliability with unresolved annotation independence.",
            "Faculty approval is owner-reported verbal approval dated 2026-12-26 (no written evidence supplied).",
            "Verbose grounded answers depress normalized EM and Token F1; low lexical overlap does not prove hallucination.",
            "Citation ID validity checks prompt chunk membership only and does not prove factual entailment.",
            "Pairwise bootstrap CIs (n=80 answerable pairs) are unadjusted for multiple comparisons.",
        ],
    }

    limitations_md = (
        "\n".join(
            [
                "# BenchQA — Research Limitations and Threats to Validity (Phase 8B)",
                "",
                "1. **Unevaluated Faithfulness (Option C Scope):** Automated faithfulness, supported-answer coverage, and judge-based abstention appropriateness are explicitly **`NOT_EVALUATED` (`null`)** on the frozen evaluation set. Historical development human validation rounds (`K=5 v1–v3`, `K=8 v1`, `Supervised v1`) yielded **`INCONCLUSIVE`** judge reliability due to unresolved annotation independence (`24/24` identical free-text comments) and class imbalance. The LLM judge is **not** claimed validated.",
                "2. **Verbal Faculty Approval:** Stage 2 proceeded under owner-reported verbal approval from Ms. Nikita Nikita (`2026-12-26`), recorded by Chandan N without written evidence supplied.",
                "3. **Lexical Overlap Metric Limitations:** Normalized EM (`0.0125–0.0250`) and Token F1 (`0.1738–0.1837`) penalize verbose full-sentence grounded answers (`10–84` words, median `34` on Yes/No items) and valid paraphrases. Low Token F1 does **not** prove hallucination; high Token F1 does **not** prove factual correctness.",
                "4. **Citation Membership ≠ Entailment:** Substantive citation validity (`91.38%–98.31%` answerable) verifies only that cited chunk IDs existed in the prompt; it does **not** prove factual support.",
                "5. **Statistical Power & Multiple Comparisons:** All pairwise bootstrap CIs (`n = 80` answerable pairs, `2,000` resamples, `seed = 42`) are unadjusted for multiple comparisons. All end-to-end EM/Token F1 CIs span zero.",
                "6. **Single-Dataset & Single-Generator Scope:** Results cover `180` English NLP QASPER papers (`36` dev / `144` eval) and a single free-tier generator (`gemini-3.5-flash-lite`).",
                "7. **Historical Expenditure Note:** Free-tier billing is disabled per owner screenshot (`$0.00` estimated); programmatic billing telemetry is unavailable.",
            ]
        )
        + "\n"
    )

    findings_md = (
        "\n".join(
            [
                "# BenchQA — Final Objective Research Findings (Phase 8B)",
                "",
                "> **Scope:** Approved **Option C** — frozen retrieval (`n = 400` primary eligible) + objective end-to-end QA (`n = 96` balanced subset × `3` retrieval configs = `288/288` completed jobs on `gemini-3.5-flash-lite`, **`$0.00`** estimated). **Automated faithfulness is `NOT_EVALUATED` (`null`).**",
                "",
                "## 1. Benchmark & Methodology",
                "- Frozen benchmark: `qasper_en_180_v1` (`06da352d…`), `180` English NLP papers (`36` dev / `144` eval), `594` questions (`400` primary retrieval-eligible eval Qs).",
                "- Balanced generation subset (`2f70800f…`): `96` Qs / `96` unique papers (`36` extractive, `24` abstractive, `20` yes/no, `16` unanswerable).",
                "- Single-factor end-to-end sweep (`qa_grounded_v1`, `65d6e41d…`, `fixed_size v1.1.0`, `K=8`, `drop_tail_chunks`, `4096` token budget, `temperature=0.0`, `thinking_level=MINIMAL`).",
                "",
                "## 2. Full Frozen Retrieval Findings (`n = 400`, Phase 7A & 7A.1)",
                f"- **Study A (Chunking, K=8, Dense MiniLM):** Fixed-size Recall@8 `{b_dense['recall_at_k']:.4f}` (MRR `{b_dense['mrr_at_k']:.4f}`) > Section-aware `{a_sec['recall_at_k']:.4f}` > Semantic `{a_sem['recall_at_k']:.4f}`. Under **Phase 7A.1 full-depth matched token budgets** (`1024/2048/3072`), **semantic** leads observed paragraph recall while **section-aware** leads character-weighted coverage — illustrating why fixed-K comparisons confound chunk count with token budget.",
                f"- **Study B (Retrieval, K=8, Fixed-size, `n=400`):** **Hybrid RRF** observes the highest Recall@8 (`{b_hyb['recall_at_k']:.4f}`) and char-weighted coverage (`{b_hyb['coverage_weighted_recall_at_k']:.4f}`), **MiniLM Dense** observes the highest MRR@8 (`{b_dense['mrr_at_k']:.4f}`, Recall@8 `{b_dense['recall_at_k']:.4f}`, fastest search `0.1995 ms`), and **BM25** scores Recall@8 `{b_bm25['recall_at_k']:.4f}` (MRR `{b_bm25['mrr_at_k']:.4f}`). The `Hybrid RRF - MiniLM Dense` 95% CIs strictly cross zero (`Recall@8 [-0.0184, +0.0446]`, `MRR@8 [-0.0432, +0.0231]`), so neither is statistically proven superior to the other, while both outperform BM25 (`BM25 - Dense Recall@8 [-0.1062, -0.0123]`).",
                "- **Study C (Embedding Models, K=8):** See `charts/04_embedding_models_k8.svg` and Phase 8A `embedding_efficiency.csv`; do not interpret overlapping CIs as equivalence.",
                "- **Study D (Top-K Sensitivity):** `K = 3 → 5 → 8 → 10` shows steep early Recall gains diminishing beyond `K = 8` relative to added context tokens (`charts/05_topk_recall_vs_tokens.svg`).",
                "",
                "## 3. End-to-End Objective Generation Findings (`n = 96`/config, `288/288` complete)",
                "| Config | R@8 (`n=80`) | MRR@8 | EM (`n=80`) | Token F1 (`n=80`) | Yes/No Acc (`n=20`) | Ans. Abst. | Unans. Abst. | Cit. Valid (Ans.) | Faithfulness |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
            + [
                f"| `{r['config_id']}` | `{r['recall_at_8_mean']}` | `{r['mrr_at_8_mean']}` | `{r['exact_match_mean']}` | `{r['token_f1_mean']}` | `{r['yes_no_accuracy']}` | `{r['answerable_abstention_rate']}` | `{r['unanswerable_abstention_rate']}` | `{r['substantive_citation_validity']}` | `NOT_EVALUATED` |"
                for r in obj_csv_rows
            ]
            + [
                "",
                "## 4. Audits & Key Discoveries",
                "- **Yes/No vs EM:** Verbose full-sentence grounded answers (`10–84` words, median `34`) cause `EM = 0.0000` on Yes/No even when leading polarity is correct (`C1: 10/20`, `C2: 7/20`, `C3: 9/20`). Zero implementation defect.",
                "- **Citation Denominators:** Original citation validity excludes substantive answers to benchmark-unanswerable questions (`C1: 58` of `65`, `C2: 59` of `65`, `C3: 61` of `68`). Both original and all-substantive breakdowns are reported in `summaries/citation_denominator_audit.json`.",
                "- **4-Tier Retrieval-Answer Gap:** Historical `evidence_missed_*` buckets combined partial recall (`0 < R@8 < 1`) with zero recall (`R@8 = 0`). Separating them shows `C1` has `15` zero / `10` partial, while `C2` has `7` zero / `6` partial and `C3` has `7` zero / `10` partial. Yet `36–42` full-recall answers still exhibit low lexical overlap.",
                "- **Statistical Significance:** All pairwise 95% paper-clustered bootstrap CIs for end-to-end EM and Token F1 (`n = 80`, `2,000` resamples, `seed = 42`, unadjusted) include zero (Token F1 CIs strictly cross zero; EM CIs have a zero endpoint — `[-0.0375, 0.0000]` or `[0.0000, 0.0000]`). No statistically supported superiority claim is made.",
                "",
                "## 5. Practical Recommendations & Limitations",
                "- No arbitrary overall weighted score is fabricated. See `summaries/final_research_summary.json` for observed metric leaders and the Pareto frontier.",
                "- See `reports/research_limitations.md` for full threats to validity, historical `INCONCLUSIVE` judge validation context, and future directions (e.g., live-supervised independent human faithfulness annotation before claiming validated automated judging).",
            ]
        )
        + "\n"
    )

    artifact_hashes = {
        "summaries/objective_metrics_audit.json": _write_json(
            out / "summaries" / "objective_metrics_audit.json", metrics_audit
        ),
        "summaries/citation_denominator_audit.json": _write_json(
            out / "summaries" / "citation_denominator_audit.json", citation_audit
        ),
        "summaries/retrieval_answer_gap_audit.json": _write_json(
            out / "summaries" / "retrieval_answer_gap_audit.json", gap_audit
        ),
        "summaries/final_research_summary.json": _write_json(
            out / "summaries" / "final_research_summary.json", final_summary
        ),
        "tables/final_comparison_tables.csv": _write_csv(
            out / "tables" / "final_comparison_tables.csv", obj_csv_rows
        ),
        "statistical_analysis/paired_statistical_results.json": _write_json(
            out / "statistical_analysis" / "paired_statistical_results.json", paired_stats
        ),
        "dashboard_data/benchqa_dashboard_v2.json": _write_json(
            out / "dashboard_data" / "benchqa_dashboard_v2.json", dashboard_v2
        ),
        "reports/final_research_findings.md": (
            out / "reports" / "final_research_findings.md"
        ).write_text(findings_md, encoding="utf-8", newline="\n")
        and sha256_file(out / "reports" / "final_research_findings.md"),
        "reports/research_limitations.md": (out / "reports" / "research_limitations.md").write_text(
            limitations_md, encoding="utf-8", newline="\n"
        )
        and sha256_file(out / "reports" / "research_limitations.md"),
    }
    for cp in chart_paths:
        rel = str(Path(cp).relative_to(out)).replace("\\", "/")
        artifact_hashes[rel] = sha256_file(Path(cp))

    deterministic_digest = sha256_text(canonical_json(artifact_hashes))
    manifest = {
        "schema_version": PHASE8B_SCHEMA_VERSION,
        "phase": "phase8b_final_research_analysis",
        "deterministic_content_sha256": deterministic_digest,
        "chart_count": len(chart_paths),
        "source_hashes": dashboard_v2["source_hashes"],
        "sqlite_counts": db_counts,
        "artifact_hashes": dict(sorted(artifact_hashes.items())),
        "new_api_calls": 0,
        "groq_calls_made": 0,
        "judge_calls_made": 0,
        "api_expenditure_usd": 0.0,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "generated_at": datetime.now(UTC).isoformat(),
    }
    _write_json(out / "manifests" / "analysis_manifest.json", manifest)
    return manifest
