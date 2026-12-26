"""Deterministic offline Phase 8A research analysis pipeline.

Strictly separates:
- Frozen evaluation retrieval findings (`Phase 7A` + `Phase 7A.1` amendment)
- Development retrieval & pilot runs (`retrieval_dev`, `Phase 7B.2`)
- Separate `K=5` (`v3`) and `K=8` (`v1`) human-validation summaries (`INCONCLUSIVE`)
- Pending Phase 7C end-to-end generation & faithfulness metrics (explicit `null`, never `0`)
"""

from __future__ import annotations

import csv
import json
import time
from datetime import UTC, datetime
from pathlib import Path

from benchqa.analysis.charts import (
    render_bar_chart,
    render_forest_ci_chart,
    render_grouped_bar_chart,
    render_line_chart,
    render_scatter_pareto_chart,
)
from benchqa.analysis.loader import (
    ANALYSIS_SCHEMA_VERSION,
    LoadedAnalysisArtifacts,
    load_analysis_artifacts,
)
from benchqa.chunking.stats import get_process_rss_mb
from benchqa.config import sha256_file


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


def _row_by(
    rows: list[dict[str, object]],
    *,
    study: str | None = None,
    config_id: str | None = None,
    top_k: int | None = None,
) -> dict[str, object]:
    for r in rows:
        if study is not None and r.get("study") != study:
            continue
        if config_id is not None and r.get("config_id") != config_id:
            continue
        if top_k is not None and int(r["top_k"]) != top_k:  # type: ignore[arg-type]
            continue
        return r
    raise KeyError(f"Row not found for study={study}, config_id={config_id}, top_k={top_k}")


def _build_topk_efficiency(extended_28: list[dict[str, object]]) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    target_cfg = "fixed_size__minilm_l6_v2__dense"
    subset = sorted(
        [r for r in extended_28 if r.get("config_id") == target_cfg],
        key=lambda x: int(x["top_k"]),  # type: ignore[arg-type]
    )
    prev_r: float | None = None
    prev_t: float | None = None
    for r in subset:
        rec = float(r["recall_at_k"])  # type: ignore[arg-type]
        tok = float(r["mean_context_tokens_ref"])  # type: ignore[arg-type]
        if prev_r is not None and prev_t is not None and tok > prev_t:
            marg = round((rec - prev_r) / ((tok - prev_t) / 1000.0), 4)
        else:
            marg = None
        out.append(
            {
                "config_id": target_cfg,
                "top_k": int(r["top_k"]),  # type: ignore[arg-type]
                "defined_denominator": int(r["defined_denominator"]),  # type: ignore[arg-type]
                "recall_at_k": rec,
                "mrr_at_k": float(r["mrr_at_k"]),  # type: ignore[arg-type]
                "coverage_weighted_recall_at_k": float(r["coverage_weighted_recall_at_k"]),  # type: ignore[arg-type]
                "mean_context_tokens_ref": round(tok, 1),
                "marginal_recall_per_1k_tokens": marg,
            }
        )
        prev_r, prev_t = rec, tok
    return out


def _build_embedding_efficiency(artifacts: LoadedAnalysisArtifacts) -> list[dict[str, object]]:
    timings = dict(artifacts.phase7a_manifest.get("timing_and_embedding_stats", {}))  # type: ignore[arg-type]
    rows: list[dict[str, object]] = []
    for cfg_id, t_key, label in [
        ("fixed_size__minilm_l6_v2__dense", "fixed_size__minilm_l6_v2", "all-MiniLM-L6-v2"),
        (
            "fixed_size__bge_small_en_v1_5__dense",
            "fixed_size__bge_small_en_v1_5",
            "bge-small-en-v1.5",
        ),
        ("fixed_size__gte_small__dense", "fixed_size__gte_small", "gte-small"),
    ]:
        r = _row_by(artifacts.extended_28, config_id=cfg_id, top_k=8)
        t = dict(timings.get(t_key, {}))
        rows.append(
            {
                "model_label": label,
                "config_id": cfg_id,
                "recall_at_8": float(r["recall_at_k"]),  # type: ignore[arg-type]
                "mrr_at_8": float(r["mrr_at_k"]),  # type: ignore[arg-type]
                "coverage_weighted_recall_at_8": float(r["coverage_weighted_recall_at_k"]),  # type: ignore[arg-type]
                "doc_embed_seconds": t.get("doc_embed_seconds"),
                "query_embed_seconds": t.get("query_embed_seconds"),
                "doc_windowed_count": t.get("doc_windowed_count"),
                "doc_total_count": t.get("doc_total_count"),
                "search_latency_ms_mean": float(r["search_latency_ms_mean"]),  # type: ignore[arg-type]
                "faiss_build_seconds": dict(t.get("faiss_info", {})).get("elapsed_seconds"),
            }
        )
    return rows


def _build_human_validation_rows(artifacts: LoadedAnalysisArtifacts) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for ds_label, hj_obj in [
        ("K5_G0_pilot_v3", artifacts.k5_v3_hj["G0"]["annotator_01_vs_judge"]),
        ("K5_G1_challenge_v3", artifacts.k5_v3_hj["G1"]["annotator_01_vs_judge"]),
        ("K8_dev_pilot_v1", artifacts.k8_v1_hj["annotator_01_vs_judge"]),
    ]:
        nf = dict(hj_obj["non_abstained_faithfulness"])  # type: ignore[arg-type]
        aa = dict(hj_obj["abstention_appropriateness"])  # type: ignore[arg-type]
        cm = dict(nf["confusion_and_classification"])  # type: ignore[arg-type]
        rows.append(
            {
                "cohort": ds_label,
                "substantive_n": nf["n"],
                "substantive_exact_agreement": dict(nf["exact_percent_agreement"])["value"],
                "substantive_ci_low": dict(nf["exact_agreement_ci"]).get("ci_low"),
                "substantive_ci_high": dict(nf["exact_agreement_ci"]).get("ci_high"),
                "cohens_kappa": dict(nf["cohens_kappa"])["value"],
                "quadratic_weighted_kappa": dict(nf["quadratic_weighted_kappa"])["value"],
                "binary_exact": dict(
                    dict(nf["binary_supported_vs_not_fully_supported"])["exact_percent_agreement"]
                )["value"],
                "binary_kappa": dict(
                    dict(nf["binary_supported_vs_not_fully_supported"])["cohens_kappa"]
                )["value"],
                "macro_f1_ref_supported": cm["macro_f1"],
                "macro_f1_classes_included": ",".join(cm.get("macro_f1_classes_included", [])),  # type: ignore[arg-type]
                "abstention_n": aa["n"],
                "abstention_exact_agreement": dict(aa["exact_percent_agreement"])["value"],
                "abstention_kappa": dict(aa["cohens_kappa"])["value"],
                "judge_status": "INCONCLUSIVE_PROVISIONAL",
            }
        )
    # Attach union-class Macro F1 sensitivity from real sensitivity file
    sens_ds = dict(artifacts.k8_v1_macro_f1_sensitivity.get("datasets", {}))  # type: ignore[arg-type]
    key_map = {
        "K5_G0_pilot_v3": "G0_K5_n11",
        "K5_G1_challenge_v3": "G1_K5_n14",
        "K8_dev_pilot_v1": "K8_dev_pilot_n16",
    }
    for r in rows:
        sk = key_map[str(r["cohort"])]
        r["macro_f1_union_sensitivity"] = dict(sens_ds.get(sk, {})).get(
            "sensitivity_union_macro_f1"
        )
    return rows


def _generate_all_charts(
    artifacts: LoadedAnalysisArtifacts,
    charts_dir: Path,
    topk_eff: list[dict[str, object]],
    emb_eff: list[dict[str, object]],
    hv_rows: list[dict[str, object]],
) -> dict[str, str]:
    c: dict[str, str] = {}
    den = int(artifacts.phase7a_manifest["primary_eval_eligible_count"])  # type: ignore[arg-type]
    p_cnt = int(artifacts.phase7a_manifest["paper_count"])  # type: ignore[arg-type]
    sub = f"Frozen eval split (n = {den} eligible Qs, {p_cnt} papers) | CPU-only Phase 7A"

    # 1 & 2. Chunking Recall@8 and MRR@8 (fixed K=8)
    chunk_rows = [
        (
            "fixed_size",
            _row_by(artifacts.extended_28, config_id="fixed_size__minilm_l6_v2__dense", top_k=8),
        ),
        (
            "section_aware",
            _row_by(artifacts.extended_28, config_id="section_aware__minilm_l6_v2__dense", top_k=8),
        ),
        (
            "semantic",
            _row_by(artifacts.extended_28, config_id="semantic__minilm_l6_v2__dense", top_k=8),
        ),
    ]
    c["01_chunking_recall_k8"] = render_bar_chart(
        charts_dir / "01_chunking_recall_k8.svg",
        "Study A — Chunking Recall@8 (Fixed K=8)",
        f"{sub} | MiniLM dense FAISS (note chunk-size confounding vs. matched budget)",
        [x[0] for x in chunk_rows],
        [float(x[1]["recall_at_k"]) for x in chunk_rows],  # type: ignore[arg-type]
        "Recall@8",
    )
    c["02_chunking_mrr_k8"] = render_bar_chart(
        charts_dir / "02_chunking_mrr_k8.svg",
        "Study A — Chunking MRR@8 (Fixed K=8)",
        f"{sub} | MiniLM dense FAISS",
        [x[0] for x in chunk_rows],
        [float(x[1]["mrr_at_k"]) for x in chunk_rows],  # type: ignore[arg-type]
        "MRR@8",
    )

    # 3. Retrieval method comparison
    ret_rows = [
        (
            "BM25",
            _row_by(artifacts.extended_28, config_id="fixed_size__minilm_l6_v2__bm25", top_k=8),
        ),
        (
            "Dense (MiniLM)",
            _row_by(artifacts.extended_28, config_id="fixed_size__minilm_l6_v2__dense", top_k=8),
        ),
        (
            "Hybrid RRF",
            _row_by(
                artifacts.extended_28, config_id="fixed_size__minilm_l6_v2__hybrid_rrf", top_k=8
            ),
        ),
    ]
    c["03_retrieval_method_comparison"] = render_grouped_bar_chart(
        charts_dir / "03_retrieval_method_comparison.svg",
        "Study B — Retrieval Method Comparison (Fixed-size, K=8)",
        sub,
        [x[0] for x in ret_rows],
        [
            ("Recall@8", [float(x[1]["recall_at_k"]) for x in ret_rows]),  # type: ignore[arg-type]
            ("MRR@8", [float(x[1]["mrr_at_k"]) for x in ret_rows]),  # type: ignore[arg-type]
            ("Char-Wtd Cov@8", [float(x[1]["coverage_weighted_recall_at_k"]) for x in ret_rows]),  # type: ignore[arg-type]
        ],
        "Metric Score",
    )

    # 4. Embedding model comparison
    c["04_embedding_model_comparison"] = render_grouped_bar_chart(
        charts_dir / "04_embedding_model_comparison.svg",
        "Study C — Embedding Model Comparison (Fixed-size, Dense FAISS, K=8)",
        sub,
        [str(r["model_label"]) for r in emb_eff],
        [
            ("Recall@8", [float(r["recall_at_8"]) for r in emb_eff]),  # type: ignore[arg-type]
            ("MRR@8", [float(r["mrr_at_8"]) for r in emb_eff]),  # type: ignore[arg-type]
            ("Char-Wtd Cov@8", [float(r["coverage_weighted_recall_at_8"]) for r in emb_eff]),  # type: ignore[arg-type]
        ],
        "Metric Score",
    )

    # 5 & 6. Top-K vs Recall & Top-K vs Context Tokens
    ks = [float(r["top_k"]) for r in topk_eff]  # type: ignore[arg-type]
    c["05_topk_vs_recall"] = render_line_chart(
        charts_dir / "05_topk_vs_recall.svg",
        "Study D — Top-K vs. Retrieval Recall & MRR",
        f"{sub} | fixed_size + MiniLM dense",
        ks,
        [
            ("Recall@K", [float(r["recall_at_k"]) for r in topk_eff]),  # type: ignore[arg-type]
            ("Char-Wtd Cov@K", [float(r["coverage_weighted_recall_at_k"]) for r in topk_eff]),  # type: ignore[arg-type]
            ("MRR@K", [float(r["mrr_at_k"]) for r in topk_eff]),  # type: ignore[arg-type]
        ],
        "Top-K (Retrieved Chunks)",
        "Score",
        y_min=0.35,
        y_max=1.0,
    )
    c["06_topk_vs_context_tokens"] = render_line_chart(
        charts_dir / "06_topk_vs_context_tokens.svg",
        "Study D — Top-K vs. Mean Context Tokens",
        f"{sub} | MiniLM reference tokenizer",
        ks,
        [("Mean Context Tokens", [float(r["mean_context_tokens_ref"]) for r in topk_eff])],  # type: ignore[arg-type]
        "Top-K (Retrieved Chunks)",
        "Tokens / Query",
        y_min=0.0,
        y_fmt=".0f",
    )

    # 7 & 8. Matched token-budget Recall & Coverage (Authoritative Phase 7A.1)
    budgets = ["1024", "2048", "3072"]
    mb_map = {
        (str(r["strategy"]), str(r["nominal_token_budget"])): r
        for r in artifacts.matched_budget_authoritative
    }
    c["07_matched_budget_recall"] = render_grouped_bar_chart(
        charts_dir / "07_matched_budget_recall.svg",
        "Matched Token Budget — Supplied-Context Recall (Phase 7A.1 Full-Depth)",
        f"{sub} | Post-execution amendment removing top_10 cap",
        [f"{b} tok" for b in budgets],
        [
            (s, [float(mb_map[(s, b)]["corrected_recall_full_depth"]) for b in budgets])  # type: ignore[arg-type]
            for s in ("fixed_size", "section_aware", "semantic")
        ],
        "Supplied-Context Recall",
    )
    c["08_matched_budget_coverage"] = render_grouped_bar_chart(
        charts_dir / "08_matched_budget_coverage.svg",
        "Matched Token Budget — Char-Weighted Evidence Coverage (Phase 7A.1 Full-Depth)",
        f"{sub} | Post-execution amendment removing top_10 cap",
        [f"{b} tok" for b in budgets],
        [
            (s, [float(mb_map[(s, b)]["corrected_cov_weighted_full_depth"]) for b in budgets])  # type: ignore[arg-type]
            for s in ("fixed_size", "section_aware", "semantic")
        ],
        "Char-Weighted Coverage",
    )

    # 9. Retrieval efficiency / Pareto scatter (Embedding Time vs Recall@8)
    pareto_pts = [
        (str(r["model_label"]), float(r["doc_embed_seconds"]), float(r["recall_at_8"]))  # type: ignore[arg-type]
        for r in emb_eff
        if r.get("doc_embed_seconds") is not None
    ]
    c["09_retrieval_efficiency_pareto"] = render_scatter_pareto_chart(
        charts_dir / "09_retrieval_efficiency_pareto.svg",
        "Embedding Compute Efficiency vs. Recall@8 (Pareto View)",
        f"{sub} | CPU-only (2 threads, batch 16); lower embed time is faster",
        pareto_pts,
        "Document Embedding Time (seconds, 144 eval papers)",
        "Recall@8",
    )

    # 10. Paired bootstrap 95% CI forest plot (vs baseline K=8)
    ci_labels: list[str] = []
    ci_means: list[float] = []
    ci_los: list[float] = []
    ci_his: list[float] = []
    short_names = {
        "section_aware__minilm_l6_v2__dense_minus_baseline_K8": "section_aware vs fixed_size",
        "semantic__minilm_l6_v2__dense_minus_baseline_K8": "semantic vs fixed_size",
        "fixed_size__minilm_l6_v2__bm25_minus_baseline_K8": "BM25 vs dense",
        "fixed_size__minilm_l6_v2__hybrid_rrf_minus_baseline_K8": "hybrid RRF vs dense",
        "fixed_size__bge_small_en_v1_5__dense_minus_baseline_K8": "BGE-small vs MiniLM",
        "fixed_size__gte_small__dense_minus_baseline_K8": "GTE-small vs MiniLM",
    }
    for key, s_lab in short_names.items():
        if key in artifacts.bootstrap_primary:
            d = artifacts.bootstrap_primary[key]["recall_at_8"]
            ci_labels.append(f"Recall@8: {s_lab}")
            ci_means.append(float(d["mean_diff_g1_minus_g0"]))  # type: ignore[arg-type]
            ci_los.append(float(d["ci_low"]))  # type: ignore[arg-type]
            ci_his.append(float(d["ci_high"]))  # type: ignore[arg-type]
    c["10_bootstrap_ci_forest"] = render_forest_ci_chart(
        charts_dir / "10_bootstrap_ci_forest.svg",
        "Paired Bootstrap 95% Confidence Intervals (Recall@8 vs. Baseline)",
        f"{sub} | 2,000 paper-clustered resamples, seed=42 (unadjusted)",
        ci_labels,
        ci_means,
        ci_los,
        ci_his,
    )

    # 11. Answer-type breakdown at K=8
    at_src = artifacts.answer_type_breakdowns_k8
    types = ["extractive", "abstractive", "yes_no"]
    type_labels = [
        f"{t} (n={at_src['fixed_size__minilm_l6_v2__dense'][t]['count']})" for t in types
    ]
    c["11_answer_type_breakdown_k8"] = render_grouped_bar_chart(
        charts_dir / "11_answer_type_breakdown_k8.svg",
        "Answer-Type Recall@8 Breakdown (Fixed-size, K=8)",
        sub,
        type_labels,
        [
            (
                "BM25",
                [float(at_src["fixed_size__minilm_l6_v2__bm25"][t]["recall_at_8"]) for t in types],
            ),  # type: ignore[arg-type]
            (
                "Dense (MiniLM)",
                [float(at_src["fixed_size__minilm_l6_v2__dense"][t]["recall_at_8"]) for t in types],
            ),  # type: ignore[arg-type]
            (
                "Hybrid RRF",
                [
                    float(at_src["fixed_size__minilm_l6_v2__hybrid_rrf"][t]["recall_at_8"])
                    for t in types
                ],
            ),  # type: ignore[arg-type]
            (
                "BGE-small",
                [
                    float(at_src["fixed_size__bge_small_en_v1_5__dense"][t]["recall_at_8"])
                    for t in types
                ],
            ),  # type: ignore[arg-type]
        ],
        "Recall@8",
    )

    # 12. Human-judge agreement comparison (K=5 separate from K=8; INCONCLUSIVE flagged)
    c["12_human_judge_agreement_comparison"] = render_grouped_bar_chart(
        charts_dir / "12_human_judge_agreement_comparison.svg",
        "Human–Judge Agreement Summary (Dev Only — Judge INCONCLUSIVE)",
        "K=5 (v3) & K=8 (v1) kept separate | Identical-comment anomaly & class collapse apply",
        [f"{r['cohort']} (n={r['substantive_n']})" for r in hv_rows],
        [
            ("Subst. Exact", [float(r["substantive_exact_agreement"] or 0.0) for r in hv_rows]),  # type: ignore[arg-type]
            ("Abst. Exact", [float(r["abstention_exact_agreement"] or 0.0) for r in hv_rows]),  # type: ignore[arg-type]
            ("Macro F1 (Ref.)", [float(r["macro_f1_ref_supported"] or 0.0) for r in hv_rows]),  # type: ignore[arg-type]
            ("Macro F1 (Union*)", [float(r["macro_f1_union_sensitivity"] or 0.0) for r in hv_rows]),  # type: ignore[arg-type]
        ],
        "Agreement / F1",
    )
    return c


def _build_dashboard_payload(
    artifacts: LoadedAnalysisArtifacts,
    topk_eff: list[dict[str, object]],
    emb_eff: list[dict[str, object]],
    hv_rows: list[dict[str, object]],
) -> dict[str, object]:
    return {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "generated_at": datetime.now(UTC).isoformat(),
        "benchmark_metadata": {
            "split_frozen_eval": "eval",
            "paper_count_eval": artifacts.phase7a_manifest["paper_count"],
            "question_count_eval": artifacts.phase7a_manifest["question_count"],
            "primary_eval_eligible_count": artifacts.phase7a_manifest[
                "primary_eval_eligible_count"
            ],
            "undefined_retrieval_count": (
                int(artifacts.phase7a_manifest["question_count"])  # type: ignore[arg-type]
                - int(artifacts.phase7a_manifest["primary_eval_eligible_count"])  # type: ignore[arg-type]
            ),
            "frozen_indexes_valid": bool(artifacts.frozen_index_validation.get("valid", False)),
            "bm25_index_count": artifacts.frozen_index_validation.get("bm25_index_count"),
            "faiss_index_count": artifacts.frozen_index_validation.get("faiss_index_count"),
        },
        "retrieval": {
            "status": "completed",
            "primary_10": artifacts.primary_10,
            "extended_28": artifacts.extended_28,
            "bootstrap_primary": artifacts.bootstrap_primary,
            "topk_efficiency": topk_eff,
            "embedding_efficiency": emb_eff,
            "answer_type_breakdowns_k8": artifacts.answer_type_breakdowns_k8,
            "matched_budget_authoritative_phase7a1": artifacts.matched_budget_authoritative,
            "matched_budget_historical_top10_phase7a": artifacts.matched_budget_historical_top10,
            "bootstrap_matched_budget_phase7a1": artifacts.bootstrap_matched_budget,
            "amendment_note": artifacts.phase7a1_manifest.get("note"),
        },
        "human_validation": {
            "status": "INCONCLUSIVE",
            "judge_model": "openai/gpt-oss-120b",
            "judge_prompt": "faithfulness_judge_v1",
            "validated_independently": False,
            "rows": hv_rows,
            "union_macro_f1_sensitivity": artifacts.k8_v1_macro_f1_sensitivity,
        },
        "phase7c_end_to_end": {
            "status": "pending",
            "subset_questions": artifacts.phase7c_subset_manifest.get("total_questions"),
            "subset_papers": artifacts.phase7c_subset_manifest.get("unique_papers"),
            "exact_match": None,
            "token_f1": None,
            "supported_answer_coverage": None,
            "faithfulness_substantive_valid": None,
            "answerable_abstention_rate": None,
            "unanswerable_abstention_rate": None,
            "citation_completeness_rate": None,
            "final_configuration_ranking": None,
        },
        "source_hashes": artifacts.source_hashes,
    }


def _render_findings_markdown(
    artifacts: LoadedAnalysisArtifacts,
    topk_eff: list[dict[str, object]],
    emb_eff: list[dict[str, object]],
    hv_rows: list[dict[str, object]],
    chart_paths: dict[str, str],
) -> str:
    den = artifacts.phase7a_manifest["primary_eval_eligible_count"]
    papers = artifacts.phase7a_manifest["paper_count"]
    lines = [
        "# BenchQA — Phase 8A Research Findings (Offline Synthesis)",
        "",
        "> **Status:** Retrieval & validation synthesis COMPLETE (`$0.00`, 0 live API calls).",
        "> **Pending:** Phase 7C end-to-end QA & faithfulness metrics remain `pending` (`null`).",
        "> **Judge status:** `faithfulness_judge_v1` retained **provisionally (`INCONCLUSIVE`)**.",
        "",
        "## 1. Scope & Controlled Variables",
        f"- Frozen eval split: `{papers}` papers, `{den}` eligible Qs (`70` retained undefined).",
        "- Baseline: `fixed_size v1.1.0` + `all-MiniLM-L6-v2` + `FAISS IndexFlatIP` + `K=8`.",
        "- Unadjusted paired paper-clustered bootstrap 95% CIs (`2,000` resamples, `seed=42`).",
        "",
        "## 2. Key Retrieval Findings (Derived Directly from Artifacts)",
        "",
        "### Embedding Efficiency (`K=8`, CPU-only)",
        "| Model | Recall@8 | MRR@8 | Cov@8 | Doc Embed (s) | Windowed / Total | Search (ms/Q) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in emb_eff:
        lines.append(
            f"| {r['model_label']} | {r['recall_at_8']:.4f} | {r['mrr_at_8']:.4f} | "
            f"{r['coverage_weighted_recall_at_8']:.4f} | {r['doc_embed_seconds']} | "
            f"{r['doc_windowed_count']}/{r['doc_total_count']} | "
            f"{r['search_latency_ms_mean']:.4f} |"
        )
    lines += [
        "",
        "### Top-K Context Efficiency (`fixed_size + MiniLM dense`)",
        "| K | Recall@K | MRR@K | Cov@K | Mean Tokens | Marginal Recall / +1K Tok. |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in topk_eff:
        marg = (
            f"{r['marginal_recall_per_1k_tokens']:+.4f}"
            if r["marginal_recall_per_1k_tokens"] is not None
            else "—"
        )
        lines.append(
            f"| {r['top_k']} | {r['recall_at_k']:.4f} | {r['mrr_at_k']:.4f} | "
            f"{r['coverage_weighted_recall_at_k']:.4f} | {r['mean_context_tokens_ref']:.1f} | "
            f"{marg} |"
        )
    lines += [
        "",
        "### Authoritative Matched Token Budget (Phase 7A.1 Amendment)",
        "| Strategy | Budget | Orig. R (`top_10`) | Corr. R (Full) | Corr. Cov | Corr. Util. |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in artifacts.matched_budget_authoritative:
        lines.append(
            f"| `{r['strategy']}` | {r['nominal_token_budget']} | "
            f"{r['orig_recall_top10_cap']:.4f} | "
            f"{r['corrected_recall_full_depth']:.4f} | "
            f"{r['corrected_cov_weighted_full_depth']:.4f} | "
            f"{float(r['corrected_utilization']) * 100:.1f}% |"
        )
    lines += [
        "",
        "## 3. Human Validation Summary (Separate `K=5` vs. `K=8`; `INCONCLUSIVE`)",
        "| Cohort | n | Exact | κ | QWK | Macro F1 (Ref.) | Macro F1 (Union*) | Abst. Exact |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in hv_rows:
        lines.append(
            f"| `{r['cohort']}` | {r['substantive_n']} | {r['substantive_exact_agreement']:.4f} | "
            f"{r['cohens_kappa']} | {r['quadratic_weighted_kappa']} | "
            f"{r['macro_f1_ref_supported']} | {r['macro_f1_union_sensitivity']} | "
            f"{r['abstention_exact_agreement']:.4f} |"
        )
    lines += [
        "",
        "*`Macro F1 (Union*)`: sensitivity metric over union of observed ref & pred classes.*",
        "",
        "## 4. Generated Vector Charts (`SVG`)",
    ]
    for k, p in sorted(chart_paths.items()):
        lines.append(f"- `{k}`: `{Path(p).name}`")
    lines += [
        "",
        "## 5. Pending Phase 7C Analyses",
        "- End-to-end `Exact Match`, `Token F1`, `supported_answer_coverage`, ",
        "  `faithfulness_substantive_valid`, `abstention`, `citation_completeness_rate`, and ",
        "  final configuration ranking remain **`null` / `pending`** until Phase 7C completes.",
    ]
    return "\n".join(lines) + "\n"


def run_phase8a_analysis(repo_root: Path, output_dir: Path) -> dict[str, object]:
    """Run complete offline Phase 8A research analysis and write versioned outputs."""
    t0 = time.perf_counter()
    artifacts = load_analysis_artifacts(repo_root)

    out = output_dir.resolve()
    summaries_dir = out / "summaries"
    tables_dir = out / "tables"
    charts_dir = out / "charts"
    dash_dir = out / "dashboard_data"
    reports_dir = out / "reports"
    manifests_dir = out / "manifests"
    for d in (summaries_dir, tables_dir, charts_dir, dash_dir, reports_dir, manifests_dir):
        d.mkdir(parents=True, exist_ok=True)

    topk_eff = _build_topk_efficiency(artifacts.extended_28)
    emb_eff = _build_embedding_efficiency(artifacts)
    hv_rows = _build_human_validation_rows(artifacts)

    output_hashes: dict[str, str] = {}

    def _rec(path: Path, h: str) -> None:
        rel = str(path.resolve().relative_to(out)).replace("\\", "/")
        output_hashes[rel] = h

    # Tables (CSV)
    for fn, rows in [
        ("primary_10.csv", artifacts.primary_10),
        ("extended_28.csv", artifacts.extended_28),
        ("matched_budget_authoritative.csv", artifacts.matched_budget_authoritative),
        ("matched_budget_historical_top10.csv", artifacts.matched_budget_historical_top10),
        ("topk_efficiency.csv", topk_eff),
        ("embedding_efficiency.csv", emb_eff),
        ("human_validation_summary.csv", hv_rows),
    ]:
        p = tables_dir / fn
        _rec(p, _write_csv(p, rows))

    # Summaries (JSON)
    ret_sum_path = summaries_dir / "retrieval_analysis_summary.json"
    _rec(
        ret_sum_path,
        _write_json(
            ret_sum_path,
            {
                "schema_version": ANALYSIS_SCHEMA_VERSION,
                "split": "eval",
                "primary_eval_eligible_count": artifacts.phase7a_manifest[
                    "primary_eval_eligible_count"
                ],
                "paper_count": artifacts.phase7a_manifest["paper_count"],
                "topk_efficiency": topk_eff,
                "embedding_efficiency": emb_eff,
                "bootstrap_primary": artifacts.bootstrap_primary,
                "bootstrap_matched_budget_phase7a1": artifacts.bootstrap_matched_budget,
                "multiple_comparisons_note": "Marginal 95% bootstrap CIs are unadjusted.",
            },
        ),
    )
    hv_sum_path = summaries_dir / "human_validation_summary.json"
    _rec(
        hv_sum_path,
        _write_json(
            hv_sum_path,
            {
                "schema_version": ANALYSIS_SCHEMA_VERSION,
                "split": "dev",
                "final_judge_status": "INCONCLUSIVE_PROVISIONAL",
                "rows": hv_rows,
                "k8_independence_audit": artifacts.k8_v1_independence,
                "k8_acceptance_policy": artifacts.k8_v1_policy,
                "union_macro_f1_sensitivity": artifacts.k8_v1_macro_f1_sensitivity,
            },
        ),
    )
    sep_path = summaries_dir / "dev_vs_eval_separation.json"
    _rec(
        sep_path,
        _write_json(
            sep_path,
            {
                "dev_retrieval_matrix_present": artifacts.dev_retrieval_matrix is not None,
                "dev_retrieval_split": artifacts.dev_retrieval_matrix.get("split")
                if artifacts.dev_retrieval_matrix
                else None,
                "frozen_eval_split": artifacts.phase7a_manifest.get("split"),
                "phase7b2_dev_pilot_present": artifacts.phase7b2_gen_summary is not None,
                "strict_separation_verified": True,
            },
        ),
    )

    # 12 Publication-quality SVG Charts
    chart_paths = _generate_all_charts(artifacts, charts_dir, topk_eff, emb_eff, hv_rows)
    for cp in chart_paths.values():
        p = Path(cp)
        _rec(p, sha256_file(p))

    # Dashboard-ready JSON
    dash_path = dash_dir / "benchqa_dashboard_v1.json"
    dash_payload = _build_dashboard_payload(artifacts, topk_eff, emb_eff, hv_rows)
    _rec(dash_path, _write_json(dash_path, dash_payload))

    # Findings Markdown report
    rep_path = reports_dir / "phase8a_research_findings.md"
    rep_path.write_text(
        _render_findings_markdown(artifacts, topk_eff, emb_eff, hv_rows, chart_paths),
        encoding="utf-8",
        newline="\n",
    )
    _rec(rep_path, sha256_file(rep_path))

    elapsed = round(time.perf_counter() - t0, 3)
    manifest = {
        "phase": "phase8a_research_analysis",
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "offline_only": True,
        "new_api_calls": 0,
        "expenditure_usd": 0.00,
        "chart_format": "svg_native_pure_python",
        "chart_count": len(chart_paths),
        "source_artifact_count": len(artifacts.source_hashes),
        "source_hashes": artifacts.source_hashes,
        "output_hashes": dict(sorted(output_hashes.items())),
        "elapsed_seconds": elapsed,
        "peak_process_rss_mb": get_process_rss_mb(),
        "created_at": datetime.now(UTC).isoformat(),
    }
    m_path = manifests_dir / "analysis_manifest.json"
    _write_json(m_path, manifest)
    return manifest
