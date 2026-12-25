"""Controlled paired comparison utilities for Phase 6.1 (G0 vs. G1 `qa_concise_v2`).

Preserves all Phase 1 EM/F1 metric definitions unchanged. Adds a separately labeled
supplementary normalized yes/no accuracy metric strictly for `yes_no` reference questions.
"""

from __future__ import annotations

import json
import random
import re
import statistics
from collections import Counter, defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from benchqa.config import canonical_json, sha256_file
from benchqa.evaluation.judge_schemas import JudgeResult
from benchqa.generation.schemas import GenerationResult

_LEADING_YN_RE = re.compile(r"^\s*(yes|no)\b", re.IGNORECASE)


def extract_leading_yes_no(answer_text: str) -> str | None:
    """Extract normalized leading `yes` / `no` token strictly for supplementary reporting."""
    if not answer_text:
        return None
    m = _LEADING_YN_RE.match(answer_text.strip())
    return m.group(1).lower() if m else None


def _normalized_yes_no_reference(reference_groups: Sequence[Sequence[str]]) -> str | None:
    """Return canonical `yes`/`no` if any annotation unambiguously specifies yes or no."""
    vals: set[str] = set()
    for group in reference_groups:
        for s in group:
            low = str(s).strip().lower().rstrip(".!")
            if low in ("yes", "no"):
                vals.add(low)
    if len(vals) == 1:
        return next(iter(vals))
    return None


def compute_supplementary_yes_no_metrics(
    rows: Sequence[dict[str, object]],
) -> dict[str, object]:
    """Supplementary exact/leading yes-no accuracy on `yes_no` questions (separate from EM/F1)."""
    yn_rows = [r for r in rows if r.get("primary_answer_type") == "yes_no"]
    exact_hits = 0
    leading_hits = 0
    substantive_n = 0
    exact_hits_subst = 0
    leading_hits_subst = 0
    valid_ref_n = 0
    skipped_unambig = 0

    for r in yn_rows:
        ref_yn = _normalized_yes_no_reference(r.get("reference_answers", []))  # type: ignore[arg-type]
        if ref_yn is None:
            skipped_unambig += 1
            continue
        valid_ref_n += 1
        abstained = bool(r.get("abstained"))
        gen_ans = str(r.get("generated_answer") or "").strip()
        low_clean = gen_ans.lower().rstrip(".!")
        lead = extract_leading_yes_no(gen_ans)

        if not abstained:
            substantive_n += 1
            if low_clean == ref_yn:
                exact_hits += 1
                exact_hits_subst += 1
            if lead == ref_yn:
                leading_hits += 1
                leading_hits_subst += 1

    return {
        "note": (
            "Supplementary diagnostic reported SEPARATELY from official Phase 1 EM/Token F1. "
            "Exact requires normalized output == 'yes'/'no'; leading checks initial token only."
        ),
        "yes_no_total_questions": len(yn_rows),
        "yes_no_valid_ref_denominator": valid_ref_n,
        "skipped_ambiguous_ref_count": skipped_unambig,
        "exact_yes_no_correct_all": exact_hits,
        "exact_yes_no_accuracy_all": (
            round(exact_hits / valid_ref_n, 4) if valid_ref_n else None
        ),
        "leading_yes_no_correct_all": leading_hits,
        "leading_yes_no_accuracy_all": (
            round(leading_hits / valid_ref_n, 4) if valid_ref_n else None
        ),
        "substantive_denominator": substantive_n,
        "exact_yes_no_accuracy_substantive": (
            round(exact_hits_subst / substantive_n, 4) if substantive_n else None
        ),
        "leading_yes_no_accuracy_substantive": (
            round(leading_hits_subst / substantive_n, 4) if substantive_n else None
        ),
    }


def verify_identical_contexts(
    g0_results: dict[str, GenerationResult],
    g1_results: dict[str, GenerationResult],
    question_ids: Sequence[str],
) -> dict[str, object]:
    """Assert identical `context_content_hash` and ordered `included_chunk_ids` across G0 & G1."""
    mismatches: list[dict[str, object]] = []
    for qid in question_ids:
        r0 = g0_results[qid]
        r1 = g1_results[qid]
        if (
            r0.context_content_hash != r1.context_content_hash
            or r0.included_chunk_ids != r1.included_chunk_ids
            or r0.excluded_chunk_ids != r1.excluded_chunk_ids
        ):
            mismatches.append(
                {
                    "question_id": qid,
                    "g0_hash": r0.context_content_hash,
                    "g1_hash": r1.context_content_hash,
                    "g0_chunks": r0.included_chunk_ids,
                    "g1_chunks": r1.included_chunk_ids,
                }
            )
    return {
        "total_checked": len(question_ids),
        "all_identical": len(mismatches) == 0,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }


def paper_level_paired_bootstrap(
    paper_ids: Sequence[str],
    diffs: Sequence[float],
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, object]:
    """Paper-clustered paired bootstrap CI for mean(`G1 - G0`)."""
    if not diffs or len(paper_ids) != len(diffs):
        return {"defined": False, "n": 0, "reason": "empty_or_mismatched"}
    by_paper: dict[str, list[float]] = defaultdict(list)
    for pid, d in zip(paper_ids, diffs, strict=True):
        by_paper[pid].append(float(d))
    clusters = sorted(by_paper.keys())
    mean_diff = statistics.fmean(diffs)
    if len(clusters) < 2:
        return {
            "defined": False,
            "n_questions": len(diffs),
            "n_papers": len(clusters),
            "mean_diff": round(mean_diff, 4),
            "reason": "fewer_than_2_papers",
        }
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(resamples):
        sample_vals: list[float] = []
        for _ in range(len(clusters)):
            c = clusters[rng.randrange(len(clusters))]
            sample_vals.extend(by_paper[c])
        boot_means.append(statistics.fmean(sample_vals))
    boot_means.sort()
    alpha = (1.0 - confidence) / 2.0
    lo = boot_means[int(alpha * resamples)]
    hi = boot_means[min(resamples - 1, int((1.0 - alpha) * resamples))]
    return {
        "defined": True,
        "n_questions": len(diffs),
        "n_papers": len(clusters),
        "resamples": resamples,
        "confidence_level": confidence,
        "seed": seed,
        "mean_diff_g1_minus_g0": round(mean_diff, 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
    }


def _load_jsonl_by_qid(path: Path) -> dict[str, dict[str, object]]:
    out: dict[str, dict[str, object]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                r = json.loads(line)
                out[str(r["question_id"])] = r
    return out


def _load_judge_by_qid(path: Path) -> dict[str, JudgeResult]:
    out: dict[str, JudgeResult] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                j = JudgeResult.model_validate_json(line)
                out[j.question_id] = j
    return out


def _answer_word_len(row: dict[str, object]) -> int | None:
    if row.get("status") != "success" or row.get("abstained"):
        return None
    txt = str(row.get("generated_answer") or "").strip()
    return len(txt.split()) if txt else 0


def compare_g0_vs_g1(
    g0_gen_summary_path: Path,
    g0_gen_jsonl_path: Path,
    g0_judge_jsonl_path: Path,
    g1_gen_summary_path: Path,
    g1_gen_jsonl_path: Path,
    g1_judge_jsonl_path: Path,
    output_dir: Path,
    bootstrap_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, object]:
    """Compute complete paired G0 vs. G1 comparison strictly from real measured files."""
    g0_sum = json.loads(g0_gen_summary_path.read_text(encoding="utf-8"))
    g1_sum = json.loads(g1_gen_summary_path.read_text(encoding="utf-8"))
    g0_rows = _load_jsonl_by_qid(g0_gen_jsonl_path)
    g1_rows = _load_jsonl_by_qid(g1_gen_jsonl_path)
    g0_jdg = _load_judge_by_qid(g0_judge_jsonl_path)
    g1_jdg = _load_judge_by_qid(g1_judge_jsonl_path)

    qids = sorted(set(g0_rows.keys()) & set(g1_rows.keys()))

    # Paired EM, F1, length, faithfulness, transitions
    em_pids, em_diffs = [], []
    f1_pids, f1_diffs = [], []
    len_pids, len_diffs = [], []
    faith_both_g0, faith_both_g1 = [], []
    f1_changes: Counter[str] = Counter()
    em_changes: Counter[str] = Counter()
    transitions: Counter[str] = Counter()
    per_question: list[dict[str, object]] = []

    g0_supported_all = 0
    g1_supported_all = 0
    g0_supported_ans = 0
    g1_supported_ans = 0
    answerable_n = 0
    g0_lens: list[int] = []
    g1_lens: list[int] = []

    for qid in qids:
        r0 = g0_rows[qid]
        r1 = g1_rows[qid]
        j0 = g0_jdg.get(qid)
        j1 = g1_jdg.get(qid)
        pid = str(r0["paper_id"])
        is_unans = bool(r0.get("is_unanswerable"))
        if not is_unans:
            answerable_n += 1

        ok0 = r0.get("status") == "success"
        ok1 = r1.get("status") == "success"
        a0 = bool(r0.get("abstained")) if ok0 else None
        a1 = bool(r1.get("abstained")) if ok1 else None

        if ok0 and ok1:
            if not a0 and not a1:
                transitions["both_answered"] += 1
            elif a0 and a1:
                transitions["both_abstained"] += 1
            elif not a0 and a1:
                transitions["g0_answered_g1_abstained"] += 1
            else:
                transitions["g0_abstained_g1_answered"] += 1
        else:
            transitions["incomplete_generation_pair"] += 1

        l0 = _answer_word_len(r0)
        l1 = _answer_word_len(r1)
        if l0 is not None:
            g0_lens.append(l0)
        if l1 is not None:
            g1_lens.append(l1)
        if l0 is not None and l1 is not None:
            len_pids.append(pid)
            len_diffs.append(float(l1 - l0))

        e0 = r0.get("exact_match")
        e1 = r1.get("exact_match")
        f0 = r0.get("token_f1")
        f1 = r1.get("token_f1")
        d_em = None
        d_f1 = None
        if isinstance(e0, (int, float)) and isinstance(e1, (int, float)):
            d_em = float(e1) - float(e0)
            em_pids.append(pid)
            em_diffs.append(d_em)
            if d_em > 1e-9:
                em_changes["improved"] += 1
            elif d_em < -1e-9:
                em_changes["regressed"] += 1
            else:
                em_changes["unchanged"] += 1
        if isinstance(f0, (int, float)) and isinstance(f1, (int, float)):
            d_f1 = float(f1) - float(f0)
            f1_pids.append(pid)
            f1_diffs.append(d_f1)
            if d_f1 > 1e-9:
                f1_changes["improved"] += 1
            elif d_f1 < -1e-9:
                f1_changes["regressed"] += 1
            else:
                f1_changes["unchanged"] += 1

        v0 = (
            j0.structured_judgment.verdict
            if j0 and j0.status == "success" and j0.structured_judgment
            else None
        )
        v1 = (
            j1.structured_judgment.verdict
            if j1 and j1.status == "success" and j1.structured_judgment
            else None
        )
        s0 = (
            j0.structured_judgment.score
            if j0 and j0.status == "success" and j0.structured_judgment
            else None
        )
        s1 = (
            j1.structured_judgment.score
            if j1 and j1.status == "success" and j1.structured_judgment
            else None
        )
        if v0 == "supported":
            g0_supported_all += 1
            if not is_unans:
                g0_supported_ans += 1
        if v1 == "supported":
            g1_supported_all += 1
            if not is_unans:
                g1_supported_ans += 1
        if a0 is False and a1 is False and s0 is not None and s1 is not None:
            faith_both_g0.append(s0)
            faith_both_g1.append(s1)

        per_question.append(
            {
                "question_id": qid,
                "paper_id": pid,
                "primary_answer_type": r0.get("primary_answer_type"),
                "is_unanswerable": is_unans,
                "g0_abstained": a0,
                "g1_abstained": a1,
                "g0_word_len": l0,
                "g1_word_len": l1,
                "g0_em": e0,
                "g1_em": e1,
                "delta_em": round(d_em, 4) if d_em is not None else None,
                "g0_f1": round(float(f0), 4) if isinstance(f0, (int, float)) else None,
                "g1_f1": round(float(f1), 4) if isinstance(f1, (int, float)) else None,
                "delta_f1": round(d_f1, 4) if d_f1 is not None else None,
                "g0_judge_verdict": v0,
                "g1_judge_verdict": v1,
                "g0_judge_score": s0,
                "g1_judge_score": s1,
                "g0_answer": r0.get("generated_answer"),
                "g1_answer": r1.get("generated_answer"),
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    pq_out = output_dir / "g0_vs_g1_per_question.jsonl"
    with pq_out.open("w", encoding="utf-8", newline="\n") as handle:
        for row in per_question:
            handle.write(canonical_json(row) + "\n")

    n_q = len(qids)
    report: dict[str, object] = {
        "experiment": "G1_concise_formatting_vs_G0_baseline",
        "split": "dev",
        "varied_factor": "prompt_version (qa_grounded_v1 -> qa_concise_v2)",
        "paired_question_count": n_q,
        "answerable_question_count": answerable_n,
        "g0_prompt": {
            "version": g0_sum.get("prompt_version"),
            "hash": g0_sum.get("prompt_hash"),
        },
        "g1_prompt": {
            "version": g1_sum.get("prompt_version"),
            "hash": g1_sum.get("prompt_hash"),
        },
        "exact_match_bootstrap": paper_level_paired_bootstrap(
            em_pids, em_diffs, resamples=bootstrap_resamples, seed=seed
        ),
        "token_f1_bootstrap": paper_level_paired_bootstrap(
            f1_pids, f1_diffs, resamples=bootstrap_resamples, seed=seed
        ),
        "word_length_both_answered_bootstrap": paper_level_paired_bootstrap(
            len_pids, len_diffs, resamples=bootstrap_resamples, seed=seed
        ),
        "em_change_counts": dict(sorted(em_changes.items())),
        "f1_change_counts": dict(sorted(f1_changes.items())),
        "answer_abstention_transitions": dict(sorted(transitions.items())),
        "mean_answer_length_words_substantive": {
            "g0_denominator": len(g0_lens),
            "g0_mean": round(statistics.fmean(g0_lens), 2) if g0_lens else None,
            "g1_denominator": len(g1_lens),
            "g1_mean": round(statistics.fmean(g1_lens), 2) if g1_lens else None,
        },
        "supplementary_yes_no": {
            "g0": compute_supplementary_yes_no_metrics([g0_rows[q] for q in qids]),
            "g1": compute_supplementary_yes_no_metrics([g1_rows[q] for q in qids]),
        },
        "paired_faithfulness_both_substantive": {
            "denominator": len(faith_both_g0),
            "g0_mean_score_0_to_2": (
                round(statistics.fmean(faith_both_g0), 4) if faith_both_g0 else None
            ),
            "g1_mean_score_0_to_2": (
                round(statistics.fmean(faith_both_g1), 4) if faith_both_g1 else None
            ),
            "mean_diff_g1_minus_g0": (
                round(
                    statistics.fmean(
                        [b - a for a, b in zip(faith_both_g0, faith_both_g1, strict=True)]
                    ),
                    4,
                )
                if faith_both_g0
                else None
            ),
        },
        "supported_answer_coverage": {
            "all_questions_denominator": n_q,
            "g0_supported_count": g0_supported_all,
            "g0_supported_rate_all": round(g0_supported_all / n_q, 4) if n_q else None,
            "g1_supported_count": g1_supported_all,
            "g1_supported_rate_all": round(g1_supported_all / n_q, 4) if n_q else None,
            "answerable_denominator": answerable_n,
            "g0_supported_answerable_count": g0_supported_ans,
            "g0_supported_answerable_rate": (
                round(g0_supported_ans / answerable_n, 4) if answerable_n else None
            ),
            "g1_supported_answerable_count": g1_supported_ans,
            "g1_supported_answerable_rate": (
                round(g1_supported_ans / answerable_n, 4) if answerable_n else None
            ),
        },
        "g0_summary_ref": str(g0_gen_summary_path),
        "g1_summary_ref": str(g1_gen_summary_path),
        "per_question_file": str(pq_out),
        "per_question_sha256": sha256_file(pq_out),
        "created_at": datetime.now(UTC).isoformat(),
        "caveat": (
            "Exploratory development-only comparison (n=24). Automated faithfulness judge "
            "verdicts remain provisional until validated against genuine human annotations."
        ),
    }
    summary_out = output_dir / "g0_vs_g1_summary.json"
    summary_out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report
