"""Inter-annotator (human-human) and human-LLM judge agreement metrics.

Handles edge cases rigorously:
- Returns `defined=False, value=None` when Cohen's kappa or weighted kappa denominator is
  zero (e.g., single-class predictions or zero sample size) — NEVER fabricates values.
- Distinguishes factual faithfulness agreement (non-abstained items, 3-class + ordinal +
  binary supported vs. not-fully-supported) from abstention-appropriateness agreement.
- Uses documented deterministic bootstrap (`seed=42`) for confidence intervals where practical.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from benchqa.evaluation.judge_schemas import JudgeResult
from benchqa.validation.schemas import HumanAnnotationRecord

NON_ABSTAINED_CLASSES: tuple[str, ...] = ("unsupported", "partially_supported", "supported")
BINARY_MAPPING_DOC = {
    "supported": "supported",
    "partially_supported": "not_fully_supported",
    "unsupported": "not_fully_supported",
}


def exact_percent_agreement(y_a: Sequence[object], y_b: Sequence[object]) -> dict[str, object]:
    n = len(y_a)
    if n == 0 or len(y_b) != n:
        return {"value": None, "defined": False, "n": 0, "reason": "empty_or_mismatched"}
    matches = sum(1 for a, b in zip(y_a, y_b, strict=True) if a == b)
    return {"value": round(matches / n, 4), "defined": True, "matches": matches, "n": n}


def cohens_kappa(
    y_a: Sequence[str | bool],
    y_b: Sequence[str | bool],
    labels: Sequence[str | bool] | None = None,
) -> dict[str, object]:
    n = len(y_a)
    if n == 0 or len(y_b) != n:
        return {"value": None, "defined": False, "n": 0, "reason": "empty_or_mismatched"}
    cats = list(labels) if labels is not None else sorted(set(y_a) | set(y_b), key=str)
    observed_cats = set(y_a) | set(y_b)
    if len(cats) < 2 or len(observed_cats) < 2:
        po = sum(1 for a, b in zip(y_a, y_b, strict=True) if a == b) / n
        return {
            "value": None,
            "defined": False,
            "n": n,
            "observed_agreement": round(po, 4),
            "expected_agreement": 1.0,
            "reason": "single_observed_class_both_evaluators",
        }
    po = sum(1 for a, b in zip(y_a, y_b, strict=True) if a == b) / n
    ca = Counter(y_a)
    cb = Counter(y_b)
    pe = sum((ca[c] / n) * (cb[c] / n) for c in cats)
    denom = 1.0 - pe
    if denom <= 1e-12:
        return {
            "value": None,
            "defined": False,
            "n": n,
            "observed_agreement": round(po, 4),
            "expected_agreement": round(pe, 4),
            "reason": "zero_kappa_denominator_marginal_collapse",
        }
    kappa = (po - pe) / denom
    return {
        "value": round(kappa, 4),
        "defined": True,
        "n": n,
        "observed_agreement": round(po, 4),
        "expected_agreement": round(pe, 4),
    }


def weighted_cohens_kappa(
    y_a: Sequence[int],
    y_b: Sequence[int],
    categories: Sequence[int] = (0, 1, 2),
    weighting: str = "quadratic",
) -> dict[str, object]:
    n = len(y_a)
    if n == 0 or len(y_b) != n:
        return {"value": None, "defined": False, "n": 0, "reason": "empty_or_mismatched"}
    cats = list(categories)
    k = len(cats)
    idx_map = {c: i for i, c in enumerate(cats)}
    span = max(1, max(cats) - min(cats))

    obs = [[0.0] * k for _ in range(k)]
    for a, b in zip(y_a, y_b, strict=True):
        obs[idx_map[a]][idx_map[b]] += 1.0

    row_sums = [sum(obs[i]) for i in range(k)]
    col_sums = [sum(obs[i][j] for i in range(k)) for j in range(k)]

    num = 0.0
    den = 0.0
    for i in range(k):
        for j in range(k):
            diff = abs(cats[i] - cats[j]) / span
            w = (diff * diff) if weighting == "quadratic" else diff
            exp_ij = (row_sums[i] * col_sums[j]) / n
            num += w * obs[i][j]
            den += w * exp_ij

    if den <= 1e-12:
        return {
            "value": None,
            "defined": False,
            "n": n,
            "weighting": weighting,
            "reason": "zero_weighted_kappa_denominator",
        }
    return {"value": round(1.0 - (num / den), 4), "defined": True, "n": n, "weighting": weighting}


def confusion_matrix_and_classification(
    y_ref: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] = NON_ABSTAINED_CLASSES,
) -> dict[str, object]:
    """Confusion matrix (`rows=reference`, `cols=prediction`) + per-class P/R/F1 + macro F1."""
    lab_list = list(labels)
    idx = {lab: i for i, lab in enumerate(lab_list)}
    mat = [[0] * len(lab_list) for _ in range(len(lab_list))]
    for r, p in zip(y_ref, y_pred, strict=True):
        if r in idx and p in idx:
            mat[idx[r]][idx[p]] += 1

    per_class: dict[str, dict[str, object]] = {}
    supported_f1s: list[float] = []
    included_classes: list[str] = []
    excluded_classes: list[str] = []
    for i, lab in enumerate(lab_list):
        tp = mat[i][i]
        fn = sum(mat[i]) - tp
        fp = sum(mat[r][i] for r in range(len(lab_list))) - tp
        support = tp + fn
        pred_count = tp + fp
        prec = (tp / pred_count) if pred_count > 0 else None
        rec = (tp / support) if support > 0 else None
        if prec is not None and rec is not None and (prec + rec) > 0:
            f1: float | None = 2 * prec * rec / (prec + rec)
        elif support > 0:
            # Genuine reference instances exist with zero true positives (even when
            # predicted == 0 and precision is undefined): F1 is 0.0, NEVER dropped from macro F1.
            f1 = 0.0
        else:
            f1 = None
        if support > 0 and f1 is not None:
            supported_f1s.append(f1)
            included_classes.append(lab)
        else:
            excluded_classes.append(lab)
        per_class[lab] = {
            "support": support,
            "predicted": pred_count,
            "precision": round(prec, 4) if prec is not None else None,
            "recall": round(rec, 4) if rec is not None else None,
            "f1": round(f1, 4) if f1 is not None else None,
        }

    return {
        "labels": lab_list,
        "matrix_rows_ref_cols_pred": mat,
        "per_class": per_class,
        "macro_f1": round(sum(supported_f1s) / len(supported_f1s), 4) if supported_f1s else None,
        "macro_f1_classes_defined": len(supported_f1s),
        "macro_f1_classes_included": included_classes,
        "macro_f1_classes_excluded": excluded_classes,
        "macro_f1_definition": (
            "unweighted_mean_over_reference_supported_classes_with_zero_tp_f1_set_to_zero"
        ),
    }


def _bootstrap_agreement_ci(
    y_a: Sequence[object],
    y_b: Sequence[object],
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, object]:
    n = len(y_a)
    if n < 2:
        return {"defined": False, "reason": "insufficient_samples_for_ci"}
    rng = random.Random(seed)
    stats: list[float] = []
    for _ in range(resamples):
        hits = 0
        for _ in range(n):
            idx = rng.randrange(n)
            if y_a[idx] == y_b[idx]:
                hits += 1
        stats.append(hits / n)
    stats.sort()
    alpha = (1.0 - confidence) / 2.0
    lo = stats[int(alpha * resamples)]
    hi = stats[min(resamples - 1, int((1.0 - alpha) * resamples))]
    return {
        "defined": True,
        "confidence_level": confidence,
        "resamples": resamples,
        "seed": seed,
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
    }


def compute_pairwise_agreement(
    pairs: Sequence[dict[str, object]],
    ref_label: str,
    pred_label: str,
    bootstrap_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, object]:
    """Compute comprehensive agreement between two paired label streams."""
    non_abst = [
        p
        for p in pairs
        if p["ref_verdict"] != "abstained" and p["pred_verdict"] != "abstained"
    ]
    abst_pairs = [
        p
        for p in pairs
        if p["ref_verdict"] == "abstained"
        and p["pred_verdict"] == "abstained"
        and p["ref_abst_app"] is not None
        and p["pred_abst_app"] is not None
    ]

    ref_v = [str(p["ref_verdict"]) for p in non_abst]
    pred_v = [str(p["pred_verdict"]) for p in non_abst]
    ref_s = [
        int(p["ref_score"])
        for p in non_abst
        if p["ref_score"] is not None and p["pred_score"] is not None
    ]
    pred_s = [
        int(p["pred_score"])
        for p in non_abst
        if p["ref_score"] is not None and p["pred_score"] is not None
    ]

    ref_bin = [BINARY_MAPPING_DOC[v] for v in ref_v]
    pred_bin = [BINARY_MAPPING_DOC[v] for v in pred_v]

    ref_aa = [bool(p["ref_abst_app"]) for p in abst_pairs]
    pred_aa = [bool(p["pred_abst_app"]) for p in abst_pairs]

    return {
        "reference_stream": ref_label,
        "predicted_stream": pred_label,
        "total_paired_items": len(pairs),
        "non_abstained_faithfulness": {
            "n": len(non_abst),
            "reference_distribution": dict(sorted(Counter(ref_v).items())),
            "predicted_distribution": dict(sorted(Counter(pred_v).items())),
            "exact_percent_agreement": exact_percent_agreement(ref_v, pred_v),
            "exact_agreement_ci": _bootstrap_agreement_ci(
                ref_v, pred_v, resamples=bootstrap_resamples, seed=seed
            ),
            "cohens_kappa": cohens_kappa(ref_v, pred_v, labels=NON_ABSTAINED_CLASSES),
            "linear_weighted_kappa": weighted_cohens_kappa(ref_s, pred_s, weighting="linear"),
            "quadratic_weighted_kappa": weighted_cohens_kappa(
                ref_s, pred_s, weighting="quadratic"
            ),
            "confusion_and_classification": confusion_matrix_and_classification(
                ref_v, pred_v, labels=NON_ABSTAINED_CLASSES
            ),
            "binary_supported_vs_not_fully_supported": {
                "mapping": BINARY_MAPPING_DOC,
                "exact_percent_agreement": exact_percent_agreement(ref_bin, pred_bin),
                "agreement_ci": _bootstrap_agreement_ci(
                    ref_bin, pred_bin, resamples=bootstrap_resamples, seed=seed
                ),
                "cohens_kappa": cohens_kappa(
                    ref_bin, pred_bin, labels=["not_fully_supported", "supported"]
                ),
            },
        },
        "abstention_appropriateness": {
            "n": len(abst_pairs),
            "reference_distribution": dict(sorted(Counter(str(x) for x in ref_aa).items())),
            "predicted_distribution": dict(sorted(Counter(str(x) for x in pred_aa).items())),
            "exact_percent_agreement": exact_percent_agreement(ref_aa, pred_aa),
            "cohens_kappa": cohens_kappa(ref_aa, pred_aa, labels=[False, True]),
        },
    }


def load_annotations_jsonl(path: Path) -> list[HumanAnnotationRecord]:
    rows: list[HumanAnnotationRecord] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(HumanAnnotationRecord.model_validate_json(line))
    return rows


def compute_human_human_agreement(
    annotator_a_records: Sequence[HumanAnnotationRecord],
    annotator_b_records: Sequence[HumanAnnotationRecord],
    label_a: str = "annotator_a",
    label_b: str = "annotator_b",
) -> dict[str, object]:
    map_a = {r.question_id: r for r in annotator_a_records}
    map_b = {r.question_id: r for r in annotator_b_records}
    common = sorted(set(map_a.keys()) & set(map_b.keys()))
    pairs = [
        {
            "question_id": qid,
            "ref_verdict": map_a[qid].verdict,
            "pred_verdict": map_b[qid].verdict,
            "ref_score": map_a[qid].faithfulness_score,
            "pred_score": map_b[qid].faithfulness_score,
            "ref_abst_app": map_a[qid].abstention_appropriate,
            "pred_abst_app": map_b[qid].abstention_appropriate,
        }
        for qid in common
    ]
    return compute_pairwise_agreement(pairs, ref_label=label_a, pred_label=label_b)


def compute_human_judge_agreement(
    human_records: Sequence[HumanAnnotationRecord],
    judge_jsonl_path: Path,
    human_label: str = "human",
    judge_label: str = "groq_judge",
) -> dict[str, object]:
    judge_map: dict[str, JudgeResult] = {}
    with judge_jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                j = JudgeResult.model_validate_json(line)
                if j.status == "success" and j.structured_judgment is not None:
                    judge_map[j.question_id] = j
    human_map = {r.question_id: r for r in human_records}
    common = sorted(set(human_map.keys()) & set(judge_map.keys()))
    pairs = [
        {
            "question_id": qid,
            "ref_verdict": human_map[qid].verdict,
            "pred_verdict": judge_map[qid].structured_judgment.verdict,  # type: ignore[union-attr]
            "ref_score": human_map[qid].faithfulness_score,
            "pred_score": judge_map[qid].structured_judgment.score,  # type: ignore[union-attr]
            "ref_abst_app": human_map[qid].abstention_appropriate,
            "pred_abst_app": judge_map[qid].structured_judgment.abstention_appropriate,  # type: ignore[union-attr]
        }
        for qid in common
    ]
    res = compute_pairwise_agreement(pairs, ref_label=human_label, pred_label=judge_label)
    res["caveat"] = (
        "Small development pilot sample; do NOT claim general judge reliability solely "
        "from n<=24 development agreement."
    )
    return res
