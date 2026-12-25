"""Core retrieval and answer evaluation metrics for BenchQA.

Important conceptual distinction:
- `evidence_recall_at_k` and `mean_reciprocal_rank` evaluate **evidence retrieval**
  against gold supporting paragraph IDs mapped from QASPER annotations.
- `exact_match` and `token_f1` evaluate **lexical agreement with human reference answers**
  (standard QASPER/SQuAD normalization). They do **NOT** measure faithfulness/grounding of
  generated answers against retrieved context (faithfulness requires independent human or
  validated LLM-as-judge evaluation in Phase 2).
- Undefined/inapplicable metrics (e.g., Recall@K for a question with no gold evidence, or
  EM/F1 for an unanswerable question with no reference answer string) explicitly return
  `defined=False` and `value=None` instead of silently substituting `0.0` or `1.0`.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class RetrievedItem:
    """Single retrieved unit (chunk or paragraph) with provenance to source paragraph IDs."""

    chunk_id: str
    rank: int
    score: float
    paragraph_ids: tuple[str, ...]
    paper_id: str | None = None


@dataclass(frozen=True)
class MetricResult:
    """Explicit metric result distinguishing defined numerical values from inapplicable cases."""

    value: float | None
    defined: bool
    reason: str | None = None


@dataclass(frozen=True)
class AggregateMetric:
    """Aggregate summary tracking both defined count and skipped/undefined count."""

    mean: float | None
    defined_count: int
    undefined_count: int
    total_count: int


def normalize_text(text: str) -> str:
    """Normalize text using standard QASPER/SQuAD answer normalization rules.

    Steps: lowercase -> remove ASCII punctuation -> remove English articles (`a`, `an`, `the`)
    -> collapse whitespace and strip leading/trailing spaces.
    """
    lowered = text.lower()
    no_punct = lowered.translate(_PUNCT_TABLE)
    no_articles = _ARTICLES_RE.sub(" ", no_punct)
    return _WHITESPACE_RE.sub(" ", no_articles).strip()


def _order_and_slice_retrieved(
    retrieved: Sequence[RetrievedItem], k: int | None
) -> list[RetrievedItem]:
    """Sort retrieved items deterministically by 1-indexed rank (then chunk_id) and take top-k."""
    if k is not None and k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    ordered = sorted(retrieved, key=lambda item: (item.rank, item.chunk_id))
    if k is None:
        return ordered
    return ordered[:k]


def evidence_recall_at_k(
    retrieved: Sequence[RetrievedItem],
    gold_paragraph_ids: Iterable[str],
    k: int,
) -> MetricResult:
    """Compute Evidence Recall@K without double-counting overlapping chunks.

    Relevance rule:
        A gold paragraph ID `p` is retrieved at cutoff `k` if it appears in the
        `paragraph_ids` provenance set of **any** chunk among the top-`k` ranked chunks.
        Because we compute set union over retrieved paragraph IDs, multiple overlapping
        chunks pointing to the same gold paragraph count at most once.

    Formula:
        Recall@K = |Union(chunk.paragraph_ids for chunk in top_k) ∩ G| / |G|

    Edge cases:
        - If `G` (gold_paragraph_ids) is empty: returns `defined=False, value=None`.
        - If `k == 0` or `retrieved` is empty with non-empty `G`: returns `0.0`.
    """
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}")
    gold_set = {pid for pid in gold_paragraph_ids if pid}
    if not gold_set:
        return MetricResult(value=None, defined=False, reason="no_gold_evidence")

    top_k = _order_and_slice_retrieved(retrieved, k)
    retrieved_para_ids: set[str] = set()
    for item in top_k:
        retrieved_para_ids.update(pid for pid in item.paragraph_ids if pid)

    hits = len(retrieved_para_ids & gold_set)
    return MetricResult(value=hits / len(gold_set), defined=True)


def mean_reciprocal_rank(
    retrieved: Sequence[RetrievedItem],
    gold_paragraph_ids: Iterable[str],
    k: int | None = None,
) -> MetricResult:
    """Compute Reciprocal Rank (RR) for a single question (mean over questions = MRR).

    Relevance rule:
        Find the smallest rank `r` (among the top-`k` chunks if `k` is provided) whose
        `paragraph_ids` set intersects the non-empty gold paragraph ID set `G`.
        Returns `1 / r` if found, else `0.0`.

    Note:
        Uses the chunk's explicit 1-indexed position in sorted rank order (`1, 2, ...`).
        If `G` is empty: returns `defined=False, value=None`.
    """
    gold_set = {pid for pid in gold_paragraph_ids if pid}
    if not gold_set:
        return MetricResult(value=None, defined=False, reason="no_gold_evidence")

    top_items = _order_and_slice_retrieved(retrieved, k)
    for position, item in enumerate(top_items, start=1):
        if any(pid in gold_set for pid in item.paragraph_ids if pid):
            return MetricResult(value=1.0 / position, defined=True)
    return MetricResult(value=0.0, defined=True)


def exact_match(
    prediction: str,
    reference_answers: Sequence[str],
) -> MetricResult:
    """Compute Exact Match (EM) maximized across all valid human reference answers.

    For multi-annotation questions, returns `1.0` if the normalized prediction matches
    at least one normalized non-empty reference answer, else `0.0`.
    Returns `defined=False, value=None` when no non-empty reference answers exist
    (e.g., unanswerable questions without reference answer strings).
    """
    valid_refs = [normalize_text(ref) for ref in reference_answers if normalize_text(ref)]
    if not valid_refs:
        return MetricResult(value=None, defined=False, reason="no_reference_answers")

    norm_pred = normalize_text(prediction)
    score = 1.0 if any(norm_pred == ref for ref in valid_refs) else 0.0
    return MetricResult(value=score, defined=True)


def _pair_token_f1(norm_pred: str, norm_ref: str) -> float:
    """Compute multiset (bag-of-tokens) F1 between two normalized strings."""
    pred_tokens = norm_pred.split()
    ref_tokens = norm_ref.split()
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(ref_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return (2.0 * precision * recall) / (precision + recall)


def token_f1(
    prediction: str,
    reference_answers: Sequence[str],
) -> MetricResult:
    """Compute Token-level F1 maximized across all valid human reference answers.

    Uses standard SQuAD/QASPER bag-of-tokens overlap after `normalize_text`.
    Returns `defined=False, value=None` when no non-empty reference answers exist.
    """
    valid_refs = [normalize_text(ref) for ref in reference_answers if normalize_text(ref)]
    if not valid_refs:
        return MetricResult(value=None, defined=False, reason="no_reference_answers")

    norm_pred = normalize_text(prediction)
    best = max(_pair_token_f1(norm_pred, ref) for ref in valid_refs)
    return MetricResult(value=best, defined=True)


def evaluate_answer_against_annotations(
    prediction: str,
    annotation_reference_groups: Sequence[Sequence[str]],
    is_unanswerable: bool = False,
) -> dict[str, MetricResult]:
    """Evaluate a prediction against multiple human answer annotations.

    For extractive annotations containing multiple spans in a single annotation, callers
    may pass either each span joined or per-annotation candidate lists. Here we flatten
    non-empty reference strings across annotations (taking max EM and max Token F1 across
    human annotators) and keep unanswerable questions explicitly marked as inapplicable
    for EM/Token F1 so abstention accuracy is reported separately.
    """
    if is_unanswerable:
        return {
            "exact_match": MetricResult(value=None, defined=False, reason="unanswerable_question"),
            "token_f1": MetricResult(value=None, defined=False, reason="unanswerable_question"),
        }

    candidates: list[str] = []
    for group in annotation_reference_groups:
        cleaned = [s.strip() for s in group if s and s.strip()]
        if not cleaned:
            continue
        if len(cleaned) == 1:
            candidates.append(cleaned[0])
        else:
            # Join multi-span answers for holistic comparison, preserving QASPER convention.
            candidates.append(" ".join(cleaned))

    return {
        "exact_match": exact_match(prediction, candidates),
        "token_f1": token_f1(prediction, candidates),
    }


def aggregate_metrics(results: Iterable[MetricResult]) -> AggregateMetric:
    """Compute mean across defined metric results while explicitly counting undefined ones."""
    defined_values: list[float] = []
    undefined_count = 0
    for item in results:
        if item.defined and item.value is not None:
            defined_values.append(item.value)
        else:
            undefined_count += 1
    total = len(defined_values) + undefined_count
    mean = (sum(defined_values) / len(defined_values)) if defined_values else None
    return AggregateMetric(
        mean=mean,
        defined_count=len(defined_values),
        undefined_count=undefined_count,
        total_count=total,
    )
