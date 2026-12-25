"""Validation of structured model answers, citations, and abstention consistency."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from pydantic import ValidationError

from benchqa.generation.schemas import (
    ABSTENTION_TEXT,
    CitationValidation,
    StructuredAnswer,
)

_ABSTAIN_HINT_RE = re.compile(
    r"\b(insufficient evidence|cannot be determined|not provided|"
    r"not stated|not mentioned|unable to answer)\b",
    re.IGNORECASE,
)


def parse_structured_answer(raw_text: str) -> tuple[StructuredAnswer | None, str | None]:
    """Parse JSON model output strictly into `StructuredAnswer` without inventing fields."""
    if not raw_text or not raw_text.strip():
        return None, "empty_response_text"
    cleaned = raw_text.strip()
    # Strip optional markdown code fences only for parsing, preserving raw_response_text unchanged
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return None, f"invalid_json: {exc}"
    if not isinstance(payload, dict):
        return None, f"expected_json_object_got_{type(payload).__name__}"
    try:
        parsed = StructuredAnswer.model_validate(payload)
    except ValidationError as exc:
        return None, f"schema_validation_failed: {exc.error_count()} errors"
    return parsed, None


def validate_citations_and_abstention(
    structured: StructuredAnswer,
    supplied_chunk_ids: Sequence[str],
) -> CitationValidation:
    """Validate that cited chunk IDs belong strictly to supplied context and flags are consistent.

    Note: Valid citations do NOT prove faithfulness! Faithfulness is deferred to Phase 6.
    """
    supplied_set = set(supplied_chunk_ids)
    valid_ids: list[str] = []
    invalid_ids: list[str] = []
    seen: set[str] = set()
    warnings: list[str] = []

    for cid in structured.cited_chunk_ids:
        if cid in seen:
            continue
        seen.add(cid)
        if cid in supplied_set:
            valid_ids.append(cid)
        else:
            invalid_ids.append(cid)

    if invalid_ids:
        warnings.append(f"Model cited chunk_id(s) not in supplied context: {invalid_ids}")

    answer_clean = structured.answer.strip()
    missing_when_answered = (not structured.abstained) and (len(valid_ids) == 0)
    if missing_when_answered:
        warnings.append("Non-abstained answer contains no valid cited_chunk_ids.")

    abstention_consistent = True
    if structured.abstained:
        if valid_ids or invalid_ids:
            abstention_consistent = False
            warnings.append("Abstained response unexpectedly included cited_chunk_ids.")
        if not answer_clean:
            abstention_consistent = False
            warnings.append("Abstained response returned empty answer text.")
        elif answer_clean != ABSTENTION_TEXT:
            warnings.append("Abstained answer text differed from canonical abstention template.")
    else:
        if not answer_clean:
            abstention_consistent = False
            warnings.append("Non-abstained response returned empty answer text.")
        elif _ABSTAIN_HINT_RE.search(answer_clean) and not valid_ids:
            abstention_consistent = False
            warnings.append("Answer text suggests abstention while abstained=false.")

    all_valid = (len(invalid_ids) == 0) and (not missing_when_answered)
    return CitationValidation(
        all_citations_valid=all_valid,
        valid_cited_chunk_ids=valid_ids,
        invalid_cited_chunk_ids=invalid_ids,
        missing_citations_when_answered=missing_when_answered,
        abstention_consistent=abstention_consistent,
        warnings=warnings,
    )
