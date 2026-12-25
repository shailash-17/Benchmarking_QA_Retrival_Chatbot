"""Typed schemas for BenchQA Phase 6 blind human validation and agreement analysis."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

ANNOTATION_SCHEMA_VERSION = "1.0.0"
AnnotationVerdict = Literal["supported", "partially_supported", "unsupported", "abstained"]

ALLOWED_VERDICTS: tuple[str, ...] = (
    "supported",
    "partially_supported",
    "unsupported",
    "abstained",
)


class BlindEvidenceExcerpt(BaseModel):
    """Exact excerpt supplied to the generator (NO gold metadata)."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    rank: int
    chunk_id: str
    text: str


class BlindAnnotationItem(BaseModel):
    """Blind worksheet row containing ZERO judge verdicts, gold answers, or metrics."""

    model_config = ConfigDict(extra="forbid")
    annotation_item_id: str
    display_order: int
    question_id: str
    question_text: str
    supplied_evidence_text: str
    supplied_evidence_excerpts: list[BlindEvidenceExcerpt] = Field(default_factory=list)
    generated_answer: str
    cited_chunk_ids: list[str] = Field(default_factory=list)
    abstained: bool
    # Blank fields to be completed strictly by independent human annotators
    annotator_id: str = ""
    human_verdict: str = ""
    human_faithfulness_score: str = ""
    unsupported_claims: str = ""
    abstention_appropriate: str = ""
    annotator_comments: str = ""


class HumanAnnotationRecord(BaseModel):
    """Validated independent human annotation (never overwritten by adjudication)."""

    model_config = ConfigDict(extra="forbid")
    schema_version: str = ANNOTATION_SCHEMA_VERSION
    annotation_item_id: str
    question_id: str
    annotator_id: str
    verdict: AnnotationVerdict
    faithfulness_score: int | None
    unsupported_claims: str = ""
    abstention_appropriate: bool | None = None
    comments: str = ""
    source_file: str = ""
    imported_at: str


class AdjudicatedAnnotationRecord(BaseModel):
    """Separate adjudicated consensus label preserving original annotator records."""

    model_config = ConfigDict(extra="forbid")
    schema_version: str = ANNOTATION_SCHEMA_VERSION
    annotation_item_id: str
    question_id: str
    adjudicator_id: str
    source_annotator_ids: list[str]
    verdict: AnnotationVerdict
    faithfulness_score: int | None
    abstention_appropriate: bool | None = None
    adjudication_notes: str = ""
    created_at: str
