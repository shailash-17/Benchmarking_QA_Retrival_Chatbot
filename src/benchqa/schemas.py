"""Typed data contracts for BenchQA with strict anti-leakage boundaries.

Three-zone data separation:
1. `QuestionInput`: safe runtime input for retrieval & answer generation (NO gold answers/evidence).
2. `GoldReference`: evaluation-only record containing reference answers and gold evidence.
3. `JudgeInput`: faithfulness judge input containing ONLY question, retrieved context, and
   generated answer (NO gold reference answers or gold evidence).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

AnswerType = Literal["extractive", "abstractive", "yes_no", "unanswerable", "unknown"]
SplitName = Literal["dev", "eval"]
EvidenceMatchStatus = Literal[
    "matched_exact",
    "matched_normalized",
    "matched_substring",
    "matched_non_paragraph_marker",
    "matched_section_header",
    "ambiguous",
    "unmatched",
]


class ParagraphRecord(BaseModel):
    """Canonical paragraph unit preserving section structure and deterministic ID."""

    model_config = ConfigDict(extra="forbid")
    paragraph_id: str
    paper_id: str
    section_index: int
    section_name: str
    paragraph_index: int
    text: str
    is_abstract: bool = False


class SectionRecord(BaseModel):
    """Ordered section heading with its child paragraph IDs."""

    model_config = ConfigDict(extra="forbid")
    section_index: int
    section_name: str
    paragraph_ids: list[str]


class PaperRecord(BaseModel):
    """Normalized scientific paper record independent of any chunking strategy."""

    model_config = ConfigDict(extra="forbid")
    paper_id: str
    source_split: str
    title: str
    abstract: str
    sections: list[SectionRecord]
    paragraphs: list[ParagraphRecord]
    raw_record_sha256: str


class AnswerAnnotation(BaseModel):
    """Single human-authored answer annotation preserved faithfully from source data."""

    model_config = ConfigDict(extra="forbid")
    annotation_index: int
    annotation_id: str | None = None
    worker_id: str | None = None
    answer_type: AnswerType
    unanswerable: bool = False
    yes_no: bool | None = None
    extractive_spans: list[str] = Field(default_factory=list)
    free_form_answer: str = ""
    evidence: list[str] = Field(default_factory=list)
    highlighted_evidence: list[str] = Field(default_factory=list)

    @property
    def reference_strings(self) -> list[str]:
        """Return non-empty normalized candidate strings representing this annotation."""
        if self.answer_type == "unanswerable" or self.unanswerable:
            return []
        if self.answer_type == "yes_no" and self.yes_no is not None:
            return ["yes" if self.yes_no else "no"]
        if self.answer_type == "extractive" and self.extractive_spans:
            return [s for s in self.extractive_spans if s and s.strip()]
        if self.free_form_answer and self.free_form_answer.strip():
            return [self.free_form_answer.strip()]
        if self.extractive_spans:
            return [s for s in self.extractive_spans if s and s.strip()]
        return []

    @property
    def primary_reference_text(self) -> str:
        """Return a single display/comparison string for this annotation."""
        if self.answer_type == "unanswerable" or self.unanswerable:
            return ""
        if self.answer_type == "yes_no" and self.yes_no is not None:
            return "yes" if self.yes_no else "no"
        if self.answer_type == "extractive" and self.extractive_spans:
            return " ; ".join(s.strip() for s in self.extractive_spans if s and s.strip())
        return self.free_form_answer.strip()


class EvidenceMapping(BaseModel):
    """Traceable mapping from a single gold evidence string to canonical paragraph IDs."""

    model_config = ConfigDict(extra="forbid")
    annotation_index: int
    source_field: Literal["evidence", "highlighted_evidence"]
    evidence_text: str
    status: EvidenceMatchStatus
    matched_paragraph_ids: list[str] = Field(default_factory=list)
    match_score: float | None = None
    note: str = ""


class NormalizedQARecord(BaseModel):
    """Internal pre-split record binding a question to its source human annotations."""

    model_config = ConfigDict(extra="forbid")
    question_id: str
    paper_id: str
    source_split: str
    question_text: str
    annotations: list[AnswerAnnotation]
    nlp_background: str | None = None
    topic_background: str | None = None
    paper_read: str | None = None
    search_query: str | None = None
    question_writer: str | None = None


class QuestionInput(BaseModel):
    """Zone 1 (Runtime): SAFE input passed to retrievers and answer generators.

    Strictly forbids extra fields so gold answers or gold evidence can never leak in.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)
    question_id: str
    paper_id: str
    split: SplitName
    question_text: str


class GoldReference(BaseModel):
    """Zone 2 (Evaluation Only): gold reference answers and evidence mappings."""

    model_config = ConfigDict(extra="forbid")
    question_id: str
    paper_id: str
    split: SplitName
    annotations: list[AnswerAnnotation]
    evidence_mappings: list[EvidenceMapping] = Field(default_factory=list)
    gold_paragraph_ids: list[str] = Field(default_factory=list)
    gold_evidence_texts: list[str] = Field(default_factory=list)
    answer_types: list[AnswerType] = Field(default_factory=list)
    primary_answer_type: AnswerType = "unknown"
    is_unanswerable: bool = False
    has_non_empty_gold_evidence: bool = False
    has_matched_gold_paragraphs: bool = False
    is_primary_eval_eligible: bool = False


class JudgeInput(BaseModel):
    """Zone 3 (Faithfulness Judge Only): excludes gold reference answers and gold evidence."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    question_id: str
    question_text: str
    retrieved_context: str
    generated_answer: str


class ExclusionRecord(BaseModel):
    """Explicit audit record explaining why a source paper or question was excluded."""

    model_config = ConfigDict(extra="forbid")
    entity_type: Literal["paper", "question", "record"]
    entity_id: str
    source_split: str
    reason: str
    detail: str = ""


class CorpusManifest(BaseModel):
    """Audit manifest for the deterministically built corpus."""

    model_config = ConfigDict(extra="forbid")
    schema_version: str
    dataset_name: str
    dataset_revision: str
    source_splits: list[str]
    sampling_seed: int
    eligibility_criteria: dict[str, object]
    selected_paper_count: int
    selected_paper_ids: list[str]
    total_source_papers_seen: int
    eligible_paper_count: int
    excluded_paper_count: int
    statistics: dict[str, object]
    file_hashes: dict[str, str]
    created_at: str


class BenchmarkManifest(BaseModel):
    """Immutable manifest for the frozen paper-level dev/eval benchmark."""

    model_config = ConfigDict(extra="forbid")
    benchmark_id: str
    benchmark_version: str
    schema_version: str
    dataset_name: str
    dataset_revision: str
    source_splits: list[str]
    sampling_seed: int
    retrieval_scope: str
    corpus_manifest_sha256: str
    dev_paper_count: int
    eval_paper_count: int
    dev_question_count: int
    eval_question_count: int
    dev_paper_ids: list[str]
    eval_paper_ids: list[str]
    dev_question_ids: list[str]
    eval_question_ids: list[str]
    split_statistics: dict[str, object]
    file_hashes: dict[str, str]
    frozen: bool = True
    created_at: str
