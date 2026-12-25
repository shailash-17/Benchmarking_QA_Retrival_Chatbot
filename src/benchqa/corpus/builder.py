"""Deterministic corpus construction and paragraph-level evidence mapping."""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from benchqa.config import (
    BenchmarkConfig,
    canonical_json,
    sha256_file,
    sha256_text,
)
from benchqa.schemas import (
    AnswerType,
    CorpusManifest,
    EvidenceMapping,
    ExclusionRecord,
    NormalizedQARecord,
    PaperRecord,
)

_NORM_SPACE_RE = re.compile(r"\s+")
_NORM_PUNCT_RE = re.compile(r"[^\w\s]+")
_NON_PARAGRAPH_MARKER_RE = re.compile(r"^\s*(FLOAT SELECTED|TABLE|FIGURE)\s*:", re.IGNORECASE)


def _normalize_for_match(text: str) -> str:
    """Normalize text for robust paragraph evidence matching."""
    lowered = text.lower().replace("\u00a0", " ")
    no_punct = _NORM_PUNCT_RE.sub(" ", lowered)
    return _NORM_SPACE_RE.sub(" ", no_punct).strip()


def _token_containment(needle_norm: str, haystack_norm: str) -> float:
    """Fraction of needle tokens present in haystack tokens."""
    needle_tokens = set(needle_norm.split())
    if not needle_tokens:
        return 0.0
    haystack_tokens = set(haystack_norm.split())
    return len(needle_tokens & haystack_tokens) / len(needle_tokens)


def map_single_evidence(
    paper: PaperRecord,
    annotation_index: int,
    source_field: str,
    evidence_text: str,
    overlap_threshold: float = 0.80,
) -> EvidenceMapping:
    """Map one gold evidence string back to canonical paragraph ID(s) of its paper."""
    raw = evidence_text.strip()
    if not raw:
        return EvidenceMapping(
            annotation_index=annotation_index,
            source_field=source_field,  # type: ignore[arg-type]
            evidence_text=evidence_text,
            status="unmatched",
            note="empty_evidence_string",
        )

    if _NON_PARAGRAPH_MARKER_RE.match(raw):
        return EvidenceMapping(
            annotation_index=annotation_index,
            source_field=source_field,  # type: ignore[arg-type]
            evidence_text=evidence_text,
            status="matched_non_paragraph_marker",
            matched_paragraph_ids=[],
            note="references_figure_or_table_float",
        )

    # 1. Exact stripped text match
    exact_hits = [p.paragraph_id for p in paper.paragraphs if p.text.strip() == raw]
    if len(exact_hits) == 1:
        return EvidenceMapping(
            annotation_index=annotation_index,
            source_field=source_field,  # type: ignore[arg-type]
            evidence_text=evidence_text,
            status="matched_exact",
            matched_paragraph_ids=exact_hits,
            match_score=1.0,
        )
    if len(exact_hits) > 1:
        return EvidenceMapping(
            annotation_index=annotation_index,
            source_field=source_field,  # type: ignore[arg-type]
            evidence_text=evidence_text,
            status="ambiguous",
            matched_paragraph_ids=exact_hits,
            match_score=1.0,
            note="multiple_exact_paragraph_matches",
        )

    # 2. Exact normalized match
    norm_ev = _normalize_for_match(raw)
    if not norm_ev:
        return EvidenceMapping(
            annotation_index=annotation_index,
            source_field=source_field,  # type: ignore[arg-type]
            evidence_text=evidence_text,
            status="unmatched",
            note="evidence_empty_after_normalization",
        )

    norm_paragraphs = [(p.paragraph_id, _normalize_for_match(p.text)) for p in paper.paragraphs]
    norm_hits = [pid for pid, norm_p in norm_paragraphs if norm_p == norm_ev]
    if len(norm_hits) == 1:
        return EvidenceMapping(
            annotation_index=annotation_index,
            source_field=source_field,  # type: ignore[arg-type]
            evidence_text=evidence_text,
            status="matched_normalized",
            matched_paragraph_ids=norm_hits,
            match_score=1.0,
        )
    if len(norm_hits) > 1:
        return EvidenceMapping(
            annotation_index=annotation_index,
            source_field=source_field,  # type: ignore[arg-type]
            evidence_text=evidence_text,
            status="ambiguous",
            matched_paragraph_ids=norm_hits,
            match_score=1.0,
            note="multiple_normalized_paragraph_matches",
        )

    # 3. Substring containment (guard against tiny strings matching accidentally)
    if len(norm_ev) >= 15:
        sub_hits = [pid for pid, norm_p in norm_paragraphs if norm_ev in norm_p]
        if len(sub_hits) == 1:
            return EvidenceMapping(
                annotation_index=annotation_index,
                source_field=source_field,  # type: ignore[arg-type]
                evidence_text=evidence_text,
                status="matched_substring",
                matched_paragraph_ids=sub_hits,
                match_score=1.0,
                note="evidence_is_unique_paragraph_substring",
            )
        if len(sub_hits) > 1:
            return EvidenceMapping(
                annotation_index=annotation_index,
                source_field=source_field,  # type: ignore[arg-type]
                evidence_text=evidence_text,
                status="ambiguous",
                matched_paragraph_ids=sub_hits,
                match_score=1.0,
                note="evidence_substring_of_multiple_paragraphs",
            )

    # 4. Token containment fallback (minor PDF/tokenization artifacts or multi-sentence spans)
    if len(norm_ev.split()) >= 5:
        scored = [
            (pid, _token_containment(norm_ev, norm_p)) for pid, norm_p in norm_paragraphs if norm_p
        ]
        passing = [(pid, score) for pid, score in scored if score >= overlap_threshold]
        if passing:
            best_score = max(score for _, score in passing)
            top = [pid for pid, score in passing if score == best_score]
            if len(top) == 1:
                return EvidenceMapping(
                    annotation_index=annotation_index,
                    source_field=source_field,  # type: ignore[arg-type]
                    evidence_text=evidence_text,
                    status="matched_normalized",
                    matched_paragraph_ids=top,
                    match_score=round(best_score, 4),
                    note=f"token_containment>={overlap_threshold}",
                )
            return EvidenceMapping(
                annotation_index=annotation_index,
                source_field=source_field,  # type: ignore[arg-type]
                evidence_text=evidence_text,
                status="ambiguous",
                matched_paragraph_ids=top,
                match_score=round(best_score, 4),
                note="tied_token_containment_matches",
            )

    # 5. Diagnostic check: QASPER annotators occasionally select a section header as evidence.
    section_names_norm = {
        _normalize_for_match(s.section_name) for s in paper.sections if s.section_name
    }
    if norm_ev in section_names_norm:
        return EvidenceMapping(
            annotation_index=annotation_index,
            source_field=source_field,  # type: ignore[arg-type]
            evidence_text=evidence_text,
            status="matched_section_header",
            matched_paragraph_ids=[],
            match_score=1.0,
            note="evidence_matches_section_heading_not_body_paragraph",
        )

    return EvidenceMapping(
        annotation_index=annotation_index,
        source_field=source_field,  # type: ignore[arg-type]
        evidence_text=evidence_text,
        status="unmatched",
        note="no_paragraph_match_found",
    )


def map_qa_evidence(
    paper: PaperRecord,
    qa: NormalizedQARecord,
    overlap_threshold: float = 0.80,
) -> list[EvidenceMapping]:
    """Map all evidence strings across all human annotations for one question."""
    mappings: list[EvidenceMapping] = []
    for ann in qa.annotations:
        for ev_text in ann.evidence:
            mappings.append(
                map_single_evidence(
                    paper, ann.annotation_index, "evidence", ev_text, overlap_threshold
                )
            )
        for hl_text in ann.highlighted_evidence:
            mappings.append(
                map_single_evidence(
                    paper,
                    ann.annotation_index,
                    "highlighted_evidence",
                    hl_text,
                    overlap_threshold,
                )
            )
    return mappings


def determine_primary_answer_type(answer_types: list[AnswerType]) -> AnswerType:
    """Choose a single deterministic primary answer type across multiple annotations."""
    if not answer_types:
        return "unknown"
    counts = Counter(answer_types)
    # Deterministic tie-breaking priority
    priority: dict[str, int] = {
        "extractive": 0,
        "abstractive": 1,
        "yes_no": 2,
        "unanswerable": 3,
        "unknown": 4,
    }
    return sorted(counts.keys(), key=lambda t: (-counts[t], priority.get(t, 99)))[0]


def evaluate_paper_eligibility(
    paper: PaperRecord,
    qa_records: list[NormalizedQARecord],
    config: BenchmarkConfig,
) -> tuple[bool, list[str]]:
    """Return `(is_eligible, failure_reasons)` for a candidate paper."""
    reasons: list[str] = []
    c = config.corpus
    if c.require_title and not paper.title.strip():
        reasons.append("missing_title")
    if c.require_abstract and not paper.abstract.strip():
        reasons.append("missing_abstract")
    body_paragraphs = [p for p in paper.paragraphs if not p.is_abstract and p.text.strip()]
    if c.require_full_text and len(body_paragraphs) < c.min_paragraphs:
        reasons.append("insufficient_full_text_paragraphs")
    if len(qa_records) < c.min_questions:
        reasons.append("insufficient_questions")

    if c.require_at_least_one_answerable_question_with_evidence:
        has_usable = False
        for qa in qa_records:
            answerable_anns = [
                a for a in qa.annotations if not a.unanswerable and a.answer_type != "unanswerable"
            ]
            if not answerable_anns:
                continue
            mappings = map_qa_evidence(
                paper, qa, config.evidence_matching.secondary_overlap_threshold
            )
            if any(m.matched_paragraph_ids for m in mappings if m.source_field == "evidence"):
                has_usable = True
                break
        if not has_usable:
            reasons.append("no_answerable_question_with_mapped_paragraph_evidence")

    return (len(reasons) == 0, reasons)


def build_corpus(
    papers: list[PaperRecord],
    qa_records: list[NormalizedQARecord],
    exclusions_in: list[ExclusionRecord],
    config: BenchmarkConfig,
    dataset_revision: str,
    output_dir: Path,
) -> tuple[CorpusManifest, list[PaperRecord], list[NormalizedQARecord], list[EvidenceMapping]]:
    """Filter eligible papers, deterministically sample target count, and persist corpus files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    exclusions = list(exclusions_in)

    # Deduplicate papers explicitly
    unique_papers: dict[str, PaperRecord] = {}
    for paper in papers:
        if paper.paper_id in unique_papers:
            exclusions.append(
                ExclusionRecord(
                    entity_type="paper",
                    entity_id=paper.paper_id,
                    source_split=paper.source_split,
                    reason="duplicate_paper_id",
                    detail="Subsequent duplicate paper record excluded.",
                )
            )
            continue
        unique_papers[paper.paper_id] = paper

    # Group QA records by paper_id (preserving unique question_id check)
    qa_by_paper: dict[str, list[NormalizedQARecord]] = {pid: [] for pid in unique_papers}
    seen_qids: set[str] = set()
    for qa in qa_records:
        if qa.question_id in seen_qids:
            exclusions.append(
                ExclusionRecord(
                    entity_type="question",
                    entity_id=qa.question_id,
                    source_split=qa.source_split,
                    reason="duplicate_question_id",
                    detail=f"Duplicate question ID in paper {qa.paper_id}",
                )
            )
            continue
        if qa.paper_id not in unique_papers:
            exclusions.append(
                ExclusionRecord(
                    entity_type="question",
                    entity_id=qa.question_id,
                    source_split=qa.source_split,
                    reason="orphan_question_unknown_paper",
                    detail=f"Paper {qa.paper_id} not in unique paper set.",
                )
            )
            continue
        seen_qids.add(qa.question_id)
        qa_by_paper[qa.paper_id].append(qa)

    eligible_ids: list[str] = []
    for pid in sorted(unique_papers.keys()):
        paper = unique_papers[pid]
        ok, reasons = evaluate_paper_eligibility(paper, qa_by_paper[pid], config)
        if ok:
            eligible_ids.append(pid)
        else:
            exclusions.append(
                ExclusionRecord(
                    entity_type="paper",
                    entity_id=pid,
                    source_split=paper.source_split,
                    reason=",".join(reasons),
                    detail="Failed corpus eligibility criteria.",
                )
            )

    target = config.corpus.target_paper_count
    if len(eligible_ids) < target:
        raise ValueError(
            f"Only {len(eligible_ids)} eligible papers available, fewer than target {target}."
        )

    rng = random.Random(config.corpus.sampling_seed)
    shuffled = list(eligible_ids)
    rng.shuffle(shuffled)
    selected_ids = sorted(shuffled[:target])
    selected_id_set = set(selected_ids)

    selected_papers = [unique_papers[pid] for pid in selected_ids]
    selected_qa: list[NormalizedQARecord] = []
    all_mappings: list[EvidenceMapping] = []
    mapping_status_counts: Counter[str] = Counter()
    answer_type_counts: Counter[str] = Counter()
    annotation_type_counts: Counter[str] = Counter()
    source_split_counts: Counter[str] = Counter()
    total_paragraphs = 0
    total_sections = 0

    for paper in selected_papers:
        source_split_counts[paper.source_split] += 1
        total_paragraphs += len(paper.paragraphs)
        total_sections += len(paper.sections)
        p_qas = sorted(qa_by_paper[paper.paper_id], key=lambda q: q.question_id)
        for qa in p_qas:
            selected_qa.append(qa)
            ann_types = [a.answer_type for a in qa.annotations]
            for t in ann_types:
                annotation_type_counts[t] += 1
            answer_type_counts[determine_primary_answer_type(ann_types)] += 1
            ev_maps = map_qa_evidence(
                paper, qa, config.evidence_matching.secondary_overlap_threshold
            )
            all_mappings.extend(ev_maps)
            for m in ev_maps:
                mapping_status_counts[f"{m.source_field}:{m.status}"] += 1

    # Record non-selected eligible papers explicitly for complete auditability
    not_selected_count = len(eligible_ids) - len(selected_ids)
    for pid in sorted(set(eligible_ids) - selected_id_set):
        exclusions.append(
            ExclusionRecord(
                entity_type="paper",
                entity_id=pid,
                source_split=unique_papers[pid].source_split,
                reason="not_sampled_deterministic_seed",
                detail=(
                    f"Outside {target}-paper sample drawn with seed={config.corpus.sampling_seed}."
                ),
            )
        )

    # Persist JSONL artifacts deterministically
    papers_path = output_dir / "papers.jsonl"
    qa_path = output_dir / "qa_records.jsonl"
    mappings_path = output_dir / "evidence_mappings.jsonl"
    exclusions_path = output_dir / "exclusions.jsonl"

    _write_jsonl(papers_path, [p.model_dump(mode="json") for p in selected_papers])
    _write_jsonl(qa_path, [q.model_dump(mode="json") for q in selected_qa])
    _write_jsonl(mappings_path, [m.model_dump(mode="json") for m in all_mappings])
    _write_jsonl(exclusions_path, [e.model_dump(mode="json") for e in exclusions])

    stats: dict[str, object] = {
        "selected_paper_count": len(selected_papers),
        "selected_source_split_counts": dict(sorted(source_split_counts.items())),
        "total_sections": total_sections,
        "total_paragraphs": total_paragraphs,
        "avg_paragraphs_per_paper": round(total_paragraphs / len(selected_papers), 2),
        "total_questions": len(selected_qa),
        "avg_questions_per_paper": round(len(selected_qa) / len(selected_papers), 2),
        "total_annotations": sum(annotation_type_counts.values()),
        "question_primary_answer_types": dict(sorted(answer_type_counts.items())),
        "annotation_answer_types": dict(sorted(annotation_type_counts.items())),
        "evidence_mapping_status_counts": dict(sorted(mapping_status_counts.items())),
        "eligible_not_sampled_paper_count": not_selected_count,
    }

    file_hashes = {
        "papers.jsonl": sha256_file(papers_path),
        "qa_records.jsonl": sha256_file(qa_path),
        "evidence_mappings.jsonl": sha256_file(mappings_path),
        "exclusions.jsonl": sha256_file(exclusions_path),
    }

    manifest = CorpusManifest(
        schema_version=config.schema_version,
        dataset_name=config.dataset.name,
        dataset_revision=dataset_revision,
        source_splits=list(config.dataset.source_splits),
        sampling_seed=config.corpus.sampling_seed,
        eligibility_criteria=config.corpus.model_dump(mode="json"),
        selected_paper_count=len(selected_papers),
        selected_paper_ids=selected_ids,
        total_source_papers_seen=len(papers),
        eligible_paper_count=len(eligible_ids),
        excluded_paper_count=len(unique_papers) - len(selected_ids),
        statistics=stats,
        file_hashes=file_hashes,
        created_at=datetime.now(UTC).isoformat(),
    )

    manifest_path = output_dir / "corpus_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest, selected_papers, selected_qa, all_mappings


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    """Write deterministic UTF-8 JSONL rows."""
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(canonical_json(row) + "\n")


def corpus_content_hash(manifest: CorpusManifest) -> str:
    """Stable hash of corpus contents independent of timestamp."""
    payload = {
        "dataset_name": manifest.dataset_name,
        "dataset_revision": manifest.dataset_revision,
        "sampling_seed": manifest.sampling_seed,
        "selected_paper_ids": manifest.selected_paper_ids,
        "file_hashes": manifest.file_hashes,
    }
    return sha256_text(canonical_json(payload))
