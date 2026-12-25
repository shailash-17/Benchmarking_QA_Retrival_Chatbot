"""Isolated unit tests for corpus construction, evidence mapping, splits, and anti-leakage."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from benchqa.benchmark.builder import (
    benchmark_content_hash,
    build_frozen_benchmark,
    stratified_paper_split,
    validate_frozen_benchmark,
)
from benchqa.config import BenchmarkConfig, CorpusSettings, SplitSettings
from benchqa.corpus.builder import build_corpus, map_single_evidence
from benchqa.schemas import (
    AnswerAnnotation,
    JudgeInput,
    NormalizedQARecord,
    PaperRecord,
    ParagraphRecord,
    QuestionInput,
    SectionRecord,
)


def _make_paper(paper_id: str, split: str = "train", body_text: str | None = None) -> PaperRecord:
    text = body_text or f"We evaluate our method on benchmark dataset for paper {paper_id}."
    p_abs = ParagraphRecord(
        paragraph_id=f"{paper_id}::abs::0",
        paper_id=paper_id,
        section_index=-1,
        section_name="Abstract",
        paragraph_index=0,
        text=f"Abstract of {paper_id}.",
        is_abstract=True,
    )
    p_body = ParagraphRecord(
        paragraph_id=f"{paper_id}::s0::p0",
        paper_id=paper_id,
        section_index=0,
        section_name="Experiments",
        paragraph_index=0,
        text=text,
        is_abstract=False,
    )
    return PaperRecord(
        paper_id=paper_id,
        source_split=split,
        title=f"Title {paper_id}",
        abstract=p_abs.text,
        sections=[
            SectionRecord(
                section_index=0, section_name="Experiments", paragraph_ids=[p_body.paragraph_id]
            )
        ],
        paragraphs=[p_abs, p_body],
        raw_record_sha256="0" * 64,
    )


def _make_qa(
    paper_id: str, qid: str, ans_type: str = "extractive", ev: str | None = None
) -> NormalizedQARecord:
    ev_text = (
        ev
        if ev is not None
        else f"We evaluate our method on benchmark dataset for paper {paper_id}."
    )
    if ans_type == "unanswerable":
        ann = AnswerAnnotation(annotation_index=0, answer_type="unanswerable", unanswerable=True)
    elif ans_type == "yes_no":
        ann = AnswerAnnotation(
            annotation_index=0, answer_type="yes_no", yes_no=True, evidence=[ev_text]
        )
    elif ans_type == "abstractive":
        ann = AnswerAnnotation(
            annotation_index=0,
            answer_type="abstractive",
            free_form_answer="A free-form answer",
            evidence=[ev_text],
        )
    else:
        ann = AnswerAnnotation(
            annotation_index=0,
            answer_type="extractive",
            extractive_spans=["our method"],
            evidence=[ev_text],
        )
    return NormalizedQARecord(
        question_id=qid,
        paper_id=paper_id,
        source_split="train",
        question_text=f"Question {qid}?",
        annotations=[ann],
    )


class TestAntiLeakageSchemas:
    def test_question_input_forbids_gold_fields(self) -> None:
        with pytest.raises(ValidationError):
            QuestionInput(
                question_id="q1",
                paper_id="p1",
                split="eval",
                question_text="What?",
                gold_paragraph_ids=["p1::s0::p0"],  # type: ignore[call-arg]
            )

    def test_question_input_forbids_reference_answers(self) -> None:
        with pytest.raises(ValidationError):
            QuestionInput(
                question_id="q1",
                paper_id="p1",
                split="eval",
                question_text="What?",
                reference_answers=["secret"],  # type: ignore[call-arg]
            )

    def test_judge_input_forbids_gold_fields(self) -> None:
        with pytest.raises(ValidationError):
            JudgeInput(
                question_id="q1",
                question_text="What?",
                retrieved_context="ctx",
                generated_answer="ans",
                reference_answer="gold",  # type: ignore[call-arg]
            )


class TestEvidenceMapping:
    def test_exact_match(self) -> None:
        paper = _make_paper("p1")
        m = map_single_evidence(paper, 0, "evidence", paper.paragraphs[1].text)
        assert m.status == "matched_exact"
        assert m.matched_paragraph_ids == ["p1::s0::p0"]

    def test_normalized_match(self) -> None:
        paper = _make_paper("p1")
        m = map_single_evidence(
            paper, 0, "evidence", "  WE EVALUATE, our method on benchmark dataset for paper p1! "
        )
        assert m.status == "matched_normalized"
        assert m.matched_paragraph_ids == ["p1::s0::p0"]

    def test_float_marker_recognized(self) -> None:
        paper = _make_paper("p1")
        m = map_single_evidence(paper, 0, "evidence", "FLOAT SELECTED: Table 1: Main results")
        assert m.status == "matched_non_paragraph_marker"
        assert m.matched_paragraph_ids == []

    def test_unmatched_reported(self) -> None:
        paper = _make_paper("p1")
        m = map_single_evidence(paper, 0, "evidence", "Completely unrelated sentence not in paper.")
        assert m.status == "unmatched"
        assert m.matched_paragraph_ids == []

    def test_ambiguous_detected(self) -> None:
        dup_text = "Exact duplicate sentence appearing twice in this paper."
        paper = PaperRecord(
            paper_id="p_dup",
            source_split="train",
            title="Dup",
            abstract="Abs",
            sections=[SectionRecord(section_index=0, section_name="S", paragraph_ids=["a", "b"])],
            paragraphs=[
                ParagraphRecord(
                    paragraph_id="a",
                    paper_id="p_dup",
                    section_index=0,
                    section_name="S",
                    paragraph_index=0,
                    text=dup_text,
                ),
                ParagraphRecord(
                    paragraph_id="b",
                    paper_id="p_dup",
                    section_index=0,
                    section_name="S",
                    paragraph_index=1,
                    text=dup_text,
                ),
            ],
            raw_record_sha256="0" * 64,
        )
        m = map_single_evidence(paper, 0, "evidence", dup_text)
        assert m.status == "ambiguous"
        assert m.matched_paragraph_ids == ["a", "b"]


class TestCorpusAndFrozenBenchmark:
    def _small_config(self) -> BenchmarkConfig:
        return BenchmarkConfig(
            benchmark_id="test_bmk_v1",
            corpus=CorpusSettings(
                target_paper_count=5, min_papers=1, max_papers=10, sampling_seed=42
            ),
            splits=SplitSettings(
                dev_paper_count=2, eval_paper_count=3, dev_fraction=0.4, eval_fraction=0.6
            ),
        )

    def test_deterministic_selection_and_duplicate_detection(self, tmp_path: Path) -> None:
        papers = [_make_paper(f"p{i}") for i in range(8)]
        papers.append(_make_paper("p0"))  # duplicate paper_id
        qas = [
            _make_qa(f"p{i}", f"q{i}", ans_type="extractive" if i % 2 == 0 else "abstractive")
            for i in range(8)
        ]
        cfg = self._small_config()

        m1, _, _, _ = build_corpus(papers, qas, [], cfg, "rev_abc", tmp_path / "run1")
        m2, _, _, _ = build_corpus(
            list(reversed(papers)), qas, [], cfg, "rev_abc", tmp_path / "run2"
        )

        assert m1.selected_paper_ids == m2.selected_paper_ids
        assert len(m1.selected_paper_ids) == 5
        assert m1.file_hashes == m2.file_hashes

        exclusions = [
            json.loads(line)
            for line in (tmp_path / "run1" / "exclusions.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        assert any(e["reason"] == "duplicate_paper_id" for e in exclusions)

    def test_split_isolation_reproducibility_and_overwrite_guard(self, tmp_path: Path) -> None:
        papers = [_make_paper(f"p{i}") for i in range(5)]
        qas = [_make_qa(f"p{i}", f"q{i}_a", ans_type="extractive") for i in range(5)] + [
            _make_qa(f"p{i}", f"q{i}_u", ans_type="unanswerable") for i in range(5)
        ]
        cfg = self._small_config()

        cm, sel_papers, sel_qas, _ = build_corpus(
            papers, qas, [], cfg, "rev_test", tmp_path / "corpus"
        )
        db_path = tmp_path / "test.db"

        bm1, hash1 = build_frozen_benchmark(
            sel_papers, sel_qas, cm, cfg, tmp_path / "bmk1", db_path=db_path
        )
        bm2, hash2 = build_frozen_benchmark(sel_papers, sel_qas, cm, cfg, tmp_path / "bmk2")

        assert hash1 == hash2
        assert benchmark_content_hash(bm1) == benchmark_content_hash(bm2)
        assert set(bm1.dev_paper_ids).isdisjoint(set(bm1.eval_paper_ids))
        assert set(bm1.dev_question_ids).isdisjoint(set(bm1.eval_question_ids))
        assert bm1.dev_paper_count == 2
        assert bm1.eval_paper_count == 3

        # Validate integrity & strict Zone 1 anti-leakage
        report = validate_frozen_benchmark(tmp_path / "bmk1" / cfg.benchmark_id)
        assert report["valid"] is True
        assert report["errors"] == []

        # Overwrite protection
        with pytest.raises(FileExistsError):
            build_frozen_benchmark(sel_papers, sel_qas, cm, cfg, tmp_path / "bmk1")

        # Tamper detection
        eval_q = tmp_path / "bmk1" / cfg.benchmark_id / "eval_questions.jsonl"
        eval_q.write_text(eval_q.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        # Even whitespace change breaks SHA-256
        eval_q.write_text(eval_q.read_text(encoding="utf-8") + " ", encoding="utf-8")
        bad = validate_frozen_benchmark(tmp_path / "bmk1" / cfg.benchmark_id)
        assert bad["valid"] is False
        assert any("SHA-256 mismatch" in e for e in bad["errors"])

    def test_stratified_split_keeps_paper_questions_together(self) -> None:
        papers = [_make_paper(f"p{i}") for i in range(10)]
        qa_by_paper = {p.paper_id: [_make_qa(p.paper_id, f"{p.paper_id}_q1")] for p in papers}
        dev_ids, eval_ids = stratified_paper_split(
            papers, qa_by_paper, dev_count=2, eval_count=8, seed=42
        )
        assert len(dev_ids) == 2
        assert len(eval_ids) == 8
        assert set(dev_ids).isdisjoint(set(eval_ids))
