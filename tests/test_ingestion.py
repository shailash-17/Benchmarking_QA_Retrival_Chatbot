"""Isolated unit tests for QASPER schema normalization and malformed-record handling."""

from __future__ import annotations

from benchqa.ingestion.qasper import classify_answer_type, normalize_qasper_paper


def _sample_raw_paper() -> dict[str, object]:
    return {
        "id": "2001.00001",
        "title": "Sample Test Paper",
        "abstract": "We study retrieval quality.",
        "full_text": {
            "section_name": ["Introduction", "Results"],
            "paragraphs": [
                ["Paragraph one introduces the problem."],
                ["Paragraph two reports F1 of 80.5.", "   "],
            ],
        },
        "qas": {
            "question": ["What metric?", "Is it better?", "Missing fact?", "Explain why."],
            "question_id": ["q1", "q2", "q3", "q4"],
            "nlp_background": ["two", "two", "two", "two"],
            "topic_background": ["familiar"] * 4,
            "paper_read": ["no"] * 4,
            "search_query": [""] * 4,
            "question_writer": ["w1"] * 4,
            "answers": [
                {
                    "answer": [
                        {
                            "unanswerable": False,
                            "extractive_spans": ["F1"],
                            "yes_no": None,
                            "free_form_answer": "",
                            "evidence": ["Paragraph two reports F1 of 80.5."],
                            "highlighted_evidence": ["F1 of 80.5"],
                        },
                        {
                            "unanswerable": False,
                            "extractive_spans": ["F1 score"],
                            "yes_no": None,
                            "free_form_answer": "",
                            "evidence": ["Paragraph two reports F1 of 80.5."],
                            "highlighted_evidence": ["F1"],
                        },
                    ],
                    "annotation_id": ["a1", "a2"],
                    "worker_id": ["u1", "u2"],
                },
                {
                    "answer": [
                        {
                            "unanswerable": False,
                            "extractive_spans": [],
                            "yes_no": True,
                            "free_form_answer": "",
                            "evidence": ["Paragraph one introduces the problem."],
                            "highlighted_evidence": [],
                        }
                    ],
                    "annotation_id": ["a3"],
                    "worker_id": ["u3"],
                },
                {
                    "answer": [
                        {
                            "unanswerable": True,
                            "extractive_spans": [],
                            "yes_no": None,
                            "free_form_answer": "",
                            "evidence": [],
                            "highlighted_evidence": [],
                        }
                    ],
                    "annotation_id": ["a4"],
                    "worker_id": ["u4"],
                },
                {
                    "answer": [
                        {
                            "unanswerable": False,
                            "extractive_spans": [],
                            "yes_no": None,
                            "free_form_answer": "Because it improves recall.",
                            "evidence": ["Paragraph one introduces the problem."],
                            "highlighted_evidence": [],
                        }
                    ],
                    "annotation_id": ["a5"],
                    "worker_id": ["u5"],
                },
            ],
        },
    }


def test_classify_all_answer_types() -> None:
    assert classify_answer_type({"unanswerable": True}) == "unanswerable"
    assert classify_answer_type({"unanswerable": False, "yes_no": False}) == "yes_no"
    assert (
        classify_answer_type({"unanswerable": False, "yes_no": None, "extractive_spans": ["span"]})
        == "extractive"
    )
    assert (
        classify_answer_type(
            {
                "unanswerable": False,
                "yes_no": None,
                "extractive_spans": [],
                "free_form_answer": "summary",
            }
        )
        == "abstractive"
    )
    assert (
        classify_answer_type(
            {
                "unanswerable": False,
                "yes_no": None,
                "extractive_spans": [],
                "free_form_answer": "",
            }
        )
        == "unknown"
    )


def test_normalize_preserves_structure_ids_and_multiple_annotations() -> None:
    paper, qas, exclusions = normalize_qasper_paper(_sample_raw_paper(), source_split="train")
    assert paper is not None
    assert exclusions == []
    assert paper.paper_id == "2001.00001"
    # Abstract + 2 non-empty body paragraphs (blank paragraph skipped)
    assert [p.paragraph_id for p in paper.paragraphs] == [
        "2001.00001::abs::0",
        "2001.00001::s0::p0",
        "2001.00001::s1::p0",
    ]
    assert len(qas) == 4
    assert len(qas[0].annotations) == 2
    assert qas[0].annotations[0].annotation_id == "a1"
    assert [q.annotations[0].answer_type for q in qas] == [
        "extractive",
        "yes_no",
        "unanswerable",
        "abstractive",
    ]
    assert qas[1].annotations[0].reference_strings == ["yes"]
    assert qas[2].annotations[0].reference_strings == []


def test_malformed_records_emitted_explicitly() -> None:
    paper, qas, excs = normalize_qasper_paper({"id": ""}, source_split="train")
    assert paper is None
    assert qas == []
    assert excs[0].reason == "missing_paper_id"

    bad_ft = _sample_raw_paper()
    bad_ft["full_text"] = {"section_name": ["Only one"], "paragraphs": [[], []]}
    paper2, _, excs2 = normalize_qasper_paper(bad_ft, source_split="train")
    assert paper2 is None
    assert excs2[0].reason == "section_paragraph_length_mismatch"

    bad_qas = _sample_raw_paper()
    bad_qas["qas"]["question_id"] = ["q1"]  # type: ignore[index]
    paper3, qas3, excs3 = normalize_qasper_paper(bad_qas, source_split="train")
    assert paper3 is not None
    assert qas3 == []
    assert excs3[0].reason == "qas_parallel_length_mismatch"
