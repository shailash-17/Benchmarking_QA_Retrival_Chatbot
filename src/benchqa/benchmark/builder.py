"""Frozen paper-level benchmark builder and integrity validator."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

from benchqa.config import BenchmarkConfig, canonical_json, sha256_file, sha256_text
from benchqa.corpus.builder import (
    _write_jsonl,
    corpus_content_hash,
    determine_primary_answer_type,
    map_qa_evidence,
)
from benchqa.db import persist_benchmark
from benchqa.schemas import (
    BenchmarkManifest,
    CorpusManifest,
    GoldReference,
    NormalizedQARecord,
    PaperRecord,
    QuestionInput,
    SplitName,
)


def _paper_stratum(qa_records: list[NormalizedQARecord]) -> tuple[bool, bool, bool, bool]:
    """Stratification key capturing which answer types appear in a paper."""
    present = {ann.answer_type for qa in qa_records for ann in qa.annotations}
    return (
        "extractive" in present,
        "abstractive" in present,
        "yes_no" in present,
        "unanswerable" in present,
    )


def stratified_paper_split(
    papers: list[PaperRecord],
    qa_by_paper: dict[str, list[NormalizedQARecord]],
    dev_count: int,
    eval_count: int,
    seed: int,
) -> tuple[list[str], list[str]]:
    """Deterministically split papers into exact `(dev_ids, eval_ids)` with zero overlap."""
    total = len(papers)
    if dev_count + eval_count != total:
        raise ValueError(
            f"Split counts dev={dev_count} + eval={eval_count} != total papers={total}."
        )

    strata: dict[tuple[bool, bool, bool, bool], list[str]] = defaultdict(list)
    for paper in sorted(papers, key=lambda p: p.paper_id):
        strata[_paper_stratum(qa_by_paper[paper.paper_id])].append(paper.paper_id)

    rng = random.Random(seed)
    target_ratio = dev_count / total
    exact_quotas: list[tuple[tuple[bool, bool, bool, bool], int, float]] = []
    allocated: dict[tuple[bool, bool, bool, bool], int] = {}

    for key in sorted(strata.keys()):
        group = strata[key]
        rng.shuffle(group)
        raw_quota = len(group) * target_ratio
        base = int(raw_quota)
        allocated[key] = base
        exact_quotas.append((key, len(group), raw_quota - base))

    remainder = dev_count - sum(allocated.values())
    # Largest-remainder allocation with deterministic key tie-break
    for key, size, _frac in sorted(exact_quotas, key=lambda x: (-x[2], x[0])):
        if remainder <= 0:
            break
        if allocated[key] < size:
            allocated[key] += 1
            remainder -= 1

    dev_ids: list[str] = []
    eval_ids: list[str] = []
    for key in sorted(strata.keys()):
        group = strata[key]
        n_dev = allocated[key]
        dev_ids.extend(group[:n_dev])
        eval_ids.extend(group[n_dev:])

    dev_ids.sort()
    eval_ids.sort()
    assert len(dev_ids) == dev_count
    assert len(eval_ids) == eval_count
    assert set(dev_ids).isdisjoint(set(eval_ids))
    return dev_ids, eval_ids


def build_frozen_benchmark(
    papers: list[PaperRecord],
    qa_records: list[NormalizedQARecord],
    corpus_manifest: CorpusManifest,
    config: BenchmarkConfig,
    benchmark_dir: Path,
    db_path: Path | None = None,
) -> tuple[BenchmarkManifest, str]:
    """Construct an immutable frozen benchmark with strict Zone 1 / Zone 2 separation."""
    out_dir = benchmark_dir / config.benchmark_id
    manifest_path = out_dir / config.splits.manifest_filename

    if manifest_path.exists() and not config.splits.allow_overwrite_frozen:
        raise FileExistsError(
            f"Frozen benchmark already exists at {manifest_path}. "
            "Refusing to overwrite. Bump `benchmark_id` / `benchmark_version` for a new version."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    paper_map = {p.paper_id: p for p in papers}
    qa_by_paper: dict[str, list[NormalizedQARecord]] = defaultdict(list)
    for qa in sorted(qa_records, key=lambda q: (q.paper_id, q.question_id)):
        qa_by_paper[qa.paper_id].append(qa)

    dev_paper_ids, eval_paper_ids = stratified_paper_split(
        papers=papers,
        qa_by_paper=qa_by_paper,
        dev_count=config.splits.dev_paper_count,
        eval_count=config.splits.eval_paper_count,
        seed=config.corpus.sampling_seed,
    )

    paper_splits: dict[str, SplitName] = {pid: "dev" for pid in dev_paper_ids}
    paper_splits.update({pid: "eval" for pid in eval_paper_ids})

    dev_q_inputs: list[QuestionInput] = []
    eval_q_inputs: list[QuestionInput] = []
    dev_gold_refs: list[GoldReference] = []
    eval_gold_refs: list[GoldReference] = []

    split_stats: dict[str, dict[str, object]] = {
        "dev": {"paper_count": len(dev_paper_ids)},
        "eval": {"paper_count": len(eval_paper_ids)},
    }
    counters: dict[str, dict[str, Counter[str]]] = {
        "dev": {
            "primary_answer_types": Counter(),
            "evidence_mapping": Counter(),
            "flags": Counter(),
        },
        "eval": {
            "primary_answer_types": Counter(),
            "evidence_mapping": Counter(),
            "flags": Counter(),
        },
    }

    for pid in sorted(paper_map.keys()):
        split = paper_splits[pid]
        paper = paper_map[pid]
        for qa in qa_by_paper[pid]:
            q_input = QuestionInput(
                question_id=qa.question_id,
                paper_id=pid,
                split=split,
                question_text=qa.question_text,
            )

            mappings = map_qa_evidence(
                paper, qa, config.evidence_matching.secondary_overlap_threshold
            )
            gold_evidence_texts = sorted(
                {ev.strip() for ann in qa.annotations for ev in ann.evidence if ev and ev.strip()}
            )
            gold_para_ids = sorted(
                {
                    para_id
                    for m in mappings
                    if m.source_field == "evidence"
                    for para_id in m.matched_paragraph_ids
                }
            )
            answer_types = [ann.answer_type for ann in qa.annotations]
            primary_type = determine_primary_answer_type(answer_types)
            is_unanswerable = all(
                ann.unanswerable or ann.answer_type == "unanswerable" for ann in qa.annotations
            )
            has_ev_text = len(gold_evidence_texts) > 0
            has_mapped_paras = len(gold_para_ids) > 0
            primary_eligible = (not is_unanswerable) and has_mapped_paras

            gold_ref = GoldReference(
                question_id=qa.question_id,
                paper_id=pid,
                split=split,
                annotations=qa.annotations,
                evidence_mappings=mappings,
                gold_paragraph_ids=gold_para_ids,
                gold_evidence_texts=gold_evidence_texts,
                answer_types=answer_types,
                primary_answer_type=primary_type,
                is_unanswerable=is_unanswerable,
                has_non_empty_gold_evidence=has_ev_text,
                has_matched_gold_paragraphs=has_mapped_paras,
                is_primary_eval_eligible=primary_eligible,
            )

            counters[split]["primary_answer_types"][primary_type] += 1
            if is_unanswerable:
                counters[split]["flags"]["unanswerable"] += 1
            if has_ev_text:
                counters[split]["flags"]["has_non_empty_gold_evidence"] += 1
            if has_mapped_paras:
                counters[split]["flags"]["has_matched_gold_paragraphs"] += 1
            if primary_eligible:
                counters[split]["flags"]["primary_eval_eligible"] += 1
            for m in mappings:
                counters[split]["evidence_mapping"][f"{m.source_field}:{m.status}"] += 1

            if split == "dev":
                dev_q_inputs.append(q_input)
                dev_gold_refs.append(gold_ref)
            else:
                eval_q_inputs.append(q_input)
                eval_gold_refs.append(gold_ref)

    # Hard split-isolation assertions
    dev_qids = [q.question_id for q in dev_q_inputs]
    eval_qids = [q.question_id for q in eval_q_inputs]
    assert set(dev_qids).isdisjoint(set(eval_qids)), "Question ID leakage across splits!"
    assert {q.paper_id for q in dev_q_inputs}.isdisjoint({q.paper_id for q in eval_q_inputs}), (
        "Paper ID leakage across splits!"
    )

    for split in ("dev", "eval"):
        split_stats[split]["question_count"] = len(dev_qids if split == "dev" else eval_qids)
        split_stats[split]["primary_answer_types"] = dict(
            sorted(counters[split]["primary_answer_types"].items())
        )
        split_stats[split]["flags"] = dict(sorted(counters[split]["flags"].items()))
        split_stats[split]["evidence_mapping"] = dict(
            sorted(counters[split]["evidence_mapping"].items())
        )

    # Persist Zone 1 & Zone 2 files separately
    papers_path = out_dir / "papers.jsonl"
    dev_q_path = out_dir / "dev_questions.jsonl"
    eval_q_path = out_dir / "eval_questions.jsonl"
    dev_gold_path = out_dir / "dev_gold_references.jsonl"
    eval_gold_path = out_dir / "eval_gold_references.jsonl"

    ordered_papers = [paper_map[pid] for pid in sorted(paper_map.keys())]
    _write_jsonl(
        papers_path,
        [{**p.model_dump(mode="json"), "split": paper_splits[p.paper_id]} for p in ordered_papers],
    )
    _write_jsonl(dev_q_path, [q.model_dump(mode="json") for q in dev_q_inputs])
    _write_jsonl(eval_q_path, [q.model_dump(mode="json") for q in eval_q_inputs])
    _write_jsonl(dev_gold_path, [g.model_dump(mode="json") for g in dev_gold_refs])
    _write_jsonl(eval_gold_path, [g.model_dump(mode="json") for g in eval_gold_refs])

    file_hashes = {
        "papers.jsonl": sha256_file(papers_path),
        "dev_questions.jsonl": sha256_file(dev_q_path),
        "eval_questions.jsonl": sha256_file(eval_q_path),
        "dev_gold_references.jsonl": sha256_file(dev_gold_path),
        "eval_gold_references.jsonl": sha256_file(eval_gold_path),
    }

    manifest = BenchmarkManifest(
        benchmark_id=config.benchmark_id,
        benchmark_version=config.benchmark_version,
        schema_version=config.schema_version,
        dataset_name=config.dataset.name,
        dataset_revision=corpus_manifest.dataset_revision,
        source_splits=list(config.dataset.source_splits),
        sampling_seed=config.corpus.sampling_seed,
        retrieval_scope=config.retrieval_scope.default,
        corpus_manifest_sha256=corpus_content_hash(corpus_manifest),
        dev_paper_count=len(dev_paper_ids),
        eval_paper_count=len(eval_paper_ids),
        dev_question_count=len(dev_qids),
        eval_question_count=len(eval_qids),
        dev_paper_ids=dev_paper_ids,
        eval_paper_ids=eval_paper_ids,
        dev_question_ids=dev_qids,
        eval_question_ids=eval_qids,
        split_statistics=split_stats,
        file_hashes=file_hashes,
        frozen=config.splits.freeze_manifest,
        created_at=datetime.now(UTC).isoformat(),
    )

    manifest_path.write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    manifest_hash = benchmark_content_hash(manifest)

    if db_path is not None:
        persist_benchmark(
            db_path=db_path,
            manifest=manifest,
            manifest_sha256=manifest_hash,
            papers=ordered_papers,
            paper_splits=paper_splits,
            question_inputs=dev_q_inputs + eval_q_inputs,
            gold_references=dev_gold_refs + eval_gold_refs,
        )

    return manifest, manifest_hash


def benchmark_content_hash(manifest: BenchmarkManifest) -> str:
    """Stable content hash of the benchmark independent of `created_at` timestamp."""
    payload = {
        "benchmark_id": manifest.benchmark_id,
        "benchmark_version": manifest.benchmark_version,
        "schema_version": manifest.schema_version,
        "dataset_name": manifest.dataset_name,
        "dataset_revision": manifest.dataset_revision,
        "source_splits": manifest.source_splits,
        "sampling_seed": manifest.sampling_seed,
        "retrieval_scope": manifest.retrieval_scope,
        "corpus_manifest_sha256": manifest.corpus_manifest_sha256,
        "dev_paper_ids": manifest.dev_paper_ids,
        "eval_paper_ids": manifest.eval_paper_ids,
        "dev_question_ids": manifest.dev_question_ids,
        "eval_question_ids": manifest.eval_question_ids,
        "file_hashes": manifest.file_hashes,
    }
    return sha256_text(canonical_json(payload))


def validate_frozen_benchmark(benchmark_dir: Path) -> dict[str, object]:
    """Verify integrity hashes, split isolation, and strict Zone 1 anti-leakage schemas."""
    manifest_path = benchmark_dir / "benchmark_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    manifest = BenchmarkManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))

    errors: list[str] = []
    # 1. File hashes
    for filename, expected_hash in manifest.file_hashes.items():
        fpath = benchmark_dir / filename
        if not fpath.is_file():
            errors.append(f"Missing benchmark file: {filename}")
            continue
        actual_hash = sha256_file(fpath)
        if actual_hash != expected_hash:
            errors.append(
                f"SHA-256 mismatch for {filename}: expected {expected_hash}, got {actual_hash}"
            )

    # 2. Paper overlap
    dev_papers = set(manifest.dev_paper_ids)
    eval_papers = set(manifest.eval_paper_ids)
    if dev_papers & eval_papers:
        errors.append(f"Paper overlap between dev and eval: {sorted(dev_papers & eval_papers)}")

    # 3. Zone 1 schema validation (strict extra='forbid' blocks any leaked gold keys!)
    split_qids: dict[str, list[str]] = {}
    for split, q_file, g_file, allowed_papers in (
        ("dev", "dev_questions.jsonl", "dev_gold_references.jsonl", dev_papers),
        ("eval", "eval_questions.jsonl", "eval_gold_references.jsonl", eval_papers),
    ):
        q_rows = _read_jsonl(benchmark_dir / q_file)
        g_rows = _read_jsonl(benchmark_dir / g_file)
        q_ids: list[str] = []
        for row in q_rows:
            q_obj = QuestionInput.model_validate(row)
            if q_obj.split != split:
                errors.append(
                    f"Question {q_obj.question_id} has wrong split {q_obj.split} in {q_file}"
                )
            if q_obj.paper_id not in allowed_papers:
                errors.append(
                    f"Question {q_obj.question_id} paper {q_obj.paper_id} not in {split} papers"
                )
            q_ids.append(q_obj.question_id)

        g_ids = [GoldReference.model_validate(row).question_id for row in g_rows]
        if set(q_ids) != set(g_ids):
            errors.append(f"Question/gold ID mismatch in {split} split.")
        split_qids[split] = q_ids

    if set(split_qids["dev"]) & set(split_qids["eval"]):
        errors.append("Question ID overlap detected between dev and eval splits.")

    if len(split_qids["dev"]) != manifest.dev_question_count:
        errors.append("dev_question_count mismatch with actual JSONL lines.")
    if len(split_qids["eval"]) != manifest.eval_question_count:
        errors.append("eval_question_count mismatch with actual JSONL lines.")

    return {
        "valid": len(errors) == 0,
        "benchmark_id": manifest.benchmark_id,
        "benchmark_version": manifest.benchmark_version,
        "manifest_content_sha256": benchmark_content_hash(manifest),
        "dev_papers": len(dev_papers),
        "eval_papers": len(eval_papers),
        "dev_questions": len(split_qids["dev"]),
        "eval_questions": len(split_qids["eval"]),
        "errors": errors,
    }


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    """Read UTF-8 JSONL records from disk."""
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
