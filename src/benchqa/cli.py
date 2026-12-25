"""Command-line interface for BenchQA Phase 1 workflows.

Commands:
    inspect-dataset     Inspect cached/remote `allenai/qasper` Parquet splits and schema.
    smoke-test          Run a small real-data ingestion & evidence-mapping smoke test.
    build-corpus        Build the deterministic 180-paper corpus from real QASPER.
    build-benchmark     Create the frozen paper-level 36/144 dev/eval benchmark + SQLite DB.
    validate-benchmark  Verify SHA-256 hashes, split isolation, and anti-leakage schemas.
    stats               Display actual corpus and frozen benchmark statistics from disk.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from benchqa.benchmark.builder import build_frozen_benchmark, validate_frozen_benchmark
from benchqa.config import find_repo_root, load_base_config, load_benchmark_config
from benchqa.corpus.builder import build_corpus, map_qa_evidence
from benchqa.ingestion.qasper import (
    DEFAULT_PARQUET_REVISION,
    ingest_qasper_splits,
    inspect_qasper_dataset,
    save_json,
)
from benchqa.schemas import (
    BenchmarkManifest,
    CorpusManifest,
    NormalizedQARecord,
    PaperRecord,
)


def _load_jsonl_models(path: Path, model_cls: type) -> list:
    items = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                items.append(model_cls.model_validate_json(line))
    return items


def _resolved_revision(cfg_rev: str | None) -> str:
    return cfg_rev or DEFAULT_PARQUET_REVISION


def cmd_inspect_dataset(args: argparse.Namespace) -> int:
    root = find_repo_root()
    base_cfg = load_base_config(repo_root=root)
    bmk_cfg = load_benchmark_config(repo_root=root)
    paths = base_cfg.paths.resolve(root)
    raw_dir = paths["raw_data_dir"] / "qasper"
    rev = _resolved_revision(args.revision or bmk_cfg.dataset.revision)

    summary = inspect_qasper_dataset(
        raw_dir=raw_dir,
        repo_id=bmk_cfg.dataset.name,
        revision=rev,
        splits=("train", "validation", "test"),
    )
    if args.output:
        save_json(Path(args.output), summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def cmd_smoke_test(args: argparse.Namespace) -> int:
    root = find_repo_root()
    base_cfg = load_base_config(repo_root=root)
    bmk_cfg = load_benchmark_config(repo_root=root)
    paths = base_cfg.paths.resolve(root)
    raw_dir = paths["raw_data_dir"] / "qasper"
    rev = _resolved_revision(bmk_cfg.dataset.revision)

    t0 = time.perf_counter()
    papers, qas, exclusions, source_counts = ingest_qasper_splits(
        raw_dir=raw_dir,
        repo_id=bmk_cfg.dataset.name,
        revision=rev,
        splits=bmk_cfg.dataset.source_splits,
        limit_per_split=args.limit_per_split,
    )
    paper_map = {p.paper_id: p for p in papers}
    status_counts: Counter[str] = Counter()
    ans_type_counts: Counter[str] = Counter()
    for qa in qas:
        for ann in qa.annotations:
            ans_type_counts[ann.answer_type] += 1
        for m in map_qa_evidence(
            paper_map[qa.paper_id], qa, bmk_cfg.evidence_matching.secondary_overlap_threshold
        ):
            status_counts[f"{m.source_field}:{m.status}"] += 1

    elapsed = round(time.perf_counter() - t0, 2)
    report = {
        "dataset": bmk_cfg.dataset.name,
        "revision": rev,
        "limit_per_split": args.limit_per_split,
        "source_split_full_counts": source_counts,
        "ingested_papers": len(papers),
        "ingested_questions": len(qas),
        "exclusions_count": len(exclusions),
        "annotation_answer_types": dict(sorted(ans_type_counts.items())),
        "evidence_mapping_status": dict(sorted(status_counts.items())),
        "elapsed_seconds": elapsed,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def cmd_build_corpus(_args: argparse.Namespace) -> int:
    root = find_repo_root()
    base_cfg = load_base_config(repo_root=root)
    bmk_cfg = load_benchmark_config(repo_root=root)
    paths = base_cfg.paths.resolve(root)
    raw_dir = paths["raw_data_dir"] / "qasper"
    processed_dir = paths["processed_data_dir"]
    rev = _resolved_revision(bmk_cfg.dataset.revision)

    t0 = time.perf_counter()
    papers, qas, exclusions, source_counts = ingest_qasper_splits(
        raw_dir=raw_dir,
        repo_id=bmk_cfg.dataset.name,
        revision=rev,
        splits=bmk_cfg.dataset.source_splits,
    )
    manifest, _sel_papers, _sel_qas, _mappings = build_corpus(
        papers=papers,
        qa_records=qas,
        exclusions_in=exclusions,
        config=bmk_cfg,
        dataset_revision=rev,
        output_dir=processed_dir,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    print(
        json.dumps(
            {
                "status": "ok",
                "output_dir": str(processed_dir),
                "source_split_counts": source_counts,
                "eligible_paper_count": manifest.eligible_paper_count,
                "selected_paper_count": manifest.selected_paper_count,
                "excluded_paper_count": manifest.excluded_paper_count,
                "statistics": manifest.statistics,
                "elapsed_seconds": elapsed,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def cmd_build_benchmark(_args: argparse.Namespace) -> int:
    root = find_repo_root()
    base_cfg = load_base_config(repo_root=root)
    bmk_cfg = load_benchmark_config(repo_root=root)
    paths = base_cfg.paths.resolve(root)
    processed_dir = paths["processed_data_dir"]
    benchmark_dir = paths["benchmark_dir"]
    db_path = paths["db_path"]

    corpus_manifest_path = processed_dir / "corpus_manifest.json"
    if not corpus_manifest_path.is_file():
        raise FileNotFoundError(
            f"Corpus manifest not found at {corpus_manifest_path}. Run `build-corpus` first."
        )

    corpus_manifest = CorpusManifest.model_validate_json(
        corpus_manifest_path.read_text(encoding="utf-8")
    )
    papers = _load_jsonl_models(processed_dir / "papers.jsonl", PaperRecord)
    qa_records = _load_jsonl_models(processed_dir / "qa_records.jsonl", NormalizedQARecord)

    t0 = time.perf_counter()
    manifest, manifest_hash = build_frozen_benchmark(
        papers=papers,
        qa_records=qa_records,
        corpus_manifest=corpus_manifest,
        config=bmk_cfg,
        benchmark_dir=benchmark_dir,
        db_path=db_path,
    )
    elapsed = round(time.perf_counter() - t0, 2)
    print(
        json.dumps(
            {
                "status": "ok",
                "benchmark_dir": str(benchmark_dir / bmk_cfg.benchmark_id),
                "db_path": str(db_path),
                "manifest_content_sha256": manifest_hash,
                "dev_paper_count": manifest.dev_paper_count,
                "eval_paper_count": manifest.eval_paper_count,
                "dev_question_count": manifest.dev_question_count,
                "eval_question_count": manifest.eval_question_count,
                "elapsed_seconds": elapsed,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def cmd_validate_benchmark(_args: argparse.Namespace) -> int:
    root = find_repo_root()
    base_cfg = load_base_config(repo_root=root)
    bmk_cfg = load_benchmark_config(repo_root=root)
    paths = base_cfg.paths.resolve(root)
    bmk_dir = paths["benchmark_dir"] / bmk_cfg.benchmark_id
    report = validate_frozen_benchmark(bmk_dir)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["valid"] else 1


def cmd_stats(_args: argparse.Namespace) -> int:
    root = find_repo_root()
    base_cfg = load_base_config(repo_root=root)
    bmk_cfg = load_benchmark_config(repo_root=root)
    paths = base_cfg.paths.resolve(root)

    out: dict[str, object] = {}
    corpus_manifest_path = paths["processed_data_dir"] / "corpus_manifest.json"
    if corpus_manifest_path.is_file():
        cm = CorpusManifest.model_validate_json(corpus_manifest_path.read_text(encoding="utf-8"))
        out["corpus"] = {
            "dataset_name": cm.dataset_name,
            "dataset_revision": cm.dataset_revision,
            "source_splits": cm.source_splits,
            "sampling_seed": cm.sampling_seed,
            "total_source_papers_seen": cm.total_source_papers_seen,
            "eligible_paper_count": cm.eligible_paper_count,
            "selected_paper_count": cm.selected_paper_count,
            "excluded_paper_count": cm.excluded_paper_count,
            "statistics": cm.statistics,
        }

    bmk_manifest_path = (
        paths["benchmark_dir"] / bmk_cfg.benchmark_id / bmk_cfg.splits.manifest_filename
    )
    if bmk_manifest_path.is_file():
        bm = BenchmarkManifest.model_validate_json(bmk_manifest_path.read_text(encoding="utf-8"))
        out["benchmark"] = {
            "benchmark_id": bm.benchmark_id,
            "benchmark_version": bm.benchmark_version,
            "schema_version": bm.schema_version,
            "retrieval_scope": bm.retrieval_scope,
            "dev_paper_count": bm.dev_paper_count,
            "eval_paper_count": bm.eval_paper_count,
            "dev_question_count": bm.dev_question_count,
            "eval_question_count": bm.eval_question_count,
            "split_statistics": bm.split_statistics,
            "file_hashes": bm.file_hashes,
        }

    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="benchqa", description="BenchQA Phase 1 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect-dataset", help="Inspect QASPER Parquet splits and schema")
    p_inspect.add_argument("--revision", default=None, help="Override Hub Parquet revision SHA")
    p_inspect.add_argument("--output", default=None, help="Optional JSON output path")
    p_inspect.set_defaults(func=cmd_inspect_dataset)

    p_smoke = sub.add_parser("smoke-test", help="Run small real-data ingestion smoke test")
    p_smoke.add_argument("--limit-per-split", type=int, default=5)
    p_smoke.set_defaults(func=cmd_smoke_test)

    p_corpus = sub.add_parser("build-corpus", help="Build deterministic 180-paper corpus")
    p_corpus.set_defaults(func=cmd_build_corpus)

    p_bmk = sub.add_parser("build-benchmark", help="Build frozen paper-level benchmark + SQLite DB")
    p_bmk.set_defaults(func=cmd_build_benchmark)

    p_val = sub.add_parser("validate-benchmark", help="Validate frozen benchmark integrity")
    p_val.set_defaults(func=cmd_validate_benchmark)

    p_stats = sub.add_parser("stats", help="Display corpus and benchmark statistics")
    p_stats.set_defaults(func=cmd_stats)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
