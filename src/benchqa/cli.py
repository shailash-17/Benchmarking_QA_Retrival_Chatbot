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


def _load_split_papers(
    benchmark_dir: Path,
    split: str = "dev",
    limit: int | None = None,
    paper_ids: list[str] | None = None,
) -> list[PaperRecord]:
    papers_path = benchmark_dir / "papers.jsonl"
    if not papers_path.is_file():
        raise FileNotFoundError(f"Benchmark papers not found: {papers_path}")
    wanted = set(paper_ids) if paper_ids else None
    selected: list[PaperRecord] = []
    with papers_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            row_split = raw.pop("split", None)
            if split != "all" and row_split != split:
                continue
            if wanted is not None and raw.get("paper_id") not in wanted:
                continue
            selected.append(PaperRecord.model_validate(raw))
    selected.sort(key=lambda p: p.paper_id)
    if limit is not None:
        selected = selected[:limit]
    return selected


def _build_chunking_config_from_args(
    args: argparse.Namespace,
    strategy: str,
    yaml_cfg: dict,
):
    from benchqa.chunking.schemas import ChunkingConfig

    budgets = yaml_cfg.get("budgets", {})
    tok = yaml_cfg.get("tokenizer", {})
    sec = yaml_cfg.get("section_aware", {})
    sem = yaml_cfg.get("semantic", {})
    rt = yaml_cfg.get("runtime", {})

    return ChunkingConfig(
        strategy=strategy,  # type: ignore[arg-type]
        chunking_version=yaml_cfg.get("chunking_version", "1.0.0"),
        target_tokens=args.target_tokens
        if args.target_tokens is not None
        else budgets.get("target_tokens", 256),
        overlap_tokens=args.overlap_tokens
        if args.overlap_tokens is not None
        else budgets.get("overlap_tokens", 32),
        max_tokens=args.max_tokens
        if args.max_tokens is not None
        else budgets.get("max_tokens", 384),
        min_tokens=args.min_tokens
        if args.min_tokens is not None
        else budgets.get("min_tokens", 32),
        tokenizer_model=tok.get("model", "sentence-transformers/all-MiniLM-L6-v2"),
        tokenizer_revision=tok.get("revision", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
        merge_short_sections=bool(sec.get("merge_short_sections", False)),
        section_overlap_paragraphs=int(sec.get("section_overlap_paragraphs", 0)),
        semantic_model=sem.get("model", "sentence-transformers/all-MiniLM-L6-v2"),
        semantic_model_revision=sem.get("revision", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
        semantic_threshold_mode=args.threshold_mode or sem.get("threshold_mode", "percentile"),
        semantic_similarity_threshold=(
            args.similarity_threshold
            if args.similarity_threshold is not None
            else sem.get("similarity_threshold", 0.55)
        ),
        semantic_similarity_percentile=(
            args.similarity_percentile
            if args.similarity_percentile is not None
            else sem.get("similarity_percentile", 25.0)
        ),
        cpu_threads=args.cpu_threads if args.cpu_threads is not None else rt.get("cpu_threads", 2),
        batch_size=args.batch_size if args.batch_size is not None else rt.get("batch_size", 16),
    )


def cmd_chunk(args: argparse.Namespace) -> int:
    from benchqa.chunking.runner import run_chunking_batch
    from benchqa.config import load_yaml

    root = find_repo_root()
    base_cfg = load_base_config(repo_root=root)
    bmk_cfg = load_benchmark_config(repo_root=root)
    chunk_yaml = load_yaml(root / "configs" / "chunking.yaml")
    paths = base_cfg.paths.resolve(root)

    if args.split != "dev" and not args.allow_eval_split:
        raise ValueError(
            "Refusing to run chunking on non-dev split without --allow-eval-split. "
            "Tune chunking strategies strictly on `dev` papers."
        )

    bmk_dir = paths["benchmark_dir"] / bmk_cfg.benchmark_id
    paper_ids = (
        [x.strip() for x in args.paper_ids.split(",") if x.strip()] if args.paper_ids else None
    )
    papers = _load_split_papers(bmk_dir, split=args.split, limit=args.limit, paper_ids=paper_ids)
    if not papers:
        raise ValueError("No papers matched the requested filter.")

    cache_dirs = chunk_yaml.get("cache_dirs", {})
    chunk_cache_dir = root / cache_dirs.get("chunks", "cache/chunks")
    emb_cache_dir = root / cache_dirs.get("semantic_embeddings", "cache/chunking_embeddings")
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else root / cache_dirs.get("outputs", "artifacts/chunking")
    )

    strategies = (
        ["fixed_size", "section_aware", "semantic"] if args.strategy == "all" else [args.strategy]
    )
    results = []
    for strat in strategies:
        cfg = _build_chunking_config_from_args(args, strat, chunk_yaml)
        summary = run_chunking_batch(
            papers=papers,
            config=cfg,
            chunk_cache_dir=chunk_cache_dir,
            embedding_cache_dir=emb_cache_dir,
            output_dir=output_dir,
            use_cache=not args.no_cache,
            show_progress=not args.quiet,
        )
        results.append(summary)

    print(json.dumps(results if len(results) > 1 else results[0], indent=2, ensure_ascii=False))
    all_ok = all(r["stats"]["all_papers_valid"] for r in results)  # type: ignore[index]
    return 0 if all_ok else 1


def cmd_validate_chunks(args: argparse.Namespace) -> int:
    from benchqa.chunking.schemas import ChunkingConfig, ChunkRecord
    from benchqa.chunking.validation import validate_paper_chunks

    root = find_repo_root()
    base_cfg = load_base_config(repo_root=root)
    bmk_cfg = load_benchmark_config(repo_root=root)
    paths = base_cfg.paths.resolve(root)
    bmk_dir = paths["benchmark_dir"] / bmk_cfg.benchmark_id

    summary = json.loads(Path(args.summary_file).read_text(encoding="utf-8"))
    cfg = ChunkingConfig.model_validate(summary["config"])
    chunks_path = Path(args.chunks_file or summary["output_chunks_file"])

    chunks_by_paper: dict[str, list[ChunkRecord]] = {}
    with chunks_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                c = ChunkRecord.model_validate_json(line)
                chunks_by_paper.setdefault(c.paper_id, []).append(c)

    papers = _load_split_papers(bmk_dir, split="all", paper_ids=summary["paper_ids"])
    reports = [validate_paper_chunks(p, chunks_by_paper.get(p.paper_id, []), cfg) for p in papers]
    out = {
        "valid": all(r.valid for r in reports),
        "paper_count": len(reports),
        "strategy": cfg.strategy,
        "errors": [{"paper_id": r.paper_id, "errors": r.errors} for r in reports if not r.valid],
        "warning_count": sum(len(r.warnings) for r in reports),
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0 if out["valid"] else 1


def cmd_chunk_stats(args: argparse.Namespace) -> int:
    root = find_repo_root()
    stats_dir = Path(args.dir) if args.dir else root / "artifacts" / "chunking"
    summaries = []
    if stats_dir.is_dir():
        for sp in sorted(stats_dir.glob("*_summary.json")):
            data = json.loads(sp.read_text(encoding="utf-8"))
            summaries.append(
                {
                    "summary_file": str(sp),
                    "strategy": data.get("strategy"),
                    "config_hash": data.get("config_hash", "")[:12],
                    "paper_count": data.get("stats", {}).get("paper_count"),
                    "cache": data.get("cache"),
                    "runtime": data.get("runtime"),
                    "stats": data.get("stats"),
                }
            )
    print(json.dumps(summaries, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="benchqa", description="BenchQA CLI (Phases 1-2)")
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

    p_chunk = sub.add_parser("chunk", help="Build chunks with provenance and persistent caching")
    p_chunk.add_argument(
        "--strategy",
        choices=["fixed_size", "section_aware", "semantic", "all"],
        default="all",
    )
    p_chunk.add_argument("--split", choices=["dev", "eval", "all"], default="dev")
    p_chunk.add_argument("--allow-eval-split", action="store_true")
    p_chunk.add_argument("--limit", type=int, default=None)
    p_chunk.add_argument("--paper-ids", default=None, help="Comma-separated paper IDs")
    p_chunk.add_argument("--target-tokens", type=int, default=None)
    p_chunk.add_argument("--overlap-tokens", type=int, default=None)
    p_chunk.add_argument("--max-tokens", type=int, default=None)
    p_chunk.add_argument("--min-tokens", type=int, default=None)
    p_chunk.add_argument("--threshold-mode", choices=["fixed", "percentile"], default=None)
    p_chunk.add_argument("--similarity-threshold", type=float, default=None)
    p_chunk.add_argument("--similarity-percentile", type=float, default=None)
    p_chunk.add_argument("--cpu-threads", type=int, default=None)
    p_chunk.add_argument("--batch-size", type=int, default=None)
    p_chunk.add_argument("--output-dir", default=None)
    p_chunk.add_argument("--no-cache", action="store_true")
    p_chunk.add_argument("--quiet", action="store_true")
    p_chunk.set_defaults(func=cmd_chunk)

    p_vchk = sub.add_parser("validate-chunks", help="Validate chunk JSONL provenance and coverage")
    p_vchk.add_argument("--summary-file", required=True)
    p_vchk.add_argument("--chunks-file", default=None)
    p_vchk.set_defaults(func=cmd_validate_chunks)

    p_cstats = sub.add_parser("chunk-stats", help="Display saved chunking summary statistics")
    p_cstats.add_argument("--dir", default=None)
    p_cstats.set_defaults(func=cmd_chunk_stats)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
