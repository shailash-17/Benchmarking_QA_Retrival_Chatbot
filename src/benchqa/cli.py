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


def _load_split_questions_and_gold(
    benchmark_dir: Path,
    split: str = "dev",
    limit: int | None = None,
    paper_ids: set[str] | None = None,
):
    from benchqa.schemas import GoldReference, QuestionInput

    q_path = benchmark_dir / f"{split}_questions.jsonl"
    g_path = benchmark_dir / f"{split}_gold_references.jsonl"
    questions = _load_jsonl_models(q_path, QuestionInput)
    golds = _load_jsonl_models(g_path, GoldReference)
    if paper_ids is not None:
        questions = [q for q in questions if q.paper_id in paper_ids]
    questions.sort(key=lambda q: (q.paper_id, q.question_id))
    if limit is not None:
        questions = questions[:limit]
    gold_by_qid = {g.question_id: g for g in golds}
    return questions, gold_by_qid


def _load_embedding_config_from_yaml(ret_yaml: dict, args: argparse.Namespace):
    from benchqa.embeddings.schemas import EmbeddingConfig

    emb = ret_yaml.get("embedding", {})
    return EmbeddingConfig(
        embedding_version=ret_yaml.get("embedding_version", "1.0.0"),
        model_name=emb.get("model_name", "sentence-transformers/all-MiniLM-L6-v2"),
        model_revision=emb.get("model_revision", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
        tokenizer_revision=emb.get(
            "tokenizer_revision", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
        ),
        query_prefix=emb.get("query_prefix", ""),
        document_prefix=emb.get("document_prefix", ""),
        window_overlap_tokens=int(emb.get("window_overlap_tokens", 32)),
        pooling_method=emb.get("pooling_method", "token_weighted_mean"),
        normalize_l2=bool(emb.get("normalize_l2", True)),
        cpu_threads=args.cpu_threads
        if getattr(args, "cpu_threads", None) is not None
        else int(emb.get("cpu_threads", 2)),
        batch_size=args.batch_size
        if getattr(args, "batch_size", None) is not None
        else int(emb.get("batch_size", 16)),
    )


def cmd_embed_chunks(args: argparse.Namespace) -> int:
    from benchqa.config import load_yaml
    from benchqa.embeddings.engine import EmbeddingEngine
    from benchqa.retrieval.evaluator import (
        find_chunk_summary_for_strategy,
        load_chunks_from_summary,
    )

    root = find_repo_root()
    ret_yaml = load_yaml(root / "configs" / "retrieval.yaml")
    p_cfg = ret_yaml.get("paths", {})
    chunk_dir = (
        Path(args.chunks_dir)
        if args.chunks_dir
        else root / p_cfg.get("chunk_artifacts_dir", "artifacts/chunking_dev_v1_1")
    )
    emb_cache_dir = root / p_cfg.get("embedding_cache_dir", "cache/embeddings")
    emb_cfg = _load_embedding_config_from_yaml(ret_yaml, args)
    engine = EmbeddingEngine(config=emb_cfg, cache_dir=emb_cache_dir)

    strategies = (
        ret_yaml.get("evaluation", {}).get(
            "chunking_strategies", ["fixed_size", "section_aware", "semantic"]
        )
        if args.strategy == "all"
        else [args.strategy]
    )
    out = []
    for strat in strategies:
        sp = find_chunk_summary_for_strategy(chunk_dir, strat)
        chunks, c_summary = load_chunks_from_summary(sp)
        chunks.sort(key=lambda c: c.chunk_id)
        _vecs, meta, _ws = engine.embed_documents(
            doc_ids=[c.chunk_id for c in chunks],
            texts=[c.text for c in chunks],
            extra_fingerprint=f"{strat}:{c_summary['config_hash']}",
            use_cache=not args.no_cache,
            show_progress=not args.quiet,
        )
        out.append({"strategy": strat, **meta.model_dump(mode="json")})
    print(json.dumps(out if len(out) > 1 else out[0], indent=2, ensure_ascii=False))
    return 0


def cmd_build_indexes(args: argparse.Namespace) -> int:
    from benchqa.config import load_yaml
    from benchqa.embeddings.engine import EmbeddingEngine
    from benchqa.retrieval.evaluator import (
        build_bm25_indexes,
        build_or_load_faiss_indexes,
        find_chunk_summary_for_strategy,
        group_chunks_by_paper,
        load_chunks_from_summary,
    )

    root = find_repo_root()
    ret_yaml = load_yaml(root / "configs" / "retrieval.yaml")
    p_cfg = ret_yaml.get("paths", {})
    bm25_cfg = ret_yaml.get("bm25", {})
    chunk_dir = (
        Path(args.chunks_dir)
        if args.chunks_dir
        else root / p_cfg.get("chunk_artifacts_dir", "artifacts/chunking_dev_v1_1")
    )
    emb_cache_dir = root / p_cfg.get("embedding_cache_dir", "cache/embeddings")
    idx_cache_dir = root / p_cfg.get("index_cache_dir", "cache/indexes")
    emb_cfg = _load_embedding_config_from_yaml(ret_yaml, args)
    engine = EmbeddingEngine(config=emb_cfg, cache_dir=emb_cache_dir)

    strategies = (
        ret_yaml.get("evaluation", {}).get(
            "chunking_strategies", ["fixed_size", "section_aware", "semantic"]
        )
        if args.strategy == "all"
        else [args.strategy]
    )
    report: list[dict[str, object]] = []
    for strat in strategies:
        sp = find_chunk_summary_for_strategy(chunk_dir, strat)
        chunks, c_summary = load_chunks_from_summary(sp)
        c_hash = str(c_summary["config_hash"])
        grouped = group_chunks_by_paper(chunks)
        entry: dict[str, object] = {"strategy": strat, "chunk_config_hash": c_hash[:12]}

        bm25_root = idx_cache_dir / "bm25" / f"{strat}_{c_hash[:8]}"
        _, bm25_s = build_bm25_indexes(
            grouped,
            k1=float(bm25_cfg.get("k1", 1.5)),
            b=float(bm25_cfg.get("b", 0.75)),
            epsilon=float(bm25_cfg.get("epsilon", 0.25)),
            meta_root=bm25_root,
        )
        entry["bm25"] = {"build_seconds": bm25_s, "papers": len(grouped)}

        ordered = [c for pid in sorted(grouped.keys()) for c in grouped[pid]]
        vecs, meta, _ = engine.embed_documents(
            doc_ids=[c.chunk_id for c in ordered],
            texts=[c.text for c in ordered],
            extra_fingerprint=f"{strat}:{c_hash}",
            use_cache=not args.no_cache,
            show_progress=not args.quiet,
        )
        vecs_by_paper = {}
        off = 0
        for pid in sorted(grouped.keys()):
            n = len(grouped[pid])
            vecs_by_paper[pid] = vecs[off : off + n]
            off += n
        faiss_root = idx_cache_dir / "faiss" / f"{strat}_{c_hash[:8]}_{engine.config_hash[:8]}"
        _, faiss_info = build_or_load_faiss_indexes(
            grouped,
            vecs_by_paper,
            emb_cfg.model_name,
            emb_cfg.model_revision,
            faiss_root,
            use_cache=not args.no_cache,
        )
        entry["faiss"] = faiss_info
        entry["embedding_cache_hit"] = meta.cache_hit
        report.append(entry)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def cmd_retrieve(args: argparse.Namespace) -> int:
    from benchqa.config import load_yaml
    from benchqa.embeddings.engine import EmbeddingEngine
    from benchqa.retrieval.bm25 import BM25PaperIndex, BM25Retriever
    from benchqa.retrieval.dense import DenseFaissRetriever, FaissPaperIndex
    from benchqa.retrieval.evaluator import (
        find_chunk_summary_for_strategy,
        load_chunks_from_summary,
    )
    from benchqa.retrieval.hybrid import HybridRRFRetriever
    from benchqa.retrieval.schemas import RetrievalConfig
    from benchqa.schemas import QuestionInput

    root = find_repo_root()
    ret_yaml = load_yaml(root / "configs" / "retrieval.yaml")
    p_cfg = ret_yaml.get("paths", {})
    bm25_cfg = ret_yaml.get("bm25", {})
    hybrid_cfg = ret_yaml.get("hybrid", {})
    chunk_dir = root / p_cfg.get("chunk_artifacts_dir", "artifacts/chunking_dev_v1_1")
    sp = find_chunk_summary_for_strategy(chunk_dir, args.strategy)
    chunks, c_summary = load_chunks_from_summary(sp)
    p_chunks = sorted([c for c in chunks if c.paper_id == args.paper_id], key=lambda c: c.chunk_id)
    if not p_chunks:
        raise ValueError(f"No chunks found for paper_id='{args.paper_id}' in {sp}.")

    q = QuestionInput(
        question_id=args.question_id,
        paper_id=args.paper_id,
        split="dev",
        question_text=args.query,
    )
    c_hash = str(c_summary["config_hash"])
    bm25_ret = BM25Retriever(
        RetrievalConfig(
            method="bm25",
            top_k=args.top_k,
            bm25_k1=float(bm25_cfg.get("k1", 1.5)),
            bm25_b=float(bm25_cfg.get("b", 0.75)),
            bm25_epsilon=float(bm25_cfg.get("epsilon", 0.25)),
        ),
        {args.paper_id: BM25PaperIndex(args.paper_id, p_chunks)},
        chunk_config_hash=c_hash,
    )
    if args.method == "bm25":
        hits = bm25_ret.retrieve(q, top_k=args.top_k)
    else:
        emb_cfg = _load_embedding_config_from_yaml(ret_yaml, args)
        engine = EmbeddingEngine(
            config=emb_cfg, cache_dir=root / p_cfg.get("embedding_cache_dir", "cache/embeddings")
        )
        d_vecs, _, _ = engine.embed_documents(
            [c.chunk_id for c in p_chunks],
            [c.text for c in p_chunks],
            extra_fingerprint=f"{args.strategy}:{c_hash}",
        )
        q_vecs, _, _ = engine.embed_queries([q.question_id], [q.question_text])
        dense_ret = DenseFaissRetriever(
            RetrievalConfig(
                method="dense",
                top_k=args.top_k,
                embedding_model=emb_cfg.model_name,
                embedding_revision=emb_cfg.model_revision,
            ),
            {
                args.paper_id: FaissPaperIndex(
                    args.paper_id, p_chunks, d_vecs, emb_cfg.model_name, emb_cfg.model_revision
                )
            },
            {q.question_id: q_vecs[0]},
            chunk_config_hash=c_hash,
        )
        if args.method == "dense":
            hits = dense_ret.retrieve(q, top_k=args.top_k)
        else:
            h_ret = HybridRRFRetriever(
                RetrievalConfig(
                    method="hybrid",
                    top_k=args.top_k,
                    embedding_model=emb_cfg.model_name,
                    embedding_revision=emb_cfg.model_revision,
                    rrf_k=int(hybrid_cfg.get("rrf_k", 60)),
                    candidate_depth=int(hybrid_cfg.get("candidate_depth", 50)),
                ),
                bm25_retriever=bm25_ret,
                dense_retriever=dense_ret,
                chunk_config_hash=c_hash,
            )
            hits = h_ret.retrieve(q, top_k=args.top_k)

    print(json.dumps([h.model_dump(mode="json") for h in hits], indent=2, ensure_ascii=False))
    return 0


def cmd_eval_retrieval(args: argparse.Namespace) -> int:
    from benchqa.config import load_yaml
    from benchqa.retrieval.evaluator import run_retrieval_matrix

    root = find_repo_root()
    base_cfg = load_base_config(repo_root=root)
    bmk_cfg = load_benchmark_config(repo_root=root)
    ret_yaml = load_yaml(root / "configs" / "retrieval.yaml")
    paths = base_cfg.paths.resolve(root)

    if args.split != "dev":
        raise ValueError(
            "Phase 3 retrieval evaluation is restricted strictly to `dev` papers. "
            "Do not execute experiments on the frozen `eval` set."
        )

    bmk_dir = paths["benchmark_dir"] / bmk_cfg.benchmark_id
    papers = _load_split_papers(bmk_dir, split="dev", limit=args.limit_papers)
    allowed_pids = {p.paper_id for p in papers}
    questions, gold_by_qid = _load_split_questions_and_gold(
        bmk_dir, split="dev", limit=args.limit_questions, paper_ids=allowed_pids
    )

    p_cfg = ret_yaml.get("paths", {})
    ev_cfg = ret_yaml.get("evaluation", {})
    strategies = (
        ev_cfg.get("chunking_strategies", ["fixed_size", "section_aware", "semantic"])
        if args.strategy == "all"
        else [args.strategy]
    )
    methods = (
        ev_cfg.get("retrieval_methods", ["bm25", "dense", "hybrid"])
        if args.method == "all"
        else [args.method]
    )
    top_k_vals = (
        [int(x.strip()) for x in args.top_k.split(",") if x.strip()]
        if args.top_k
        else [int(x) for x in ev_cfg.get("top_k_values", [3, 5, 8, 10])]
    )

    emb_cfg = _load_embedding_config_from_yaml(ret_yaml, args)
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else root / p_cfg.get("output_dir", "artifacts/retrieval_dev")
    )

    report = run_retrieval_matrix(
        papers=papers,
        questions=questions,
        gold_by_qid=gold_by_qid,
        chunk_artifacts_dir=root / p_cfg.get("chunk_artifacts_dir", "artifacts/chunking_dev_v1_1"),
        strategies=strategies,
        methods=methods,
        top_k_values=top_k_vals,
        embedding_config=emb_cfg,
        retrieval_cfg=ret_yaml,
        embedding_cache_dir=root / p_cfg.get("embedding_cache_dir", "cache/embeddings"),
        index_cache_dir=root / p_cfg.get("index_cache_dir", "cache/indexes"),
        retrieval_cache_dir=root / p_cfg.get("retrieval_cache_dir", "cache/retrieval"),
        output_dir=out_dir,
        use_cache=not args.no_cache,
        show_progress=not args.quiet,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "output_dir": str(out_dir),
                "paper_count": report["paper_count"],
                "question_count": report["question_count"],
                "runs_count": len(report["runs"]),  # type: ignore[arg-type]
                "runtime": report["runtime"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def cmd_validate_indexes(args: argparse.Namespace) -> int:
    from benchqa.config import load_yaml

    root = find_repo_root()
    if getattr(args, "eval_deep", False):
        from benchqa.embeddings.engine import load_model_profiles
        from benchqa.experiments.phase7a1_audit import validate_frozen_indexes_deep

        base_cfg = load_base_config(repo_root=root)
        bmk_cfg = load_benchmark_config(repo_root=root)
        bmk_dir = base_cfg.paths.resolve(root)["benchmark_dir"] / bmk_cfg.benchmark_id
        eval_papers = _load_split_papers(bmk_dir, split="eval")
        dev_papers = _load_split_papers(bmk_dir, split="dev")
        profiles, _ = load_model_profiles(root / "configs" / "embedding_models.yaml")
        exp_models = {
            p.model_name: {"revision": p.model_revision, "dim": p.embedding_dim}
            for p in profiles.values()
        }
        idx_root = Path(args.index_dir) if args.index_dir else root / "cache" / "indexes_eval"
        chunk_dir = root / "artifacts" / "chunking_eval_v1_1"
        report = validate_frozen_indexes_deep(
            index_root=idx_root,
            chunk_artifacts_dir=chunk_dir,
            expected_paper_ids={p.paper_id for p in eval_papers},
            dev_paper_ids={p.paper_id for p in dev_papers},
            expected_models=exp_models,
            faiss_subdir="faiss_eval",
        )
        print(json.dumps(report, indent=2))
        return 0 if report["valid"] else 1

    ret_yaml = load_yaml(root / "configs" / "retrieval.yaml")
    p_cfg = ret_yaml.get("paths", {})
    idx_root = (
        Path(args.index_dir)
        if args.index_dir
        else root / p_cfg.get("index_cache_dir", "cache/indexes")
    )
    bm25_metas = (
        sorted((idx_root / "bm25").rglob("meta.json")) if (idx_root / "bm25").is_dir() else []
    )
    faiss_metas = (
        sorted((idx_root / "faiss").rglob("meta.json")) if (idx_root / "faiss").is_dir() else []
    )
    errors = []
    for mp in faiss_metas:
        meta = json.loads(mp.read_text(encoding="utf-8"))
        idx_file = mp.parent / "index.faiss"
        if not idx_file.is_file():
            errors.append(f"Missing index.faiss for {mp}")
        elif meta.get("ntotal", 0) < 0 or meta.get("dim", 0) <= 0:
            errors.append(f"Invalid FAISS metadata in {mp}")

    print(
        json.dumps(
            {
                "valid": len(errors) == 0,
                "bm25_index_metadata_count": len(bm25_metas),
                "faiss_index_count": len(faiss_metas),
                "errors": errors,
            },
            indent=2,
        )
    )
    return 0 if not errors else 1


def cmd_retrieval_stats(args: argparse.Namespace) -> int:
    root = find_repo_root()
    summary_path = (
        Path(args.summary_file)
        if args.summary_file
        else root / "artifacts" / "retrieval_dev" / "retrieval_matrix_summary.json"
    )
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    compact = []
    for r in data.get("runs", []):
        ev = r["evaluation"]
        entry = {
            "strategy": r["chunking_strategy"],
            "method": r["retrieval_method"],
            "cache_hit": r["retrieval_cache_hit"],
            "latency_ms": ev["latency_ms"],
            "metrics_by_k": {},
        }
        for k, m in ev["metrics_by_k"].items():
            entry["metrics_by_k"][k] = {
                "primary_recall": m["primary_eligible_subset"]["recall_at_k"],
                "primary_mrr": m["primary_eligible_subset"]["mrr_at_k"],
                "primary_cov_weighted": m["primary_eligible_subset"][
                    "coverage_weighted_recall_at_k"
                ],
                "mean_ctx_tokens": m["context_tokens"]["mean"],
            }
        compact.append(entry)
    print(json.dumps({"runtime": data.get("runtime"), "runs": compact}, indent=2))
    return 0


def cmd_list_models(_args: argparse.Namespace) -> int:
    from benchqa.embeddings.engine import load_model_profiles

    root = find_repo_root()
    profiles, raw = load_model_profiles(root / "configs" / "embedding_models.yaml")
    print(
        json.dumps(
            {
                "embedding_version": raw.get("embedding_version"),
                "models": [
                    {
                        "alias": p.alias,
                        "model_name": p.model_name,
                        "revision": p.model_revision,
                        "license": p.license,
                        "embedding_dim": p.embedding_dim,
                        "max_seq_length": p.max_seq_length,
                        "native_pooling": p.native_pooling,
                        "query_prefix": p.query_prefix,
                        "estimated_download_mb": p.estimated_download_mb,
                    }
                    for p in profiles.values()
                ],
            },
            indent=2,
        )
    )
    return 0


def cmd_inspect_model(args: argparse.Namespace) -> int:
    from benchqa.embeddings.engine import load_model_profiles

    root = find_repo_root()
    profiles, _ = load_model_profiles(root / "configs" / "embedding_models.yaml")
    if args.alias not in profiles:
        raise ValueError(f"Unknown model alias '{args.alias}'. Available: {sorted(profiles)}")
    print(json.dumps(profiles[args.alias].model_dump(mode="json"), indent=2))
    return 0


def cmd_download_model(args: argparse.Namespace) -> int:
    from benchqa.embeddings.engine import download_model_profile, load_model_profiles

    root = find_repo_root()
    profiles, raw = load_model_profiles(root / "configs" / "embedding_models.yaml")
    rt = raw.get("runtime", {})
    hf_cache_dir = root / rt.get("hf_cache_dir", "models/hf_cache")
    max_mb = float(rt.get("max_download_mb_per_model", 200.0))

    aliases = list(profiles.keys()) if args.alias == "all" else [args.alias]
    results = []
    for alias in aliases:
        if alias not in profiles:
            raise ValueError(f"Unknown model alias '{alias}'. Available: {sorted(profiles)}")
        results.append(download_model_profile(profiles[alias], hf_cache_dir, max_mb=max_mb))
    print(json.dumps(results if len(results) > 1 else results[0], indent=2))
    return 0


def cmd_compare_embeddings(args: argparse.Namespace) -> int:
    from benchqa.embeddings.comparison import run_embedding_model_comparison
    from benchqa.embeddings.engine import load_model_profiles

    root = find_repo_root()
    base_cfg = load_base_config(repo_root=root)
    bmk_cfg = load_benchmark_config(repo_root=root)
    profiles, raw = load_model_profiles(root / "configs" / "embedding_models.yaml")
    paths = base_cfg.paths.resolve(root)

    if args.split != "dev":
        raise ValueError("Phase 4 embedding comparison is restricted strictly to `dev`.")

    cmp_cfg = raw.get("comparison", {})
    rt_cfg = raw.get("runtime", {})
    if args.models == "all":
        selected_profiles = list(profiles.values())
    else:
        wanted = [x.strip() for x in args.models.split(",") if x.strip()]
        selected_profiles = []
        for alias in wanted:
            if alias not in profiles:
                raise ValueError(f"Unknown model alias '{alias}'. Available: {sorted(profiles)}")
            selected_profiles.append(profiles[alias])

    bmk_dir = paths["benchmark_dir"] / bmk_cfg.benchmark_id
    papers = _load_split_papers(bmk_dir, split="dev", limit=args.limit_papers)
    allowed_pids = {p.paper_id for p in papers}
    questions, gold_by_qid = _load_split_questions_and_gold(
        bmk_dir, split="dev", limit=args.limit_questions, paper_ids=allowed_pids
    )
    top_k_vals = (
        [int(x.strip()) for x in args.top_k.split(",") if x.strip()]
        if args.top_k
        else [int(x) for x in cmp_cfg.get("top_k_values", [3, 5, 8, 10])]
    )
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else root / cmp_cfg.get("output_dir", "artifacts/embedding_comparison_dev")
    )
    report = run_embedding_model_comparison(
        profiles=selected_profiles,
        papers=papers,
        questions=questions,
        gold_by_qid=gold_by_qid,
        chunk_summary_path=root / cmp_cfg["chunk_summary_file"],
        embedding_cache_dir=root / cmp_cfg.get("embedding_cache_dir", "cache/embeddings"),
        index_cache_dir=root / cmp_cfg.get("index_cache_dir", "cache/indexes"),
        output_dir=out_dir,
        top_k_values=top_k_vals,
        coverage_hit_threshold=float(cmp_cfg.get("coverage_hit_threshold", 0.50)),
        cpu_threads=args.cpu_threads
        if args.cpu_threads is not None
        else int(rt_cfg.get("cpu_threads", 2)),
        batch_size=args.batch_size
        if args.batch_size is not None
        else int(rt_cfg.get("batch_size", 16)),
        bootstrap_resamples=int(cmp_cfg.get("bootstrap_resamples", 2000)),
        confidence_level=float(cmp_cfg.get("confidence_level", 0.95)),
        seed=int(cmp_cfg.get("seed", 42)),
        embedding_version=str(raw.get("embedding_version", "1.1.0")),
        use_cache=not args.no_cache,
        show_progress=not args.quiet,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "output_dir": str(out_dir),
                "models_evaluated": [m["profile"]["alias"] for m in report["models"]],  # type: ignore[index]
                "paper_count": report["paper_count"],
                "question_count": report["question_count"],
                "runtime": report["runtime"],
            },
            indent=2,
        )
    )
    return 0


def _load_generation_config_from_yaml(root: Path):
    from benchqa.config import load_yaml
    from benchqa.generation.schemas import GenerationConfig

    raw = load_yaml(root / "configs" / "providers.yaml")
    gen = raw.get("generator", {})
    rl = gen.get("rate_limits", {})
    rt = gen.get("retries", {})
    pilot = gen.get("pilot", {})
    if not gen.get("model"):
        raise ValueError("generator.model is not configured in configs/providers.yaml.")
    return (
        GenerationConfig(
            provider=gen.get("provider", "google_genai"),
            api_key_env=gen.get("api_key_env", "GEMINI_API_KEY"),
            model=str(gen["model"]),
            allow_fallback=bool(gen.get("allow_fallback", False)),
            temperature=float(gen.get("temperature", 0.0)),
            max_output_tokens=int(gen.get("max_output_tokens", 512)),
            max_input_context_tokens=int(gen.get("max_input_context_tokens", 4096)),
            packing_policy=gen.get("packing_policy", "drop_tail_chunks"),
            prompt_version=gen.get("prompt_version", "qa_grounded_v1"),
            response_schema_version=str(gen.get("response_schema_version", "1.0.0")),
            thinking_level=gen.get("thinking_level"),
            thinking_budget=gen.get("thinking_budget"),
            requests_per_minute=int(rl.get("requests_per_minute") or 5),
            requests_per_day=int(rl.get("requests_per_day") or 30),
            tokens_per_minute=int(rl.get("tokens_per_minute") or 100000),
            max_attempts=int(rt.get("max_attempts", 3)),
            initial_backoff_seconds=float(rt.get("initial_backoff_seconds", 4.0)),
            max_backoff_seconds=float(rt.get("max_backoff_seconds", 60.0)),
            timeout_seconds=float(rt.get("timeout_seconds", 60.0)),
            max_total_requests_budget=int(pilot.get("max_total_requests_budget", 30)),
        ),
        pilot,
    )


def _load_pilot_inputs(root: Path, pilot_cfg: dict):
    from benchqa.generation.pilot import load_saved_retrieval_rows, select_stratified_dev_pilot

    base_cfg = load_base_config(repo_root=root)
    bmk_cfg = load_benchmark_config(repo_root=root)
    paths = base_cfg.paths.resolve(root)
    bmk_dir = paths["benchmark_dir"] / bmk_cfg.benchmark_id

    all_papers = _load_split_papers(bmk_dir, split="dev")
    paragraph_lengths = {
        par.paragraph_id: len(par.text) for p in all_papers for par in p.paragraphs
    }

    chunk_summary = json.loads((root / pilot_cfg["chunk_summary_file"]).read_text(encoding="utf-8"))
    chunks_by_id: dict[str, dict[str, object]] = {}
    with Path(chunk_summary["output_chunks_file"]).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                raw_c = json.loads(line)
                chunks_by_id[str(raw_c["chunk_id"])] = raw_c

    chunks_by_qid, ret_meta_by_qid = load_saved_retrieval_rows(
        root / pilot_cfg["retrieval_per_question_file"],
        chunks_by_id,
        top_k=int(pilot_cfg.get("top_k", 5)),
    )
    all_qs, gold_by_qid = _load_split_questions_and_gold(bmk_dir, split="dev")
    selected = select_stratified_dev_pilot(
        questions=all_qs,
        gold_by_qid=gold_by_qid,
        answerable_target=int(pilot_cfg.get("answerable_target", 20)),
        unanswerable_target=int(pilot_cfg.get("unanswerable_target", 4)),
        seed=int(pilot_cfg.get("seed", 42)),
    )
    return (
        selected,
        gold_by_qid,
        chunks_by_qid,
        ret_meta_by_qid,
        chunks_by_id,
        paragraph_lengths,
        paths,
    )


def _get_ref_tokenizer(root: Path):
    from benchqa.chunking.tokenizers import HuggingFaceTokenCounter
    from benchqa.config import load_yaml

    emb_yaml = load_yaml(root / "configs" / "embedding_models.yaml")
    return HuggingFaceTokenCounter(
        model_name=emb_yaml.get(
            "reference_tokenizer_model", "sentence-transformers/all-MiniLM-L6-v2"
        ),
        revision=emb_yaml.get(
            "reference_tokenizer_revision", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
        ),
    )


def cmd_check_gemini(_args: argparse.Namespace) -> int:
    from benchqa.generation.provider import GeminiProvider, load_api_key
    from benchqa.generation.redaction import redact_secrets

    root = find_repo_root()
    gen_cfg, _ = _load_generation_config_from_yaml(root)
    api_key = load_api_key(gen_cfg.api_key_env, str(root / ".env"))
    if not api_key:
        print(
            json.dumps(
                {"configured": False, "env_var": gen_cfg.api_key_env, "model": gen_cfg.model},
                indent=2,
            )
        )
        return 1
    try:
        provider = GeminiProvider(api_key)
        models = provider.list_generate_models()
        target_full = (
            gen_cfg.model if gen_cfg.model.startswith("models/") else f"models/{gen_cfg.model}"
        )
        match = next((m for m in models if m["name"] == target_full), None)
        print(
            json.dumps(
                {
                    "configured": True,
                    "env_var": gen_cfg.api_key_env,
                    "model": gen_cfg.model,
                    "model_available": match is not None,
                    "model_metadata": match,
                    "total_generate_models": len(models),
                },
                indent=2,
            )
        )
        return 0 if match is not None else 1
    except Exception as exc:
        print(
            json.dumps(
                {
                    "configured": True,
                    "model_available": False,
                    "error_type": type(exc).__name__,
                    "error_message": redact_secrets(str(exc), [api_key]),
                },
                indent=2,
            )
        )
        return 1


def cmd_inspect_generation(_args: argparse.Namespace) -> int:
    from benchqa.generation.prompts import compute_prompt_hash
    from benchqa.generation.schemas import ABSTENTION_TEXT, StructuredAnswer

    root = find_repo_root()
    gen_cfg, pilot_cfg = _load_generation_config_from_yaml(root)
    print(
        json.dumps(
            {
                "generation_config": gen_cfg.model_dump(mode="json"),
                "prompt_hash": compute_prompt_hash(gen_cfg.prompt_version),
                "abstention_text": ABSTENTION_TEXT,
                "response_schema": StructuredAnswer.model_json_schema(),
                "pilot_config": pilot_cfg,
            },
            indent=2,
        )
    )
    return 0


def cmd_estimate_pilot(_args: argparse.Namespace) -> int:
    from collections import Counter

    from benchqa.generation.pilot import estimate_pilot_budget

    root = find_repo_root()
    gen_cfg, pilot_cfg = _load_generation_config_from_yaml(root)
    selected, gold_by_qid, chunks_by_qid, _, _, _, _ = _load_pilot_inputs(root, pilot_cfg)
    tok = _get_ref_tokenizer(root)
    est = estimate_pilot_budget(selected, chunks_by_qid, gen_cfg, tok)
    type_counts = Counter(gold_by_qid[q.question_id].primary_answer_type for q in selected)
    est["answer_type_distribution"] = dict(sorted(type_counts.items()))
    est["selected_question_ids"] = [q.question_id for q in selected]
    print(json.dumps(est, indent=2))
    return 0


def cmd_run_pilot(args: argparse.Namespace) -> int:
    from benchqa.generation.cache import GenerationStore
    from benchqa.generation.pilot import run_dev_pilot
    from benchqa.generation.provider import GeminiProvider, GenerationService, load_api_key

    root = find_repo_root()
    gen_cfg, pilot_cfg = _load_generation_config_from_yaml(root)
    api_key = load_api_key(gen_cfg.api_key_env, str(root / ".env"))
    if not api_key:
        raise RuntimeError(f"{gen_cfg.api_key_env} is not configured in .env or environment.")

    if args.max_requests is not None:
        gen_cfg = gen_cfg.model_copy(update={"max_total_requests_budget": int(args.max_requests)})
    if getattr(args, "prompt_version", None):
        gen_cfg = gen_cfg.model_copy(update={"prompt_version": str(args.prompt_version)})
    if getattr(args, "rpd_limit", None) is not None:
        gen_cfg = gen_cfg.model_copy(update={"requests_per_day": int(args.rpd_limit)})

    if getattr(args, "top_k", None) is not None:
        pilot_cfg = dict(pilot_cfg)
        pilot_cfg["top_k"] = int(args.top_k)
    selected, gold_by_qid, chunks_by_qid, ret_meta_by_qid, chunks_by_id, para_lens, paths = (
        _load_pilot_inputs(root, pilot_cfg)
    )
    if args.smoke_one:
        selected = selected[:1]
    elif args.limit is not None:
        selected = selected[: args.limit]

    tok = _get_ref_tokenizer(root)
    store = GenerationStore(paths["db_path"])
    provider = GeminiProvider(api_key)
    service = GenerationService(gen_cfg, store, provider, secret_values=[api_key])
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else root / pilot_cfg.get("output_dir", "artifacts/generation_pilot_dev")
    )
    report = run_dev_pilot(
        questions=selected,
        gold_by_qid=gold_by_qid,
        chunks_by_qid=chunks_by_qid,
        ret_meta_by_qid=ret_meta_by_qid,
        chunks_by_id=chunks_by_id,
        paragraph_lengths=para_lens,
        gen_service=service,
        ref_tokenizer=tok,
        output_dir=out_dir,
        use_cache=not args.no_cache,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def cmd_api_usage(args: argparse.Namespace) -> int:
    from benchqa.generation.cache import GenerationStore

    root = find_repo_root()
    paths = load_base_config(repo_root=root).paths.resolve(root)
    store = GenerationStore(paths["db_path"])
    print(json.dumps(store.get_usage_summary(provider=args.provider), indent=2))
    return 0


def _load_judge_config_from_yaml(root: Path):
    from benchqa.config import load_yaml
    from benchqa.evaluation.judge_schemas import JudgeConfig

    raw = load_yaml(root / "configs" / "providers.yaml")
    jdg = raw.get("judge", {})
    rl = jdg.get("rate_limits", {})
    rt = jdg.get("retries", {})
    pilot = jdg.get("pilot", {})
    if not jdg.get("model"):
        raise ValueError("judge.model is not configured in configs/providers.yaml.")
    return (
        JudgeConfig(
            provider=jdg.get("provider", "groq"),
            api_key_env=jdg.get("api_key_env", "GROQ_API_KEY"),
            base_url=str(jdg.get("base_url", "https://api.groq.com/openai/v1")),
            model=str(jdg["model"]),
            allow_fallback=bool(jdg.get("allow_fallback", False)),
            temperature=float(jdg.get("temperature", 0.0)),
            max_output_tokens=int(jdg.get("max_output_tokens", 1024)),
            reasoning_effort=jdg.get("reasoning_effort"),
            response_format=str(jdg.get("response_format", "json_object")),  # type: ignore[arg-type]
            rubric_version=str(jdg.get("rubric_version", "faithfulness_rubric_v1")),
            prompt_version=str(jdg.get("prompt_version", "faithfulness_judge_v1")),
            response_schema_version=str(jdg.get("response_schema_version", "1.0.0")),
            requests_per_minute=int(rl.get("requests_per_minute") or 3),
            requests_per_day=int(rl.get("requests_per_day") or 30),
            tokens_per_minute=int(rl.get("tokens_per_minute") or 7000),
            tokens_per_day=int(rl.get("tokens_per_day") or 180000),
            max_attempts=int(rt.get("max_attempts", 3)),
            initial_backoff_seconds=float(rt.get("initial_backoff_seconds", 5.0)),
            max_backoff_seconds=float(rt.get("max_backoff_seconds", 90.0)),
            timeout_seconds=float(rt.get("timeout_seconds", 60.0)),
            max_total_requests_budget=int(pilot.get("max_total_requests_budget", 30)),
        ),
        pilot,
    )


def _load_judge_pilot_inputs(root: Path, judge_pilot_cfg: dict):
    from benchqa.evaluation.judge_runner import (
        build_judge_inputs_from_cached_generations,
        load_cached_generation_results,
    )

    base_cfg = load_base_config(repo_root=root)
    bmk_cfg = load_benchmark_config(repo_root=root)
    paths = base_cfg.paths.resolve(root)
    bmk_dir = paths["benchmark_dir"] / bmk_cfg.benchmark_id

    src_gen_dir = root / judge_pilot_cfg.get(
        "source_generation_dir", "artifacts/generation_pilot_dev"
    )
    gen_summary = json.loads((src_gen_dir / "pilot_summary.json").read_text(encoding="utf-8"))
    selected_qids = list(gen_summary["selected_question_ids"])

    all_qs, gold_by_qid = _load_split_questions_and_gold(bmk_dir, split="dev")
    q_map = {q.question_id: q for q in all_qs}
    selected_qs = [q_map[qid] for qid in selected_qids]

    chunk_summary = json.loads(
        (root / judge_pilot_cfg["chunk_summary_file"]).read_text(encoding="utf-8")
    )
    chunks_by_id: dict[str, dict[str, object]] = {}
    with Path(chunk_summary["output_chunks_file"]).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                raw_c = json.loads(line)
                chunks_by_id[str(raw_c["chunk_id"])] = raw_c

    gen_rows_by_qid: dict[str, dict[str, object]] = {}
    per_q_gen = src_gen_dir / "pilot_per_question.jsonl"
    if per_q_gen.is_file():
        with per_q_gen.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    r = json.loads(line)
                    gen_rows_by_qid[str(r["question_id"])] = r

    cache_keys_by_qid = {
        qid: str(r["cache_key"]) for qid, r in gen_rows_by_qid.items() if r.get("cache_key")
    }
    if len(cache_keys_by_qid) == len(selected_qids):
        from benchqa.evaluation.judge_runner import load_cached_generation_results_by_cache_keys

        gen_results = load_cached_generation_results_by_cache_keys(
            paths["db_path"], cache_keys_by_qid
        )
    else:
        gen_results = load_cached_generation_results(
            paths["db_path"],
            selected_qids,
            prompt_version=str(gen_summary["prompt_version"]),
        )
    judge_inputs = build_judge_inputs_from_cached_generations(
        selected_qs, gen_results, chunks_by_id
    )

    return judge_inputs, gen_rows_by_qid, gold_by_qid, paths


def cmd_check_groq(_args: argparse.Namespace) -> int:
    from benchqa.evaluation.judge_provider import GroqJudgeProvider
    from benchqa.generation.provider import load_api_key
    from benchqa.generation.redaction import redact_secrets

    root = find_repo_root()
    j_cfg, _ = _load_judge_config_from_yaml(root)
    api_key = load_api_key(j_cfg.api_key_env, str(root / ".env"))
    if not api_key:
        print(
            json.dumps(
                {"configured": False, "env_var": j_cfg.api_key_env, "model": j_cfg.model},
                indent=2,
            )
        )
        return 1
    try:
        provider = GroqJudgeProvider(api_key, timeout_seconds=j_cfg.timeout_seconds)
        models = provider.list_models()
        match = next((m for m in models if m["id"] == j_cfg.model), None)
        print(
            json.dumps(
                {
                    "configured": True,
                    "env_var": j_cfg.api_key_env,
                    "model": j_cfg.model,
                    "model_available": match is not None,
                    "model_metadata": match,
                    "total_active_models": len(models),
                },
                indent=2,
            )
        )
        return 0 if match is not None else 1
    except Exception as exc:
        print(
            json.dumps(
                {
                    "configured": True,
                    "model_available": False,
                    "error_type": type(exc).__name__,
                    "error_message": redact_secrets(str(exc), [api_key]),
                },
                indent=2,
            )
        )
        return 1


def cmd_inspect_judge(_args: argparse.Namespace) -> int:
    from benchqa.evaluation.judge_prompts import compute_judge_prompt_hash
    from benchqa.evaluation.judge_schemas import VERDICT_TO_SCORE, JudgeStructuredResponse

    root = find_repo_root()
    j_cfg, j_pilot_cfg = _load_judge_config_from_yaml(root)
    print(
        json.dumps(
            {
                "judge_config": j_cfg.model_dump(mode="json"),
                "prompt_hash": compute_judge_prompt_hash(
                    j_cfg.prompt_version, j_cfg.rubric_version
                ),
                "verdict_to_score": VERDICT_TO_SCORE,
                "response_schema": JudgeStructuredResponse.model_json_schema(),
                "pilot_config": j_pilot_cfg,
            },
            indent=2,
        )
    )
    return 0


def cmd_estimate_judge(_args: argparse.Namespace) -> int:
    from benchqa.evaluation.judge_runner import estimate_judge_budget

    root = find_repo_root()
    j_cfg, j_pilot_cfg = _load_judge_config_from_yaml(root)
    judge_inputs, _, _, _ = _load_judge_pilot_inputs(root, j_pilot_cfg)
    tok = _get_ref_tokenizer(root)
    est = estimate_judge_budget(judge_inputs, j_cfg, tok)
    print(json.dumps(est, indent=2))
    return 0


def cmd_run_judge(args: argparse.Namespace) -> int:
    from benchqa.evaluation.judge_cache import JudgeStore
    from benchqa.evaluation.judge_provider import GroqJudgeProvider, JudgeService
    from benchqa.evaluation.judge_runner import run_judge_pilot
    from benchqa.generation.provider import load_api_key

    root = find_repo_root()
    j_cfg, j_pilot_cfg = _load_judge_config_from_yaml(root)
    api_key = load_api_key(j_cfg.api_key_env, str(root / ".env"))
    if not api_key:
        raise RuntimeError(f"{j_cfg.api_key_env} is not configured in .env or environment.")

    if args.max_requests is not None:
        j_cfg = j_cfg.model_copy(update={"max_total_requests_budget": int(args.max_requests)})
    if getattr(args, "rpd_limit", None) is not None:
        j_cfg = j_cfg.model_copy(update={"requests_per_day": int(args.rpd_limit)})

    if getattr(args, "source_generation_dir", None):
        j_pilot_cfg = dict(j_pilot_cfg)
        j_pilot_cfg["source_generation_dir"] = str(args.source_generation_dir)

    judge_inputs, gen_rows_by_qid, gold_by_qid, paths = _load_judge_pilot_inputs(root, j_pilot_cfg)
    if args.smoke_one:
        judge_inputs = judge_inputs[:1]
    elif args.limit is not None:
        judge_inputs = judge_inputs[: args.limit]

    tok = _get_ref_tokenizer(root)
    store = JudgeStore(paths["db_path"])
    provider = GroqJudgeProvider(api_key, timeout_seconds=j_cfg.timeout_seconds)
    service = JudgeService(j_cfg, store, provider, secret_values=[api_key])
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else root / j_pilot_cfg.get("output_dir", "artifacts/judge_pilot_dev")
    )
    report = run_judge_pilot(
        judge_inputs=judge_inputs,
        judge_service=service,
        ref_tokenizer=tok,
        output_dir=out_dir,
        gen_pilot_rows_by_qid=gen_rows_by_qid,
        gold_by_qid=gold_by_qid,
        use_cache=not args.no_cache,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def cmd_judge_usage(_args: argparse.Namespace) -> int:
    from benchqa.evaluation.judge_cache import JudgeStore

    root = find_repo_root()
    paths = load_base_config(repo_root=root).paths.resolve(root)
    store = JudgeStore(paths["db_path"])
    print(json.dumps(store.get_judge_usage_summary(provider="groq"), indent=2))
    return 0


def cmd_export_annotations(args: argparse.Namespace) -> int:
    from benchqa.validation.worksheet import export_blind_worksheets

    root = find_repo_root()
    _j_cfg, j_pilot_cfg = _load_judge_config_from_yaml(root)
    judge_inputs, _, _, _ = _load_judge_pilot_inputs(root, j_pilot_cfg)
    out_dir = Path(args.output_dir) if args.output_dir else root / "artifacts" / "human_validation"
    manifest = export_blind_worksheets(judge_inputs, out_dir, seed=int(args.seed))
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


def cmd_import_annotations(args: argparse.Namespace) -> int:
    from benchqa.validation.importer import import_human_annotations

    root = find_repo_root()
    item_map_path = (
        Path(args.item_map)
        if args.item_map
        else root / "artifacts" / "human_validation" / "annotation_item_map.jsonl"
    )
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else root / "artifacts" / "human_validation" / "imported"
    )
    report = import_human_annotations(
        input_path=Path(args.input),
        item_map_path=item_map_path,
        output_dir=out_dir,
        strict=not args.no_strict,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["imported"] else 1


def cmd_compute_agreement(args: argparse.Namespace) -> int:
    from benchqa.validation.agreement import (
        compute_human_human_agreement,
        compute_human_judge_agreement,
        load_annotations_jsonl,
    )

    recs_a = load_annotations_jsonl(Path(args.a))
    if args.mode == "human-human":
        if not args.b:
            raise ValueError("--b is required for human-human agreement.")
        recs_b = load_annotations_jsonl(Path(args.b))
        report = compute_human_human_agreement(
            recs_a, recs_b, label_a=Path(args.a).stem, label_b=Path(args.b).stem
        )
    else:
        root = find_repo_root()
        j_file = (
            Path(args.judge_file)
            if args.judge_file
            else root / "artifacts" / "judge_pilot_dev" / "judge_per_question.jsonl"
        )
        report = compute_human_judge_agreement(
            recs_a, j_file, human_label=Path(args.a).stem, judge_label="groq_judge"
        )
    if args.output:
        Path(args.output).write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def cmd_phase7c_option_c(args: argparse.Namespace) -> int:
    from benchqa.chunking.tokenizers import HuggingFaceTokenCounter
    from benchqa.experiments.phase7c_option_c import (
        CONSERVATIVE_RPD,
        MAX_LIVE_ATTEMPTS_BUDGET,
        evaluate_option_c_artifacts,
        run_option_c_dry_run,
        run_option_c_live,
        run_stage1_preflight,
    )

    root = find_repo_root()
    out_dir = Path(args.output_dir) if args.output_dir else None

    if args.mode == "evaluate":
        report = evaluate_option_c_artifacts(repo_root=root, output_dir=out_dir)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    tok = HuggingFaceTokenCounter(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    )
    if args.mode == "preflight":
        res = run_stage1_preflight(repo_root=root, ref_tokenizer=tok, output_dir=out_dir)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["context_verification_passed"] else 1
    if args.mode == "dry-run":
        res = run_option_c_dry_run(repo_root=root, ref_tokenizer=tok, output_dir=out_dir)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["dry_run_passed"] else 1
    if args.mode == "run":
        approval_path = Path(args.faculty_approval_file) if args.faculty_approval_file else None
        res = run_option_c_live(
            repo_root=root,
            ref_tokenizer=tok,
            authorize_live=bool(args.authorize_live),
            faculty_approval_path=approval_path,
            output_dir=out_dir,
            max_attempts=args.max_attempts
            if args.max_attempts is not None
            else MAX_LIVE_ATTEMPTS_BUDGET,
            rpd_limit=args.rpd_limit if args.rpd_limit is not None else CONSERVATIVE_RPD,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    raise ValueError(f"Unsupported mode: {args.mode}")


def cmd_run_phase8b(args: argparse.Namespace) -> int:
    from benchqa.analysis.phase8b import DEFAULT_PHASE8B_OUTPUT_DIR, run_phase8b_analysis

    root = find_repo_root()
    out_dir = Path(args.output_dir) if args.output_dir else root / DEFAULT_PHASE8B_OUTPUT_DIR
    manifest = run_phase8b_analysis(repo_root=root, output_dir=out_dir)
    print(
        json.dumps(
            {
                "status": "ok",
                "output_dir": str(out_dir),
                "chart_count": manifest["chart_count"],
                "deterministic_content_sha256": manifest["deterministic_content_sha256"],
                "new_api_calls": manifest["new_api_calls"],
                "groq_calls_made": manifest["groq_calls_made"],
                "judge_calls_made": manifest["judge_calls_made"],
                "elapsed_seconds": manifest["elapsed_seconds"],
            },
            indent=2,
        )
    )
    return 0


def cmd_run_analysis(args: argparse.Namespace) -> int:
    from benchqa.analysis.pipeline import run_phase8a_analysis

    root = find_repo_root()
    out_dir = (
        Path(args.output_dir)
        if args.output_dir
        else root / "artifacts" / "phase8a_research_analysis"
    )
    manifest = run_phase8a_analysis(repo_root=root, output_dir=out_dir)
    print(
        json.dumps(
            {
                "status": "ok",
                "output_dir": str(out_dir),
                "chart_count": manifest["chart_count"],
                "source_artifact_count": manifest["source_artifact_count"],
                "elapsed_seconds": manifest["elapsed_seconds"],
                "new_api_calls": manifest["new_api_calls"],
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="benchqa", description="BenchQA CLI (Phases 1-6)")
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

    p_emb = sub.add_parser("embed-chunks", help="Build cached CPU embeddings for saved chunks")
    p_emb.add_argument(
        "--strategy",
        choices=["fixed_size", "section_aware", "semantic", "all"],
        default="all",
    )
    p_emb.add_argument("--chunks-dir", default=None)
    p_emb.add_argument("--cpu-threads", type=int, default=None)
    p_emb.add_argument("--batch-size", type=int, default=None)
    p_emb.add_argument("--no-cache", action="store_true")
    p_emb.add_argument("--quiet", action="store_true")
    p_emb.set_defaults(func=cmd_embed_chunks)

    p_idx = sub.add_parser("build-indexes", help="Build persistent BM25 metadata and FAISS indexes")
    p_idx.add_argument(
        "--strategy",
        choices=["fixed_size", "section_aware", "semantic", "all"],
        default="all",
    )
    p_idx.add_argument("--chunks-dir", default=None)
    p_idx.add_argument("--cpu-threads", type=int, default=None)
    p_idx.add_argument("--batch-size", type=int, default=None)
    p_idx.add_argument("--no-cache", action="store_true")
    p_idx.add_argument("--quiet", action="store_true")
    p_idx.set_defaults(func=cmd_build_indexes)

    p_ret = sub.add_parser("retrieve", help="Retrieve chunks for a single real dev question")
    p_ret.add_argument(
        "--strategy", choices=["fixed_size", "section_aware", "semantic"], required=True
    )
    p_ret.add_argument("--method", choices=["bm25", "dense", "hybrid"], required=True)
    p_ret.add_argument("--paper-id", required=True)
    p_ret.add_argument("--question-id", default="adhoc_query")
    p_ret.add_argument("--query", required=True)
    p_ret.add_argument("--top-k", type=int, default=5)
    p_ret.add_argument("--cpu-threads", type=int, default=None)
    p_ret.add_argument("--batch-size", type=int, default=None)
    p_ret.set_defaults(func=cmd_retrieve)

    p_evr = sub.add_parser("eval-retrieval", help="Evaluate retrieval matrix on dev split only")
    p_evr.add_argument("--split", choices=["dev"], default="dev")
    p_evr.add_argument(
        "--strategy",
        choices=["fixed_size", "section_aware", "semantic", "all"],
        default="all",
    )
    p_evr.add_argument(
        "--method",
        choices=["bm25", "dense", "hybrid", "all"],
        default="all",
    )
    p_evr.add_argument("--top-k", default=None, help="Comma-separated K values, e.g. 3,5,8,10")
    p_evr.add_argument("--limit-papers", type=int, default=None)
    p_evr.add_argument("--limit-questions", type=int, default=None)
    p_evr.add_argument("--cpu-threads", type=int, default=None)
    p_evr.add_argument("--batch-size", type=int, default=None)
    p_evr.add_argument("--output-dir", default=None)
    p_evr.add_argument("--no-cache", action="store_true")
    p_evr.add_argument("--quiet", action="store_true")
    p_evr.set_defaults(func=cmd_eval_retrieval)

    p_vidx = sub.add_parser("validate-indexes", help="Validate persisted BM25 and FAISS indexes")
    p_vidx.add_argument("--index-dir", default=None)
    p_vidx.add_argument(
        "--eval-deep",
        action="store_true",
        help="Deep audit of 720 eval FAISS + 144 BM25 indexes",
    )
    p_vidx.set_defaults(func=cmd_validate_indexes)

    p_rstats = sub.add_parser("retrieval-stats", help="Display retrieval matrix summary metrics")
    p_rstats.add_argument("--summary-file", default=None)
    p_rstats.set_defaults(func=cmd_retrieval_stats)

    p_lmod = sub.add_parser("list-models", help="List verified embedding model profiles")
    p_lmod.set_defaults(func=cmd_list_models)

    p_imod = sub.add_parser("inspect-model", help="Inspect one embedding model profile")
    p_imod.add_argument("alias")
    p_imod.set_defaults(func=cmd_inspect_model)

    p_dmod = sub.add_parser("download-model", help="Download approved safetensors model weights")
    p_dmod.add_argument("alias")
    p_dmod.set_defaults(func=cmd_download_model)

    p_cmp = sub.add_parser(
        "compare-embeddings", help="Run controlled multi-embedding dev comparison"
    )
    p_cmp.add_argument("--split", choices=["dev"], default="dev")
    p_cmp.add_argument("--models", default="all", help="Comma-separated aliases or 'all'")
    p_cmp.add_argument("--top-k", default=None)
    p_cmp.add_argument("--limit-papers", type=int, default=None)
    p_cmp.add_argument("--limit-questions", type=int, default=None)
    p_cmp.add_argument("--cpu-threads", type=int, default=None)
    p_cmp.add_argument("--batch-size", type=int, default=None)
    p_cmp.add_argument("--output-dir", default=None)
    p_cmp.add_argument("--no-cache", action="store_true")
    p_cmp.add_argument("--quiet", action="store_true")
    p_cmp.set_defaults(func=cmd_compare_embeddings)

    p_cg = sub.add_parser("check-gemini", help="Verify GEMINI_API_KEY presence and live model")
    p_cg.set_defaults(func=cmd_check_gemini)

    p_ig = sub.add_parser("inspect-generation", help="Inspect generation config and prompt hash")
    p_ig.set_defaults(func=cmd_inspect_generation)

    p_ep = sub.add_parser("estimate-pilot", help="Estimate dev pilot requests and token budget")
    p_ep.set_defaults(func=cmd_estimate_pilot)

    p_rp = sub.add_parser("run-pilot", help="Run genuine Gemini dev generation pilot")
    p_rp.add_argument("--smoke-one", action="store_true", help="Run a single real request first")
    p_rp.add_argument("--limit", type=int, default=None)
    p_rp.add_argument("--max-requests", type=int, default=None)
    p_rp.add_argument("--prompt-version", default=None)
    p_rp.add_argument("--top-k", type=int, default=None)
    p_rp.add_argument("--rpd-limit", type=int, default=None)
    p_rp.add_argument("--output-dir", default=None)
    p_rp.add_argument("--no-cache", action="store_true")
    p_rp.set_defaults(func=cmd_run_pilot)

    p_au = sub.add_parser("api-usage", help="Display SQLite API request and token usage ledger")
    p_au.add_argument("--provider", default=None)
    p_au.set_defaults(func=cmd_api_usage)

    p_cgr = sub.add_parser("check-groq", help="Verify GROQ_API_KEY presence and live judge model")
    p_cgr.set_defaults(func=cmd_check_groq)

    p_ijd = sub.add_parser("inspect-judge", help="Inspect judge config, rubric, and prompt hash")
    p_ijd.set_defaults(func=cmd_inspect_judge)

    p_ejd = sub.add_parser("estimate-judge", help="Estimate judge requests and token budget")
    p_ejd.set_defaults(func=cmd_estimate_judge)

    p_rjd = sub.add_parser("run-judge", help="Run genuine Groq faithfulness judge pilot")
    p_rjd.add_argument("--smoke-one", action="store_true", help="Run a single real request first")
    p_rjd.add_argument("--limit", type=int, default=None)
    p_rjd.add_argument("--max-requests", type=int, default=None)
    p_rjd.add_argument("--rpd-limit", type=int, default=None)
    p_rjd.add_argument("--source-generation-dir", default=None)
    p_rjd.add_argument("--output-dir", default=None)
    p_rjd.add_argument("--no-cache", action="store_true")
    p_rjd.set_defaults(func=cmd_run_judge)

    p_ju = sub.add_parser("judge-usage", help="Display SQLite Groq judge usage ledger")
    p_ju.set_defaults(func=cmd_judge_usage)

    p_ea = sub.add_parser(
        "export-annotations", help="Export blind randomized human-annotation worksheets"
    )
    p_ea.add_argument("--output-dir", default=None)
    p_ea.add_argument("--seed", type=int, default=42)
    p_ea.set_defaults(func=cmd_export_annotations)

    p_ia = sub.add_parser("import-annotations", help="Validate and import genuine human labels")
    p_ia.add_argument("--input", required=True)
    p_ia.add_argument("--item-map", default=None)
    p_ia.add_argument("--output-dir", default=None)
    p_ia.add_argument("--no-strict", action="store_true")
    p_ia.set_defaults(func=cmd_import_annotations)

    p_ca = sub.add_parser("compute-agreement", help="Compute human-human or human-judge agreement")
    p_ca.add_argument("--mode", choices=["human-human", "human-judge"], required=True)
    p_ca.add_argument("--a", required=True, help="First imported annotator JSONL file")
    p_ca.add_argument("--b", default=None, help="Second annotator JSONL (for human-human)")
    p_ca.add_argument("--judge-file", default=None)
    p_ca.add_argument("--output", default=None)
    p_ca.set_defaults(func=cmd_compute_agreement)

    p_an = sub.add_parser(
        "run-analysis", help="Run offline Phase 8A research analysis and export charts/JSON"
    )
    p_an.add_argument("--output-dir", default=None)
    p_an.set_defaults(func=cmd_run_analysis)

    p_p7cc = sub.add_parser(
        "phase7c-option-c",
        help="Phase 7C-C (Option C) offline preflight/dry-run/evaluate and gated Stage 2 runner",
    )
    p_p7cc.add_argument(
        "--mode",
        choices=["preflight", "dry-run", "run", "evaluate"],
        default="preflight",
    )
    p_p7cc.add_argument("--authorize-live", action="store_true")
    p_p7cc.add_argument("--faculty-approval-file", default=None)
    p_p7cc.add_argument("--max-attempts", type=int, default=None)
    p_p7cc.add_argument("--rpd-limit", type=int, default=None)
    p_p7cc.add_argument("--output-dir", default=None)
    p_p7cc.set_defaults(func=cmd_phase7c_option_c)

    p_p8b = sub.add_parser(
        "run-phase8b",
        help="Run offline Phase 8B research analysis and export charts/dashboard v2",
    )
    p_p8b.add_argument("--output-dir", default=None)
    p_p8b.set_defaults(func=cmd_run_phase8b)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
