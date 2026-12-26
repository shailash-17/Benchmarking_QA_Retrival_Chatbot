# BenchQA — Benchmarking Retrieval for Scientific-Paper QA

**BenchQA** is a reproducible, CPU-only research platform for evaluating retrieval-augmented question answering (RAG) over scientific papers using the real **QASPER** (`allenai/qasper`) dataset. It combines controlled single-factor retrieval benchmarking, objective end-to-end answer-quality evaluation (**Option C**), independent development-stage human–judge validation audits, deterministic vector chart generation, a read-only FastAPI backend (`v0.10.3`), and an interactive React + Vite + TypeScript + Tailwind CSS + Recharts dashboard.

> **Final Local Status (`main`, Phase 11 Release Preparation COMPLETE — Local Only):**  
> - **Frozen Retrieval (`n = 400` primary eligible):** Complete (`Phase 7A` + `Phase 7A.1` full-depth matched-token-budget amendment, `864` validated CPU indexes).  
> - **End-to-End Objective QA (`Phase 7C-C · Option C`, `n = 96` × `3` configs):** **`288 / 288` completed** on `gemini-3.5-flash-lite` (`311/332` attempts, `23` transient retries, `801,500` successful tokens, est. **`$0.00`** Free-tier spend).  
> - **Automated Faithfulness:** Explicitly **`NOT_EVALUATED` (`null`)** — historical development judge validation (`K=5`, `K=8`, `Supervised`) yielded **`INCONCLUSIVE`** reliability.  
> - **Dashboard & Visual Acceptance (`Phase 10.3 / 10.4`):** **PASS** across all `8` routes at desktop (`1440×900`), tablet (`768×1024`), and mobile (`390×844`), `27` allowlisted SVGs, `27` archived PNGs, `0` console/network/CORS errors, `0` npm vulnerabilities.  
> - **License & Public Release:** Recommended **MIT** or **Apache-2.0** ([docs/licensing_review.md](docs/licensing_review.md)) — **awaiting owner approval**. No remote push performed.

---

## Key Research Findings

### Full Frozen Retrieval Benchmark (`n = 400` primary retrieval-eligible, `within_paper`, `K=8`)
- **Chunking (`Study A`, Dense MiniLM):** Fixed-size leads at fixed `K=8` (`Recall@8 = 0.8379`, `MRR@8 = 0.5324`) over section-aware (`0.6782`) and semantic (`0.7318`). Under **Phase 7A.1 full-depth matched token budgets (`1024/2048/3072`)**, **semantic** leads observed paragraph recall (`0.8491` at `2048`) while **section-aware** leads character-weighted coverage (`0.7917` at `2048`) — demonstrating that fixed-K comparisons confound chunk count with token budget.
- **Retrieval (`Study B`, Fixed-size `v1.1.0`, `K=8`):** **Hybrid RRF** observes the highest `Recall@8` (**`0.8512`**, coverage `0.7670`), **MiniLM Dense** observes the highest `MRR@8` (**`0.5324`**, `Recall@8 = 0.8379`, fastest search `0.1995 ms`), and **BM25** scores `Recall@8 = 0.7778` (`MRR@8 = 0.4081`). Pairwise `Hybrid RRF − MiniLM Dense` 95% CIs **strictly cross zero** (`Recall@8 [-0.0184, +0.0446]`, `MRR@8 [-0.0432, +0.0231]`). Both outperform BM25.
- **Embeddings (`Study C`, CPU-only, `K=8`):** `all-MiniLM-L6-v2` (`0.8379`, `607.5 s`, windowed `3,204/3,352`), `bge-small-en-v1.5` (`0.8334`, `2,334.8 s`, `0` windowed), `gte-small` (`0.8109`, `1,019.3 s`, `0` windowed). Overlapping CIs do not prove equivalence.
- **Top-K Sensitivity (`Study D`):** Steep early recall gains from `K=3 → 5 → 8` taper beyond `K=8` relative to added context tokens.

### End-to-End Objective Evaluation (`Phase 7C-C · Option C`, `n = 96`/config: `80` answerable, `16` unanswerable)
| Config | `Recall@8` (`n=80`) | `MRR@8` | `EM` (`n=80`) | `Token F1` (`n=80`) | `Yes/No Acc` (`n=20`) | Ans. Abst. (`n=80`) | Unans. Abst. (`n=16`) | Cit. Valid (Ans. / All) | Faithfulness |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C1_bm25_k8` | `0.7545` | `0.3942` | `0.0250` | `0.1738` | `0.5000` | `0.2750` | `0.5625` | `0.9138` / `0.9231` | `NOT_EVALUATED` |
| `C2_dense_minilm_k8` | `0.8634` | `0.5364` | `0.0125` | `0.1771` | `0.3500` | `0.2625` | `0.6250` | `0.9831` / `0.9846` | `NOT_EVALUATED` |
| `C3_hybrid_rrf_k8` | `0.8450` | `0.5106` | `0.0125` | `0.1837` | `0.4500` | `0.2375` | `0.5625` | `0.9672` / `0.9706` | `NOT_EVALUATED` |

- **All pairwise 95% paper-clustered bootstrap CIs (`2,000` resamples, `seed = 42`, unadjusted) for end-to-end EM and Token F1 include zero** — no overall winning configuration is claimed.
- **Yes/No vs EM:** Verbose full-sentence grounded answers (`10–84` words, median `34`) fail strict normalized EM (`0.0000`) even when leading polarity matches (`10/20`, `7/20`, `9/20`).
- **4-Tier Gap Audit:** Dense & hybrid cut zero-recall items (`15 → 7`) vs BM25, yet `36–42` full-recall answers still show low lexical overlap (low Token F1 ≠ hallucination; citation validity ≠ factual entailment).

---

## Architecture & Repository Layout

```text
scientific_paper_qa/
├── configs/                 # base.yaml, benchmark.yaml, chunking.yaml, retrieval.yaml, embedding_models.yaml, providers.yaml
├── src/benchqa/
│   ├── ingestion/           # Real allenai/qasper Parquet loader
│   ├── corpus/ & benchmark/ # Deterministic 180-paper corpus & frozen 36/144 dev/eval split
│   ├── chunking/            # fixed_size, section_aware, semantic (v1.1.0, 100% source coverage)
│   ├── embeddings/          # CPU Sentence-Transformers wrapper w/ token-safe windowing & disk cache
│   ├── retrieval/           # BM25, FAISS IndexFlatIP dense, Hybrid RRF
│   ├── generation/          # Locked Gemini adapter, cache, rate limiter (rolling 24h), pre-invoke ledger
│   ├── evaluation/          # Recall@K, MRR, EM, Token F1, judge prompts v1/v2/v3
│   ├── validation/          # Blind XLSX/CSV worksheets & statistical agreement audit
│   ├── experiments/         # Phase 7A, 7A.1, 7C-C (Option C) gated runner & evaluation
│   ├── analysis/            # Phase 8A & 8B offline pipelines + pure-Python vector SVG generator
│   └── api/                 # Read-only FastAPI v0.10.3 (19 OpenAPI paths, 27 allowlisted SVGs)
├── frontend/                # React 18 + Vite 6 + TypeScript + Tailwind 3 + Recharts 2 (8 routes)
├── tests/                   # 136 backend pytest tests + 10 frontend Vitest tests
├── docs/                    # Protocols, audits, guides, licensing, artifact inventory, demo checklist
└── scripts/                 # start_benchqa.ps1 local helper
```

---

## Quick Start (Localhost Offline, `$0.00`)

```powershell
# 1. Python setup (CPU-only PyTorch FIRST)
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -e ".[chunking,retrieval,llm,api,dev]"
.venv\Scripts\python.exe -m pip check

# 2. Frontend setup
Set-Location frontend
npm ci
Set-Location ..

# 3. Start Backend (Terminal 1 — 127.0.0.1:8000, read-only DB, offline HF cache)
$env:HF_HOME = "C:\Users\Shailash\Downloads\scientific_paper_qa\models\hf_cache"
$env:HF_HUB_OFFLINE = "1"
.venv\Scripts\python.exe -m uvicorn benchqa.api.app:app --host 127.0.0.1 --port 8000

# 4. Start Dashboard (Terminal 2 — http://127.0.0.1:5173)
Set-Location frontend
npm run dev
```

*(Live AI generation is disabled by default; zero API keys are exposed to the browser.)*

---

## Key Documentation
- [docs/reproducibility_guide.md](docs/reproducibility_guide.md) — offline rebuilds, pinned SHA-256 hashes, optional gated live generation.
- [docs/licensing_review.md](docs/licensing_review.md) — QASPER (CC BY 4.0), embedding models, dependencies, **MIT / Apache-2.0** recommendation.
- [docs/release_artifact_inventory.md](docs/release_artifact_inventory.md) — safe public release inclusions vs strictly excluded files.
- [docs/demo_and_release_checklist.md](docs/demo_and_release_checklist.md) — 5-minute demo script & final release checklist.
- [docs/phase7c_option_c_protocol.md](docs/phase7c_option_c_protocol.md) — prospective Option C methodological amendment.
- [docs/phase10_3_dashboard_integration.md](docs/phase10_3_dashboard_integration.md) & [docs/phase10_4_visual_acceptance.md](docs/phase10_4_visual_acceptance.md) — API v0.10.3 & browser acceptance records.
- [docs/frontend_guide.md](docs/frontend_guide.md) — dashboard routes & startup instructions.
- [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) — completed phased roadmap.

---

## Major Limitations
1. **Faithfulness Not Evaluated:** Under approved Option C, automated faithfulness, supported-answer coverage, and judge-based abstention appropriateness are **`NOT_EVALUATED` (`null`)**. Historical development judge validation (`K=5`, `K=8`, `Supervised`) yielded **`INCONCLUSIVE`** reliability.
2. **Verbal Faculty Approval:** Stage 2 proceeded under owner-reported verbal approval from Ms. Nikita Nikita (`2026-12-26`, recorded by Chandan N; no written evidence supplied).
3. **Metric & Scope Boundaries:** Lexical EM/Token F1 penalize verbose grounded answers and valid paraphrases; citation validity checks chunk membership only (not factual entailment); pairwise CIs are unadjusted; single dataset (`180` English NLP QASPER papers) & single generator (`gemini-3.5-flash-lite`).
4. **License Pending:** Final `LICENSE` file awaits project-owner choice between **MIT** and **Apache-2.0**.

---

## License
Proposed copyright holder: **`Copyright (c) 2026 BenchQA Contributors`**. **MIT License finalization PENDING explicit contributor & institutional authorization** (no `LICENSE` file created yet; see [docs/licensing_review.md](docs/licensing_review.md)). QASPER retains **CC BY 4.0** attribution; underlying arXiv papers retain authors' rights and are not redistributed in Git.

A sanitized, gitignored aggregate release bundle (`artifacts/release_bundle_v1.zip`, `38` files, `27` SVGs, SHA-256 `3570b7ca543139a9b6cd02e2bb54e0953a2531df8b499ca660a1f8621a528cde`) is available locally for clean-clone read-only inspection (interactive `/sandbox` and `/api/benchmark/papers` require the offline corpus rebuild in [docs/reproducibility_guide.md](docs/reproducibility_guide.md)).
