# BenchQA — Licensing & Attribution Review

> **Status:** **PENDING EXPLICIT CONTRIBUTOR & INSTITUTIONAL AUTHORIZATION.** Proposed copyright line: **`Copyright (c) 2026 BenchQA Contributors`**. No `LICENSE` file has been created yet; authorization must be explicitly confirmed before finalizing MIT License and publishing publicly.

## 1. Codebase License Recommendation
- **Recommended:** **MIT License** (simple, permissive, compatible with all core dependencies below, widely used for academic research tooling) **or Apache-2.0** (adds explicit patent grant).
- **Important scope note:** Any chosen code license applies **only** to BenchQA source code, tests, scripts, and original documentation — **not** to QASPER paper text, third-party model weights, or external API outputs.

## 2. Dataset Attribution & Rights
| Dataset | Source | License / Conditions | Release Guidance |
| --- | --- | --- | --- |
| **QASPER** | `allenai/qasper` (Parquet) | **CC BY 4.0** (dataset annotations; underlying arXiv papers retain authors' / arXiv licenses) | **Do NOT redistribute raw/full paper texts in Git.** Provide scripts/CLI (`build-corpus`, `build-benchmark`) so users download directly from Hugging Face Hub with proper attribution (Dasigi et al., NAACL 2021). |

## 3. Pinned Embedding Models (`configs/embedding_models.yaml`)
| Alias | Hugging Face Model | Revision SHA | License | Redistribution |
| --- | --- | --- | --- | --- |
| `minilm_l6_v2` | `sentence-transformers/all-MiniLM-L6-v2` | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` | **Apache-2.0** | Excluded from Git (`models/` gitignored); downloaded via Hub |
| `bge_small_en_v1_5` | `BAAI/bge-small-en-v1.5` | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` | **MIT** | Excluded from Git (`models/` gitignored); downloaded via Hub |
| `gte_small` | `thenlper/gte-small` | `17e1f347d17fe144873b1201da91788898c639cd` | **MIT** | Excluded from Git (`models/` gitignored); downloaded via Hub |

## 4. Core Software Dependencies
- **Python (permissive):** FastAPI (MIT), Uvicorn (BSD-3-Clause), Pydantic (MIT), PyTorch CPU (BSD-3-Clause), Transformers (Apache-2.0), Sentence-Transformers (Apache-2.0), FAISS-CPU (MIT), Rank-BM25 (Apache-2.0), Hugging Face Datasets (Apache-2.0), `google-genai` (Apache-2.0), `groq` (Apache-2.0), `openpyxl` (MIT), `pytest` (MIT), `ruff` (MIT).
- **Frontend (permissive):** React 18 (MIT), Vite 6 (MIT), React Router 7 (MIT), Tailwind CSS 3 (MIT), Recharts 2 (MIT), Lucide React (ISC), TypeScript (Apache-2.0), Vitest 4 (MIT), jsdom 31 (MIT).
- **Cloud API Terms:** Outputs from `gemini-3.5-flash-lite` (Google AI Studio Free tier) and `openai/gpt-oss-120b` (Groq Free tier) are subject to respective provider terms and are kept out of public Git (`data/`, `artifacts/`, `cache/` gitignored).

## 5. Required Owner Action Before Publication
Choose either **MIT** or **Apache-2.0**, confirm copyright holder line, and authorize adding `LICENSE` plus updating `pyproject.toml` `license` metadata before any public repository release.
