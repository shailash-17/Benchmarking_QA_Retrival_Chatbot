# BenchQA — Phase 9 (FastAPI) & Phase 10 (React Dashboard) Parallel Architecture Plan

> **Strict Integrity Rule:** Production API and dashboard must render **ONLY verified records from SQLite and persisted artifact JSON/CSV files**. **Zero hardcoded scores, zero simulated data, zero fabricated placeholders.** Pending Phase 7C / human-validation sections display honest structured `pending` states.

---

## 1. Phase 9 — FastAPI Backend (`src/benchqa/api/`)

### Database & Artifact Access Architecture (Strictly Read-Only for Production UI)
- `src/benchqa/api/repository.py` — read-only SQLite connection (`mode=ro`) over `data/benchqa.db` + cached, SHA-256-verified loader over `artifacts/` (`frozen_retrieval_phase7a/`, `frozen_retrieval_phase7a1_matched_budget/`, `phase7b2_k8_dev_pilot/`, `human_validation_k8_results_v1/`, `human_validation_results_v{1,2,3}/`, and `phase7c_*` once present).
- `src/benchqa/api/schemas.py` — strict Pydantic response models carrying `status: "completed" | "pending" | "inconclusive"`, `source_artifact`, `artifact_sha256`, `denominator`, and `split` (`"dev"` vs. `"eval"`).
- CORS restricted to `configs/base.yaml` (`http://localhost:5173`, `http://127.0.0.1:5173`). Zero API keys exposed to frontend.

### Endpoint Specifications
| Method & Path | Purpose | Immediate Status |
| --- | --- | --- |
| `GET /api/health` | Service status, benchmark ID/hash, index validity flag, DB counts | **Ready now** |
| `GET /api/benchmark/summary` | `qasper_en_180_v1` split counts, eligibility, answer types | **Ready now** |
| `GET /api/retrieval/primary` | 10 primary controlled study rows (`Study A–D`) + bootstrap CIs | **Ready now** |
| `GET /api/retrieval/extended` | Full 28 config × `K` matrix with filter params (`strategy`, `method`, `embedding`, `k`) | **Ready now** |
| `GET /api/retrieval/matched-budget` | Original (`top_10`-cap) vs. Phase 7A.1 full-depth matched-token-budget + CIs | **Ready now** |
| `GET /api/retrieval/breakdowns` | Answer-type (`K=8`) & per-paper distributions + compute/latency stats | **Ready now** |
| `GET /api/validation/summary` | Separate `K=5` (`v1`/`v2`/`v3`) and `K=8` (`v1` `INCONCLUSIVE`) audits + sensitivity Macro F1 | **Ready now** |
| `GET /api/experiments/phase7c` | Returns `{status: "pending", protocol_locked: true, ready_contexts: 288}` until Phase 7C artifacts exist | **Honest pending** |
| `GET /api/demo/papers` | List `dev` papers available for interactive within-paper retrieval demo | **Ready now** |
| `POST /api/demo/retrieve` | Live **local CPU** within-paper retrieval (`BM25` / `MiniLM Dense` / `Hybrid RRF`, `K` selectable, **no LLM cost, no gold leakage**) | **Ready now** |
| `POST /api/demo/qa` | Optional Gemini-grounded QA demo (disabled by default behind explicit env flag; returns `503` if disabled/quota-capped) | **Gated** |

---

## 2. Phase 10 — React + Vite + Tailwind + Recharts Dashboard (`frontend/`)

### Component Architecture
- `AppLayout` + `StatusBanner` (displays benchmark hash `06da352d...`, `CPU-only`, `$0.00`, and clear `Provisional Judge / Phase 7C Pending` badge).
- **Tab 1 — Overview & Benchmark:** Split counts (`36` dev / `144` eval papers, `400` eligible + `70` undefined), integrity hashes, API ledger snapshot (`128` Gemini / `111` Groq).
- **Tab 2 — Controlled Retrieval Studies (`Phase 7A`):** Interactive filters (`Study A–D`, metric selector, `K`), Recharts grouped bar charts with **bootstrap 95% CI error bars**, sortable 28-row matrix.
- **Tab 3 — Matched Token Budget (`Phase 7A.1 Amendment`):** Side-by-side toggle comparing original `top_10`-capped vs. full-depth corrected results, utilization bar chart, and clear *"post-execution amendment"* disclosure banner.
- **Tab 4 — Compute & Latency Pareto:** Scatter plots (Recall@8 vs. embedding seconds / search ms/Q) and disk cache breakdown.
- **Tab 5 — Validation & Judge Audit:** Separate cards for `K=5` (`v1`/`v2`/`v3`) and `K=8` (`INCONCLUSIVE`), confusion-matrix heatmaps, Macro F1 reference-vs-union sensitivity comparison, and explicit provenance warnings.
- **Tab 6 — Phase 7C End-to-End QA:** Honest **Pending State Panel** showing the locked `96`-Q × `3`-config protocol, `288/288` ready contexts, and zero simulated scores — automatically lights up once real Phase 7C JSON artifacts land.
- **Tab 7 — Live Paper Retrieval Sandbox:** Choose a `dev` paper, type a question, switch `BM25` / `Dense` / `Hybrid RRF` & `K`, inspect ranked chunks with section paths and scores (**zero gold answers leaked**).

### Recommended Parallel Development Sequence
1. **Now (Zero API calls, parallel to mentor review):** Build `src/benchqa/analysis/retrieval_summary.py` → **Phase 9 FastAPI** (read-only endpoints + tests) → **Phase 10 React Dashboard** (wired to real Phase 7A/7A.1/7B.3 JSONs + honest pending states for Phase 7C).
2. **In parallel (Human track):** Faculty mentor reviews the `docs/supervised_human_audit_plan.md` (`n=24` cached `dev` items, `0` API calls) and decides whether to run a supervised audit before/alongside Phase 7C.
3. **Upon explicit approval:** Execute **Phase 7C** (`96 × 3 = 288` unique ordered `K=8` calls, `~6–7` UTC days free tier, `\$0.00`), then Phase 8 end-to-end analysis automatically populates Tab 6 of the dashboard!
