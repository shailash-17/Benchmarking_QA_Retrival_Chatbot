# BenchQA — Frontend Dashboard Guide (`v0.10.3`)

> **Localhost Research Dashboard.** React + Vite + TypeScript + Tailwind CSS + Recharts connected read-only to the BenchQA FastAPI backend (`http://127.0.0.1:8000`). **Zero hardcoded metrics, zero simulated scores, zero browser-side AI API keys.**

---

## 1. Architecture & Directory Layout

```text
frontend/
├── .env.example                  # Non-secret API URL & timeout defaults
├── index.html                    # Clean app entry (no external CDNs)
├── package.json / package-lock.json
├── tailwind.config.js / postcss.config.js / vite.config.ts
├── tsconfig.json / tsconfig.app.json / eslint.config.js
└── src/
    ├── api/client.ts             # Typed fetch wrapper, AbortController, read cache, errors
    ├── components/               # Reusable cards, badges, tooltips, table, CI forest plot
    ├── hooks/useApiData.ts       # Abort-safe loading/error/manual-retry hook
    ├── layouts/DashboardLayout.tsx # Responsive navy sidebar + status header
    ├── pages/                    # Lazy-loaded research views (8 routes)
    ├── styles/index.css          # Tailwind base + accessible focus states
    ├── test/                     # Vitest + React Testing Library isolated tests
    ├── types/api.ts              # Strict TypeScript interfaces matching FastAPI OpenAPI
    └── utils/                    # Formatters, CI interpreter, CSV export, safe Markdown
```

## 2. Dashboard Pages

1. **Research Overview (`/`):** Corpus/split counts, eligibility, pipeline status, Retrieval highlights, answer-type distribution, SQLite cache ledger snapshot, and methodology summary.
2. **Retrieval Comparison (`/retrieval`):** Controlled Study B (`BM25` / `Dense` / `Hybrid RRF`), answer-type `K=8` breakdown, filterable & sortable 28-row table with CSV export, and paired bootstrap 95% CI forest plot.
3. **Chunking Analysis (`/chunking`):** Authoritative Phase 7A.1 full-depth matched token-budget view (`1024`, `2048`, `3072`) with optional overlay of superseded historical `top_10`-capped results, plus fixed-K (`3`, `5`, `8`, `10`) toggle.
4. **Embeddings & Efficiency (`/embeddings`):** `all-MiniLM-L6-v2` vs `bge-small-en-v1.5` vs `gte-small` retrieval quality, Pareto scatter (offline CPU embedding minutes vs Recall@8), windowing counts, Top-K scaling curve, and marginal recall per 1k tokens.
5. **Human Validation (`/validation`):** Separate `G0 K=5 (v3)`, `G1 K=5 challenge (v3)`, and `Fresh K=8 (v1)` cohorts with prominent **`INCONCLUSIVE — provisional automated judge`** warning, union-class Macro F1 sensitivity analysis, `Undefined` Kappa handling, and provenance disclosures (zero raw private comments).
6. **End-to-End Experiments (`/experiments`):** Completed Phase 7C-C (Option C) results (`288/288` jobs on `gemini-3.5-flash-lite`, `311` attempts, `23` retries, `801,500` successful tokens, `$0.00` estimated spend): objective metrics table, answer-type filter (`unanswerable` EM/F1 shown as `N/A`), citation integrity audit (answerable vs all-substantive, non-entailment disclaimer), 4-tier retrieval–answer gap chart, paired bootstrap 95% CI forest plot, and latency/token table. Automated faithfulness, supported-answer coverage, and judge-based abstention appropriateness remain **`NOT EVALUATED` (`null`)**.
7. **QA Retrieval Sandbox (`/sandbox`):** Searchable `dev`-only paper selector (`36` papers), chunking/method/embedding/K controls with incompatible combos disabled, single-flight anti-duplicate guard, explicit monotonic latency breakdown (`queue_wait`, `model_load`, `query_embedding`, `index_load`, `search`, `end_to_end`), and disabled `Generate Answer` control.
8. **Charts & Findings (`/reports`):** Interactive gallery of `27` allowlisted pure-Python SVG figures (`15` final Phase 8B + `12` historical Phase 8A, safe `<img>` rendering + SVG download) and pure-React safe Markdown tabs for `final_research_findings.md`, `research_limitations.md`, and historical `phase8a_research_findings.md`.

## 3. Environment Configuration

Copy `frontend/.env.example` to `frontend/.env.local` if you need custom ports or timeouts:

```env
VITE_API_BASE_URL=http://127.0.0.1:8000
VITE_API_TIMEOUT_MS=15000
VITE_RETRIEVAL_TIMEOUT_MS=120000
```

Never add `GEMINI_API_KEY` or `GROQ_API_KEY` to any `VITE_*` variable.

## 4. Exact Windows Startup Commands (Two PowerShell Terminals)

**Terminal 1 — FastAPI Backend (`127.0.0.1:8000`):**
```powershell
$env:HF_HOME = "C:\Users\Shailash\Downloads\scientific_paper_qa\models\hf_cache"
$env:HF_HUB_OFFLINE = "1"
.venv\Scripts\python.exe -m uvicorn benchqa.api.app:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — React Vite Dashboard (`http://127.0.0.1:5173`):**
```powershell
cd frontend
npm install   # only needed on first run
npm run dev
```

To **stop** either server, press `Ctrl+C` in its PowerShell terminal. To **restart**, re-run the command above.

Optional helper script: run `.\scripts\start_benchqa.ps1` to view instructions or open both commands manually (no background services or Windows startup tasks are created).

## 5. Production Build & Automated Checks

```powershell
cd frontend
npm run typecheck
npm run lint
npm run test
npm run build
```

## 6. Offline Limitations & Security Notes

- **Live AI generation disabled:** `POST /api/demo/qa` returns `503 live_generation_disabled`. Evidence retrieval works completely offline on CPU (`$0.00`).
- **Cold dense retrieval:** The first `Dense` or `Hybrid` query after backend startup initializes the local SentenceTransformer model (`~17–49 s` on CPU depending on disk cache warmth); warm calls complete in `~30 ms`.
- **No public deployment:** Local prototype binds to loopback only (`127.0.0.1`) with no authentication.
- **Future Phase 7C integration:** Once authorized and executed, update the dashboard artifact export (`benchqa run-analysis`) and `/api/experiments/phase7c` will populate all null-aware cards automatically without changing the frontend architecture.

## 7. Troubleshooting

- **"Backend offline" badge:** Confirm Terminal 1 is running on `127.0.0.1:8000` and check `http://127.0.0.1:8000/api/health`.
- **CORS error in browser:** Ensure Vite is opened via `http://127.0.0.1:5173` or `http://localhost:5173` (the exact allowlist in `configs/base.yaml`).
- **Sandbox retrieval timeout:** First dense load may take longer on constrained laptops; increase `VITE_RETRIEVAL_TIMEOUT_MS` if needed. Requests are intentionally never auto-retried.
- **Incompatible embedding disabled:** `bge-small-en-v1.5` and `gte-small` dev FAISS indexes exist only for `fixed_size`; switch strategy to `fixed_size` or model to `all-MiniLM-L6-v2`.
