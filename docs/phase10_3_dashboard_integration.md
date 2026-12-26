# BenchQA — Phase 10.3: Final FastAPI & React Dashboard Integration

## Summary
Integrated Phase 8B's schema `2.0.0` dashboard artifact (`artifacts/phase8b_final_research_analysis/dashboard_data/benchqa_dashboard_v2.json`), 15 final research SVG figures, and Phase 7C-C (Option C) objective end-to-end results into the existing FastAPI backend (`v0.10.3`) and React + Vite + TypeScript + Tailwind + Recharts dashboard.

## Backend Changes (`v0.10.3`)
- `src/benchqa/api/config.py` — bumped `API_VERSION = "0.10.3"`, added `analysis_v2_dir`.
- `src/benchqa/api/services/artifacts.py` — added `ALLOWLISTED_CHARTS_V2` (`15` final Phase 8B SVGs alongside `12` historical Phase 8A SVGs = `27` total), strict `get_dashboard_v2()` schema validation (rejects corrupt JSON, missing keys, non-`2.0.0` schema, or non-`null` faithfulness fields with no silent fallback), `get_findings_markdown(version="v2"|"v1")`, and `get_limitations_markdown()`.
- `src/benchqa/api/schemas.py` — extended `Phase7CStatusResponse` and added `group` to `ChartItem`.
- `src/benchqa/api/routers/health.py` — added `GET /api/dashboard/v2`; updated `GET /api/health` and `GET /api/experiments/phase7c` to serve validated `v2` data with explicit `NOT_EVALUATED` / `null` faithfulness.
- `src/benchqa/api/routers/charts.py` — `GET /api/charts` returns `27` allowlisted SVGs grouped into `final_phase8b` (`15`) and `historical_phase8a` (`12`); `GET /api/reports/findings?version=v2|v1`; added `GET /api/reports/limitations`.
- OpenAPI artifact exported to `artifacts/phase10_3_dashboard/openapi_v0_10_3.json` (`19` paths).

## Frontend Changes
- `src/types/api.ts` & `src/api/client.ts` — strict v2 interfaces, explicit nullable faithfulness fields, `getFindingsReport(signal, version)` and `getLimitationsReport()`.
- `OverviewPage.tsx` — shows completed `288/288` Stage 2 status, `311` attempts, `23` transient retries, `801,500` successful tokens, `$0.00` estimated spend (distinguished from billing telemetry), and Phase 8B key findings (distinguishing Hybrid RRF Recall@8 `85.12%` vs MiniLM Dense MRR@8 `53.24%`).
- `RetrievalComparisonPage.tsx` — adds a clearly separated balanced generation subset table (`n=96 / 80 answerable`) without mixing denominators with full eval (`n=470 / 400 eligible`).
- `HumanValidationPage.tsx` — adds the final Option C decision banner explicitly labeling automated faithfulness, supported-answer coverage, and judge-based abstention appropriateness as `NOT EVALUATED`.
- `EndToEndExperimentsPage.tsx` — displays complete Option C results: execution summary, objective metrics table, answer-type filter (`unanswerable` EM/F1 shown as `N/A`), citation integrity audit (answerable vs all-substantive, answer-level vs citation-ID-level, explicit non-entailment disclaimer), 4-tier retrieval–answer gap chart, paired bootstrap CI forest plot, and latency/token efficiency table.
- `ReportsGalleryPage.tsx` — groups `15` final Phase 8B SVGs + `12` historical Phase 8A SVGs with safe `<img>` rendering and download links, plus tabs for Final Findings (Phase 8B), Limitations, and Historical Findings (Phase 8A).
- `SandboxPage.tsx` — unchanged dev-only retrieval sandbox (`36` dev papers, live answer generation disabled, zero browser LLM keys).

## Verification
- Backend: `136 passed` (`tests/test_phase10_3_api.py`, `tests/test_phase9_api.py`, and all prior suites), Ruff clean, `pip check` clean.
- Frontend: `npm run typecheck`, `npm run lint`, `npm run test` (`9/9` passed), `npm run build`, `npm audit` (`0` vulnerabilities), `npm audit --omit=dev` (`0` vulnerabilities), secret scan `SECRET_HITS: []`.
- Browser visual verification & screenshots: **BLOCKED** (`chrome_devtools` `list_pages` timed out after 60s waiting for Chrome remote debugging approval; no screenshots fabricated). Pre-existing local listeners found on `127.0.0.1:8000` (PID `10868`) and `127.0.0.1:5173` (PID `33032`); restart port `8000` so it serves `v0.10.3`.
- Zero live Gemini/Groq/judge calls, `$0.00` expenditure, localhost-only (`127.0.0.1:8000` / `127.0.0.1:5173`).

## Startup Instructions
```powershell
# Terminal 1 — FastAPI backend (localhost only, read-only DB)
.venv\Scripts\uvicorn.exe benchqa.api.app:app --host 127.0.0.1 --port 8000

# Terminal 2 — React dashboard (localhost only)
Set-Location frontend
npm run dev
```
