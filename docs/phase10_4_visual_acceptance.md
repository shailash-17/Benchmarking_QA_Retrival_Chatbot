# BenchQA — Phase 10.4: Final Browser Visual Acceptance Report

> **Verdict:** **PASS (All 8 Routes Verified Across Desktop 1440×900, Tablet 768×1024, and Mobile 390×844; 3 Targeted Defects Fixed & Re-Verified).**  
> **Servers left running on localhost:** FastAPI `v0.10.3` (`127.0.0.1:8000`, `HF_HUB_OFFLINE=1`) and Vite React (`127.0.0.1:5173`).  
> **Reminder:** Disable Chrome remote debugging (`chrome://inspect/#remote-debugging`) after inspection.

## 1. Routes Verified
| Route | Desktop (1440×900) | Tablet (768×1024) | Mobile (390×844) |
| --- | :---: | :---: | :---: |
| `/` (Overview) | PASS | PASS | PASS |
| `/retrieval` (Retrieval Comparison) | PASS | PASS | PASS |
| `/chunking` (Chunking Analysis) | PASS | PASS | PASS |
| `/embeddings` (Embeddings & Efficiency) | PASS | PASS | PASS |
| `/validation` (Human Validation) | PASS | PASS | PASS |
| `/experiments` (End-to-End Option C) | PASS | PASS | PASS |
| `/sandbox` (Dev-Only Retrieval Sandbox) | PASS | PASS | PASS |
| `/reports` (27 SVGs & Reports) | PASS | PASS | PASS |
| Mobile Navigation Drawer | N/A | N/A | PASS |

## 2. Targeted Defects Discovered & Fixed
1. **Stale global header pill (`DashboardLayout.tsx`):** Hardcoded `Phase 7C: Pending` replaced with dynamic `health?.phase7c_status === 'completed' ? 'Phase 7C-C: Completed' : 'Phase 7C: Pending'`.
2. **Stale `/embeddings` footnote (`EmbeddingsEfficiencyPage.tsx`):** Updated note to clarify MiniLM Dense vs BM25 vs Hybrid RRF were evaluated in Phase 7C-C (Option C) for objective QA, BGE/GTE were not run through LLM generation, and faithfulness remains `NOT EVALUATED`.
3. **Ordered Markdown list collapse (`safeMarkdown.tsx`):** Added `<ol>` block parser so `1.`–`7.` items on `/reports` → `Limitations` render as a structured numbered list (+ regression test).
4. **Lazy SVG dimensions (`ReportsGalleryPage.tsx`):** Added explicit `width={760} height={440}` on lazy-loaded SVG `<img>` elements to clear the DevTools info notice.

## 3. Sandbox Verification (`1603.04513`, Fixed-size, K=5)
| Method | Queue | Model Init | Query Embed | Index Load | Search Only | End-to-End |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| BM25 (Lexical) | `0.04 ms` | `0.00 ms` | `0.00 ms` | `9.15 ms` | `1.77 ms` | `549.92 ms` |
| MiniLM Dense *(cold)* | `0.01 ms` | `36.78 s` | `137.41 ms` | `1.41 ms` | `0.17 ms` | `36.92 s` |
| Hybrid RRF *(warm)* | `0.01 ms` | `0.00 ms` | `44.91 ms` | `8.94 ms` | `0.96 ms` | `55.65 ms` |

- `Generate Answer` confirmed **DISABLED**.

## 4. Minor Non-Blocking Observations Retained
- Narrow `390×844` mobile Recharts auto-hide middle/edge X-axis tick labels to prevent overlap (values remain available on hover/tables).
- Minor desktop spacing notes: `/` card title wraps near pill; `/chunking` Export CSV wraps below subtitle; `/embeddings` Pareto scatter relies on tooltip hover for labels.

## 5. Console, Network, Screenshots & Integrity
- Console errors: **`0`** | Failed HTTP API requests: **`0`** | CORS errors: **`0`**.
- `27` genuine screenshots (`25` initial route/viewport captures + `2` post-fix re-checks) archived in `artifacts/phase10_3_dashboard/screenshots/` with SHA-256 manifest at `artifacts/phase10_3_dashboard/screenshot_manifest.json`.
- Zero DevTools issues after adding explicit SVG dimensions; `0` console errors, `0` failed API requests, `0` CORS errors.
- Zero live Gemini/Groq/judge calls, **`$0.00`** expenditure.
