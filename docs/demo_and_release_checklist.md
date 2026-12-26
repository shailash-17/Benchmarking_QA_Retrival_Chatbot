# BenchQA — Project Demonstration Guide & Final Release Checklist

## 1. Local Live Demo Walkthrough (~5 Minutes, `$0.00` Offline)

### Start Servers (Two PowerShell Terminals)
```powershell
# Terminal 1 — FastAPI Backend (127.0.0.1:8000, read-only DB, offline HF cache)
$env:HF_HOME = "C:\Users\Shailash\Downloads\scientific_paper_qa\models\hf_cache"
$env:HF_HUB_OFFLINE = "1"
.venv\Scripts\python.exe -m uvicorn benchqa.api.app:app --host 127.0.0.1 --port 8000

# Terminal 2 — React Dashboard (http://127.0.0.1:5173)
Set-Location frontend
npm run dev
```

### Recommended Walkthrough Order
1. **Research Overview (`/`):** Highlight `180` QASPER papers (`36` dev / `144` eval), `400` primary retrieval-eligible questions, green **`Phase 7C-C: Completed`** header pill, `288/288` jobs, `$0.00` estimated spend, and Option C `NOT EVALUATED` faithfulness status.
2. **Retrieval Comparison (`/retrieval`):** Contrast full eval (`n=400`: Hybrid RRF `85.12%`, MiniLM Dense `83.79%`, BM25 `77.78%`) vs balanced generation subset (`n=96 / 80 ans.`: Dense `86.34%`, Hybrid `84.50%`, BM25 `75.45%`). Explain why Hybrid RRF − Dense CIs cross zero.
3. **Chunking Analysis (`/chunking`):** Show fixed-K (`fixed_size` leads) vs authoritative Phase 7A.1 full-depth matched token budgets (`semantic` leads paragraph recall; `section_aware` leads char coverage). Toggle historical top-10 overlay.
4. **Embeddings & Efficiency (`/embeddings`):** Compare `all-MiniLM-L6-v2` (windowed 256 tok), `bge-small-en-v1.5`, and `gte-small` (512 tok).
5. **Human Validation (`/validation`):** Show honest **`INCONCLUSIVE`** dev-cohort findings and Option C `NOT EVALUATED` banner (no private evaluator comments).
6. **End-to-End Experiments (`/experiments`):** Walk through `C1/C2/C3` EM/Token F1, `unanswerable` `N/A` filter, citation integrity denominators (`58/65`, `59/65`, `61/68`), 4-tier gap chart, bootstrap CI forest plot (all spanning zero), and latency/token table.
7. **QA Retrieval Sandbox (`/sandbox`):** Run `BM25`, `MiniLM Dense`, and `Hybrid RRF` on a dev paper (`1603.04513`) to show cold model init vs search latency (`<2 ms`) and confirm `Generate Answer` is disabled.
8. **Charts & Findings (`/reports`):** Browse `27` allowlisted SVGs (`15` Phase 8B + `12` Phase 8A) and the `Final Findings`, `Limitations` (formatted `<ol>`), and `Historical Findings` tabs.

Stop both servers cleanly with `Ctrl+C` when finished.

---

## 2. Final Release Checklist
- [x] Working tree clean on `main`, zero unapproved files tracked (`git ls-files` audited).
- [x] Secret scan clean across tracked files & Git history (1 confirmed fake test fixture in `tests/test_generation.py:101`).
- [x] Zero real `.env`, API keys, DBs, model weights, QASPER texts, or private annotations tracked.
- [x] Backend regression suite green (`pytest`, `ruff`, `pip check`).
- [x] Frontend checks green (`typecheck`, `lint`, `vitest`, `vite build`, `npm audit`: `0` vulnerabilities).
- [x] Clean isolated local clone verified.
- [x] All `8` routes visually accepted on desktop/tablet/mobile (`27` archived PNGs, `0` console/network/CORS errors).
- [x] Scientific hashes & SQLite totals verified unchanged (`407 / 110 / 439 / 111`).
- [x] Automated faithfulness remains honestly `NOT_EVALUATED` (`null`).
- [ ] **Owner approval required:** Select license (**MIT** vs **Apache-2.0**) and add `LICENSE` file.
- [ ] **Owner approval required:** Decide whether to push repository publicly (NO remote push performed).
- [ ] **Owner reminder:** Disable Chrome remote debugging (`chrome://inspect/#remote-debugging`).
