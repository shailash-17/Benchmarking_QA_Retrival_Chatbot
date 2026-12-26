# BenchQA — Reproducibility Guide

> **Two Strictly Distinct Modes:** All retrieval experiments, objective evaluation audits, research charts, dashboard v2 export, FastAPI API, and React UI are **100% reproducible offline (`$0.00`)**. Live Gemini answer generation is **optional**, gated behind dual authorization (`--authorize-live` + documented faculty approval JSON), and never required to verify published findings.

## 1. Environment
- **OS / Shell:** Windows 10/11, PowerShell 5.1
- **Python:** `3.11.9` (CPU-only PyTorch; never install CUDA/GPU wheels)
- **Node.js / npm:** `24.19.0` / `11.17.0`
- **Pinned workspace hashes:**
  - `qasper_en_180_v1` benchmark content hash: `06da352d2885251ec09f62c10fff9b7ce0d8a82966d95f2d754117a3dc98082a`
  - `frozen_eval_96_subset_manifest.json`: `2f70800fd1b5696eb19f16a06d2d1cf1ddf6178eeb885b28dea7ac60ca875fcf`
  - `qa_grounded_v1` prompt hash: `65d6e41d53645071dd58bb2e7a020d1e4316ab401cfd97ec0ce0ffbe0a721b2d`
  - `faithfulness_judge_v1`: `a74d843549e3fa234707a7812a8543da8d9e402c18a9fc1043c1d223c8985ee6` (provisional, unused in frozen Option C)
  - `faithfulness_judge_v2`: `0ae4ff7bea265500ccd4ce4ee5f0d04691ede3cb306e5f335464011c76503130` (unexecuted)
  - `faithfulness_judge_v3` (`faithfulness_rubric_v2`): `648f895472236fb6b76b3d55e41c28da21512e2614998ee2ea32042c1938d23c` (unexecuted)
  - Phase 8B `analysis_manifest.json`: `189f69ee9abb8858cc1181dd4ad6989ce21d3b89d3116f6aca0049dcfceb5233`
  - Phase 8B `deterministic_content_sha256`: `4aac36e38cecd2abfada056d7cab0103db193cdfaa5e7bcf59422fdb567ec2b6`

## 2. Clean Installation (CPU-Only)
```powershell
# Python environment
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -e ".[chunking,retrieval,llm,api,dev]"
.venv\Scripts\python.exe -m pip check

# Frontend dependencies
Set-Location frontend
npm ci
npm run typecheck
npm run lint
npm run test
npm run build
```

## 3. Offline Benchmark & Index Rebuild (`$0.00`)
```powershell
$env:HF_HOME = "<workspace>\models\hf_cache"
# Step 1: Rebuild real allenai/qasper 180-paper corpus & frozen 36/144 benchmark
.venv\Scripts\benchqa.exe build-corpus
.venv\Scripts\benchqa.exe build-benchmark
.venv\Scripts\benchqa.exe validate-benchmark

# Step 2: Rebuild chunks (v1.1.0), CPU embeddings, and 864 frozen retrieval indexes
.venv\Scripts\benchqa.exe chunk --strategy all --split dev --quiet --output-dir artifacts/chunking_dev_v1_1
.venv\Scripts\benchqa.exe chunk --strategy all --split eval --allow-eval-split --quiet --output-dir artifacts/chunking_eval_v1_1
.venv\Scripts\benchqa.exe validate-indexes --eval-deep
```

## 4. Offline Research Analysis & Dashboard Rebuild (`$0.00`, Zero API Calls)
```powershell
# Recompute Phase 8A retrieval summaries + 12 SVGs
.venv\Scripts\benchqa.exe run-analysis

# Recompute Phase 8B audits + 15 SVGs + benchqa_dashboard_v2.json (deterministic)
.venv\Scripts\benchqa.exe run-phase8b

# Recompute Option C objective metrics from preserved raw predictions
.venv\Scripts\benchqa.exe phase7c-option-c --mode evaluate
```

## 5. Optional Live Generation (Disabled by Default — Requires Owner + Faculty Gate)
Never run automatically. Requires a `.env` file with a verified free-tier `GEMINI_API_KEY` (never committed), live quota check in Google AI Studio, documented faculty approval JSON (matching `docs/faculty_approval_template.json`), and explicit `--authorize-live`:
```powershell
.venv\Scripts\benchqa.exe phase7c-option-c --mode preflight
.venv\Scripts\benchqa.exe phase7c-option-c --mode dry-run
.venv\Scripts\benchqa.exe phase7c-option-c --mode run --authorize-live --faculty-approval-file path\to\approval.json --max-attempts 332 --rpd-limit 450
```
- Groq / automated faithfulness judging is **disabled** (`judge_enabled = False`) under approved Option C.
- Remote crash semantics: bounded-budget at-least-once via durable pre-invoke `in_flight` SQLite ledger rows.

## 6. Automated Verification Commands
```powershell
# Backend (preload faiss on Windows to prevent _swigfaiss DLL init issue)
.venv\Scripts\python.exe -c "import faiss, pytest; raise SystemExit(pytest.main(['-q']))"
.venv\Scripts\ruff.exe check src tests
.venv\Scripts\python.exe -m pip check

# Frontend
Set-Location frontend
npm run typecheck
npm run lint
npm run test
npm run build
npm audit
npm audit --omit=dev
```
