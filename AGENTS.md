# BenchQA — Agent & Contributor Guidelines

These rules apply to all AI coding agents and human contributors working in this repository.

## 1. Environment Rules

- **OS / Shell:** Windows, PowerShell 5.1 (do not assume bash syntax or POSIX utilities).
- **Python interpreter:** Always use the existing `.venv\Scripts\python.exe` (Python 3.11.9). **Do not** recreate `.venv`, install another Python version, or modify system-wide packages.
- **CPU-only:** Never install CUDA/GPU-specific packages (`torch+cu*`, `faiss-gpu`, etc.). When installing `sentence-transformers` in Phase 1, ensure CPU-only PyTorch is installed first.
- **Workspace boundary:** Never modify files outside `c:\Users\Shailash\Downloads\scientific_paper_qa`.

## 2. Research Integrity Rules (Non-Negotiable)

1. **No hardcoded research data:** Never hardcode papers, questions, reference answers, gold evidence, evaluation scores, or experiment results in source code.
2. **No fabricated outputs:** Never fabricate LLM API responses, human annotations, benchmark stats, or test outcomes.
3. **Mocks only in tests:** Mock clients/data are allowed exclusively inside `tests/` for isolated unit/contract tests.
4. **No simulated dashboard data:** The production frontend must render only verified records returned by FastAPI from SQLite — use honest empty states when data is absent.
5. **No silent model switching:** If a configured model returns errors or hits quota, pause/fail cleanly with a resumable checkpoint. Never silently swap to another model during a controlled experiment.
6. **Strict anti-leakage:** Gold supporting evidence and reference answers must never be passed to retrievers or generators. Reference answers must never be passed to the faithfulness judge.
7. **Split separation:** Keep `dev` and `frozen_eval` strictly separated (paper-level split). Never tune prompts or hyperparameters on `frozen_eval`.
8. **Single-factor discipline:** Controlled studies must vary only one configured factor at a time while locking corpus, question set, retrieval scope, seed, and generator.

## 3. Security & Cost Rules

1. **No unapproved paid spend:** Use free-tier APIs and open-source tools only. Never enable billing or switch to paid models without explicit user approval.
2. **Secrets hygiene:** Store API keys exclusively in `.env` (gitignored). Never print, log, hardcode, commit, or expose keys to frontend code.
3. **Git hygiene:** Keep `.venv/`, `.env`, `data/`, `cache/`, `artifacts/`, `models/`, and `node_modules/` excluded via `.gitignore`.

## 4. Engineering Standards

- Modular code inside `src/benchqa/<module>/` with clear docstrings and type annotations.
- Every experiment run must record: resolved YAML config + SHA-256 hash, dataset revision, seed, chunk/embedding fingerprints, model IDs, timestamps, and cache-hit flags.
- Implement persistent caching, rate limiting, bounded retries with backoff, and resumable SQLite checkpoints for all external API calls.
- Report all errors, blockers, incomplete work, and compatibility warnings explicitly — never suppress failures silently.

## 5. Phase Gate Rule

- **Never start the next development phase without explicit user approval.**
- Stay strictly within the scope of the approved phase (do not pre-build downstream phases or download large datasets/models early).
