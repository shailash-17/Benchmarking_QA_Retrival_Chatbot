# BenchQA — Phase 9 FastAPI Backend Reference (`v0.9.0`)

> **Localhost-only research API.** Serves verified Phase 8A artifacts, read-only SQLite counts (`data/benchqa.db`), allowlisted SVG charts, and a local CPU `dev`-only retrieval sandbox. **Zero live AI calls authorized by default (`live_qa_enabled = false`).**  
> **OpenAPI specification export:** `artifacts/phase9_api/openapi_v0_9_0.json`  
> **Interactive docs:** `http://127.0.0.1:8000/docs`

---

## 1. Dependency Installation & Exact Versions
Installed cleanly into `.venv` (`pip check`: zero broken requirements; zero upgrades to PyTorch, Transformers, Sentence Transformers, or FAISS):
- `fastapi 0.168.5`, `uvicorn 0.58.0`, `starlette 1.11.2`, `opentelemetry-api 1.46.2`
- Reused: `pydantic 2.14.4`, `httpx 0.29.0`, `pytest 9.2.0`

```powershell
.venv\Scripts\python.exe -m pip install -e ".[api]"
.venv\Scripts\python.exe -m pip check
```

## 2. Exact Windows Startup Command
```powershell
$env:HF_HOME = "C:\Users\Shailash\Downloads\scientific_paper_qa\models\hf_cache"
$env:HF_HUB_OFFLINE = "1"
.venv\Scripts\python.exe -m uvicorn benchqa.api.app:app --host 127.0.0.1 --port 8000
```

## 3. CORS & Security Configuration
- **Default binding:** `127.0.0.1:8000` (never `0.0.0.0`).
- **CORS allowlist (`configs/base.yaml`):** `http://localhost:5173`, `http://127.0.0.1:5173` (`allow_credentials=False`, methods `GET, POST, OPTIONS`).
- **Read-only SQLite:** `file:data/benchqa.db?mode=ro` (parameterized queries only; never exposes keys, raw private comments, or absolute paths).
- **Allowlisted SVG charts:** Explicit dictionary lookup only; blocks path traversal and `<script>` / `javascript:` payloads; sets `X-Content-Type-Options: nosniff`.
- **Public deployment note:** Local prototype uses no authentication; before any public hosting, add TLS termination, API authentication/rate limiting, and remove local demo model endpoints or isolate workers.

## 4. Complete Endpoint Inventory

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Status, API version, artifact/DB/index validity, Phase 7C status, SQLite counts |
| `GET` | `/api/benchmark/summary` | `qasper_en_180_v1` counts, eligibility, metric definitions, provenance |
| `GET` | `/api/benchmark/papers` | Paginated paper list (`split`, `search`, `offset`, `limit <= 50`) |
| `GET` | `/api/benchmark/papers/{paper_id}` | Paper metadata & section previews (no frozen Qs/gold exposed) |
| `GET` | `/api/retrieval/primary` | 10 primary controlled study rows (`?study=...`) |
| `GET` | `/api/retrieval/extended` | 28 config × `K` matrix (`?strategy=...&method=...&embedding=...&top_k=...`) |
| `GET` | `/api/retrieval/matched-budget` | Authoritative Phase 7A.1 full-depth rows + labeled historical `top_10` rows + CIs |
| `GET` | `/api/retrieval/breakdowns` | Answer-type `K=8` breakdowns (`n=400`) |
| `GET` | `/api/retrieval/efficiency` | Top-K marginal recall & embedding compute/latency efficiency |
| `GET` | `/api/retrieval/bootstrap` | Paired paper-clustered bootstrap 95% CIs (`2,000` resamples, `seed=42`) |
| `GET` | `/api/validation/summary` | Separate `K=5` (`v3`) & `K=8` (`v1`) audits, union Macro F1 sensitivity, `INCONCLUSIVE` status |
| `GET` | `/api/experiments/phase7c` | `{status: "pending", exact_match: null, ...}` until Phase 7C artifacts exist |
| `GET` | `/api/charts` | List of 12 allowlisted SVG chart IDs & titles |
| `GET` | `/api/charts/{chart_id}` | Serve safe `image/svg+xml` chart (`nosniff`) |
| `GET` | `/api/reports/findings` | Phase 8A Markdown findings report + SHA-256 |
| `POST` | `/api/demo/retrieve` | Local CPU `dev`-only retrieval (`BM25`, `Dense`, `Hybrid RRF`); rejects frozen `eval` papers (`403`) |
| `POST` | `/api/demo/qa` | Gated QA endpoint — returns `503 live_generation_disabled` by default |

## 5. Error Format & Pending-Result Convention
All errors return structured JSON:
```json
{
  "error": {
    "code": "live_generation_disabled",
    "message": "Live AI answer generation is disabled by default in Phase 9. No cloud API calls were made.",
    "details": { "live_generation_enabled": false, "cache_only_requested": true }
  }
}
```
Unavailable Phase 7C metrics and undefined Kappa/F1 values are **always `null`** (never `0`).

## 6. Example `POST /api/demo/retrieve` Request
```json
{
  "paper_id": "1603.04513",
  "query": "What dataset is used in this paper?",
  "strategy": "fixed_size",
  "method": "bm25",
  "embedding_model": "minilm_l6_v2",
  "top_k": 5
}
```
Retrieval scores are explicitly tagged by `score_type` (`bm25`, `cosine_similarity`, or `rrf_rank_fusion`) — they are **not** interchangeable probabilities.

### Monotonic Latency Breakdown (`POST /api/demo/retrieve`)
Updated in Phase 10 Task 1 so cold SentenceTransformer initialization never leaks into search latency:
- `queue_wait_latency_ms` — time waiting to acquire the single-worker retrieval lock.
- `model_load_latency_ms` — actual lazy tokenizer + SentenceTransformer initialization (`0.0` for BM25 and warm calls).
- `query_embedding_latency_ms` — query encoding duration (`0.0` for BM25).
- `index_load_latency_ms` — FAISS index + metadata read and/or BM25 index build time.
- `search_latency_ms` — actual scoring and ranking time only.
- `end_to_end_latency_ms` — total duration across the entire retrieval call.

## 7. Known Test-Only Warning
`pytest` emits a benign deprecation warning from FastAPI's `TestClient`:
`StarletteDeprecationWarning: Using httpx with starlette.testclient is deprecated; install httpx2 instead.`
No dependency upgrade was made to avoid disturbing the verified Python 3.11 environment.
