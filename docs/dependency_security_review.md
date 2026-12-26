# BenchQA — Phase 10.2 Dependency Security Review

> **Maintenance Branch:** `chore/phase10-2-security-remediation` (branched from `e160a68`; **not yet merged into `main`**).  
> **Scope:** Frontend npm dependency security remediation + pure-React Markdown rendering fix. Zero live AI API calls (`$0.00`), zero modifications to backend ML/research packages or frozen benchmark artifacts.

---

## 1. Before vs. After Audit Summary

| Audit Scope | Before (`e160a68`) | After (Phase 10.2) |
| --- | --- | --- |
| `npm audit --omit=dev` (runtime only) | **2** (`1` moderate, `1` high) | **`0`** (`0` info/low/mod/high/crit) |
| `npm audit` (all incl. dev/test) | **10** (`4` moderate, `3` high, `3` critical) | **`0`** (`0` info/low/mod/high/crit) |
| Total installed packages (`audit.metadata.total`) | `479` (`49` prod, `431` dev) | `400` (`49` prod, `352` dev) |

Saved raw audit snapshots (gitignored): `artifacts/phase10_2_security/audit_{prod,all}_{before,after}.json`.

## 2. Exact Package Versions & Lockfile Hashes

| Package | Group | Before | After | Reason |
| --- | --- | --- | --- | --- |
| `vitest` | `devDependencies` | `2.1.9` | **`4.1.12`** | Clears `vitest`, `@vitest/mocker`, `tinypool`, `vite-node`, nested `vite`/`esbuild` |
| `jsdom` | `devDependencies` | `25.0.1` | **`31.3.0`** | Pulls `parse5 >=8.1.1`, clearing `GHSA-wp8c-jm64-5g84` |
| `react-router-dom` | `dependencies` | `6.30.6` | **`7.18.8`** | Clears all 4 `react-router` advisories (keeps declarative SPA mode, `react >=18`) |
| `vite` (top-level) | `devDependencies` | `6.4.6` | `6.4.6` | Unchanged (already patched for `GHSA-p4f5-76q4-ffq7`) |

- **Baseline `frontend/package.json` SHA-256:** `b717a0d3ab8b2271ee1aa4b171af85dcc24120b7851719952eaa31752f7b64ab`
- **Baseline `frontend/package-lock.json` SHA-256:** `d7891273f4c9c2864a034e63738dc4e89d3eb0431ae30a01fc9932b4a935d444`
- **Updated `frontend/package.json` SHA-256:** `543af687e357a0fe635f9531dd5ab4aab29e6bf9813cc280d9bdd8ed4cd5c6ea`
- **Updated `frontend/package-lock.json` SHA-256:** `d0dc2b2597d299ca6c6f59dae82cf7e9ef3b48218a01e2af654f8aaad318db65`

## 3. Advisory-by-Advisory Analysis

| Package | Advisory | Severity | Vulnerable Range | Exposure & Applicability | Remediation |
| --- | --- | --- | --- | --- | --- |
| `tinypool` | `GHSA-5gmw-xhrv-c9v3`, `GHSA-85c8-ppgw-ccpr` | Critical | `<=2.1.0`, `<2.1.2` | Dev/test only (`vitest` worker options). Low local risk, RCE if untrusted options passed. | Removed via `vitest 4.1.12` |
| `vitest` | `GHSA-5xrq-8626-4rwp`, `GHSA-82fw-gwwq-j7x9` | Critical / Mod | `<3.2.6`, `>=2.1.0 <4.1.11` | Dev/test only (UI server / redirect mocks). BenchQA does not run Vitest UI. | Upgraded to `4.1.12` |
| `@vitest/mocker` | `GHSA-82fw-gwwq-j7x9`, `GHSA-qxg6-89mg-rqv8` | Moderate | `>=2.1.0 <4.1.11`, `<4.1.12` | Dev/test only (manual mock registration). | Upgraded via `vitest 4.1.12` |
| `vite` (nested) | `GHSA-p4f5-76q4-ffq7` + 8 others | Critical–Low | `<=6.4.5` | Dev/test only nested inside `vitest`/`vite-node`; top-level `vite` was already `6.4.6`. | Eliminated via `vitest 4.1.12` |
| `esbuild` (nested) | `GHSA-67mh-4wv8-2f99` | Moderate | `<=0.24.2` | Dev/test only nested inside `vitest`/`vite-node`. | Eliminated via `vitest 4.1.12` |
| `vite-node` | transitive `vite` | Moderate | `<=2.2.0-beta.2` | Dev/test only transitive dep of `vitest 2.x`. | Eliminated via `vitest 4.1.12` |
| `parse5` (via `jsdom`) | `GHSA-wp8c-jm64-5g84` | High | `>=7.0.0 <8.1.1` | Dev/test only HTML parser DoS on malformed surrogates. | Upgraded `jsdom` to `31.3.0` (`parse5 >=8.1.1`) |
| `react-router` / `react-router-dom` | `GHSA-x8j4-g9rr-8j87` (ReDoS), `GHSA-wrjc-x8rr-h8h6`, `GHSA-337j-9hxr-rhxg`, `GHSA-7m2v-44vx-v55w` | High / Mod | `>=6.0.0 <7.18.3` | Runtime dep. No SSR hydration or external user redirect inputs used, but patched proactively via declarative v7 migration. | Upgraded to `react-router-dom 7.18.8` |

No `npm audit fix --force` or manual transitive `overrides` were used.

## 4. Compatibility & Code Changes

- **React Router v7 declarative migration:** Removed the promoted `future={{ v7_startTransition: true, v7_relativeSplatPath: true }}` props from `BrowserRouter` (`frontend/src/App.tsx`) and `MemoryRouter` (`frontend/src/test/dashboard.test.tsx`). No SSR, loaders, or framework plugins were introduced; all 8 lazy routes remain unchanged.
- **SafeMarkdown fix:** Replaced regex-based inline parsing in `frontend/src/utils/safeMarkdown.tsx` with a small character scanner so ``*`Macro F1 (Union*)`: ...*`` renders cleanly as italic text enclosing inline `<code>` without stray backticks. Preserved Phase 8A Markdown artifact (`98e034d0…`) remains untouched.
- **Static SVG presentation note:** `01_chunking_recall_k8.svg` retains a minor right-edge subtitle clip so the original Phase 8A artifact hash stays immutable; a separately versioned presentation export can be generated during final release packaging if desired.

## 5. Verification Results

- `npm run typecheck`: `TSC_EXIT=0`
- `npm run lint`: `LINT_EXIT=0`
- `npm run test` (`vitest 4.1.12`): `8 passed (8)` in `244ms`
- `npm run build` (`vite 6.4.6`): `BUILD_EXIT=0` (`2,026` modules, `10.57s`)
- Backend standalone `pytest`: `114 passed, 1 warning in 8.44s` (benign `StarletteDeprecationWarning`)
- `ruff check src tests`: `All checks passed!` (`RUFF_EXIT=0`)
- `pip check`: `No broken requirements found.` (`PIP_EXIT=0`)
- `validate-benchmark`: `valid: true` (`06da352d2885251ec09f62c10fff9b7ce0d8a82966d95f2d754117a3dc98082a`)
- `validate-indexes --eval-deep`: `valid: true` (`864` indexes, `0` errors)

## 6. Local Dev Precautions & Public Deployment Requirements

- **Local development:** Keep FastAPI and Vite bound strictly to `127.0.0.1`. Do not run `vitest --ui` exposed on network interfaces. Never store API keys in `VITE_*` variables.
- **Before any public deployment:** Terminate TLS at a reverse proxy, add authentication and rate limiting on FastAPI, serve the static `dist/` bundle via a hardened web server (not Vite dev server), disable or isolate local CPU retrieval demo endpoints, restrict CORS to the exact production origin, and re-run `npm audit` and `pip check` in CI.
