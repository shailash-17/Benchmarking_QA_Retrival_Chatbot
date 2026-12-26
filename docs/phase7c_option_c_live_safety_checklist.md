# BenchQA — Phase 7C-C (Option C) Live API Safety Checklist

> **Current Gate State:** **Stage 2 BLOCKED.** Do **not** execute live Gemini inference until every `PENDING` item below is explicitly verified by the project owner and documented faculty approval is recorded.

| # | Safety Check | Requirement | Current Status |
| --- | --- | --- | --- |
| 1 | Faculty Approval | Genuine approval JSON matching `docs/faculty_approval_template.json` (`faculty_approval_status: "APPROVED"`, `selected_option: "Option_C"`, non-empty `approved_by`, `approval_date`, `approval_evidence_reference`, `approved_research_scope`, `recorded_by`). Owner reports mentor approved Option C; **written metadata fields remain missing**. | **PENDING** |
| 2 | Owner Live Authorization | Explicit `--authorize-live` flag supplied at execution time by the project owner. | **PENDING** |
| 3 | Current Gemini Project | `.env` `GEMINI_API_KEY` suffix check vs `Gd5A`: **`MATCH`** (`Gemini API Key 2`, `Default Gemini Project`, ID `gen-lang-client-0126425374`, created `2026-12-26`). **Discrepancy:** earlier screenshots showed **`project1`**; programmatic equality between `project1` and `gen-lang-client-0126425374` **cannot** be established via SDK metadata. | **PENDING (Manual Confirmation)** |
| 4 | Free-Tier Eligibility | Screenshot for `Gemini API Key 2` / `Default Gemini Project` (`gen-lang-client-0126425374`) shows **Free tier**. | **OWNER-CONFIRMED** |
| 5 | Billing Status | Earlier `project1` screenshot showed no billing configured. **Confirm billing is disabled specifically for `gen-lang-client-0126425374` (`Default Gemini Project`).** | **PENDING (Project-Specific Confirmation)** |
| 6 | Exact Model Availability | Live read-only `models.get("gemini-3.5-flash-lite")` against the configured `Gd5A` key returned `models/gemini-3.5-flash-lite` (`generateContent`, `1,048,576` in / `65,536` out, `thinking=true`, `max_temperature=2.0`). | **VERIFIED (Read-Only API)** |
| 7 | Current RPM / TPM / RPD Limits | Latest rate-limit screenshot shows `15 RPM`, `250,000 TPM`, `500 RPD` (local conservative caps: `10 RPM`, `200,000 TPM`, `450 RPD`). **Confirm these limits apply specifically to `gen-lang-client-0126425374` (`Default Gemini Project`).** | **PENDING (Project-Specific Confirmation)** |
| 8 | Remaining Daily Quota | SQLite `api_usage_ledger`: `2026-12-25` = `103` (`19:11–21:02 UTC`, prior PT day); `2026-12-26` = `25` (`10:59–11:01 UTC`, current PT day); rolling 24h = **`128`**, leaving **`322`** slots under local `450` rolling-24h cap (until `2026-12-26T19:11 UTC`). | **CONSERVATIVE HEADROOM: 322 / 450** |
| 9 | Cumulative 332-Attempt Cap | Enforced via durable `attempt_budget_state.json` + SQLite `api_usage_ledger` (`in_flight` pre-invoke reservation; never resets across restarts). | **VERIFIED (Offline Code & Tests)** |
| 10 | No Groq / No Judge | `judge_enabled = False`; `GroqProvider` is never imported or initialized; `0` Groq calls planned. | **VERIFIED (Offline Code & Tests)** |
| 11 | No Paid / Model Fallback | `allow_fallback = False`; stops cleanly on error/quota without switching models or providers. | **VERIFIED (Offline Code & Tests)** |
| 12 | Secret Handling | API keys stay strictly in gitignored `.env`; redacted from error messages and never written to artifacts or frontend. | **VERIFIED** |

## Mandatory Stop Conditions
Live execution halts immediately (and saves durable checkpoint + budget state) if any of the following occurs:
- `budget_exhausted` (`cumulative_attempts_used >= 332` across all invocations/restarts).
- `quota_stopped` (RPD exhausted, single-request TPM exceeded, RPM/TPM wait window saturated, or SQLite ledger unreadable).
- `fatal_auth_or_config_error:FatalHTTP{400,401,403,404}` (invalid/revoked key, model unavailable, permission denied).
- `skipped_budget` (remaining run budget reached inside retry loop).
- Process crash/interruption — any request that began remote invocation already has a durable `in_flight` row in `api_usage_ledger` and remains counted.

## Resume Instructions (After Safe Stop / Quota Reset)
1. Confirm why the previous run stopped in `artifacts/frozen_generation_phase7c_option_c/run_summary.json` and `attempt_budget_state.json`.
2. Verify remaining daily quota in Google AI Studio if stopped by `quota_stopped`.
3. Re-run the exact same command (do **not** delete `attempt_budget_state.json` or `raw_predictions/`):
   ```powershell
   .venv\Scripts\benchqa.exe phase7c-option-c --mode run --authorize-live --faculty-approval-file path\to\faculty_approval.json --max-attempts 332 --rpd-limit 450
   ```
4. Completed `status="success"` items are skipped from checkpoint and `generation_cache`; remaining budget is strictly `332 - cumulative_attempts_used`.
5. Note on crash semantics: remote execution is **bounded-budget at-least-once** — if a process terminates strictly after the provider accepts a request and before local checkpoint persistence, the attempt stays durably counted in `api_usage_ledger` (`in_flight`), preventing budget overrun even though remote execution cannot be guaranteed exactly-once without provider idempotency keys.
