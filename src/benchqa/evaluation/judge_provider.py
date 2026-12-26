"""Independent faithfulness judge provider abstraction, validation, and Groq adapter."""

from __future__ import annotations

import json
import random
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import UTC, datetime

from benchqa.config import sha256_text
from benchqa.evaluation.judge_cache import JudgeStore, compute_judge_cache_key
from benchqa.evaluation.judge_prompts import (
    build_judge_user_prompt,
    compute_judge_prompt_hash,
    compute_supplied_context_hash,
    get_judge_system_prompt,
)
from benchqa.evaluation.judge_schemas import (
    JUDGE_VALIDATION_VERSION,
    VERDICT_TO_SCORE,
    JudgeConfig,
    JudgeInput,
    JudgeResult,
    JudgeStructuredResponse,
    JudgeUsage,
    JudgeValidation,
)
from benchqa.generation.provider import _extract_http_status, _extract_retry_after_seconds
from benchqa.generation.rate_limiter import QuotaExhaustedError
from benchqa.generation.redaction import redact_secrets

_RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}
_NON_RETRYABLE_HTTP_CODES = {400, 401, 403, 404}
_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


class JudgeProviderResponse:
    """Normalized low-level response from a judge LLM backend."""

    def __init__(
        self,
        text: str,
        usage: JudgeUsage,
        returned_model_version: str | None = None,
    ) -> None:
        self.text = text
        self.usage = usage
        self.returned_model_version = returned_model_version


class JudgeProvider(ABC):
    """Abstract interface allowing isolated mock testing without live Groq calls."""

    @abstractmethod
    def invoke(
        self,
        system_prompt: str,
        user_prompt: str,
        judge_config: JudgeConfig,
    ) -> JudgeProviderResponse:
        """Perform a single live judge evaluation call returning raw text + usage."""
        ...


class GroqJudgeProvider(JudgeProvider):
    """Official Groq SDK adapter (independent provider/model family, no fallback)."""

    def __init__(self, api_key: str, timeout_seconds: float = 60.0) -> None:
        from groq import Groq

        if not api_key or not api_key.strip():
            raise ValueError("GROQ_API_KEY is missing or empty.")
        self._api_key = api_key.strip()
        self._client = Groq(api_key=self._api_key, timeout=timeout_seconds, max_retries=0)

    def list_models(self) -> list[dict[str, object]]:
        """Read-only model discovery against the configured Groq account."""
        out: list[dict[str, object]] = []
        resp = self._client.models.list()
        for m in getattr(resp, "data", []):
            out.append(
                {
                    "id": getattr(m, "id", ""),
                    "owned_by": getattr(m, "owned_by", None),
                    "active": getattr(m, "active", None),
                    "context_window": getattr(m, "context_window", None),
                }
            )
        return sorted(out, key=lambda x: str(x["id"]))

    def invoke(
        self,
        system_prompt: str,
        user_prompt: str,
        judge_config: JudgeConfig,
    ) -> JudgeProviderResponse:
        kwargs: dict[str, object] = {
            "model": judge_config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": judge_config.temperature,
            "max_completion_tokens": judge_config.max_output_tokens,
            "response_format": {"type": judge_config.response_format},
        }
        if judge_config.reasoning_effort is not None:
            kwargs["reasoning_effort"] = judge_config.reasoning_effort

        resp = self._client.chat.completions.create(**kwargs)  # type: ignore[arg-type]
        choice = resp.choices[0]
        raw_text = getattr(choice.message, "content", None) or ""
        usage_meta = getattr(resp, "usage", None)
        usage = JudgeUsage(
            input_tokens=getattr(usage_meta, "prompt_tokens", None) if usage_meta else None,
            output_tokens=getattr(usage_meta, "completion_tokens", None) if usage_meta else None,
            total_tokens=getattr(usage_meta, "total_tokens", None) if usage_meta else None,
        )
        returned_model = getattr(resp, "model", None)
        return JudgeProviderResponse(
            text=raw_text,
            usage=usage,
            returned_model_version=returned_model,
        )


def parse_judge_response(
    raw_text: str,
) -> tuple[JudgeStructuredResponse | None, str | None]:
    """Strictly parse JSON judge output into `JudgeStructuredResponse`."""
    if not raw_text or not raw_text.strip():
        return None, "Empty response text from judge provider."
    cleaned = raw_text.strip()
    m = _FENCE_RE.match(cleaned)
    if m:
        cleaned = m.group(1).strip()
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON from judge: {exc.msg} (pos {exc.pos})"
    if not isinstance(payload, dict):
        return None, f"Expected JSON object from judge, got {type(payload).__name__}."
    try:
        parsed = JudgeStructuredResponse.model_validate(payload)
    except Exception as exc:
        return None, f"Judge schema validation failed: {exc}"
    return parsed, None


def validate_judge_response(
    judgment: JudgeStructuredResponse,
    judge_input: JudgeInput,
) -> JudgeValidation:
    """Verify verdict-score consistency, abstention consistency, and supporting chunk IDs."""
    warnings: list[str] = []
    expected_score = VERDICT_TO_SCORE[judgment.verdict]
    score_ok = judgment.score == expected_score
    if not score_ok:
        warnings.append(
            f"Score mismatch for verdict '{judgment.verdict}': "
            f"got {judgment.score}, expected {expected_score}."
        )

    if judge_input.abstained:
        abst_ok = (
            judgment.verdict == "abstained"
            and judgment.score is None
            and isinstance(judgment.abstention_appropriate, bool)
        )
        if not abst_ok:
            warnings.append(
                "Input was abstained=true; expected verdict='abstained', score=null, "
                "and boolean abstention_appropriate."
            )
    else:
        abst_ok = (
            judgment.verdict != "abstained"
            and judgment.score in (0, 1, 2)
            and judgment.abstention_appropriate is None
        )
        if judgment.verdict == "abstained" or judgment.score not in (0, 1, 2):
            warnings.append(
                "Input was abstained=false; expected non-abstained verdict with score in {0,1,2}."
            )
        if judgment.abstention_appropriate is not None:
            warnings.append(
                "Non-abstained answer included non-null abstention_appropriate value."
            )

    allowed_ids = {c.chunk_id for c in judge_input.supplied_chunks}
    valid_ids: list[str] = []
    invalid_ids: list[str] = []
    for cid in judgment.supporting_chunk_ids:
        if cid in allowed_ids:
            if cid not in valid_ids:
                valid_ids.append(cid)
        else:
            if cid not in invalid_ids:
                invalid_ids.append(cid)
    if invalid_ids:
        warnings.append(f"Judge referenced unknown supporting_chunk_ids: {invalid_ids}")

    is_valid = score_ok and abst_ok and (len(invalid_ids) == 0)
    return JudgeValidation(
        validation_version=JUDGE_VALIDATION_VERSION,
        is_semantically_valid=is_valid,
        evaluation_state="valid" if is_valid else "invalid_semantic",
        verdict_score_consistent=score_ok,
        abstention_status_consistent=abst_ok,
        all_supporting_chunks_valid=(len(invalid_ids) == 0),
        valid_supporting_chunk_ids=valid_ids,
        invalid_supporting_chunk_ids=invalid_ids,
        warnings=warnings,
    )


class JudgeRateLimiter:
    """Sequential RPM / TPM / RPD / TPD limiter backed by shared SQLite `api_usage_ledger`."""

    def __init__(
        self,
        store: JudgeStore,
        provider: str,
        requests_per_minute: int,
        requests_per_day: int,
        tokens_per_minute: int,
        tokens_per_day: int,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self.store = store
        self.provider = provider
        self.rpm = requests_per_minute
        self.rpd = requests_per_day
        self.tpm = tokens_per_minute
        self.tpd = tokens_per_day
        self._sleep = sleep_fn
        self._clock = clock_fn

    def acquire(self, estimated_tokens: int = 0) -> float:
        waited = 0.0
        now = self._clock()
        utc_date = datetime.fromtimestamp(now, tz=UTC).strftime("%Y-%m-%d")

        daily_reqs = self.store.count_requests_on_date(self.provider, utc_date)
        if daily_reqs >= self.rpd:
            raise QuotaExhaustedError(
                f"Daily request quota exhausted for '{self.provider}' on {utc_date}: "
                f"{daily_reqs}/{self.rpd}."
            )
        daily_toks = self.store.count_tokens_on_date(self.provider, utc_date)
        if daily_toks + estimated_tokens > self.tpd:
            raise QuotaExhaustedError(
                f"Daily token quota would be exceeded for '{self.provider}' on {utc_date}: "
                f"{daily_toks}+{estimated_tokens}/{self.tpd}."
            )

        min_interval = 60.0 / max(1, self.rpm)
        for _ in range(30):
            now = self._clock()
            recent_reqs = self.store.count_requests_since(self.provider, now - 60.0)
            recent_toks = self.store.count_tokens_since(self.provider, now - 60.0)
            if recent_reqs < self.rpm and (recent_toks + estimated_tokens) <= self.tpm:
                break
            wait_s = max(min_interval, 5.0)
            self._sleep(wait_s)
            waited += wait_s
        return round(waited, 3)


class JudgeService:
    """Orchestrates judge caching, rate limiting, bounded retries, validation & no-fallback."""

    def __init__(
        self,
        judge_config: JudgeConfig,
        store: JudgeStore,
        provider: JudgeProvider,
        rate_limiter: JudgeRateLimiter | None = None,
        secret_values: list[str] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
    ) -> None:
        if judge_config.allow_fallback is not False:
            raise ValueError("Silent judge model fallback is strictly prohibited.")
        self.config = judge_config
        self.store = store
        self.provider = provider
        self.rate_limiter = rate_limiter or JudgeRateLimiter(
            store=store,
            provider=judge_config.provider,
            requests_per_minute=judge_config.requests_per_minute,
            requests_per_day=judge_config.requests_per_day,
            tokens_per_minute=judge_config.tokens_per_minute,
            tokens_per_day=judge_config.tokens_per_day,
            sleep_fn=sleep_fn,
        )
        self._secrets = secret_values or []
        self._sleep = sleep_fn
        self._rng = rng or random.Random(42)
        self.prompt_hash = compute_judge_prompt_hash(
            judge_config.prompt_version, judge_config.rubric_version
        )
        self.system_prompt = get_judge_system_prompt(judge_config.prompt_version)

    def evaluate(
        self,
        judge_input: JudgeInput,
        estimated_prompt_tokens: int = 2000,
        use_cache: bool = True,
        remaining_run_budget: int | None = None,
    ) -> JudgeResult:
        """Evaluate a single `JudgeInput` strictly without gold references."""
        cache_key = compute_judge_cache_key(self.config, self.prompt_hash, judge_input)
        ctx_hash = compute_supplied_context_hash(judge_input)
        ans_hash = sha256_text(judge_input.generated_answer)
        supplied_ids = [c.chunk_id for c in judge_input.supplied_chunks]

        if use_cache:
            t_cache = time.perf_counter()
            cached = self.store.get_cached_success(cache_key)
            cache_ms = round((time.perf_counter() - t_cache) * 1000.0, 3)
            if cached is not None:
                hist = cached.historical_attempts_used or cached.attempts_used
                orig_api = (
                    cached.original_api_latency_ms
                    if cached.original_api_latency_ms is not None
                    else cached.api_latency_ms
                )
                return cached.model_copy(
                    update={
                        "cache_hit": True,
                        "attempts_used": 0,
                        "live_attempts_in_run": 0,
                        "historical_attempts_used": hist,
                        "original_api_latency_ms": orig_api,
                        "cache_lookup_latency_ms": cache_ms,
                    }
                )

        user_prompt = build_judge_user_prompt(judge_input)
        attempts_used = 0
        last_error_type = "unknown_error"
        last_error_msg = ""
        last_raw_text: str | None = None

        for attempt in range(1, self.config.max_attempts + 1):
            if remaining_run_budget is not None and attempts_used >= remaining_run_budget:
                return JudgeResult(
                    cache_key=cache_key,
                    question_id=judge_input.question_id,
                    paper_id=judge_input.paper_id,
                    provider=self.config.provider,
                    configured_model=self.config.model,
                    prompt_version=self.config.prompt_version,
                    prompt_hash=self.prompt_hash,
                    rubric_version=self.config.rubric_version,
                    response_schema_version=self.config.response_schema_version,
                    judge_implementation_version=self.config.judge_implementation_version,
                    status="skipped_budget",
                    input_abstained=judge_input.abstained,
                    supplied_chunk_ids=supplied_ids,
                    supplied_context_hash=ctx_hash,
                    generated_answer_hash=ans_hash,
                    cited_chunk_ids=judge_input.cited_chunk_ids,
                    attempts_used=attempts_used,
                    live_attempts_in_run=attempts_used,
                    historical_attempts_used=attempts_used,
                    error_type="run_budget_exhausted",
                    error_message="Reached approved max_total_requests_budget.",
                    created_at=datetime.now(UTC).isoformat(),
                )

            try:
                est_total = estimated_prompt_tokens + self.config.max_output_tokens
                self.rate_limiter.acquire(estimated_tokens=est_total)
            except QuotaExhaustedError as exc:
                return JudgeResult(
                    cache_key=cache_key,
                    question_id=judge_input.question_id,
                    paper_id=judge_input.paper_id,
                    provider=self.config.provider,
                    configured_model=self.config.model,
                    prompt_version=self.config.prompt_version,
                    prompt_hash=self.prompt_hash,
                    rubric_version=self.config.rubric_version,
                    response_schema_version=self.config.response_schema_version,
                    judge_implementation_version=self.config.judge_implementation_version,
                    status="quota_stopped",
                    input_abstained=judge_input.abstained,
                    supplied_chunk_ids=supplied_ids,
                    supplied_context_hash=ctx_hash,
                    generated_answer_hash=ans_hash,
                    cited_chunk_ids=judge_input.cited_chunk_ids,
                    attempts_used=attempts_used,
                    live_attempts_in_run=attempts_used,
                    historical_attempts_used=attempts_used,
                    error_type="QuotaExhaustedError",
                    error_message=redact_secrets(str(exc), self._secrets),
                    created_at=datetime.now(UTC).isoformat(),
                )

            attempts_used += 1
            t0 = time.perf_counter()
            try:
                resp = self.provider.invoke(
                    system_prompt=self.system_prompt,
                    user_prompt=user_prompt,
                    judge_config=self.config,
                )
                api_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                last_raw_text = resp.text

                structured, parse_err = parse_judge_response(resp.text)
                if parse_err is not None or structured is None:
                    self.store.record_api_attempt(
                        provider=self.config.provider,
                        model_id=self.config.model,
                        question_id=judge_input.question_id,
                        attempt_number=attempt,
                        status="invalid_response",
                        input_tokens=resp.usage.input_tokens,
                        output_tokens=resp.usage.output_tokens,
                        total_tokens=resp.usage.total_tokens,
                        latency_ms=api_ms,
                        error_summary=parse_err,
                    )
                    return JudgeResult(
                        cache_key=cache_key,
                        question_id=judge_input.question_id,
                        paper_id=judge_input.paper_id,
                        provider=self.config.provider,
                        configured_model=self.config.model,
                        returned_model_version=resp.returned_model_version,
                        prompt_version=self.config.prompt_version,
                        prompt_hash=self.prompt_hash,
                        rubric_version=self.config.rubric_version,
                        response_schema_version=self.config.response_schema_version,
                        judge_implementation_version=self.config.judge_implementation_version,
                        status="failed",
                        input_abstained=judge_input.abstained,
                        supplied_chunk_ids=supplied_ids,
                        supplied_context_hash=ctx_hash,
                        generated_answer_hash=ans_hash,
                        cited_chunk_ids=judge_input.cited_chunk_ids,
                        provider_usage=resp.usage,
                        attempts_used=attempts_used,
                        live_attempts_in_run=attempts_used,
                        historical_attempts_used=attempts_used,
                        api_latency_ms=api_ms,
                        original_api_latency_ms=api_ms,
                        raw_response_text=resp.text,
                        error_type="MalformedJudgeResponseError",
                        error_message=parse_err,
                        created_at=datetime.now(UTC).isoformat(),
                    )

                val = validate_judge_response(structured, judge_input)
                self.store.record_api_attempt(
                    provider=self.config.provider,
                    model_id=self.config.model,
                    question_id=judge_input.question_id,
                    attempt_number=attempt,
                    status="success",
                    http_status=200,
                    input_tokens=resp.usage.input_tokens,
                    output_tokens=resp.usage.output_tokens,
                    total_tokens=resp.usage.total_tokens,
                    latency_ms=api_ms,
                )
                result = JudgeResult(
                    cache_key=cache_key,
                    question_id=judge_input.question_id,
                    paper_id=judge_input.paper_id,
                    provider=self.config.provider,
                    configured_model=self.config.model,
                    returned_model_version=resp.returned_model_version,
                    prompt_version=self.config.prompt_version,
                    prompt_hash=self.prompt_hash,
                    rubric_version=self.config.rubric_version,
                    response_schema_version=self.config.response_schema_version,
                    judge_implementation_version=self.config.judge_implementation_version,
                    status="success",
                    cache_hit=False,
                    input_abstained=judge_input.abstained,
                    supplied_chunk_ids=supplied_ids,
                    supplied_context_hash=ctx_hash,
                    generated_answer_hash=ans_hash,
                    cited_chunk_ids=judge_input.cited_chunk_ids,
                    structured_judgment=structured,
                    validation=val,
                    provider_usage=resp.usage,
                    attempts_used=attempts_used,
                    live_attempts_in_run=attempts_used,
                    historical_attempts_used=attempts_used,
                    api_latency_ms=api_ms,
                    original_api_latency_ms=api_ms,
                    raw_response_text=resp.text,
                    created_at=datetime.now(UTC).isoformat(),
                )
                self.store.save_success(result)
                return result

            except Exception as exc:
                api_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                http_code = _extract_http_status(exc)
                safe_msg = redact_secrets(str(exc), self._secrets)
                last_error_type = type(exc).__name__
                last_error_msg = safe_msg

                self.store.record_api_attempt(
                    provider=self.config.provider,
                    model_id=self.config.model,
                    question_id=judge_input.question_id,
                    attempt_number=attempt,
                    status="error",
                    http_status=http_code,
                    latency_ms=api_ms,
                    error_summary=f"{last_error_type}: {safe_msg[:300]}",
                )

                if http_code in _NON_RETRYABLE_HTTP_CODES:
                    break
                is_retryable = http_code in _RETRYABLE_HTTP_CODES or http_code is None
                if not is_retryable or attempt >= self.config.max_attempts:
                    break

                retry_after = _extract_retry_after_seconds(exc)
                backoff = min(
                    self.config.max_backoff_seconds,
                    self.config.initial_backoff_seconds * (2 ** (attempt - 1)),
                )
                jitter = self._rng.uniform(0.0, 1.0)
                self._sleep((retry_after if retry_after is not None else backoff) + jitter)

        return JudgeResult(
            cache_key=cache_key,
            question_id=judge_input.question_id,
            paper_id=judge_input.paper_id,
            provider=self.config.provider,
            configured_model=self.config.model,
            prompt_version=self.config.prompt_version,
            prompt_hash=self.prompt_hash,
            rubric_version=self.config.rubric_version,
            response_schema_version=self.config.response_schema_version,
            judge_implementation_version=self.config.judge_implementation_version,
            status="failed",
            input_abstained=judge_input.abstained,
            supplied_chunk_ids=supplied_ids,
            supplied_context_hash=ctx_hash,
            generated_answer_hash=ans_hash,
            cited_chunk_ids=judge_input.cited_chunk_ids,
            attempts_used=attempts_used,
            live_attempts_in_run=attempts_used,
            historical_attempts_used=attempts_used,
            raw_response_text=last_raw_text,
            error_type=last_error_type,
            error_message=last_error_msg,
            created_at=datetime.now(UTC).isoformat(),
        )
