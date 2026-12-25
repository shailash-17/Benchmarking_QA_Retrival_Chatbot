"""Generation provider abstraction and official Google Gemini (`google-genai`) adapter."""

from __future__ import annotations

import os
import random
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import UTC, datetime

from dotenv import dotenv_values

from benchqa.generation.cache import GenerationStore, compute_generation_cache_key
from benchqa.generation.prompts import compute_prompt_hash
from benchqa.generation.rate_limiter import QuotaExhaustedError, RateLimiter
from benchqa.generation.redaction import redact_secrets
from benchqa.generation.schemas import (
    GenerationConfig,
    GenerationResult,
    PackedContext,
    TokenUsage,
)
from benchqa.generation.validation import (
    parse_structured_answer,
    validate_citations_and_abstention,
)

_RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}
_NON_RETRYABLE_HTTP_CODES = {400, 401, 403, 404}
_RETRY_AFTER_RE = re.compile(r"retry(?:\s+in|\s*-after)[^0-9]*([0-9]+(?:\.[0-9]+)?)\s*s?", re.I)


def load_api_key(env_name: str, env_file: str = ".env") -> str | None:
    """Read an API key from process env or `.env` without ever logging or printing it."""
    val = os.environ.get(env_name)
    if val and val.strip():
        return val.strip()
    if os.path.isfile(env_file):
        vals = dotenv_values(env_file)
        file_val = vals.get(env_name)
        if file_val and str(file_val).strip():
            return str(file_val).strip()
    return None


def _extract_http_status(exc: Exception) -> int | None:
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    m = re.search(r"\b(400|401|403|404|429|500|502|503|504)\b", str(exc))
    return int(m.group(1)) if m else None


def _extract_retry_after_seconds(exc: Exception) -> float | None:
    resp = getattr(exc, "response", None)
    if resp is not None:
        headers = getattr(resp, "headers", None)
        if headers and "retry-after" in {k.lower() for k in headers}:
            for k, v in headers.items():
                if k.lower() == "retry-after":
                    try:
                        return max(0.5, float(v))
                    except ValueError:
                        pass
    m = _RETRY_AFTER_RE.search(str(exc))
    if m:
        return max(0.5, float(m.group(1)))
    return None


class ProviderResponse:
    """Normalized low-level response from a generation backend."""

    def __init__(
        self,
        text: str,
        usage: TokenUsage,
        returned_model_version: str | None = None,
    ) -> None:
        self.text = text
        self.usage = usage
        self.returned_model_version = returned_model_version


class GenerationProvider(ABC):
    """Abstract interface allowing isolated mock testing without live LLM calls."""

    @abstractmethod
    def invoke(
        self,
        system_instruction: str,
        user_prompt: str,
        gen_config: GenerationConfig,
    ) -> ProviderResponse:
        """Perform a single live generation call returning raw text + usage metadata."""
        ...


_GEMINI_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "answer": {"type": "STRING"},
        "abstained": {"type": "BOOLEAN"},
        "cited_chunk_ids": {
            "type": "ARRAY",
            "items": {"type": "STRING"},
        },
    },
    "required": ["answer", "abstained", "cited_chunk_ids"],
}


class GeminiProvider(GenerationProvider):
    """Official Google Gemini adapter using `google-genai` SDK (free-tier safe, no fallback)."""

    def __init__(self, api_key: str) -> None:
        from google import genai

        if not api_key or not api_key.strip():
            raise ValueError("GEMINI_API_KEY is missing or empty.")
        self._api_key = api_key.strip()
        self._client = genai.Client(api_key=self._api_key)

    def list_generate_models(self) -> list[dict[str, object]]:
        """Read-only model discovery against the configured account."""
        out: list[dict[str, object]] = []
        for m in self._client.models.list():
            actions = list(getattr(m, "supported_actions", None) or [])
            if "generateContent" in actions:
                out.append(
                    {
                        "name": getattr(m, "name", ""),
                        "input_token_limit": getattr(m, "input_token_limit", None),
                        "output_token_limit": getattr(m, "output_token_limit", None),
                        "thinking": getattr(m, "thinking", None),
                    }
                )
        return out

    def invoke(
        self,
        system_instruction: str,
        user_prompt: str,
        gen_config: GenerationConfig,
    ) -> ProviderResponse:
        from google.genai import types

        thinking_cfg = None
        if gen_config.thinking_level is not None:
            thinking_cfg = types.ThinkingConfig(
                thinking_level=getattr(types.ThinkingLevel, gen_config.thinking_level),
                include_thoughts=False,
            )
        elif gen_config.thinking_budget is not None:
            thinking_cfg = types.ThinkingConfig(
                thinking_budget=gen_config.thinking_budget,
                include_thoughts=False,
            )

        cfg_kwargs: dict[str, object] = {
            "system_instruction": system_instruction,
            "temperature": gen_config.temperature,
            "max_output_tokens": gen_config.max_output_tokens,
            "response_mime_type": "application/json",
            "response_schema": _GEMINI_RESPONSE_SCHEMA,
        }
        if gen_config.top_p is not None:
            cfg_kwargs["top_p"] = gen_config.top_p
        if thinking_cfg is not None:
            cfg_kwargs["thinking_config"] = thinking_cfg

        config_obj = types.GenerateContentConfig(**cfg_kwargs)
        resp = self._client.models.generate_content(
            model=gen_config.model,
            contents=user_prompt,
            config=config_obj,
        )
        raw_text = getattr(resp, "text", None) or ""
        usage_meta = getattr(resp, "usage_metadata", None)
        usage = TokenUsage(
            input_tokens=getattr(usage_meta, "prompt_token_count", None) if usage_meta else None,
            output_tokens=(
                getattr(usage_meta, "candidates_token_count", None) if usage_meta else None
            ),
            thoughts_tokens=(
                getattr(usage_meta, "thoughts_token_count", None) if usage_meta else None
            ),
            total_tokens=getattr(usage_meta, "total_token_count", None) if usage_meta else None,
        )
        model_ver = getattr(resp, "model_version", None)
        return ProviderResponse(
            text=raw_text,
            usage=usage,
            returned_model_version=model_ver,
        )


class GenerationService:
    """Orchestrates caching, rate limits, bounded retries, validation, and no-fallback policy."""

    def __init__(
        self,
        gen_config: GenerationConfig,
        store: GenerationStore,
        provider: GenerationProvider,
        rate_limiter: RateLimiter | None = None,
        secret_values: list[str] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
    ) -> None:
        if gen_config.allow_fallback is not False:
            raise ValueError("Silent model fallback is strictly prohibited.")
        self.config = gen_config
        self.store = store
        self.provider = provider
        self.rate_limiter = rate_limiter or RateLimiter(
            store=store,
            provider=gen_config.provider,
            requests_per_minute=gen_config.requests_per_minute,
            requests_per_day=gen_config.requests_per_day,
            tokens_per_minute=gen_config.tokens_per_minute,
            sleep_fn=sleep_fn,
        )
        self._secrets = secret_values or []
        self._sleep = sleep_fn
        self._rng = rng or random.Random(42)
        self.prompt_hash = compute_prompt_hash(gen_config.prompt_version)

    def generate(
        self,
        question_id: str,
        paper_id: str,
        question_text: str,
        packed: PackedContext,
        retrieval_latency_ms: float | None = None,
        use_cache: bool = True,
        remaining_run_budget: int | None = None,
    ) -> GenerationResult:
        """Execute a cached, rate-limited, validated generation call with zero silent fallback."""
        cache_key = compute_generation_cache_key(
            gen_config=self.config,
            prompt_hash=self.prompt_hash,
            question_id=question_id,
            question_text=question_text,
            packed=packed,
        )

        if use_cache:
            t_cache = time.perf_counter()
            cached = self.store.get_cached_success(cache_key)
            cache_ms = round((time.perf_counter() - t_cache) * 1000.0, 3)
            if cached is not None:
                hist_attempts = cached.historical_attempts_used or cached.attempts_used
                orig_api_ms = (
                    cached.original_api_latency_ms
                    if cached.original_api_latency_ms is not None
                    else cached.api_latency_ms
                )
                complete_cached_ms = (
                    round(cache_ms + retrieval_latency_ms, 3)
                    if retrieval_latency_ms is not None
                    else cache_ms
                )
                return cached.model_copy(
                    update={
                        "cache_hit": True,
                        "attempts_used": 0,
                        "historical_attempts_used": hist_attempts,
                        "live_attempts_in_run": 0,
                        "original_api_latency_ms": orig_api_ms,
                        "cache_lookup_latency_ms": cache_ms,
                        "retrieval_latency_ms": retrieval_latency_ms,
                        "complete_live_latency_ms": None,
                        "complete_cached_latency_ms": complete_cached_ms,
                        "total_latency_ms": complete_cached_ms,
                    }
                )

        attempts_used = 0
        last_error_type = "unknown_error"
        last_error_msg = ""
        last_raw_text: str | None = None

        for attempt in range(1, self.config.max_attempts + 1):
            if remaining_run_budget is not None and attempts_used >= remaining_run_budget:
                return GenerationResult(
                    cache_key=cache_key,
                    question_id=question_id,
                    paper_id=paper_id,
                    provider=self.config.provider,
                    configured_model=self.config.model,
                    prompt_version=self.config.prompt_version,
                    prompt_hash=self.prompt_hash,
                    status="skipped_budget",
                    included_chunk_ids=packed.included_chunk_ids,
                    excluded_chunk_ids=packed.excluded_chunk_ids,
                    context_content_hash=packed.context_content_hash,
                    reference_prompt_tokens=packed.reference_prompt_tokens,
                    attempts_used=attempts_used,
                    historical_attempts_used=attempts_used,
                    live_attempts_in_run=attempts_used,
                    retrieval_latency_ms=retrieval_latency_ms,
                    error_type="run_budget_exhausted",
                    error_message="Reached approved max_total_requests_budget.",
                    created_at=datetime.now(UTC).isoformat(),
                )

            try:
                est_tokens = packed.reference_prompt_tokens + self.config.max_output_tokens
                self.rate_limiter.acquire(estimated_tokens=est_tokens)
            except QuotaExhaustedError as exc:
                return GenerationResult(
                    cache_key=cache_key,
                    question_id=question_id,
                    paper_id=paper_id,
                    provider=self.config.provider,
                    configured_model=self.config.model,
                    prompt_version=self.config.prompt_version,
                    prompt_hash=self.prompt_hash,
                    status="quota_stopped",
                    included_chunk_ids=packed.included_chunk_ids,
                    excluded_chunk_ids=packed.excluded_chunk_ids,
                    context_content_hash=packed.context_content_hash,
                    reference_prompt_tokens=packed.reference_prompt_tokens,
                    attempts_used=attempts_used,
                    historical_attempts_used=attempts_used,
                    live_attempts_in_run=attempts_used,
                    retrieval_latency_ms=retrieval_latency_ms,
                    error_type="QuotaExhaustedError",
                    error_message=redact_secrets(str(exc), self._secrets),
                    created_at=datetime.now(UTC).isoformat(),
                )

            attempts_used += 1
            t0 = time.perf_counter()
            try:
                resp = self.provider.invoke(
                    system_instruction=packed.system_instruction,
                    user_prompt=packed.user_prompt,
                    gen_config=self.config,
                )
                api_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                last_raw_text = resp.text

                structured, parse_err = parse_structured_answer(resp.text)
                if parse_err is not None or structured is None:
                    self.store.record_api_attempt(
                        provider=self.config.provider,
                        model_id=self.config.model,
                        question_id=question_id,
                        attempt_number=attempt,
                        status="invalid_response",
                        input_tokens=resp.usage.input_tokens,
                        output_tokens=resp.usage.output_tokens,
                        total_tokens=resp.usage.total_tokens,
                        latency_ms=api_ms,
                        error_summary=parse_err,
                    )
                    return GenerationResult(
                        cache_key=cache_key,
                        question_id=question_id,
                        paper_id=paper_id,
                        provider=self.config.provider,
                        configured_model=self.config.model,
                        returned_model_version=resp.returned_model_version,
                        prompt_version=self.config.prompt_version,
                        prompt_hash=self.prompt_hash,
                        status="failed",
                        included_chunk_ids=packed.included_chunk_ids,
                        excluded_chunk_ids=packed.excluded_chunk_ids,
                        context_content_hash=packed.context_content_hash,
                        reference_prompt_tokens=packed.reference_prompt_tokens,
                        provider_usage=resp.usage,
                        attempts_used=attempts_used,
                        historical_attempts_used=attempts_used,
                        live_attempts_in_run=attempts_used,
                        api_latency_ms=api_ms,
                        original_api_latency_ms=api_ms,
                        retrieval_latency_ms=retrieval_latency_ms,
                        complete_live_latency_ms=(
                            round(api_ms + retrieval_latency_ms, 2)
                            if retrieval_latency_ms is not None
                            else api_ms
                        ),
                        total_latency_ms=(
                            round(api_ms + retrieval_latency_ms, 2)
                            if retrieval_latency_ms is not None
                            else api_ms
                        ),
                        raw_response_text=resp.text,
                        error_type="MalformedResponseError",
                        error_message=parse_err,
                        created_at=datetime.now(UTC).isoformat(),
                    )

                citation_val = validate_citations_and_abstention(
                    structured, packed.included_chunk_ids
                )
                self.store.record_api_attempt(
                    provider=self.config.provider,
                    model_id=self.config.model,
                    question_id=question_id,
                    attempt_number=attempt,
                    status="success",
                    http_status=200,
                    input_tokens=resp.usage.input_tokens,
                    output_tokens=resp.usage.output_tokens,
                    total_tokens=resp.usage.total_tokens,
                    latency_ms=api_ms,
                )
                result = GenerationResult(
                    cache_key=cache_key,
                    question_id=question_id,
                    paper_id=paper_id,
                    provider=self.config.provider,
                    configured_model=self.config.model,
                    returned_model_version=resp.returned_model_version,
                    prompt_version=self.config.prompt_version,
                    prompt_hash=self.prompt_hash,
                    status="success",
                    cache_hit=False,
                    structured_answer=structured,
                    citation_validation=citation_val,
                    included_chunk_ids=packed.included_chunk_ids,
                    excluded_chunk_ids=packed.excluded_chunk_ids,
                    context_content_hash=packed.context_content_hash,
                    reference_prompt_tokens=packed.reference_prompt_tokens,
                    provider_usage=resp.usage,
                    attempts_used=attempts_used,
                    historical_attempts_used=attempts_used,
                    live_attempts_in_run=attempts_used,
                    api_latency_ms=api_ms,
                    original_api_latency_ms=api_ms,
                    retrieval_latency_ms=retrieval_latency_ms,
                    complete_live_latency_ms=(
                        round(api_ms + retrieval_latency_ms, 2)
                        if retrieval_latency_ms is not None
                        else api_ms
                    ),
                    complete_cached_latency_ms=None,
                    total_latency_ms=(
                        round(api_ms + retrieval_latency_ms, 2)
                        if retrieval_latency_ms is not None
                        else api_ms
                    ),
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
                    question_id=question_id,
                    attempt_number=attempt,
                    status="error",
                    http_status=http_code,
                    latency_ms=api_ms,
                    error_summary=f"{last_error_type}: {safe_msg[:300]}",
                )

                # Never retry permanent configuration/auth/not-found errors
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

        return GenerationResult(
            cache_key=cache_key,
            question_id=question_id,
            paper_id=paper_id,
            provider=self.config.provider,
            configured_model=self.config.model,
            prompt_version=self.config.prompt_version,
            prompt_hash=self.prompt_hash,
            status="failed",
            included_chunk_ids=packed.included_chunk_ids,
            excluded_chunk_ids=packed.excluded_chunk_ids,
            context_content_hash=packed.context_content_hash,
            reference_prompt_tokens=packed.reference_prompt_tokens,
            attempts_used=attempts_used,
            historical_attempts_used=attempts_used,
            live_attempts_in_run=attempts_used,
            raw_response_text=last_raw_text,
            error_type=last_error_type,
            error_message=last_error_msg,
            created_at=datetime.now(UTC).isoformat(),
        )
