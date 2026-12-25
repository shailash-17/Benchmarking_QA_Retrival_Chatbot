"""Secret redaction helpers ensuring API keys never appear in logs, errors, or CLI output."""

from __future__ import annotations

import re

_GOOGLE_KEY_RE = re.compile(r"\b(AIza[0-9A-Za-z\-_]{20,}|AQ\.[0-9A-Za-z\-_]{20,})\b")
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9\-_\.=]+", re.IGNORECASE)
_QUERY_KEY_RE = re.compile(r"([?&]key=)[^&\s\"']+", re.IGNORECASE)


def redact_secrets(text: str, extra_secrets: list[str] | None = None) -> str:
    """Scrub known API key values and common credential patterns from `text`."""
    if not text:
        return ""
    scrubbed = text
    if extra_secrets:
        for secret in extra_secrets:
            if secret and len(secret) >= 6:
                scrubbed = scrubbed.replace(secret, "[REDACTED]")
    scrubbed = _GOOGLE_KEY_RE.sub("[REDACTED_KEY]", scrubbed)
    scrubbed = _BEARER_RE.sub(r"\1[REDACTED]", scrubbed)
    scrubbed = _QUERY_KEY_RE.sub(r"\1[REDACTED]", scrubbed)
    return scrubbed
