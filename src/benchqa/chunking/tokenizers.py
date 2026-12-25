"""Tokenizer abstraction providing exact token counts and character-offset spans."""

from __future__ import annotations

import re
from typing import Protocol

_WORD_TOKEN_RE = re.compile(r"\S+")


class TokenCounter(Protocol):
    """Protocol implemented by real Hugging Face tokenizers and lightweight test counters."""

    @property
    def identifier(self) -> str: ...

    @property
    def revision(self) -> str: ...

    @property
    def max_length(self) -> int: ...

    def count_tokens(self, text: str) -> int: ...

    def encode_offsets(self, text: str) -> list[tuple[int, int]]:
        """Return `(char_start, char_end)` spans for every token (no special tokens)."""
        ...


class WhitespaceOffsetTokenizer:
    """Simple deterministic tokenizer ONLY intended for isolated unit tests."""

    def __init__(self, max_length: int = 256) -> None:
        self._max_length = max_length

    @property
    def identifier(self) -> str:
        return "test-whitespace-tokenizer"

    @property
    def revision(self) -> str:
        return "unit-test-v1"

    @property
    def max_length(self) -> int:
        return self._max_length

    def count_tokens(self, text: str) -> int:
        return len(self.encode_offsets(text))

    def encode_offsets(self, text: str) -> list[tuple[int, int]]:
        return [(m.start(), m.end()) for m in _WORD_TOKEN_RE.finditer(text)]


class HuggingFaceTokenCounter:
    """Production tokenizer wrapper backed by a pinned Hugging Face fast tokenizer.

    Disables silent truncation when counting tokens or producing exact character offsets.
    """

    def __init__(self, model_name: str, revision: str) -> None:
        from transformers import AutoTokenizer

        self._model_name = model_name
        self._revision = revision
        self._tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            revision=revision,
            use_fast=True,
        )
        # Preserve reported model context limit before relaxing sequence length warning
        raw_max = getattr(self._tokenizer, "model_max_length", 512)
        self._model_max_length = int(raw_max) if raw_max and raw_max < 1_000_000 else 512
        # Prevent spurious truncation warnings during full-paragraph token counting
        self._tokenizer.model_max_length = 10_000_000

    @property
    def identifier(self) -> str:
        return self._model_name

    @property
    def revision(self) -> str:
        return self._revision

    @property
    def max_length(self) -> int:
        return self._model_max_length

    @property
    def raw_tokenizer(self) -> object:
        return self._tokenizer

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        ids = self._tokenizer.encode(text, add_special_tokens=False, truncation=False)
        return len(ids)

    def encode_offsets(self, text: str) -> list[tuple[int, int]]:
        """Return character spans for all non-special tokens in `text` without truncation."""
        if not text:
            return []
        encoded = self._tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True,
        )
        raw_offsets: list[tuple[int, int]] = encoded["offset_mapping"]
        return [(int(s), int(e)) for s, e in raw_offsets if e > s]
