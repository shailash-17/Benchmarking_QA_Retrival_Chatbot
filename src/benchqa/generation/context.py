"""Explicit context-token budgeting and rank-preserving packing (no silent truncation)."""

from __future__ import annotations

from benchqa.chunking.tokenizers import TokenCounter
from benchqa.config import canonical_json, sha256_text
from benchqa.generation.prompts import (
    build_user_prompt,
    format_evidence_block,
    get_system_instruction,
)
from benchqa.generation.schemas import (
    GenerationConfig,
    GenerationInput,
    PackedContext,
    SuppliedChunk,
)


def pack_context_for_generation(
    gen_input: GenerationInput,
    gen_config: GenerationConfig,
    ref_tokenizer: TokenCounter,
) -> PackedContext:
    """Pack retrieved chunks in rank order strictly within `max_input_context_tokens`.

    Policy (`drop_tail_chunks`):
    - Reserves tokens for system instruction, question block, XML wrapper tags, and
      per-chunk `chunk_id` delimiters.
    - Keeps chunks whole in ascending rank order (1, 2, ...).
    - Never silently truncates chunk text; if adding a chunk would exceed the configured
      input token budget, that chunk is excluded and recorded in `excluded_chunk_ids`.
    """
    system_instruction = get_system_instruction(gen_config.prompt_version)
    sys_tokens = ref_tokenizer.count_tokens(system_instruction)
    empty_user = build_user_prompt(gen_input.question_text, [])
    base_user_tokens = ref_tokenizer.count_tokens(empty_user)
    q_tokens = ref_tokenizer.count_tokens(gen_input.question_text)

    budget = gen_config.max_input_context_tokens
    ordered_chunks = sorted(gen_input.retrieved_chunks, key=lambda c: (c.rank, c.chunk_id))

    included: list[SuppliedChunk] = []
    excluded_ids: list[str] = []
    used_tokens = sys_tokens + base_user_tokens

    for chunk in ordered_chunks:
        block = format_evidence_block(chunk)
        # +2 accounts conservatively for joining newlines between blocks
        block_tokens = ref_tokenizer.count_tokens(block) + 2
        if used_tokens + block_tokens <= budget:
            included.append(chunk)
            used_tokens += block_tokens
        else:
            excluded_ids.append(chunk.chunk_id)

    user_prompt = build_user_prompt(gen_input.question_text, included)
    total_prompt_tokens = sys_tokens + ref_tokenizer.count_tokens(user_prompt)
    evidence_tokens = max(0, total_prompt_tokens - sys_tokens - base_user_tokens)

    context_hash = sha256_text(
        canonical_json(
            [
                {
                    "chunk_id": c.chunk_id,
                    "rank": c.rank,
                    "paper_id": c.paper_id,
                    "text": c.text,
                }
                for c in included
            ]
        )
    )

    return PackedContext(
        system_instruction=system_instruction,
        user_prompt=user_prompt,
        included_chunk_ids=[c.chunk_id for c in included],
        excluded_chunk_ids=excluded_ids,
        included_chunks=included,
        context_content_hash=context_hash,
        reference_tokenizer_model=ref_tokenizer.identifier,
        reference_system_tokens=sys_tokens,
        reference_question_tokens=q_tokens,
        reference_evidence_tokens=evidence_tokens,
        reference_prompt_tokens=total_prompt_tokens,
        max_input_context_tokens=budget,
        packing_policy=gen_config.packing_policy,
        truncated_or_dropped_chunks=len(excluded_ids) > 0,
    )
