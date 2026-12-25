"""Grounded answer generation adapters.

Responsibilities (Phase 2):
- Build versioned QA prompts strictly from the question and retrieved chunks.
- Integrate Google Gemini API via the official `google-genai` SDK (free tier).
- Enforce persistent SQLite response caching, rate limiting, bounded retries, and model pinning.
"""
