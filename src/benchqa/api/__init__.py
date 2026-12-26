"""BenchQA Phase 9 FastAPI backend package."""

from benchqa.api.app import app, create_app
from benchqa.api.config import API_VERSION, ApiSettings

__all__ = ["API_VERSION", "ApiSettings", "app", "create_app"]
