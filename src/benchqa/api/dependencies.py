"""FastAPI dependency injection providers."""

from __future__ import annotations

from fastapi import Request

from benchqa.api.config import ApiSettings
from benchqa.api.services.artifacts import ResearchArtifactService
from benchqa.api.services.db import ReadOnlyDatabaseService
from benchqa.api.services.retrieval_demo import LocalRetrievalDemoService


def get_settings(request: Request) -> ApiSettings:
    return request.app.state.settings


def get_artifacts(request: Request) -> ResearchArtifactService:
    return request.app.state.artifacts


def get_db(request: Request) -> ReadOnlyDatabaseService:
    return request.app.state.db


def get_demo_service(request: Request) -> LocalRetrievalDemoService:
    return request.app.state.demo_service
