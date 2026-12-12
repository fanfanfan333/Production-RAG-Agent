"""
Health API router.
"""

from fastapi import APIRouter

from app.schemas.health import HealthResponse
from app.services.health_service import get_health

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="System health check",
    description=(
        "Checks PostgreSQL connectivity, the configured Qdrant collection, and whether the Ollama chat model is installed. "
        "Overall `status` is `ok` only when all three checks pass."
    ),
)
async def health_check() -> HealthResponse:
    return await get_health()
