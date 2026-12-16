"""
Health check and metrics API routes.
"""

from fastapi import APIRouter, Response
from pydantic import BaseModel

from aerial_api.database import health_check as db_health
from aerial_api.queue.redis_queue import get_redis
from aerial_api.metrics import get_metrics
from aerial_api.logging import get_logger
from aerial_api.config import settings

router = APIRouter(prefix="", tags=["health"])
logger = get_logger(__name__)


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    environment: str
    database: dict
    redis: dict
    gpu: dict | None = None


class MetricsResponse(BaseModel):
    metrics: str


@router.get("/healthz", response_model=HealthResponse)
async def liveness_check():
    """Liveness probe - basic service health."""
    return HealthResponse(
        status="healthy",
        service="aerial-api",
        version="0.1.0",
        environment=settings.environment,
        database={"status": "unknown"},
        redis={"status": "unknown"},
    )


@router.get("/readyz", response_model=HealthResponse)
async def readiness_check():
    """Readiness probe - checks dependencies."""
    # Check database
    db_status = await db_health()

    # Check Redis
    redis_status = {"status": "unknown"}
    try:
        redis = await get_redis()
        await redis.ping()
        redis_status = {"status": "healthy"}
    except Exception as e:
        redis_status = {"status": "unhealthy", "error": str(e)}

    # Check GPU
    gpu_status = None
    try:
        import torch
        if torch.cuda.is_available():
            gpu_status = {
                "available": True,
                "device_count": torch.cuda.device_count(),
                "current_device": torch.cuda.current_device(),
                "memory_allocated_mb": torch.cuda.memory_allocated() / 1024 / 1024,
                "memory_reserved_mb": torch.cuda.memory_reserved() / 1024 / 1024,
            }
        else:
            gpu_status = {"available": False}
    except Exception:
        gpu_status = {"available": False, "error": "torch not available"}

    overall_status = "healthy"
    if db_status.get("status") != "healthy" or redis_status.get("status") != "healthy":
        overall_status = "degraded"

    return HealthResponse(
        status=overall_status,
        service="aerial-api",
        version="0.1.0",
        environment=settings.environment,
        database=db_status,
        redis=redis_status,
        gpu=gpu_status,
    )


@router.get("/metrics")
async def metrics():
    """Prometheus metrics endpoint."""
    return Response(content=get_metrics(), media_type="text/plain")