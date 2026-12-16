"""
Model management API routes.
"""

from typing import Any
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from aerial_api.api.schemas import ModelInfo
from aerial_api.logging import get_logger

router = APIRouter(prefix="/models", tags=["models"])
logger = get_logger(__name__)

# Mock model registry - in production would connect to ai-engine model registry
AVAILABLE_MODELS = [
    ModelInfo(
        name="yolov11n",
        path="/models/yolov11n.pt",
        backend="pytorch",
        device="cuda",
        loaded=False,
        classes=["person", "bicycle", "car", "motorcycle", "bus", "truck"],
        input_shape=[640, 640],
    ),
    ModelInfo(
        name="yolov11s",
        path="/models/yolov11s.pt",
        backend="pytorch",
        device="cuda",
        loaded=False,
        classes=["person", "bicycle", "car", "motorcycle", "bus", "truck"],
        input_shape=[640, 640],
    ),
    ModelInfo(
        name="yolov11m",
        path="/models/yolov11m.pt",
        backend="pytorch",
        device="cuda",
        loaded=True,
        classes=["person", "bicycle", "car", "motorcycle", "bus", "truck", "fire", "smoke"],
        input_shape=[640, 640],
    ),
    ModelInfo(
        name="yolov11l",
        path="/models/yolov11l.pt",
        backend="pytorch",
        device="cuda",
        loaded=False,
        classes=["person", "bicycle", "car", "motorcycle", "bus", "truck"],
        input_shape=[640, 640],
    ),
    ModelInfo(
        name="yolov11x",
        path="/models/yolov11x.pt",
        backend="pytorch",
        device="cuda",
        loaded=False,
        classes=["person", "bicycle", "car", "motorcycle", "bus", "truck"],
        input_shape=[640, 640],
    ),
]


@router.get("", response_model=list[ModelInfo])
async def list_models():
    """List available models."""
    return AVAILABLE_MODELS


@router.get("/{model_name}", response_model=ModelInfo)
async def get_model(model_name: str):
    """Get model details."""
    for model in AVAILABLE_MODELS:
        if model.name == model_name:
            return model
    raise HTTPException(status_code=404, detail="Model not found")


class BenchmarkRequest(BaseModel):
    batch_sizes: list[int] = [1, 2, 4, 8]
    iterations: int = 100


class BenchmarkResponse(BaseModel):
    model: str
    results: dict[str, Any]


@router.post("/{model_name}/benchmark", response_model=BenchmarkResponse)
async def benchmark_model(model_name: str, request: BenchmarkRequest):
    """Run inference benchmark on model."""
    model = next((m for m in AVAILABLE_MODELS if m.name == model_name), None)
    if not model:
        raise HTTPException(status_code=404, detail="Model not found")

    # In production, this would call the ai-engine model registry
    # For now, return mock results
    results = {}
    for bs in request.batch_sizes:
        results[f"batch_{bs}"] = {
            "mean_ms": 22.5 * bs / 4,
            "median_ms": 21.0 * bs / 4,
            "p95_ms": 35.0 * bs / 4,
            "p99_ms": 45.0 * bs / 4,
            "fps": 1000 / (22.5 * bs / 4),
        }

    return BenchmarkResponse(model=model_name, results=results)