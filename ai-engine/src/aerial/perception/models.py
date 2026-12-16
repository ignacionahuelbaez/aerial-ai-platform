"""
Model registry and management for Aerial AI Engine.

Handles loading, caching, and benchmarking of detection models (YOLOv11, etc.)
Supports PyTorch, ONNX Runtime, and TensorRT backends.
"""

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any
from uuid import UUID

import torch
from ultralytics import YOLO

from aerial.config import settings
from aerial.logging import get_logger
from aerial.metrics import (
    INFERENCE_DURATION,
    INFERENCE_BATCH_SIZE,
    GPU_MEMORY_USED,
    GPU_UTILIZATION,
    increment_counter,
    observe_histogram,
    set_gauge,
)

logger = get_logger(__name__)


class ModelInfo:
    """Metadata about a loaded model."""

    def __init__(
        self,
        name: str,
        path: Path,
        model_type: str = "yolo",
        classes: list[str] | None = None,
        input_shape: tuple[int, int] = (640, 640),
        backend: str = "pytorch",
        device: str = "cpu",
    ):
        self.name = name
        self.path = path
        self.model_type = model_type
        self.classes = classes or []
        self.input_shape = input_shape
        self.backend = backend
        self.device = device
        self.loaded = False
        self.model: Any = None
        self.metadata: dict[str, Any] = {}

    def __repr__(self) -> str:
        return f"ModelInfo(name={self.name}, backend={self.backend}, device={self.device}, loaded={self.loaded})"


class ModelRegistry:
    """Registry for managing detection models."""

    def __init__(self, model_path: Path | None = None):
        self.model_path = model_path or settings.models.model_path
        self.models: dict[str, ModelInfo] = {}
        self._current_model: ModelInfo | None = None

    def discover_models(self) -> list[ModelInfo]:
        """Scan model directory for available models."""
        discovered = []
        if not self.model_path.exists():
            logger.warning("model_path_not_found", path=str(self.model_path))
            return discovered

        for file_path in self.model_path.glob("*"):
            if file_path.suffix in (".pt", ".onnx", ".engine", ".trt"):
                name = file_path.stem
                backend = self._detect_backend(file_path)
                model_info = ModelInfo(
                    name=name,
                    path=file_path,
                    backend=backend,
                    device="cuda" if settings.models.device == "cuda" else "cpu",
                )
                discovered.append(model_info)
                self.models[name] = model_info

        logger.info("models_discovered", count=len(discovered), models=[m.name for m in discovered])
        return discovered

    def _detect_backend(self, path: Path) -> str:
        """Detect model backend from file extension."""
        suffix = path.suffix.lower()
        if suffix == ".pt":
            return "pytorch"
        elif suffix == ".onnx":
            return "onnx"
        elif suffix in (".engine", ".trt"):
            return "tensorrt"
        return "unknown"

    def load_model(self, name: str, force_reload: bool = False) -> ModelInfo:
        """Load model into memory."""
        if name not in self.models:
            self.discover_models()
        if name not in self.models:
            raise ValueError(f"Model '{name}' not found in registry")

        model_info = self.models[name]
        if model_info.loaded and not force_reload:
            logger.debug("model_already_loaded", name=name)
            return model_info

        logger.info("loading_model", name=name, backend=model_info.backend, device=model_info.device)

        try:
            if model_info.backend == "pytorch":
                model_info.model = YOLO(str(model_info.path))
                model_info.model.to(model_info.device)
                # Warmup
                self._warmup(model_info)
            elif model_info.backend == "onnx":
                import onnxruntime as ort
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if model_info.device == "cuda" else ["CPUExecutionProvider"]
                model_info.model = ort.InferenceSession(str(model_info.path), providers=providers)
            elif model_info.backend == "tensorrt":
                # TensorRT engine loaded via custom inference
                model_info.model = str(model_info.path)  # Path to engine file
            else:
                raise ValueError(f"Unsupported backend: {model_info.backend}")

            model_info.loaded = True
            self._current_model = model_info

            # Extract class names
            if hasattr(model_info.model, "names"):
                model_info.classes = list(model_info.model.names.values())
            elif hasattr(model_info.model, "get_inputs"):
                # ONNX - try to get from metadata
                model_info.classes = []

            logger.info("model_loaded", name=name, classes=len(model_info.classes), device=model_info.device)
            return model_info

        except Exception as e:
            logger.error("model_load_failed", name=name, error=str(e))
            model_info.loaded = False
            raise

    def _warmup(self, model_info: ModelInfo, iterations: int = None) -> None:
        """Warmup model with dummy inputs."""
        iterations = iterations or settings.models.warmup_iterations
        dummy_input = torch.randn(1, 3, *model_info.input_shape).to(model_info.device)
        model_info.model.model.eval()
        with torch.no_grad():
            for _ in range(iterations):
                _ = model_info.model(dummy_input, verbose=False)
        logger.debug("model_warmed_up", name=model_info.name, iterations=iterations)

    def unload_model(self, name: str) -> bool:
        """Unload model from memory."""
        if name in self.models and self.models[name].loaded:
            model_info = self.models[name]
            if model_info.model is not None:
                del model_info.model
            model_info.model = None
            model_info.loaded = False
            if self._current_model == model_info:
                self._current_model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            logger.info("model_unloaded", name=name)
            return True
        return False

    def get_model(self, name: str | None = None) -> ModelInfo:
        """Get loaded model, loading if necessary."""
        name = name or settings.models.default_model
        if name not in self.models or not self.models[name].loaded:
            return self.load_model(name)
        return self.models[name]

    def list_models(self) -> list[dict[str, Any]]:
        """List all discovered models with metadata."""
        return [
            {
                "name": m.name,
                "path": str(m.path),
                "backend": m.backend,
                "device": m.device,
                "loaded": m.loaded,
                "classes": m.classes,
                "input_shape": m.input_shape,
                "metadata": m.metadata,
            }
            for m in self.models.values()
        ]

    async def benchmark_model(
        self,
        name: str,
        batch_sizes: list[int] = None,
        iterations: int = 100,
    ) -> dict[str, Any]:
        """Benchmark model inference performance."""
        model_info = self.get_model(name)
        batch_sizes = batch_sizes or [1, 2, 4, 8]
        results = {}

        device = torch.device(model_info.device)
        if device.type == "cuda":
            torch.cuda.synchronize()

        for batch_size in batch_sizes:
            if batch_size > settings.models.max_batch_size:
                continue

            dummy_input = torch.randn(batch_size, 3, *model_info.input_shape).to(device)
            times = []

            # Warmup
            with torch.no_grad():
                for _ in range(10):
                    _ = model_info.model(dummy_input, verbose=False)

            # Benchmark
            if device.type == "cuda":
                torch.cuda.synchronize()

            for _ in range(iterations):
                start = time.perf_counter()
                with torch.no_grad():
                    _ = model_info.model(dummy_input, verbose=False)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                times.append(elapsed)

            times.sort()
            results[f"batch_{batch_size}"] = {
                "mean_ms": sum(times) / len(times) * 1000,
                "median_ms": times[len(times) // 2] * 1000,
                "p95_ms": times[int(len(times) * 0.95)] * 1000,
                "p99_ms": times[int(len(times) * 0.99)] * 1000,
                "fps": batch_size / (sum(times) / len(times)),
            }

            # Record metrics
            observe_histogram(
                INFERENCE_DURATION,
                sum(times) / len(times),
                {"model": name, "device": model_info.device, "batch_size": str(batch_size)},
            )
            observe_histogram(INFERENCE_BATCH_SIZE, batch_size, {"model": name})

        # GPU memory
        if device.type == "cuda":
            set_gauge(GPU_MEMORY_USED, torch.cuda.memory_allocated(device), {"device": str(device)})
            set_gauge(GPU_UTILIZATION, 0.0, {"device": str(device)})  # Would need nvidia-ml-py for real utilization

        logger.info("benchmark_completed", model=name, results=results)
        return results

    def export_to_onnx(self, name: str, output_path: Path | None = None) -> Path:
        """Export PyTorch model to ONNX format."""
        model_info = self.get_model(name)
        if model_info.backend != "pytorch":
            raise ValueError(f"Model '{name}' is not a PyTorch model")

        output_path = output_path or self.model_path / f"{name}.onnx"
        logger.info("exporting_to_onnx", name=name, output=str(output_path))

        model_info.model.export(format="onnx", opset=12, simplify=True)
        # Ultralytics saves to runs/detect/export/ by default
        exported = Path("runs/detect/export") / f"{name}.onnx"
        if exported.exists():
            shutil.move(str(exported), str(output_path))
        else:
            # Try alternative location
            for p in Path(".").rglob(f"{name}.onnx"):
                shutil.move(str(p), str(output_path))
                break

        logger.info("onnx_export_completed", output=str(output_path))
        return output_path

    def build_tensorrt_engine(self, onnx_path: Path, output_path: Path | None = None) -> Path:
        """Build TensorRT engine from ONNX model."""
        if not shutil.which("trtexec"):
            raise RuntimeError("TensorRT trtexec not found in PATH")

        output_path = output_path or onnx_path.with_suffix(".engine")
        logger.info("building_tensorrt_engine", onnx=str(onnx_path), output=str(output_path))

        precision = settings.models.tensorrt_precision
        cmd = [
            "trtexec",
            f"--onnx={onnx_path}",
            f"--saveEngine={output_path}",
            f"--fp16" if precision in ("fp16", "int8") else "",
            f"--int8" if precision == "int8" else "",
            "--explicitBatch",
            "--workspace=4096",  # 4GB
        ]
        cmd = [c for c in cmd if c]

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if result.returncode != 0:
            logger.error("tensorrt_build_failed", stderr=result.stderr)
            raise RuntimeError(f"TensorRT build failed: {result.stderr}")

        logger.info("tensorrt_engine_built", output=str(output_path))
        return output_path


# Global registry instance
_model_registry: ModelRegistry | None = None


def get_model_registry() -> ModelRegistry:
    """Get global model registry instance."""
    global _model_registry
    if _model_registry is None:
        _model_registry = ModelRegistry()
    return _model_registry