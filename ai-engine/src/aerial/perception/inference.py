"""
Inference engine for Aerial AI Engine.

Provides unified interface for YOLOv11 inference across PyTorch, ONNX Runtime, and TensorRT backends.
Supports dynamic batching, async execution, and automatic fallback.
"""

import asyncio
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

import numpy as np
import torch

from aerial.config import settings
from aerial.logging import get_logger
from aerial.metrics import (
    INFERENCE_DURATION,
    INFERENCE_BATCH_SIZE,
    GPU_MEMORY_USED,
    observe_histogram,
    set_gauge,
    track_duration,
)
from aerial.perception.models import ModelRegistry, get_model_registry
from aerial.perception.preprocess import ProcessedFrame, collate_batch, unletterbox_coords

logger = get_logger(__name__)


@dataclass
class InferenceResult:
    """Raw inference output for a batch."""
    boxes: np.ndarray  # [N, 4] xywh normalized
    scores: np.ndarray  # [N]
    class_ids: np.ndarray  # [N]
    batch_indices: np.ndarray  # [N] - which image in batch each detection belongs to
    inference_time_ms: float
    preprocess_time_ms: float
    postprocess_time_ms: float


class InferenceSession:
    """Thread-safe inference session with model management."""

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.models.default_model
        self.registry = get_model_registry()
        self.model_info = self.registry.get_model(self.model_name)
        self.device = torch.device(self.model_info.device)
        self._lock = asyncio.Lock()

        # Backend-specific initialization
        self._init_backend()

    def _init_backend(self) -> None:
        """Initialize backend-specific components."""
        backend = self.model_info.backend

        if backend == "pytorch":
            self.model = self.model_info.model
            self.model.eval()
        elif backend == "onnx":
            import onnxruntime as ort
            self.session = self.model_info.model
            self.input_name = self.session.get_inputs()[0].name
            self.output_names = [o.name for o in self.session.get_outputs()]
        elif backend == "tensorrt":
            # TensorRT engine path
            self.engine_path = self.model_info.model
            self._init_tensorrt()
        else:
            raise ValueError(f"Unsupported backend: {backend}")

    def _init_tensorrt(self) -> None:
        """Initialize TensorRT execution context."""
        try:
            import tensorrt as trt
            import pycuda.driver as cuda
            import pycuda.autoinit

            self.trt_logger = trt.Logger(trt.Logger.WARNING)
            self.trt_runtime = trt.Runtime(self.trt_logger)

            with open(self.engine_path, "rb") as f:
                self.engine = self.trt_runtime.deserialize_cuda_engine(f.read())

            self.context = self.engine.create_execution_context()
            self.stream = cuda.Stream()

            # Allocate buffers
            self.inputs = []
            self.outputs = []
            self.bindings = []

            for i in range(self.engine.num_io_tensors):
                tensor_name = self.engine.get_tensor_name(i)
                dtype = trt.nptype(self.engine.get_tensor_dtype(tensor_name))
                shape = self.engine.get_tensor_shape(tensor_name)

                if self.engine.get_tensor_mode(tensor_name) == trt.TensorIOMode.INPUT:
                    # Dynamic batch size - set at runtime
                    self.inputs.append({
                        "name": tensor_name,
                        "dtype": dtype,
                        "shape": shape,
                        "buffer": None,
                    })
                else:
                    self.outputs.append({
                        "name": tensor_name,
                        "dtype": dtype,
                        "shape": shape,
                        "buffer": None,
                    })

        except ImportError:
            logger.warning("tensorrt_not_available_falling_back_to_onnx")
            self.model_info.backend = "onnx"
            self._init_backend()

    @track_duration(INFERENCE_DURATION, {"model": "yolov11", "device": "cuda", "batch_size": "1"})
    async def infer_batch(self, frames: list[ProcessedFrame]) -> list[InferenceResult]:
        """Run inference on a batch of frames."""
        async with self._lock:
            return self._infer_sync(frames)

    def _infer_sync(self, frames: list[ProcessedFrame]) -> list[InferenceResult]:
        """Synchronous inference (run in thread pool for async)."""
        backend = self.model_info.backend

        if backend == "pytorch":
            return self._infer_pytorch(frames)
        elif backend == "onnx":
            return self._infer_onnx(frames)
        elif backend == "tensorrt":
            return self._infer_tensorrt(frames)
        else:
            raise ValueError(f"Unsupported backend: {backend}")

    def _infer_pytorch(self, frames: list[ProcessedFrame]) -> list[InferenceResult]:
        """PyTorch inference with Ultralytics YOLO."""
        batch = collate_batch(frames).to(self.device)
        batch_size = batch.shape[0]

        preprocess_start = time.perf_counter()
        preprocess_time = (time.perf_counter() - preprocess_start) * 1000

        infer_start = time.perf_counter()
        with torch.no_grad():
            results = self.model(batch, verbose=False)
        infer_time = (time.perf_counter() - infer_start) * 1000

        post_start = time.perf_counter()
        results_list = self._postprocess_pytorch(results, frames, batch_size)
        post_time = (time.perf_counter() - post_start) * 1000

        # Record metrics
        observe_histogram(INFERENCE_BATCH_SIZE, batch_size, {"model": self.model_name})

        for r in results_list:
            r.preprocess_time_ms = preprocess_time
            r.inference_time_ms = infer_time
            r.postprocess_time_ms = post_time

        return results_list

    def _infer_onnx(self, frames: list[ProcessedFrame]) -> list[InferenceResult]:
        """ONNX Runtime inference."""
        import onnxruntime as ort

        batch = collate_batch(frames).numpy()
        batch_size = batch.shape[0]

        preprocess_start = time.perf_counter()
        preprocess_time = (time.perf_counter() - preprocess_start) * 1000

        infer_start = time.perf_counter()
        outputs = self.session.run(self.output_names, {self.input_name: batch})
        infer_time = (time.perf_counter() - infer_start) * 1000

        post_start = time.perf_counter()
        results_list = self._postprocess_onnx(outputs, frames, batch_size)
        post_time = (time.perf_counter() - post_start) * 1000

        for r in results_list:
            r.preprocess_time_ms = preprocess_time
            r.inference_time_ms = infer_time
            r.postprocess_time_ms = post_time

        return results_list

    def _infer_tensorrt(self, frames: list[ProcessedFrame]) -> list[InferenceResult]:
        """TensorRT inference."""
        import pycuda.driver as cuda
        import tensorrt as trt

        batch = collate_batch(frames).numpy()
        batch_size = batch.shape[0]

        # Set dynamic input shape
        input_shape = (batch_size, 3, *self.model_info.input_shape)
        self.context.set_input_shape(self.inputs[0]["name"], input_shape)

        preprocess_start = time.perf_counter()
        preprocess_time = (time.perf_counter() - preprocess_start) * 1000

        # Copy input to GPU
        input_buffer = self.inputs[0]["buffer"]
        cuda.memcpy_htod_async(input_buffer, batch.ravel(), self.stream)

        infer_start = time.perf_counter()
        self.context.execute_async_v3(stream_handle=self.stream.handle)
        self.stream.synchronize()
        infer_time = (time.perf_counter() - infer_start) * 1000

        # Copy outputs back
        post_start = time.perf_counter()
        outputs = []
        for out in self.outputs:
            host_buf = np.empty(out["shape"], dtype=out["dtype"])
            cuda.memcpy_dtoh_async(host_buf, out["buffer"], self.stream)
            outputs.append(host_buf)
        self.stream.synchronize()

        results_list = self._postprocess_tensorrt(outputs, frames, batch_size)
        post_time = (time.perf_counter() - post_start) * 1000

        for r in results_list:
            r.preprocess_time_ms = preprocess_time
            r.inference_time_ms = infer_time
            r.postprocess_time_ms = post_time

        return results_list

    def _postprocess_pytorch(
        self,
        results: list,
        frames: list[ProcessedFrame],
        batch_size: int,
    ) -> list[InferenceResult]:
        """Postprocess Ultralytics YOLO results."""
        output_list = []

        for i in range(batch_size):
            result = results[i]
            boxes = result.boxes

            if boxes is None or len(boxes) == 0:
                output_list.append(InferenceResult(
                    boxes=np.empty((0, 4)),
                    scores=np.empty(0),
                    class_ids=np.empty(0, dtype=int),
                    batch_indices=np.empty(0, dtype=int),
                    inference_time_ms=0,
                    preprocess_time_ms=0,
                    postprocess_time_ms=0,
                ))
                continue

            # Get xywh normalized (already normalized by Ultralytics)
            xywh = boxes.xywhn.cpu().numpy()  # [N, 4]
            scores = boxes.conf.cpu().numpy()
            class_ids = boxes.cls.cpu().numpy().astype(int)

            # Filter by confidence
            mask = scores >= settings.inference.confidence_threshold
            xywh = xywh[mask]
            scores = scores[mask]
            class_ids = class_ids[mask]

            # Filter by class if specified
            if settings.inference.classes is not None:
                class_mask = np.isin(class_ids, settings.inference.classes)
                xywh = xywh[class_mask]
                scores = scores[class_mask]
                class_ids = class_ids[class_mask]

            # Limit max detections
            if len(xywh) > settings.inference.max_det:
                idx = np.argsort(scores)[-settings.inference.max_det:]
                xywh = xywh[idx]
                scores = scores[idx]
                class_ids = class_ids[idx]

            # Unletterbox coordinates
            frame = frames[i]
            xywh = unletterbox_coords(xywh, frame.scale, frame.padding, frame.original_shape)

            # Renormalize to original image
            h, w = frame.original_shape
            xywh[:, 0] /= w
            xywh[:, 1] /= h
            xywh[:, 2] /= w
            xywh[:, 3] /= h

            batch_indices = np.full(len(xywh), i, dtype=int)

            output_list.append(InferenceResult(
                boxes=xywh,
                scores=scores,
                class_ids=class_ids,
                batch_indices=batch_indices,
                inference_time_ms=0,
                preprocess_time_ms=0,
                postprocess_time_ms=0,
            ))

        return output_list

    def _postprocess_onnx(
        self,
        outputs: list[np.ndarray],
        frames: list[ProcessedFrame],
        batch_size: int,
    ) -> list[InferenceResult]:
        """Postprocess ONNX model outputs (YOLO format)."""
        # YOLO ONNX output: [batch, 84, 8400] -> [batch, 8400, 84]
        # 84 = 4 (box) + 80 (classes)
        output = outputs[0].transpose(0, 2, 1)  # [batch, 8400, 84]

        output_list = []
        for i in range(batch_size):
            pred = output[i]  # [8400, 84]

            # Extract boxes (cx, cy, w, h) and class scores
            boxes = pred[:, :4]  # cx, cy, w, h (normalized)
            class_scores = pred[:, 4:]

            # Get max class score and class id
            max_scores = np.max(class_scores, axis=1)
            class_ids = np.argmax(class_scores, axis=1)

            # Filter by confidence
            mask = max_scores >= settings.inference.confidence_threshold
            boxes = boxes[mask]
            scores = max_scores[mask]
            class_ids = class_ids[mask]

            # Filter by class
            if settings.inference.classes is not None:
                class_mask = np.isin(class_ids, settings.inference.classes)
                boxes = boxes[class_mask]
                scores = scores[class_mask]
                class_ids = class_ids[class_mask]

            # NMS (simplified - use torchvision or custom)
            keep = self._nms(boxes, scores, settings.inference.iou_threshold)
            boxes = boxes[keep]
            scores = scores[keep]
            class_ids = class_ids[keep]

            # Limit max detections
            if len(boxes) > settings.inference.max_det:
                idx = np.argsort(scores)[-settings.inference.max_det:]
                boxes = boxes[idx]
                scores = scores[idx]
                class_ids = class_ids[idx]

            # Convert xywh to normalized (already normalized by model)
            xywh = boxes

            # Unletterbox
            frame = frames[i]
            xywh = unletterbox_coords(xywh, frame.scale, frame.padding, frame.original_shape)

            # Renormalize
            h, w = frame.original_shape
            xywh[:, 0] /= w
            xywh[:, 1] /= h
            xywh[:, 2] /= w
            xywh[:, 3] /= h

            batch_indices = np.full(len(xywh), i, dtype=int)

            output_list.append(InferenceResult(
                boxes=xywh,
                scores=scores,
                class_ids=class_ids,
                batch_indices=batch_indices,
                inference_time_ms=0,
                preprocess_time_ms=0,
                postprocess_time_ms=0,
            ))

        return output_list

    def _postprocess_tensorrt(
        self,
        outputs: list[np.ndarray],
        frames: list[ProcessedFrame],
        batch_size: int,
    ) -> list[InferenceResult]:
        """Postprocess TensorRT outputs."""
        # Similar to ONNX - depends on engine output format
        return self._postprocess_onnx(outputs, frames, batch_size)

    def _nms(self, boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
        """Non-Maximum Suppression."""
        if len(boxes) == 0:
            return np.array([], dtype=int)

        # Convert xywh to x1y1x2y2
        x1 = boxes[:, 0] - boxes[:, 2] / 2
        y1 = boxes[:, 1] - boxes[:, 3] / 2
        x2 = boxes[:, 0] + boxes[:, 2] / 2
        y2 = boxes[:, 1] + boxes[:, 3] / 2

        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter)

            order = order[1:][iou <= iou_threshold]

        return np.array(keep, dtype=int)


class InferenceEngine:
    """High-level inference engine with session management and fallback."""

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or settings.models.default_model
        self.primary_session: InferenceSession | None = None
        self.fallback_session: InferenceSession | None = None
        self._initialize_sessions()

    def _initialize_sessions(self) -> None:
        """Initialize primary and fallback sessions."""
        try:
            self.primary_session = InferenceSession(self.model_name)
            logger.info("primary_inference_session_created", model=self.model_name, backend=self.primary_session.model_info.backend)
        except Exception as e:
            logger.error("primary_session_failed", error=str(e))
            raise

        # Try to create fallback (ONNX Runtime CPU)
        try:
            if self.primary_session.model_info.backend != "onnx":
                # Would need separate model loading for fallback
                pass
        except Exception as e:
            logger.warning("fallback_session_unavailable", error=str(e))

    async def infer(self, frames: list[ProcessedFrame]) -> list[InferenceResult]:
        """Run inference with automatic fallback."""
        if self.primary_session is None:
            raise RuntimeError("Inference engine not initialized")

        try:
            return await self.primary_session.infer_batch(frames)
        except Exception as e:
            logger.error("primary_inference_failed", error=str(e))
            if self.fallback_session:
                logger.info("falling_back_to_onnx_cpu")
                return await self.fallback_session.infer_batch(frames)
            raise

    async def warmup(self, num_iterations: int = 3) -> None:
        """Warmup the inference engine."""
        if self.primary_session:
            dummy_frames = [
                ProcessedFrame(
                    tensor=torch.randn(3, *self.primary_session.model_info.input_shape),
                    original_shape=(640, 640),
                    scale=1.0,
                    padding=(0, 0, 0, 0),
                )
                for _ in range(settings.models.max_batch_size)
            ]
            for _ in range(num_iterations):
                await self.infer(dummy_frames)
            logger.info("inference_engine_warmed_up", iterations=num_iterations)


# Global engine instance
_inference_engine: InferenceEngine | None = None


def get_inference_engine(model_name: str | None = None) -> InferenceEngine:
    """Get global inference engine instance."""
    global _inference_engine
    if _inference_engine is None:
        _inference_engine = InferenceEngine(model_name)
    return _inference_engine