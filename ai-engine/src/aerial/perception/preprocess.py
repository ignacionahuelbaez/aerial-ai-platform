"""
Image preprocessing for Aerial AI Engine.

Handles decoding, resizing, normalization, tiling (SAHI), and batching.
"""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import UUID

import cv2
import numpy as np
import torch
from PIL import Image

from aerial.config import settings
from aerial.logging import get_logger
from aerial.metrics import track_duration, FRAME_PROCESSING_DURATION

logger = get_logger(__name__)


@dataclass
class ProcessedFrame:
    """Result of frame preprocessing."""
    tensor: torch.Tensor  # [C, H, W] normalized
    original_shape: tuple[int, int]  # (height, width)
    scale: float
    padding: tuple[int, int, int, int]  # top, left, bottom, right
    tiles: list["TileInfo"] | None = None
    metadata: dict[str, Any] | None = None


@dataclass
class TileInfo:
    """Information about a tile for SAHI reconstruction."""
    x: int
    y: int
    width: int
    height: int
    scale: float


def decode_image(data: bytes | str | Path | np.ndarray) -> np.ndarray:
    """Decode image from bytes, file path, numpy array, or storage URI."""
    if isinstance(data, bytes):
        nparr = np.frombuffer(data, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    elif isinstance(data, (str, Path)):
        img = cv2.imread(str(data), cv2.IMREAD_COLOR)
    elif isinstance(data, np.ndarray):
        img = data
    else:
        raise TypeError(f"Unsupported image data type: {type(data)}")

    if img is None:
        raise ValueError("Failed to decode image")

    # Convert BGR to RGB
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def letterbox_resize(
    image: np.ndarray,
    target_shape: tuple[int, int] = (640, 640),
    color: tuple[int, int, int] = (114, 114, 114),
    stride: int = 32,
    auto: bool = True,  # CAMBIO: default True para paridad con Ultralytics
) -> tuple[np.ndarray, float, tuple[int, int, int, int]]:
    """
    Resize image with unchanged aspect ratio using padding (Ultralytics-style).

    Args:
        image: Input image (H, W, C)
        target_shape: Target (height, width)
        color: Padding color (BGR)
        stride: Model stride for padding alignment
        auto: If True, use minimum rectangle padding (Ultralytics default).
              If False, pad to exact target_shape.

    Returns:
        resized_image, scale, (pad_top, pad_left, pad_bottom, pad_right)
    """
    h, w = image.shape[:2]
    target_h, target_w = target_shape

    # Scale ratio (new / old)
    scale = min(target_w / w, target_h / h)

    # Compute new dimensions
    new_w, new_h = int(round(w * scale)), int(round(h * scale))

    # Resize
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    if auto:
        # Ultralytics-style: minimum rectangle padding
        # Pad to stride multiple
        pad_w = (stride - new_w % stride) % stride
        pad_h = (stride - new_h % stride) % stride
        
        # Center the padding
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        pad_top = pad_h // 2
        pad_bottom = pad_h - pad_top
    else:
        # Legacy: pad to exact target_shape
        pad_w = (stride - new_w % stride) % stride
        pad_h = (stride - new_h % stride) % stride
        pad_w_total = max(pad_w, target_w - new_w)
        pad_h_total = max(pad_h, target_h - new_h)
        
        pad_left = pad_w_total // 2
        pad_right = pad_w_total - pad_left
        pad_top = pad_h_total // 2
        pad_bottom = pad_h_total - pad_top

    # Add padding
    padded = cv2.copyMakeBorder(
        resized, pad_top, pad_bottom, pad_left, pad_right,
        cv2.BORDER_CONSTANT, value=color
    )

    return padded, scale, (pad_top, pad_left, pad_bottom, pad_right)


def normalize_image(image: np.ndarray, mean: tuple[float, float, float] = (0.485, 0.456, 0.406), std: tuple[float, float, float] = (0.229, 0.224, 0.225)) -> np.ndarray:
    """Normalize image with ImageNet statistics (or custom)."""
    image = image.astype(np.float32) / 255.0
    mean = np.array(mean, dtype=np.float32).reshape(1, 1, 3)
    std = np.array(std, dtype=np.float32).reshape(1, 1, 3)
    return (image - mean) / std


def image_to_tensor(image: np.ndarray) -> torch.Tensor:
    """Convert HWC numpy array to CHW torch tensor."""
    tensor = torch.from_numpy(image.transpose(2, 0, 1)).float()
    return tensor


@track_duration(FRAME_PROCESSING_DURATION, {"stage": "preprocess"})
def preprocess_frame(
    image_data: bytes | str | Path,
    target_shape: tuple[int, int] = (640, 640),
    letterbox: bool = True,
    letterbox_auto: bool = True,      # auto=True para paridad con Ultralytics
    letterbox_stride: int = 32,       # stride del modelo
    normalize: bool = True,
) -> ProcessedFrame:
    """Full preprocessing pipeline for a single frame."""
    # Decode
    image = decode_image(image_data)
    original_shape = image.shape[:2]

    if letterbox:
        resized, scale, padding = letterbox_resize(
            image, target_shape, 
            stride=letterbox_stride,
            auto=letterbox_auto,
        )
    else:
        resized = cv2.resize(image, target_shape, interpolation=cv2.INTER_LINEAR)
        scale = min(target_shape[0] / original_shape[1], target_shape[1] / original_shape[0])
        padding = (0, 0, 0, 0)

    # Ultralytics YOLO expects 0-1 range, not ImageNet normalization
    normalized = resized.astype(np.float32) / 255.0

    tensor = image_to_tensor(normalized)

    return ProcessedFrame(
        tensor=tensor,
        original_shape=original_shape,
        scale=scale,
        padding=padding,
        metadata={},
    )


def create_tiles(
    image: np.ndarray,
    tile_size: int = 640,
    overlap: float = 0.2,
) -> list[tuple[np.ndarray, TileInfo]]:
    """
    Slice large image into overlapping tiles (SAHI approach).

    Returns list of (tile_image, TileInfo).
    """
    h, w = image.shape[:2]
    stride = int(tile_size * (1 - overlap))

    tiles = []
    for y in range(0, h, stride):
        for x in range(0, w, stride):
            # Calculate tile boundaries
            x_end = min(x + tile_size, w)
            y_end = min(y + tile_size, h)
            tile_w = x_end - x
            tile_h = y_end - y

            # Extract tile
            tile = image[y:y_end, x:x_end]

            # Pad if necessary
            if tile_h < tile_size or tile_w < tile_size:
                pad_h = tile_size - tile_h
                pad_w = tile_size - tile_w
                tile = cv2.copyMakeBorder(
                    tile, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(114, 114, 114)
                )

            tile_info = TileInfo(
                x=x, y=y, width=tile_w, height=tile_h, scale=1.0
            )
            tiles.append((tile, tile_info))

    return tiles


@track_duration(FRAME_PROCESSING_DURATION, {"stage": "preprocess_sahi"})
def preprocess_sahi(
    image_data: bytes | str | Path,
    tile_size: int = 640,
    overlap: float = 0.2,
    target_shape: tuple[int, int] = (640, 640),
) -> list[ProcessedFrame]:
    """
    Preprocess large image using SAHI tiling.

    Returns list of ProcessedFrame for each tile.
    """
    image = decode_image(image_data)
    original_shape = image.shape[:2]

    raw_tiles = create_tiles(image, tile_size, overlap)
    processed_tiles = []

    for tile_img, tile_info in raw_tiles:
        # Resize tile to target shape (usually same as tile_size)
        if tile_img.shape[:2] != target_shape:
            resized, scale, padding = letterbox_resize(tile_img, target_shape)
        else:
            resized = tile_img
            scale = 1.0
            padding = (0, 0, 0, 0)

        normalized = normalize_image(resized)
        tensor = image_to_tensor(normalized)

        processed = ProcessedFrame(
            tensor=tensor,
            original_shape=original_shape,
            scale=scale,
            padding=padding,
            tiles=[tile_info],
            metadata={"sahi": True, "tile_x": tile_info.x, "tile_y": tile_info.y},
        )
        processed_tiles.append(processed)

    return processed_tiles


def collate_batch(frames: list[ProcessedFrame]) -> torch.Tensor:
    """Collate list of ProcessedFrame into batch tensor [B, C, H, W]."""
    tensors = [f.tensor for f in frames]
    return torch.stack(tensors, dim=0)


def unletterbox_coords(
    coords: np.ndarray,
    scale: float,
    padding: tuple[int, int, int, int],
    original_shape: tuple[int, int],
) -> np.ndarray:
    """
    Convert coordinates from letterboxed space back to original image space.

    Args:
        coords: [N, 4] array of [x, y, w, h] or [x1, y1, x2, y2] in normalized (0-1) letterbox space
        scale: Scale factor used in letterbox
        padding: (top, left, bottom, right) padding in pixels
        original_shape: (height, width) of original image

    Returns:
        Coordinates in original image pixel space
    """
    pad_top, pad_left, _, _ = padding
    h_orig, w_orig = original_shape

    # Convert normalized to pixel coordinates in letterboxed image
    coords_px = coords.copy()
    coords_px[:, [0, 2]] *= w_orig * scale  # x coordinates
    coords_px[:, [1, 3]] *= h_orig * scale  # y coordinates

    # Remove padding
    coords_px[:, [0, 2]] -= pad_left
    coords_px[:, [1, 3]] -= pad_top

    # Scale back to original
    coords_px /= scale

    # Clip to image bounds
    coords_px[:, [0, 2]] = np.clip(coords_px[:, [0, 2]], 0, w_orig)
    coords_px[:, [1, 3]] = np.clip(coords_px[:, [1, 3]], 0, h_orig)

    return coords_px


def merge_sahi_detections(
    detections: list[dict],
    tile_infos: list[TileInfo],
    original_shape: tuple[int, int],
    iou_threshold: float = 0.5,
) -> list[dict]:
    """
    Merge detections from SAHI tiles back to original image coordinates.

    Uses NMS to remove duplicates across tile overlaps.
    """
    if not detections:
        return []

    all_boxes = []
    for det, tile_info in zip(detections, tile_infos):
        # Convert normalized bbox to original image coordinates
        x, y, w, h = det["bbox"]
        # Denormalize to tile coordinates
        x_px = x * tile_info.width
        y_px = y * tile_info.height
        w_px = w * tile_info.width
        h_px = h * tile_info.height

        # Add tile offset
        x_px += tile_info.x
        y_px += tile_info.y

        # Normalize to original image
        x_norm = x_px / original_shape[1]
        y_norm = y_px / original_shape[0]
        w_norm = w_px / original_shape[1]
        h_norm = h_px / original_shape[0]

        merged_det = det.copy()
        merged_det["bbox"] = [x_norm, y_norm, w_norm, h_norm]
        all_boxes.append(merged_det)

    # Apply NMS across all merged detections
    return nms_detections(all_boxes, iou_threshold)


def nms_detections(detections: list[dict], iou_threshold: float = 0.5) -> list[dict]:
    """Non-Maximum Suppression for detection list."""
    if not detections:
        return []

    # Sort by confidence descending
    detections = sorted(detections, key=lambda d: d["confidence"], reverse=True)

    keep = []
    while detections:
        best = detections.pop(0)
        keep.append(best)

        # Remove overlapping detections
        remaining = []
        for det in detections:
            if det["class_name"] != best["class_name"]:
                remaining.append(det)
                continue

            iou = compute_iou(best["bbox"], det["bbox"])
            if iou < iou_threshold:
                remaining.append(det)

        detections = remaining

    return keep


def compute_iou(box1: list[float], box2: list[float]) -> float:
    """Compute IoU between two boxes in [x, y, w, h] normalized format."""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2

    # Convert to x1, y1, x2, y2
    box1_coords = [x1, y1, x1 + w1, y1 + h1]
    box2_coords = [x2, y2, x2 + w2, y2 + h2]

    # Intersection
    xi1 = max(box1_coords[0], box2_coords[0])
    yi1 = max(box1_coords[1], box2_coords[1])
    xi2 = min(box1_coords[2], box2_coords[2])
    yi2 = min(box1_coords[3], box2_coords[3])

    if xi2 <= xi1 or yi2 <= yi1:
        return 0.0

    inter_area = (xi2 - xi1) * (yi2 - yi1)
    box1_area = w1 * h1
    box2_area = w2 * h2
    union_area = box1_area + box2_area - inter_area

    return inter_area / union_area