"""
Common types for Aerial AI Engine.

Shared type definitions to avoid circular imports.
"""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class TrackState(StrEnum):
    """Estado de un track."""
    NEW = "NEW"
    ACTIVE = "ACTIVE"
    LOST = "LOST"
    REMOVED = "REMOVED"


@dataclass
class TrackedObject:
    """Objeto trackeado con información completa."""
    track_id: int
    detection: Any
    state: TrackState
    trajectory: list[tuple[float, float]] = field(default_factory=list)  # (x_norm, y_norm)
    velocity: tuple[float, float] = (0.0, 0.0)  # (vx, vy) normalizado/frame
    age: int = 0                    # Frames desde creación
    time_since_update: int = 0      # Frames sin actualizar
    class_name: str = ""
    class_id: int = -1
    confidence: float = 0.0
    bbox_norm: list[float] = field(default_factory=list)  # [x, y, w, h] normalizado
