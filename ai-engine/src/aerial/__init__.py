"""
Aerial AI Engine - Core Perception Pipeline

A hardware-agnostic computer vision engine for aerial imagery processing.
Supports detection (YOLOv11), tracking (ByteTrack), geo-registration, and event generation.
"""

__version__ = "0.1.0"
__author__ = "Aerial AI Platform Team"
__license__ = "MIT"

from aerial.config import settings
from aerial.logging import get_logger, setup_logging

__all__ = [
    "get_logger",
    "settings",
    "setup_logging",
]
