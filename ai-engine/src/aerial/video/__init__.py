"""
Video processing module for Aerial AI Engine.
"""

from aerial.video.reader import VideoReader, FrameData
from aerial.video.processor import VideoProcessor
from aerial.video.writer import OutputWriter

__all__ = [
    "VideoReader",
    "FrameData",
    "VideoProcessor",
    "OutputWriter",
]