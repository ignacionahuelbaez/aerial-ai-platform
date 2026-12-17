"""
Video processing module for Aerial AI Engine.
"""

from aerial.video.processor import VideoProcessor
from aerial.video.reader import FrameData, VideoReader
from aerial.video.writer import OutputWriter

__all__ = [
    "FrameData",
    "OutputWriter",
    "VideoProcessor",
    "VideoReader",
]
