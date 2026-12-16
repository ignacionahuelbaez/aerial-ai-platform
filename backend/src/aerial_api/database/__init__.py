"""
Database module for Aerial API.
"""

from aerial_api.database.connection import get_engine, get_session_factory, init_db, close_db, get_session
from aerial_api.database.models import Job, Frame, Detection, Track, Event, Zone
from aerial_api.database.repositories import (
    JobRepository,
    FrameRepository,
    DetectionRepository,
    TrackRepository,
    EventRepository,
    ZoneRepository,
)

__all__ = [
    "get_engine",
    "get_session_factory",
    "init_db",
    "close_db",
    "get_session",
    "Job",
    "Frame",
    "Detection",
    "Track",
    "Event",
    "Zone",
    "JobRepository",
    "FrameRepository",
    "DetectionRepository",
    "TrackRepository",
    "EventRepository",
    "ZoneRepository",
]