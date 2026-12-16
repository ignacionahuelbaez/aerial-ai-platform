"""
Database module for Aerial AI Engine.

Provides async SQLAlchemy 2.0 connection management, models, and repositories.
"""

from aerial.database.connection import get_engine, get_session_factory, init_db, close_db, get_session
from aerial.database.models import (
    Job,
    Frame,
    Detection,
    Track,
    Event,
    Zone,
    JobStatus,
    EventType,
    TrackState,
)
from aerial.database.repositories import (
    JobRepository,
    FrameRepository,
    DetectionRepository,
    TrackRepository,
    EventRepository,
    ZoneRepository,
)

__all__ = [
    # Connection
    "get_engine",
    "get_session_factory",
    "init_db",
    "close_db",
    "get_session",
    # Models
    "Job",
    "Frame",
    "Detection",
    "Track",
    "Event",
    "Zone",
    "JobStatus",
    "EventType",
    "TrackState",
    # Repositories
    "JobRepository",
    "FrameRepository",
    "DetectionRepository",
    "TrackRepository",
    "EventRepository",
    "ZoneRepository",
]
