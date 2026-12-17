"""
Database module for Aerial AI Engine.

Provides async SQLAlchemy 2.0 connection management, models, and repositories.
"""

from aerial.database.connection import (
    close_db,
    get_engine,
    get_session,
    get_session_factory,
    init_db,
)
from aerial.database.models import (
    Detection,
    Event,
    EventType,
    Frame,
    Job,
    JobStatus,
    Track,
    TrackState,
    Zone,
)
from aerial.database.repositories import (
    DetectionRepository,
    EventRepository,
    FrameRepository,
    JobRepository,
    TrackRepository,
    ZoneRepository,
)

__all__ = [
    "Detection",
    "DetectionRepository",
    "Event",
    "EventRepository",
    "EventType",
    "Frame",
    "FrameRepository",
    # Models
    "Job",
    # Repositories
    "JobRepository",
    "JobStatus",
    "Track",
    "TrackRepository",
    "TrackState",
    "Zone",
    "ZoneRepository",
    "close_db",
    # Connection
    "get_engine",
    "get_session",
    "get_session_factory",
    "init_db",
]
