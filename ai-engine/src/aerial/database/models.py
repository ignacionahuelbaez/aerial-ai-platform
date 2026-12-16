"""
SQLAlchemy 2.0 models for Aerial AI Engine.

Defines the core database schema for jobs, frames, detections, tracks, events, and zones.
Uses PostGIS for geospatial data types and indexing.
"""

import enum
from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    JSON,
    BigInteger,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from geoalchemy2 import Geography, Geometry
from geoalchemy2 import Geometry, Geography


class Base(DeclarativeBase):
    """Base class for all models."""
    pass


class JobStatus(str, enum.Enum):
    PENDING = "PENDING"
    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class EventType(str, enum.Enum):
    DETECTION_NEW = "DETECTION_NEW"
    TRACK_START = "TRACK_START"
    TRACK_UPDATE = "TRACK_UPDATE"
    TRACK_LOST = "TRACK_LOST"
    ZONE_ENTER = "ZONE_ENTER"
    ZONE_EXIT = "ZONE_EXIT"
    ATTRIBUTE_CHANGE = "ATTRIBUTE_CHANGE"
    ERROR = "ERROR"


class TrackState(str, enum.Enum):
    ACTIVE = "ACTIVE"
    LOST = "LOST"
    REMOVED = "REMOVED"


class Job(Base):
    """Processing job - batch or stream."""
    __tablename__ = "jobs"
    __table_args__ = (
        Index("ix_jobs_status_created", "status", "created_at"),
        Index("ix_jobs_source_type", "source_type"),
        {"schema": "perception"},
    )

    job_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, default=uuid4
    )
    status: Mapped[JobStatus] = mapped_column(
        Enum(JobStatus, native_enum=False), default=JobStatus.PENDING, nullable=False
    )
    config: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    stats: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    source_type: Mapped[str | None] = mapped_column(String(20), nullable=True)  # UPLOAD, STREAM, BATCH
    source_uri: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    # Relationships
    frames: Mapped[list["Frame"]] = relationship(
        back_populates="job", lazy="dynamic", cascade="all, delete-orphan"
    )
    detections: Mapped[list["Detection"]] = relationship(
        back_populates="job", lazy="dynamic", cascade="all, delete-orphan"
    )
    tracks: Mapped[list["Track"]] = relationship(
        back_populates="job", lazy="dynamic", cascade="all, delete-orphan"
    )
    events: Mapped[list["Event"]] = relationship(
        back_populates="job", lazy="dynamic", cascade="all, delete-orphan"
    )


class Frame(Base):
    """Video frame or image metadata."""
    __tablename__ = "frames"
    __table_args__ = (
        Index("ix_frames_job_id", "job_id"),
        Index("ix_frames_stream_id", "stream_id"),
        Index("ix_frames_frame_number", "job_id", "frame_number"),
        Index("ix_frames_timestamp", "timestamp_ns"),
        {"schema": "perception"},
    )

    frame_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, default=uuid4
    )
    job_id: Mapped[UUID | None] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("perception.jobs.job_id", ondelete="CASCADE"), nullable=True
    )
    stream_id: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True), nullable=True)
    frame_number: Mapped[int | None] = mapped_column(Integer, nullable=True)
    timestamp_ns: Mapped[int] = mapped_column(BigInteger, nullable=False)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    geo_ref: Mapped[Geometry | None] = mapped_column(
        Geography(geometry_type="POINT", srid=4326), nullable=True
    )
    camera_pose: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    storage_uri: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # Relationships
    job: Mapped["Job"] = relationship(back_populates="frames")
    detections: Mapped[list["Detection"]] = relationship(
        back_populates="frame", lazy="dynamic", cascade="all, delete-orphan"
    )


class Detection(Base):
    """Object detection result."""
    __tablename__ = "detections"
    __table_args__ = (
        Index("ix_detections_frame_id", "frame_id"),
        Index("ix_detections_track_id", "track_id"),
        Index("ix_detections_job_id", "job_id"),
        Index("ix_detections_class_name", "class_name"),
        Index("ix_detections_geo_location", "geo_location", postgresql_using="gist"),
        Index("ix_detections_created_at", "created_at"),
        {"schema": "perception"},
    )

    detection_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, default=uuid4
    )
    frame_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("perception.frames.frame_id", ondelete="CASCADE"), nullable=False
    )
    job_id: Mapped[UUID | None] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("perception.jobs.job_id", ondelete="CASCADE"), nullable=True
    )
    track_id: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True), nullable=True)
    class_name: Mapped[str] = mapped_column(String(50), nullable=False)
    class_id: Mapped[int] = mapped_column(Integer, nullable=False)
    confidence: Mapped[float] = mapped_column(nullable=False)
    bbox: Mapped[dict[str, float]] = mapped_column(JSON, nullable=False)  # {x, y, w, h} normalized
    polygon: Mapped[Geometry | None] = mapped_column(
        Geometry(geometry_type="POLYGON", srid=4326), nullable=True
    )
    geo_location: Mapped[Geometry | None] = mapped_column(
        Geography(geometry_type="POINT", srid=4326), nullable=True
    )
    uncertainty_m: Mapped[float | None] = mapped_column(nullable=True)
    attributes: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # Relationships
    frame: Mapped["Frame"] = relationship(back_populates="detections")
    job: Mapped["Job"] = relationship(back_populates="detections")


class Track(Base):
    """Object track across frames."""
    __tablename__ = "tracks"
    __table_args__ = (
        Index("ix_tracks_job_id", "job_id"),
        Index("ix_tracks_stream_id", "stream_id"),
        Index("ix_tracks_class_name", "class_name"),
        Index("ix_tracks_state", "state"),
        Index("ix_tracks_trajectory", "trajectory", postgresql_using="gist"),
        {"schema": "perception"},
    )

    track_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, default=uuid4
    )
    job_id: Mapped[UUID | None] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("perception.jobs.job_id", ondelete="CASCADE"), nullable=True
    )
    stream_id: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True), nullable=True)
    class_name: Mapped[str] = mapped_column(String(50), nullable=False)
    state: Mapped[TrackState] = mapped_column(
        Enum(TrackState, native_enum=False), default=TrackState.ACTIVE, nullable=False
    )
    trajectory: Mapped[Geometry | None] = mapped_column(
        Geography(geometry_type="LINESTRING", srid=4326), nullable=True
    )
    start_time: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_update: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    metadata: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    # Relationships
    job: Mapped["Job"] = relationship(back_populates="tracks")
    events: Mapped[list["Event"]] = relationship(
        back_populates="track", lazy="dynamic", cascade="all, delete-orphan"
    )


class Event(Base):
    """System event for real-time notifications."""
    __tablename__ = "events"
    __table_args__ = (
        Index("ix_events_track_id", "track_id"),
        Index("ix_events_zone_id", "zone_id"),
        Index("ix_events_type", "event_type"),
        Index("ix_events_timestamp", "timestamp_ns"),
        Index("ix_events_job_id", "job_id"),
        {"schema": "perception"},
    )

    event_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, default=uuid4
    )
    event_type: Mapped[EventType] = mapped_column(
        Enum(EventType, native_enum=False), nullable=False
    )
    job_id: Mapped[UUID | None] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("perception.jobs.job_id", ondelete="CASCADE"), nullable=True
    )
    track_id: Mapped[UUID | None] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("perception.tracks.track_id", ondelete="SET NULL"), nullable=True
    )
    zone_id: Mapped[UUID | None] = mapped_column(PG_UUID(as_uuid=True), nullable=True)
    detection_snapshot: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    metadata: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    timestamp_ns: Mapped[int] = mapped_column(BigInteger, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )

    # Relationships
    job: Mapped["Job"] = relationship(back_populates="events")
    track: Mapped["Track"] = relationship(back_populates="events")


class Zone(Base):
    """Geofence / zone of interest."""
    __tablename__ = "zones"
    __table_args__ = (
        Index("ix_zones_geometry", "geometry", postgresql_using="gist"),
        Index("ix_zones_type", "zone_type"),
        {"schema": "perception"},
    )

    zone_id: Mapped[UUID] = mapped_column(
        PG_UUID(as_uuid=True), primary_key=True, default=uuid4
    )
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    geometry: Mapped[Geometry] = mapped_column(
        Geography(geometry_type="POLYGON", srid=4326), nullable=False
    )
    zone_type: Mapped[str] = mapped_column(String(30), default="ALERT", nullable=False)  # INCLUSION, EXCLUSION, ALERT
    metadata: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )