"""
Pydantic schemas for Aerial API requests and responses.
"""

from datetime import datetime
from typing import Any
from uuid import UUID
from enum import Enum

from pydantic import BaseModel, Field, ConfigDict


class JobStatus(str, Enum):
    PENDING = "PENDING"
    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class EventType(str, Enum):
    DETECTION_NEW = "DETECTION_NEW"
    TRACK_START = "TRACK_START"
    TRACK_UPDATE = "TRACK_UPDATE"
    TRACK_LOST = "TRACK_LOST"
    ZONE_ENTER = "ZONE_ENTER"
    ZONE_EXIT = "ZONE_EXIT"
    ATTRIBUTE_CHANGE = "ATTRIBUTE_CHANGE"
    ERROR = "ERROR"


class TrackState(str, Enum):
    ACTIVE = "ACTIVE"
    LOST = "LOST"
    REMOVED = "REMOVED"


# Job Schemas
class JobConfig(BaseModel):
    model: str = "yolov11m"
    confidence_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    max_det: int = Field(default=300, ge=1, le=1000)
    classes: list[int] | None = None
    tracking: dict[str, Any] = Field(default_factory=dict)
    geo: dict[str, Any] = Field(default_factory=dict)
    preprocess: dict[str, Any] = Field(default_factory=dict)
    output: dict[str, Any] = Field(default_factory=dict)


class JobCreate(BaseModel):
    config: JobConfig
    source_type: str = "UPLOAD"  # UPLOAD, STREAM, BATCH


class JobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    job_id: UUID
    status: JobStatus
    config: dict[str, Any]
    stats: dict[str, Any]
    source_type: str | None
    source_uri: str | None
    error_message: str | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None


class JobListResponse(BaseModel):
    jobs: list[JobResponse]
    total: int
    limit: int
    offset: int


class JobStats(BaseModel):
    frames_processed: int = 0
    detections_count: int = 0
    tracks_count: int = 0
    events_count: int = 0
    processing_time_sec: float = 0.0


# Detection Schemas
class BoundingBox(BaseModel):
    x: float = Field(ge=0.0, le=1.0)
    y: float = Field(ge=0.0, le=1.0)
    w: float = Field(ge=0.0, le=1.0)
    h: float = Field(ge=0.0, le=1.0)


class GeoLocation(BaseModel):
    lat: float
    lon: float
    alt: float
    uncertainty_m: float | None = None


class DetectionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    detection_id: UUID
    frame_id: UUID
    track_id: UUID | None
    class_name: str
    class_id: int
    confidence: float
    bbox: BoundingBox
    geo_location: GeoLocation | None
    attributes: dict[str, Any]
    created_at: datetime


class DetectionsListResponse(BaseModel):
    detections: list[DetectionResponse]
    total: int
    limit: int
    offset: int


# Track Schemas
class TrackResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    track_id: UUID
    job_id: UUID | None
    stream_id: UUID | None
    class_name: str
    state: TrackState
    trajectory: dict | None  # GeoJSON LineString
    start_time: datetime | None
    last_update: datetime | None
    metadata: dict[str, Any]


class TracksListResponse(BaseModel):
    tracks: list[TrackResponse]
    total: int
    limit: int
    offset: int


# Event Schemas
class EventResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    event_id: UUID
    event_type: EventType
    job_id: UUID | None
    track_id: UUID | None
    zone_id: UUID | None
    detection_snapshot: dict[str, Any] | None
    metadata: dict[str, Any]
    timestamp_ns: int
    created_at: datetime


class EventsListResponse(BaseModel):
    events: list[EventResponse]
    total: int
    limit: int
    offset: int


# Zone Schemas
class ZoneCreate(BaseModel):
    name: str
    geometry: dict  # GeoJSON Polygon
    zone_type: str = "ALERT"  # INCLUSION, EXCLUSION, ALERT
    metadata: dict[str, Any] = Field(default_factory=dict)


class ZoneResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    zone_id: UUID
    name: str
    geometry: dict
    zone_type: str
    metadata: dict[str, Any]
    created_at: datetime
    updated_at: datetime


# Export Schemas
class ExportFormat(str, Enum):
    GEOJSON = "geojson"
    COCO = "coco"
    CSV = "csv"
    PARQUET = "parquet"


# Stream Schemas
class StreamCreate(BaseModel):
    name: str
    source_url: str  # RTSP, HTTP, WebRTC offer
    source_type: str = "RTSP"
    config: dict[str, Any] = Field(default_factory=dict)


class StreamResponse(BaseModel):
    stream_id: UUID
    name: str
    source_url: str
    source_type: str
    status: str
    created_at: datetime


# Model Schemas
class ModelInfo(BaseModel):
    name: str
    path: str
    backend: str
    device: str
    loaded: bool
    classes: list[str]
    input_shape: list[int]


# Health & Metrics
class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    database: dict
    redis: dict
    gpu: dict | None = None


# WebSocket Messages
class WSEvent(BaseModel):
    type: str
    timestamp_ns: int
    data: dict[str, Any]


class WSMessage(BaseModel):
    event_type: str
    payload: dict[str, Any]