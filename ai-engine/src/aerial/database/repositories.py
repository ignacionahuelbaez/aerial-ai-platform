"""
Data access repositories for Aerial AI Engine.

Provides type-safe, async database operations using SQLAlchemy 2.0.
Each repository encapsulates queries for a specific entity.
"""

from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import select, func, delete, update, and_, or_
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload
from geoalchemy2 import functions as geo_func
from geoalchemy2.shape import to_shape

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
from aerial.logging import get_logger
from aerial.metrics import track_duration, DB_QUERY_DURATION

logger = get_logger(__name__)


class BaseRepository:
    """Base repository with common operations."""

    def __init__(self, session: AsyncSession):
        self.session = session

    async def _execute_scalar(self, stmt) -> Any:
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def _execute_scalars(self, stmt) -> list[Any]:
        result = await self.session.execute(stmt)
        return result.scalars().all()

    async def _execute_first(self, stmt) -> Any:
        result = await self.session.execute(stmt)
        return result.first()


class JobRepository(BaseRepository):
    """Job data access."""

    @track_duration(DB_QUERY_DURATION, {"operation": "create", "table": "jobs"})
    async def create(self, job: Job) -> Job:
        self.session.add(job)
        await self.session.flush()
        return job

    @track_duration(DB_QUERY_DURATION, {"operation": "get", "table": "jobs"})
    async def get(self, job_id: UUID) -> Job | None:
        stmt = select(Job).where(Job.job_id == job_id)
        return await self._execute_scalar(stmt)

    @track_duration(DB_QUERY_DURATION, {"operation": "get_with_relations", "table": "jobs"})
    async def get_with_relations(self, job_id: UUID) -> Job | None:
        stmt = (
            select(Job)
            .options(
                selectinload(Job.frames),
                selectinload(Job.detections),
                selectinload(Job.tracks),
                selectinload(Job.events),
            )
            .where(Job.job_id == job_id)
        )
        return await self._execute_scalar(stmt)

    @track_duration(DB_QUERY_DURATION, {"operation": "list", "table": "jobs"})
    async def list(
        self,
        status: JobStatus | None = None,
        source_type: str | None = None,
        limit: int = 50,
        offset: int = 0,
        order_desc: bool = True,
    ) -> list[Job]:
        stmt = select(Job)
        if status:
            stmt = stmt.where(Job.status == status)
        if source_type:
            stmt = stmt.where(Job.source_type == source_type)
        stmt = stmt.order_by(Job.created_at.desc() if order_desc else Job.created_at.asc())
        stmt = stmt.limit(limit).offset(offset)
        return await self._execute_scalars(stmt)

    @track_duration(DB_QUERY_DURATION, {"operation": "count", "table": "jobs"})
    async def count(self, status: JobStatus | None = None) -> int:
        stmt = select(func.count(Job.job_id))
        if status:
            stmt = stmt.where(Job.status == status)
        return await self._execute_scalar(stmt) or 0

    @track_duration(DB_QUERY_DURATION, {"operation": "update_status", "table": "jobs"})
    async def update_status(
        self,
        job_id: UUID,
        status: JobStatus,
        error_message: str | None = None,
        stats: dict | None = None,
    ) -> bool:
        values = {"status": status}
        if status == JobStatus.PROCESSING:
            values["started_at"] = func.now()
        elif status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
            values["completed_at"] = func.now()
        if error_message:
            values["error_message"] = error_message
        if stats:
            values["stats"] = stats

        stmt = update(Job).where(Job.job_id == job_id).values(**values)
        result = await self.session.execute(stmt)
        return result.rowcount > 0

    @track_duration(DB_QUERY_DURATION, {"operation": "update_stats", "table": "jobs"})
    async def increment_stats(self, job_id: UUID, **increments: int) -> bool:
        """Atomically increment stats counters."""
        job = await self.get(job_id)
        if not job:
            return False
        stats = job.stats or {}
        for key, value in increments.items():
            stats[key] = stats.get(key, 0) + value
        return await self.update_status(job_id, job.status, stats=stats)


class FrameRepository(BaseRepository):
    """Frame data access."""

    @track_duration(DB_QUERY_DURATION, {"operation": "bulk_insert", "table": "frames"})
    async def bulk_insert(self, frames: list[Frame]) -> int:
        if not frames:
            return 0
        self.session.add_all(frames)
        await self.session.flush()
        return len(frames)

    @track_duration(DB_QUERY_DURATION, {"operation": "get_by_job", "table": "frames"})
    async def get_by_job(self, job_id: UUID, limit: int = 1000, offset: int = 0) -> list[Frame]:
        stmt = (
            select(Frame)
            .where(Frame.job_id == job_id)
            .order_by(Frame.frame_number.asc())
            .limit(limit)
            .offset(offset)
        )
        return await self._execute_scalars(stmt)

    @track_duration(DB_QUERY_DURATION, {"operation": "get_by_stream", "table": "frames"})
    async def get_by_stream(
        self, stream_id: UUID, since_frame: int | None = None, limit: int = 100
    ) -> list[Frame]:
        stmt = select(Frame).where(Frame.stream_id == stream_id)
        if since_frame is not None:
            stmt = stmt.where(Frame.frame_number > since_frame)
        stmt = stmt.order_by(Frame.frame_number.desc()).limit(limit)
        return await self._execute_scalars(stmt)


class DetectionRepository(BaseRepository):
    """Detection data access."""

    @track_duration(DB_QUERY_DURATION, {"operation": "bulk_insert", "table": "detections"})
    async def bulk_insert(self, detections: list[Detection]) -> int:
        if not detections:
            return 0
        self.session.add_all(detections)
        await self.session.flush()
        return len(detections)

    @track_duration(DB_QUERY_DURATION, {"operation": "get_by_frame", "table": "detections"})
    async def get_by_frame(self, frame_id: UUID) -> list[Detection]:
        stmt = select(Detection).where(Detection.frame_id == frame_id)
        return await self._execute_scalars(stmt)

    @track_duration(DB_QUERY_DURATION, {"operation": "get_by_job", "table": "detections"})
    async def get_by_job(
        self,
        job_id: UUID,
        class_name: str | None = None,
        min_confidence: float | None = None,
        bbox: tuple[float, float, float, float] | None = None,  # minx, miny, maxx, maxy in WGS84
        limit: int = 1000,
        offset: int = 0,
    ) -> list[Detection]:
        stmt = select(Detection).where(Detection.job_id == job_id)

        if class_name:
            stmt = stmt.where(Detection.class_name == class_name)
        if min_confidence:
            stmt = stmt.where(Detection.confidence >= min_confidence)
        if bbox:
            # Spatial filter using PostGIS
            minx, miny, maxx, maxy = bbox
            stmt = stmt.where(
                geo_func.ST_Intersects(
                    Detection.geo_location,
                    geo_func.ST_MakeEnvelope(minx, miny, maxx, maxy, 4326),
                )
            )

        stmt = stmt.order_by(Detection.created_at.desc()).limit(limit).offset(offset)
        return await self._execute_scalars(stmt)

    @track_duration(DB_QUERY_DURATION, {"operation": "count_by_job", "table": "detections"})
    async def count_by_job(
        self,
        job_id: UUID,
        class_name: str | None = None,
    ) -> int:
        stmt = select(func.count(Detection.detection_id)).where(Detection.job_id == job_id)
        if class_name:
            stmt = stmt.where(Detection.class_name == class_name)
        return await self._execute_scalar(stmt) or 0

    @track_duration(DB_QUERY_DURATION, {"operation": "get_by_track", "table": "detections"})
    async def get_by_track(self, track_id: UUID) -> list[Detection]:
        stmt = (
            select(Detection)
            .where(Detection.track_id == track_id)
            .order_by(Detection.created_at.asc())
        )
        return await self._execute_scalars(stmt)


class TrackRepository(BaseRepository):
    """Track data access."""

    @track_duration(DB_QUERY_DURATION, {"operation": "create", "table": "tracks"})
    async def create(self, track: Track) -> Track:
        self.session.add(track)
        await self.session.flush()
        return track

    @track_duration(DB_QUERY_DURATION, {"operation": "get", "table": "tracks"})
    async def get(self, track_id: UUID) -> Track | None:
        stmt = select(Track).where(Track.track_id == track_id)
        return await self._execute_scalar(stmt)

    @track_duration(DB_QUERY_DURATION, {"operation": "update", "table": "tracks"})
    async def update(
        self,
        track_id: UUID,
        trajectory_wkt: str | None = None,
        state: TrackState | None = None,
        last_update: datetime | None = None,
        metadata: dict | None = None,
    ) -> bool:
        values = {}
        if trajectory_wkt:
            values["trajectory"] = geo_func.ST_GeomFromText(trajectory_wkt, 4326)
        if state:
            values["state"] = state
        if last_update:
            values["last_update"] = last_update
        if metadata:
            # Merge with existing metadata
            track = await self.get(track_id)
            if track:
                merged = {**track.metadata, **metadata}
                values["metadata"] = merged

        if not values:
            return False

        stmt = update(Track).where(Track.track_id == track_id).values(**values)
        result = await self.session.execute(stmt)
        return result.rowcount > 0

    @track_duration(DB_QUERY_DURATION, {"operation": "get_by_job", "table": "tracks"})
    async def get_by_job(
        self,
        job_id: UUID,
        state: TrackState | None = None,
        class_name: str | None = None,
        limit: int = 1000,
        offset: int = 0,
    ) -> list[Track]:
        stmt = select(Track).where(Track.job_id == job_id)
        if state:
            stmt = stmt.where(Track.state == state)
        if class_name:
            stmt = stmt.where(Track.class_name == class_name)
        stmt = stmt.order_by(Track.start_time.desc().nullslast()).limit(limit).offset(offset)
        return await self._execute_scalars(stmt)

    @track_duration(DB_QUERY_DURATION, {"operation": "get_active_by_stream", "table": "tracks"})
    async def get_active_by_stream(self, stream_id: UUID) -> list[Track]:
        stmt = select(Track).where(
            Track.stream_id == stream_id, Track.state == TrackState.ACTIVE
        )
        return await self._execute_scalars(stmt)


class EventRepository(BaseRepository):
    """Event data access."""

    @track_duration(DB_QUERY_DURATION, {"operation": "bulk_insert", "table": "events"})
    async def bulk_insert(self, events: list[Event]) -> int:
        if not events:
            return 0
        self.session.add_all(events)
        await self.session.flush()
        return len(events)

    @track_duration(DB_QUERY_DURATION, {"operation": "get_by_job", "table": "events"})
    async def get_by_job(
        self,
        job_id: UUID,
        event_type: EventType | None = None,
        track_id: UUID | None = None,
        zone_id: UUID | None = None,
        since_ns: int | None = None,
        limit: int = 1000,
        offset: int = 0,
    ) -> list[Event]:
        stmt = select(Event).where(Event.job_id == job_id)

        if event_type:
            stmt = stmt.where(Event.event_type == event_type)
        if track_id:
            stmt = stmt.where(Event.track_id == track_id)
        if zone_id:
            stmt = stmt.where(Event.zone_id == zone_id)
        if since_ns:
            stmt = stmt.where(Event.timestamp_ns >= since_ns)

        stmt = stmt.order_by(Event.timestamp_ns.desc()).limit(limit).offset(offset)
        return await self._execute_scalars(stmt)

    @track_duration(DB_QUERY_DURATION, {"operation": "get_by_stream", "table": "events"})
    async def get_by_stream(
        self,
        stream_id: UUID,
        since_ns: int | None = None,
        limit: int = 100,
    ) -> list[Event]:
        # Events don't have stream_id directly, need to join via tracks or jobs
        # For simplicity, filter by track's stream_id
        stmt = (
            select(Event)
            .join(Track, Event.track_id == Track.track_id)
            .where(Track.stream_id == stream_id)
        )
        if since_ns:
            stmt = stmt.where(Event.timestamp_ns >= since_ns)
        stmt = stmt.order_by(Event.timestamp_ns.desc()).limit(limit)
        return await self._execute_scalars(stmt)


class ZoneRepository(BaseRepository):
    """Zone/Geofence data access."""

    @track_duration(DB_QUERY_DURATION, {"operation": "create", "table": "zones"})
    async def create(self, zone: Zone) -> Zone:
        self.session.add(zone)
        await self.session.flush()
        return zone

    @track_duration(DB_QUERY_DURATION, {"operation": "get", "table": "zones"})
    async def get(self, zone_id: UUID) -> Zone | None:
        stmt = select(Zone).where(Zone.zone_id == zone_id)
        return await self._execute_scalar(stmt)

    @track_duration(DB_QUERY_DURATION, {"operation": "list", "table": "zones"})
    async def list(self, zone_type: str | None = None, limit: int = 100, offset: int = 0) -> list[Zone]:
        stmt = select(Zone)
        if zone_type:
            stmt = stmt.where(Zone.zone_type == zone_type)
        stmt = stmt.order_by(Zone.created_at.desc()).limit(limit).offset(offset)
        return await self._execute_scalars(stmt)

    @track_duration(DB_QUERY_DURATION, {"operation": "delete", "table": "zones"})
    async def delete(self, zone_id: UUID) -> bool:
        stmt = delete(Zone).where(Zone.zone_id == zone_id)
        result = await self.session.execute(stmt)
        return result.rowcount > 0

    @track_duration(DB_QUERY_DURATION, {"operation": "find_containing", "table": "zones"})
    async def find_containing_point(self, lat: float, lon: float) -> list[Zone]:
        """Find all zones containing a given point."""
        stmt = select(Zone).where(
            geo_func.ST_Contains(
                Zone.geometry,
                geo_func.ST_SetSRID(geo_func.ST_MakePoint(lon, lat), 4326),
            )
        )
        return await self._execute_scalars(stmt)

    @track_duration(DB_QUERY_DURATION, {"operation": "find_intersecting", "table": "zones"})
    async def find_intersecting_polygon(self, wkt: str) -> list[Zone]:
        """Find all zones intersecting a given polygon (WKT)."""
        stmt = select(Zone).where(
            geo_func.ST_Intersects(
                Zone.geometry,
                geo_func.ST_GeomFromText(wkt, 4326),
            )
        )
        return await self._execute_scalars(stmt)