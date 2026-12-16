"""
Data access repositories for Aerial API.
"""

from datetime import datetime
from typing import Any
from uuid import UUID

from sqlalchemy import select, func, delete, update, and_
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload
from geoalchemy2 import functions as geo_func

from aerial_api.database.models import Job, Frame, Detection, Track, Event, Zone, JobStatus, EventType, TrackState
from aerial_api.logging import get_logger

logger = get_logger(__name__)


class BaseRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def _scalar(self, stmt):
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def _scalars(self, stmt):
        result = await self.session.execute(stmt)
        return result.scalars().all()

    async def _first(self, stmt):
        result = await self.session.execute(stmt)
        return result.first()


class JobRepository(BaseRepository):
    async def create(self, job: Job) -> Job:
        self.session.add(job)
        await self.session.flush()
        return job

    async def get(self, job_id: UUID) -> Job | None:
        stmt = select(Job).where(Job.job_id == job_id)
        return await self._scalar(stmt)

    async def get_with_counts(self, job_id: UUID) -> Job | None:
        stmt = (
            select(Job)
            .options(selectinload(Job.frames), selectinload(Job.detections), selectinload(Job.tracks))
            .where(Job.job_id == job_id)
        )
        return await self._scalar(stmt)

    async def list(
        self,
        status: JobStatus | None = None,
        source_type: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[Job]:
        stmt = select(Job)
        if status:
            stmt = stmt.where(Job.status == status)
        if source_type:
            stmt = stmt.where(Job.source_type == source_type)
        stmt = stmt.order_by(Job.created_at.desc()).limit(limit).offset(offset)
        return await self._scalars(stmt)

    async def count(self, status: JobStatus | None = None) -> int:
        stmt = select(func.count(Job.job_id))
        if status:
            stmt = stmt.where(Job.status == status)
        return await self._scalar(stmt) or 0

    async def update_status(self, job_id: UUID, status: JobStatus, **extra) -> bool:
        values = {"status": status}
        if status == JobStatus.PROCESSING:
            values["started_at"] = func.now()
        elif status in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
            values["completed_at"] = func.now()
        values.update(extra)

        stmt = update(Job).where(Job.job_id == job_id).values(**values)
        result = await self.session.execute(stmt)
        return result.rowcount > 0


class FrameRepository(BaseRepository):
    async def bulk_insert(self, frames: list[Frame]) -> int:
        if not frames:
            return 0
        self.session.add_all(frames)
        await self.session.flush()
        return len(frames)

    async def get_by_job(self, job_id: UUID, limit: int = 1000, offset: int = 0) -> list[Frame]:
        stmt = select(Frame).where(Frame.job_id == job_id).order_by(Frame.frame_number.asc()).limit(limit).offset(offset)
        return await self._scalars(stmt)


class DetectionRepository(BaseRepository):
    async def bulk_insert(self, detections: list[Detection]) -> int:
        if not detections:
            return 0
        self.session.add_all(detections)
        await self.session.flush()
        return len(detections)

    async def get_by_job(
        self,
        job_id: UUID,
        class_name: str | None = None,
        min_conf: float | None = None,
        limit: int = 1000,
        offset: int = 0,
    ) -> list[Detection]:
        stmt = select(Detection).where(Detection.job_id == job_id)
        if class_name:
            stmt = stmt.where(Detection.class_name == class_name)
        if min_conf:
            stmt = stmt.where(Detection.confidence >= min_conf)
        stmt = stmt.order_by(Detection.created_at.desc()).limit(limit).offset(offset)
        return await self._scalars(stmt)

    async def count_by_job(self, job_id: UUID, class_name: str | None = None) -> int:
        stmt = select(func.count(Detection.detection_id)).where(Detection.job_id == job_id)
        if class_name:
            stmt = stmt.where(Detection.class_name == class_name)
        return await self._scalar(stmt) or 0


class TrackRepository(BaseRepository):
    async def create(self, track: Track) -> Track:
        self.session.add(track)
        await self.session.flush()
        return track

    async def get(self, track_id: UUID) -> Track | None:
        stmt = select(Track).where(Track.track_id == track_id)
        return await self._scalar(stmt)

    async def get_by_job(
        self,
        job_id: UUID,
        state: TrackState | None = None,
        limit: int = 1000,
        offset: int = 0,
    ) -> list[Track]:
        stmt = select(Track).where(Track.job_id == job_id)
        if state:
            stmt = stmt.where(Track.state == state)
        stmt = stmt.order_by(Track.start_time.desc().nullslast()).limit(limit).offset(offset)
        return await self._scalars(stmt)


class EventRepository(BaseRepository):
    async def bulk_insert(self, events: list[Event]) -> int:
        if not events:
            return 0
        self.session.add_all(events)
        await self.session.flush()
        return len(events)

    async def get_by_job(
        self,
        job_id: UUID,
        event_type: EventType | None = None,
        track_id: UUID | None = None,
        limit: int = 1000,
        offset: int = 0,
    ) -> list[Event]:
        stmt = select(Event).where(Event.job_id == job_id)
        if event_type:
            stmt = stmt.where(Event.event_type == event_type)
        if track_id:
            stmt = stmt.where(Event.track_id == track_id)
        stmt = stmt.order_by(Event.timestamp_ns.desc()).limit(limit).offset(offset)
        return await self._scalars(stmt)


class ZoneRepository(BaseRepository):
    async def create(self, zone: Zone) -> Zone:
        self.session.add(zone)
        await self.session.flush()
        return zone

    async def get(self, zone_id: UUID) -> Zone | None:
        stmt = select(Zone).where(Zone.zone_id == zone_id)
        return await self._scalar(stmt)

    async def list(self, zone_type: str | None = None, limit: int = 100, offset: int = 0) -> list[Zone]:
        stmt = select(Zone)
        if zone_type:
            stmt = stmt.where(Zone.zone_type == zone_type)
        stmt = stmt.order_by(Zone.created_at.desc()).limit(limit).offset(offset)
        return await self._scalars(stmt)

    async def delete(self, zone_id: UUID) -> bool:
        stmt = delete(Zone).where(Zone.zone_id == zone_id)
        result = await self.session.execute(stmt)
        return result.rowcount > 0

    async def find_containing(self, lat: float, lon: float) -> list[Zone]:
        stmt = select(Zone).where(
            geo_func.ST_Contains(
                Zone.geometry,
                geo_func.ST_SetSRID(geo_func.ST_MakePoint(lon, lat), 4326),
            )
        )
        return await self._scalars(stmt)