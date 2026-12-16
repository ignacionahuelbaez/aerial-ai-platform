"""
Job management API routes.
"""

import os
import shutil
import uuid
from pathlib import Path
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from sqlalchemy.ext.asyncio import AsyncSession

from aerial_api.api.schemas import JobConfig, JobCreate, JobResponse, JobListResponse, JobStats, ExportFormat
from aerial_api.database import get_session, JobRepository, FrameRepository, DetectionRepository, TrackRepository
from aerial_api.config import settings
from aerial_api.logging import get_logger
from aerial_api.metrics import API_JOBS_CREATED, API_JOB_ERRORS, increment_counter

router = APIRouter(prefix="/jobs", tags=["jobs"])
logger = get_logger(__name__)

UPLOAD_DIR = Path(settings.storage.local_path) / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@router.post("", response_model=JobResponse, status_code=status.HTTP_202_ACCEPTED)
async def create_job(
    config: str = Form(...),
    files: list[UploadFile] = File(default=[]),
    source_type: str = Form("UPLOAD"),
    session: AsyncSession = Depends(get_session),
):
    """Create a new processing job with uploaded files."""
    try:
        job_config = JobConfig.model_validate_json(config)
    except Exception as e:
        increment_counter(API_JOB_ERRORS, {"error_type": "invalid_config"})
        raise HTTPException(status_code=400, detail=f"Invalid config: {e}")

    # Save uploaded files
    file_paths = []
    for file in files:
        if file.filename:
            # Validate extension
            ext = Path(file.filename).suffix.lower()
            if ext not in settings.storage.allowed_extensions:
                raise HTTPException(status_code=400, detail=f"File type not allowed: {ext}")

            # Save to upload directory
            file_id = uuid.uuid4()
            save_path = UPLOAD_DIR / f"{file_id}{ext}"
            with open(save_path, "wb") as f:
                shutil.copyfileobj(file.file, f)
            file_paths.append(str(save_path))

    # Create job record
    job_repo = JobRepository(session)
    job = await job_repo.create(Job(
        config=job_config.model_dump(),
        source_type=source_type,
        source_uri=";".join(file_paths) if file_paths else None,
    ))
    await session.commit()
    await session.refresh(job)

    # Enqueue for processing
    from aerial_api.queue import get_job_queue, JobMessage
    job_queue = get_job_queue()
    await job_queue.enqueue(JobMessage(
        job_id=job.job_id,
        source_type=source_type,
        config=job_config.model_dump(),
        files=file_paths,
    ))

    increment_counter(API_JOBS_CREATED, {"source_type": source_type})
    logger.info("job_created", job_id=str(job.job_id), files=len(file_paths))

    return job


@router.get("", response_model=JobListResponse)
async def list_jobs(
    status: str | None = Query(None),
    source_type: str | None = Query(None),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    session: AsyncSession = Depends(get_session),
):
    """List jobs with filtering and pagination."""
    job_repo = JobRepository(session)
    jobs = await job_repo.list(
        status=status,
        source_type=source_type,
        limit=limit,
        offset=offset,
    )
    total = await job_repo.count(status=status)

    return JobListResponse(
        jobs=[JobResponse.model_validate(j) for j in jobs],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get("/{job_id}", response_model=JobResponse)
async def get_job(job_id: UUID, session: AsyncSession = Depends(get_session)):
    """Get job details with stats."""
    job_repo = JobRepository(session)
    job = await job_repo.get_with_counts(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@router.get("/{job_id}/stats", response_model=JobStats)
async def get_job_stats(job_id: UUID, session: AsyncSession = Depends(get_session)):
    """Get job processing statistics."""
    job_repo = JobRepository(session)
    job = await job_repo.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    stats = job.stats or {}
    return JobStats(
        frames_processed=stats.get("frames_processed", 0),
        detections_count=stats.get("detections_count", 0),
        tracks_count=stats.get("tracks_count", 0),
        events_count=stats.get("events_count", 0),
        processing_time_sec=stats.get("processing_time_sec", 0.0),
    )


@router.get("/{job_id}/detections", response_model=list[Any])
async def get_job_detections(
    job_id: UUID,
    class_name: str | None = Query(None),
    min_confidence: float | None = Query(None, ge=0.0, le=1.0),
    limit: int = Query(1000, ge=1, le=5000),
    offset: int = Query(0, ge=0),
    session: AsyncSession = Depends(get_session),
):
    """Get detections for a job."""
    job_repo = JobRepository(session)
    job = await job_repo.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    detection_repo = DetectionRepository(session)
    detections = await detection_repo.get_by_job(
        job_id, class_name=class_name, min_conf=min_confidence, limit=limit, offset=offset
    )
    return detections


@router.get("/{job_id}/tracks", response_model=list[Any])
async def get_job_tracks(
    job_id: UUID,
    state: str | None = Query(None),
    limit: int = Query(1000, ge=1, le=5000),
    offset: int = Query(0, ge=0),
    session: AsyncSession = Depends(get_session),
):
    """Get tracks for a job."""
    job_repo = JobRepository(session)
    job = await job_repo.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    track_repo = TrackRepository(session)
    tracks = await track_repo.get_by_job(job_id, state=state, limit=limit, offset=offset)
    return tracks


@router.get("/{job_id}/events", response_model=list[Any])
async def get_job_events(
    job_id: UUID,
    event_type: str | None = Query(None),
    track_id: UUID | None = Query(None),
    limit: int = Query(1000, ge=1, le=5000),
    offset: int = Query(0, ge=0),
    session: AsyncSession = Depends(get_session),
):
    """Get events for a job."""
    job_repo = JobRepository(session)
    job = await job_repo.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    from aerial_api.database.repositories import EventRepository
    event_repo = EventRepository(session)
    events = await event_repo.get_by_job(
        job_id, event_type=event_type, track_id=track_id, limit=limit, offset=offset
    )
    return events


@router.get("/{job_id}/export")
async def export_job_results(
    job_id: UUID,
    format: ExportFormat = Query(ExportFormat.GEOJSON),
    session: AsyncSession = Depends(get_session),
):
    """Export job results in various formats."""
    job_repo = JobRepository(session)
    job = await job_repo.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    from aerial_api.database.repositories import DetectionRepository, TrackRepository
    detection_repo = DetectionRepository(session)
    track_repo = TrackRepository(session)

    detections = await detection_repo.get_by_job(job_id, limit=10000)
    tracks = await track_repo.get_by_job(job_id, limit=10000)

    if format == ExportFormat.GEOJSON:
        from fastapi.responses import StreamingResponse
        import json

        features = []
        for det in detections:
            if det.geo_location:
                features.append({
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [det.geo_location.lon, det.geo_location.lat]},
                    "properties": {
                        "detection_id": str(det.detection_id),
                        "class_name": det.class_name,
                        "confidence": det.confidence,
                        "track_id": str(det.track_id) if det.track_id else None,
                        **det.attributes,
                    }
                })

        geojson = {"type": "FeatureCollection", "features": features}
        return StreamingResponse(
            iter([json.dumps(geojson)]),
            media_type="application/geo+json",
            headers={"Content-Disposition": f"attachment; filename=job_{job_id}.geojson"}
        )

    # Other formats would be implemented similarly
    return {"message": f"Export format {format} not yet implemented"}


@router.delete("/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_job(job_id: UUID, session: AsyncSession = Depends(get_session)):
    """Delete a job and all associated data."""
    job_repo = JobRepository(session)
    job = await job_repo.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    # Delete associated files
    if job.source_uri:
        for path in job.source_uri.split(";"):
            try:
                os.remove(path)
            except OSError:
                pass

    # Database cascade will handle frames, detections, tracks, events
    await session.delete(job)
    await session.commit()
    logger.info("job_deleted", job_id=str(job_id))