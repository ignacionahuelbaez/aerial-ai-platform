"""
Zone/Geofence management API routes.
"""

from typing import Any
from uuid import UUID
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from aerial_api.api.schemas import ZoneCreate, ZoneResponse
from aerial_api.database import ZoneRepository, get_session
from aerial_api.logging import get_logger
from sqlalchemy.ext.asyncio import AsyncSession
from fastapi import Depends

router = APIRouter(prefix="/zones", tags=["zones"])
logger = get_logger(__name__)


@router.post("", response_model=ZoneResponse, status_code=201)
async def create_zone(zone: ZoneCreate, session: AsyncSession = Depends(get_session)):
    """Create a new geofence zone."""
    from aerial_api.database.models import Zone
    import json

    zone_repo = ZoneRepository(session)
    db_zone = Zone(
        name=zone.name,
        geometry=zone.geometry,  # GeoJSON dict
        zone_type=zone.zone_type,
        metadata=zone.metadata,
    )
    await zone_repo.create(db_zone)
    await session.commit()
    await session.refresh(db_zone)

    logger.info("zone_created", zone_id=str(db_zone.zone_id), name=zone.name)
    return ZoneResponse.model_validate(db_zone)


@router.get("", response_model=list[ZoneResponse])
async def list_zones(
    zone_type: str | None = Query(None),
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    session: AsyncSession = Depends(get_session),
):
    """List all zones."""
    zone_repo = ZoneRepository(session)
    zones = await zone_repo.list(zone_type=zone_type, limit=limit, offset=offset)
    return [ZoneResponse.model_validate(z) for z in zones]


@router.get("/{zone_id}", response_model=ZoneResponse)
async def get_zone(zone_id: UUID, session: AsyncSession = Depends(get_session)):
    """Get zone details."""
    zone_repo = ZoneRepository(session)
    zone = await zone_repo.get(zone_id)
    if not zone:
        raise HTTPException(status_code=404, detail="Zone not found")
    return ZoneResponse.model_validate(zone)


@router.delete("/{zone_id}", status_code=204)
async def delete_zone(zone_id: UUID, session: AsyncSession = Depends(get_session)):
    """Delete a zone."""
    zone_repo = ZoneRepository(session)
    deleted = await zone_repo.delete(zone_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Zone not found")
    await session.commit()
    logger.info("zone_deleted", zone_id=str(zone_id))


@router.get("/{zone_id}/contains")
async def check_point_in_zone(
    zone_id: UUID,
    lat: float = Query(...),
    lon: float = Query(...),
    session: AsyncSession = Depends(get_session),
):
    """Check if a point is inside a zone."""
    zone_repo = ZoneRepository(session)
    zones = await zone_repo.find_containing(lat, lon)
    zone = next((z for z in zones if z.zone_id == zone_id), None)

    return {
        "zone_id": str(zone_id),
        "contains": zone is not None,
        "point": {"lat": lat, "lon": lon},
    }