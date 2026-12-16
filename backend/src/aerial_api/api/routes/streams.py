"""
Stream management API routes.
"""

from typing import Any
from uuid import UUID
from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect, Query
from pydantic import BaseModel

from aerial_api.api.schemas import StreamCreate, StreamResponse
from aerial_api.queue.events import get_event_subscriber, Event
from aerial_api.logging import get_logger
from aerial_api.metrics import WS_CONNECTIONS, WS_MESSAGES, increment_counter, set_gauge

router = APIRouter(prefix="/streams", tags=["streams"])
logger = get_logger(__name__)

# In-memory stream registry (in production would use Redis/database)
STREAMS: dict[UUID, dict] = {}


class StreamStatus(BaseModel):
    stream_id: UUID
    status: str
    frames_processed: int = 0
    current_fps: float = 0.0


@router.post("", response_model=StreamResponse, status_code=201)
async def create_stream(stream: StreamCreate):
    """Register a new video stream."""
    import uuid
    stream_id = uuid.uuid4()

    STREAMS[stream_id] = {
        "stream_id": stream_id,
        "name": stream.name,
        "source_url": stream.source_url,
        "source_type": stream.source_type,
        "config": stream.config,
        "status": "registered",
        "frames_processed": 0,
    }

    logger.info("stream_created", stream_id=str(stream_id), name=stream.name)
    return StreamResponse(
        stream_id=stream_id,
        name=stream.name,
        source_url=stream.source_url,
        source_type=stream.source_type,
        status="registered",
    )


@router.get("", response_model=list[StreamResponse])
async def list_streams():
    """List all registered streams."""
    return [StreamResponse(**s) for s in STREAMS.values()]


@router.get("/{stream_id}", response_model=StreamResponse)
async def get_stream(stream_id: UUID):
    """Get stream details."""
    if stream_id not in STREAMS:
        raise HTTPException(status_code=404, detail="Stream not found")
    return StreamResponse(**STREAMS[stream_id])


@router.get("/{stream_id}/status", response_model=StreamStatus)
async def get_stream_status(stream_id: UUID):
    """Get stream processing status."""
    if stream_id not in STREAMS:
        raise HTTPException(status_code=404, detail="Stream not found")
    s = STREAMS[stream_id]
    return StreamStatus(
        stream_id=stream_id,
        status=s["status"],
        frames_processed=s["frames_processed"],
        current_fps=s.get("current_fps", 0.0),
    )


@router.delete("/{stream_id}", status_code=204)
async def delete_stream(stream_id: UUID):
    """Delete a stream."""
    if stream_id not in STREAMS:
        raise HTTPException(status_code=404, detail="Stream not found")
    del STREAMS[stream_id]
    logger.info("stream_deleted", stream_id=str(stream_id))


# WebSocket endpoint for real-time events
@router.websocket("/{stream_id}/ws")
async def stream_websocket(
    websocket: WebSocket,
    stream_id: UUID,
    events_only: bool = Query(False),
):
    """WebSocket for real-time stream events."""
    if stream_id not in STREAMS:
        await websocket.close(code=4004, reason="Stream not found")
        return

    await websocket.accept()
    logger.info("ws_connected", stream_id=str(stream_id))

    # Update metrics
    increment_counter(WS_CONNECTIONS, {"stream_id": str(stream_id)}, 1)
    set_gauge(WS_CONNECTIONS, len(STREAMS), {"stream_id": str(stream_id)})

    subscriber = get_event_subscriber()

    try:
        await subscriber.subscribe(stream_id=stream_id)

        async for event in subscriber.listen():
            # Filter events for this stream
            if event.stream_id and event.stream_id != stream_id:
                continue

            # Send event to client
            await websocket.send_json({
                "event_type": event.event_type,
                "timestamp_ns": event.timestamp_ns,
                "data": event.data,
                "job_id": str(event.job_id) if event.job_id else None,
            })

            increment_counter(WS_MESSAGES, {"direction": "sent", "type": event.event_type})

    except WebSocketDisconnect:
        logger.info("ws_disconnected", stream_id=str(stream_id))
    except Exception as e:
        logger.error("ws_error", stream_id=str(stream_id), error=str(e))
    finally:
        await subscriber.unsubscribe()
        increment_counter(WS_CONNECTIONS, {"stream_id": str(stream_id)}, -1)