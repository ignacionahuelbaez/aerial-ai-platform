"""
Event pub/sub for real-time streaming in Aerial API.

Uses Redis Pub/Sub for lightweight event broadcasting to WebSocket handlers.
Shares the same channel format as the ai-engine for interoperability.
"""

import json
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any, AsyncGenerator
from uuid import UUID

import redis.asyncio as redis

from aerial_api.config import settings
from aerial_api.logging import get_logger
from aerial_api.metrics import EVENTS_EMITTED, increment_counter

logger = get_logger(__name__)


@dataclass
class Event:
    """Structured event for real-time streaming."""
    event_type: str  # detection_new, track_start, track_lost, zone_enter, zone_exit, stats_update
    timestamp_ns: int
    data: dict[str, Any]
    job_id: UUID | None = None
    stream_id: UUID | None = None
    correlation_id: str | None = None

    def to_json(self) -> str:
        return json.dumps({
            "event_type": self.event_type,
            "timestamp_ns": self.timestamp_ns,
            "data": self.data,
            "job_id": str(self.job_id) if self.job_id else None,
            "stream_id": str(self.stream_id) if self.stream_id else None,
            "correlation_id": self.correlation_id,
        })

    @classmethod
    def from_json(cls, data: str) -> "Event":
        obj = json.loads(data)
        obj["job_id"] = UUID(obj["job_id"]) if obj.get("job_id") else None
        obj["stream_id"] = UUID(obj["stream_id"]) if obj.get("stream_id") else None
        return cls(**obj)

    @classmethod
    def create(
        cls,
        event_type: str,
        data: dict[str, Any],
        job_id: UUID | None = None,
        stream_id: UUID | None = None,
        correlation_id: str | None = None,
    ) -> "Event":
        return cls(
            event_type=event_type,
            timestamp_ns=int(datetime.utcnow().timestamp() * 1e9),
            data=data,
            job_id=job_id,
            stream_id=stream_id,
            correlation_id=correlation_id,
        )


class EventSubscriber:
    """Subscribe to event channels."""

    def __init__(self, redis_client: redis.Redis | None = None):
        self.redis = redis_client
        self._channel_prefix = "aerial:events"
        self._pubsub: redis.client.PubSub | None = None

    async def _ensure_redis(self) -> redis.Redis:
        if self.redis is None:
            from aerial_api.queue.redis_queue import get_redis
            self.redis = await get_redis()
        return self.redis

    def _channel(self, job_id: UUID | None = None, stream_id: UUID | None = None) -> str:
        if job_id:
            return f"{self._channel_prefix}:job:{job_id}"
        if stream_id:
            return f"{self._channel_prefix}:stream:{stream_id}"
        return f"{self._channel_prefix}:global"

    async def subscribe(
        self,
        job_id: UUID | None = None,
        stream_id: UUID | None = None,
        global_events: bool = True,
    ) -> None:
        """Subscribe to event channels."""
        r = await self._ensure_redis()
        self._pubsub = r.pubsub()

        channels = []
        if job_id:
            channels.append(self._channel(job_id=job_id))
        if stream_id:
            channels.append(self._channel(stream_id=stream_id))
        if global_events:
            channels.append(self._channel())

        await self._pubsub.subscribe(*channels)
        logger.info("event_subscribed", channels=channels)

    async def unsubscribe(self) -> None:
        """Unsubscribe from all channels."""
        if self._pubsub:
            await self._pubsub.unsubscribe()
            await self._pubsub.close()
            self._pubsub = None
            logger.info("event_unsubscribed")

    async def listen(self) -> AsyncGenerator[Event, None]:
        """Listen for events. Yields parsed Event objects."""
        if not self._pubsub:
            raise RuntimeError("Not subscribed. Call subscribe() first.")

        async for message in self._pubsub.listen():
            if message["type"] != "message":
                continue
            try:
                event = Event.from_json(message["data"])
                yield event
            except Exception as e:
                logger.error("event_parse_failed", error=str(e), data=message["data"][:200])

    @asynccontextmanager
    async def subscription(
        self,
        job_id: UUID | None = None,
        stream_id: UUID | None = None,
        global_events: bool = True,
    ) -> AsyncGenerator["EventSubscriber", None]:
        """Context manager for subscription lifecycle."""
        await self.subscribe(job_id, stream_id, global_events)
        try:
            yield self
        finally:
            await self.unsubscribe()


# Global instances
_event_subscriber: EventSubscriber | None = None


def get_event_subscriber() -> EventSubscriber:
    """Get global event subscriber instance."""
    global _event_subscriber
    if _event_subscriber is None:
        _event_subscriber = EventSubscriber()
    return _event_subscriber