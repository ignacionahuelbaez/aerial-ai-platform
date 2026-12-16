"""
Redis queue for job processing in Aerial API.
"""

import json
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

import redis.asyncio as redis

from aerial_api.config import settings
from aerial_api.logging import get_logger

logger = get_logger(__name__)

_redis_pool: redis.ConnectionPool | None = None


def get_redis_pool() -> redis.ConnectionPool:
    global _redis_pool
    if _redis_pool is None:
        _redis_pool = redis.ConnectionPool.from_url(
            settings.redis.url,
            decode_responses=True,
        )
    return _redis_pool


async def get_redis() -> redis.Redis:
    return redis.Redis(connection_pool=get_redis_pool())


@dataclass
class JobMessage:
    job_id: UUID
    source_type: str
    config: dict[str, Any]
    files: list[str] | None = None
    priority: int = 0
    created_at: datetime = None

    def __post_init__(self):
        if self.created_at is None:
            self.created_at = datetime.utcnow()

    def to_json(self) -> str:
        return json.dumps({
            "job_id": str(self.job_id),
            "source_type": self.source_type,
            "config": self.config,
            "files": self.files,
            "priority": self.priority,
            "created_at": self.created_at.isoformat(),
        })


class JobQueue:
    def __init__(self, redis_client: redis.Redis | None = None):
        self.redis = redis_client
        self.queue_name = settings.job_queue_name

    async def _ensure_redis(self) -> redis.Redis:
        if self.redis is None:
            self.redis = await get_redis()
        return self.redis

    async def enqueue(self, message: JobMessage) -> str:
        r = await self._ensure_redis()
        # Use sorted set for priority queue
        score = -message.priority * 1e12 + message.created_at.timestamp() * 1e6
        await r.zadd(self.queue_name + ":priority", {message.to_json(): score})
        await r.xadd(self.queue_name, {"data": message.to_json()})
        logger.debug("job_enqueued", job_id=str(message.job_id))
        return "ok"

    async def get_depth(self) -> int:
        r = await self._ensure_redis()
        return await r.xlen(self.queue_name)


_job_queue: JobQueue | None = None


def get_job_queue() -> JobQueue:
    global _job_queue
    if _job_queue is None:
        _job_queue = JobQueue()
    return _job_queue