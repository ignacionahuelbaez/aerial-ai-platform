"""
Redis-backed job and frame queues for Aerial AI Engine.

Uses Redis Streams for durable, ordered message processing with consumer groups.
"""

import json
import uuid
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from uuid import UUID

import redis.asyncio as redis
from redis.asyncio import Redis

from aerial.config import settings
from aerial.logging import get_logger
from aerial.metrics import (
    QUEUE_DEPTH,
    QUEUE_PROCESSING_DURATION,
    observe_histogram,
)

logger = get_logger(__name__)

# Global Redis connection pool
_redis_pool: redis.ConnectionPool | None = None


def get_redis_pool() -> redis.ConnectionPool:
    """Get or create Redis connection pool."""
    global _redis_pool
    if _redis_pool is None:
        _redis_pool = redis.ConnectionPool.from_url(
            settings.redis.url,
            max_connections=settings.redis.max_connections,
            socket_timeout=settings.redis.socket_timeout,
            socket_connect_timeout=settings.redis.socket_connect_timeout,
            decode_responses=True,
        )
    return _redis_pool


async def get_redis() -> Redis:
    """Get Redis client from pool."""
    return redis.Redis(connection_pool=get_redis_pool())


@dataclass
class JobMessage:
    """Job queue message."""
    job_id: UUID
    source_type: str  # UPLOAD, STREAM, BATCH
    config: dict[str, Any]
    files: list[str] | None = None  # Storage URIs
    priority: int = 0  # Higher = more urgent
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

    @classmethod
    def from_json(cls, data: str) -> "JobMessage":
        obj = json.loads(data)
        obj["job_id"] = UUID(obj["job_id"])
        obj["created_at"] = datetime.fromisoformat(obj["created_at"])
        return cls(**obj)


@dataclass
class FrameMessage:
    """Frame processing message."""
    frame_id: UUID
    job_id: UUID | None
    stream_id: UUID | None
    frame_number: int | None
    storage_uri: str
    timestamp_ns: int
    metadata: dict[str, Any] | None = None

    def to_json(self) -> str:
        return json.dumps({
            "frame_id": str(self.frame_id),
            "job_id": str(self.job_id) if self.job_id else None,
            "stream_id": str(self.stream_id) if self.stream_id else None,
            "frame_number": self.frame_number,
            "storage_uri": self.storage_uri,
            "timestamp_ns": self.timestamp_ns,
            "metadata": self.metadata,
        })

    @classmethod
    def from_json(cls, data: str) -> "FrameMessage":
        obj = json.loads(data)
        obj["frame_id"] = UUID(obj["frame_id"])
        obj["job_id"] = UUID(obj["job_id"]) if obj.get("job_id") else None
        obj["stream_id"] = UUID(obj["stream_id"]) if obj.get("stream_id") else None
        return cls(**obj)


class JobQueue:
    """Redis Stream-based job queue with priority support."""

    def __init__(self, redis_client: Redis | None = None):
        self.redis = redis_client
        self.queue_name = settings.queue.job_queue_name
        self._consumer_group = "aerial-workers"
        self._consumer_name = f"worker-{uuid.uuid4().hex[:8]}"

    async def _ensure_redis(self) -> Redis:
        if self.redis is None:
            self.redis = await get_redis()
        return self.redis

    async def _ensure_group(self) -> None:
        """Create consumer group if not exists."""
        r = await self._ensure_redis()
        try:
            await r.xgroup_create(self.queue_name, self._consumer_group, id="0", mkstream=True)
        except redis.ResponseError as e:
            if "BUSYGROUP" not in str(e):
                raise

    async def enqueue(self, message: JobMessage) -> str:
        """Add job to queue. Returns message ID."""
        r = await self._ensure_redis()
        # Use sorted set for priority queue
        score = -message.priority * 1e12 + message.created_at.timestamp() * 1e6
        msg_id = await r.zadd(self.queue_name + ":priority", {message.to_json(): score})
        await r.xadd(self.queue_name, {"data": message.to_json()})
        QUEUE_DEPTH.labels(queue_name="jobs").inc()
        logger.debug("job_enqueued", job_id=str(message.job_id), priority=message.priority)
        return msg_id

    async def dequeue(self, count: int = 10, block_ms: int = 5000) -> list[tuple[str, JobMessage]]:
        """Get next jobs from queue using consumer group."""
        r = await self._ensure_redis()
        await self._ensure_group()

        messages = await r.xreadgroup(
            self._consumer_group,
            self._consumer_name,
            {self.queue_name: ">"},
            count=count,
            block=block_ms,
        )

        results = []
        for _stream, msgs in messages:
            for msg_id, data in msgs:
                try:
                    job_msg = JobMessage.from_json(data["data"])
                    results.append((msg_id, job_msg))
                except Exception as e:
                    logger.exception("job_deserialize_failed", msg_id=msg_id, error=str(e))
                    await r.xack(self.queue_name, self._consumer_group, msg_id)

        return results

    async def ack(self, msg_id: str) -> bool:
        """Acknowledge processed message."""
        r = await self._ensure_redis()
        result = await r.xack(self.queue_name, self._consumer_group, msg_id)
        if result:
            QUEUE_DEPTH.labels(queue_name="jobs").dec()
        return result > 0

    async def nack(self, msg_id: str, requeue: bool = True) -> bool:
        """Negative acknowledgment - optionally requeue."""
        r = await self._ensure_redis()
        if requeue:
            # Re-add to stream for retry
            msg = await r.xrange(self.queue_name, min=msg_id, max=msg_id, count=1)
            if msg:
                await r.xadd(self.queue_name, {"data": msg[0][1]["data"]})
        return await self.ack(msg_id)

    async def get_depth(self) -> int:
        """Get approximate queue depth."""
        r = await self._ensure_redis()
        return await r.xlen(self.queue_name)

    async def close(self) -> None:
        """Close Redis connection."""
        if self.redis:
            await self.redis.close()


class FrameQueue:
    """Per-job/stream frame queue using Redis Streams."""

    def __init__(self, redis_client: Redis | None = None):
        self.redis = redis_client

    async def _ensure_redis(self) -> Redis:
        if self.redis is None:
            self.redis = await get_redis()
        return self.redis

    def _queue_name(self, job_id: UUID | None = None, stream_id: UUID | None = None) -> str:
        if job_id:
            return f"{settings.queue.frame_queue_prefix}:job:{job_id}"
        if stream_id:
            return f"{settings.queue.frame_queue_prefix}:stream:{stream_id}"
        return f"{settings.queue.frame_queue_prefix}:global"

    async def enqueue_frame(self, message: FrameMessage) -> str:
        """Add frame to processing queue."""
        r = await self._ensure_redis()
        queue = self._queue_name(message.job_id, message.stream_id)
        msg_id = await r.xadd(queue, {"data": message.to_json()})
        QUEUE_DEPTH.labels(queue_name=f"frames:{queue}").inc()
        return msg_id

    async def enqueue_batch(self, messages: list[FrameMessage]) -> int:
        """Add multiple frames efficiently using pipeline."""
        if not messages:
            return 0
        r = await self._ensure_redis()
        pipe = r.pipeline()
        for msg in messages:
            queue = self._queue_name(msg.job_id, msg.stream_id)
            pipe.xadd(queue, {"data": msg.to_json()})
            QUEUE_DEPTH.labels(queue_name=f"frames:{queue}").inc()
        await pipe.execute()
        return len(messages)

    async def dequeue_frames(
        self,
        job_id: UUID | None = None,
        stream_id: UUID | None = None,
        count: int = 50,
        block_ms: int = 1000,
    ) -> list[tuple[str, FrameMessage]]:
        """Get next frames from queue."""
        r = await self._ensure_redis()
        queue = self._queue_name(job_id, stream_id)

        messages = await r.xread({queue: "0"}, count=count, block=block_ms)
        results = []
        for _stream, msgs in messages:
            for msg_id, data in msgs:
                try:
                    frame_msg = FrameMessage.from_json(data["data"])
                    results.append((msg_id, frame_msg))
                except Exception as e:
                    logger.exception("frame_deserialize_failed", msg_id=msg_id, error=str(e))

        return results

    async def ack_frame(self, msg_id: str, job_id: UUID | None = None, stream_id: UUID | None = None) -> bool:
        """Acknowledge frame processing."""
        r = await self._ensure_redis()
        queue = self._queue_name(job_id, stream_id)
        result = await r.xdel(queue, msg_id)
        if result:
            QUEUE_DEPTH.labels(queue_name=f"frames:{queue}").dec()
        return result > 0

    async def get_depth(self, job_id: UUID | None = None, stream_id: UUID | None = None) -> int:
        """Get frame queue depth."""
        r = await self._ensure_redis()
        queue = self._queue_name(job_id, stream_id)
        return await r.xlen(queue)


# Global instances
_job_queue: JobQueue | None = None
_frame_queue: FrameQueue | None = None


def get_job_queue() -> JobQueue:
    """Get global job queue instance."""
    global _job_queue
    if _job_queue is None:
        _job_queue = JobQueue()
    return _job_queue


def get_frame_queue() -> FrameQueue:
    """Get global frame queue instance."""
    global _frame_queue
    if _frame_queue is None:
        _frame_queue = FrameQueue()
    return _frame_queue


@asynccontextmanager
async def job_processor(
    handler: Callable[[JobMessage], Any],
    concurrency: int = 4,
) -> AsyncGenerator[None, None]:
    """Context manager for running job processor workers."""
    queue = get_job_queue()
    logger.info("job_processor_starting", concurrency=concurrency)

    async def worker(worker_id: int):
        while True:
            try:
                messages = await queue.dequeue(count=1, block_ms=5000)
                for msg_id, job_msg in messages:
                    start = __import__("time").perf_counter()
                    try:
                        await handler(job_msg)
                        await queue.ack(msg_id)
                        observe_histogram(
                            QUEUE_PROCESSING_DURATION,
                            __import__("time").perf_counter() - start,
                            {"queue_name": "jobs"},
                        )
                    except Exception as e:
                        logger.exception("job_processing_failed", job_id=str(job_msg.job_id), error=str(e))
                        await queue.nack(msg_id, requeue=True)
            except Exception as e:
                logger.exception("worker_error", worker_id=worker_id, error=str(e))
                await __import__("asyncio").sleep(1)

    import asyncio
    tasks = [asyncio.create_task(worker(i)) for i in range(concurrency)]
    try:
        yield
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        logger.info("job_processor_stopped")
