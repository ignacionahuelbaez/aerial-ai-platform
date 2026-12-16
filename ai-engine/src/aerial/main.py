"""
Main entry point for Aerial AI Engine Worker.

Runs the job processor and stream processor as background workers.
"""

import asyncio
import signal
import sys
from contextlib import asynccontextmanager

from aerial.config import settings
from aerial.database import init_db, close_db
from aerial.logging import setup_logging, get_logger
from aerial.metrics import get_metrics
from aerial.perception.pipeline import PerceptionPipeline, PipelineConfig, StreamProcessor
from aerial.queue.redis_queue import get_job_queue, job_processor
from aerial.queue.events import get_event_publisher

logger = get_logger(__name__)


class Worker:
    """Main worker process."""

    def __init__(self):
        self.pipeline: PerceptionPipeline | None = None
        self.stream_processor: StreamProcessor | None = None
        self._shutdown = False

    async def start(self) -> None:
        """Initialize and start worker."""
        # Setup logging
        setup_logging()
        logger.info("worker_starting", environment=settings.environment)

        # Initialize database
        await init_db()

        # Initialize pipeline
        config = PipelineConfig(
            model_name=settings.models.default_model,
            batch_size=settings.models.max_batch_size,
            sahi_enabled=settings.inference.sahi_enabled,
            tracking_enabled=settings.tracking.enabled,
            geo_enabled=settings.geo.enabled,
        )
        self.pipeline = PerceptionPipeline(config)
        await self.pipeline.initialize()

        # Initialize stream processor
        self.stream_processor = StreamProcessor(self.pipeline)

        # Start job processor
        job_queue = get_job_queue()
        self._job_processor_task = asyncio.create_task(
            job_processor(self._handle_job, concurrency=2)
        )

        logger.info("worker_started")

    async def _handle_job(self, job_message) -> None:
        """Handle a job from the queue."""
        from aerial.database import get_session
        from aerial.database.models import Job
        from aerial.database.repositories import JobRepository

        logger.info("processing_job", job_id=str(job_message.job_id))

        async with get_session() as session:
            job_repo = JobRepository(session)
            job = await job_repo.get(job_message.job_id)

            if not job:
                logger.error("job_not_found", job_id=str(job_message.job_id))
                return

            # Update job with config from queue
            job.config = job_message.config

            await self.pipeline.process_job(job)

    async def stop(self) -> None:
        """Graceful shutdown."""
        logger.info("worker_stopping")
        self._shutdown = True

        if hasattr(self, "_job_processor_task"):
            self._job_processor_task.cancel()
            try:
                await self._job_processor_task
            except asyncio.CancelledError:
                pass

        await close_db()
        logger.info("worker_stopped")


# Global worker instance
_worker: Worker | None = None


async def main() -> None:
    """Main entry point."""
    global _worker
    _worker = Worker()

    # Setup signal handlers
    loop = asyncio.get_running_loop()

    def signal_handler():
        logger.info("shutdown_signal_received")
        asyncio.create_task(_worker.stop())

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, signal_handler)
        except NotImplementedError:
            # Windows doesn't support add_signal_handler
            pass

    try:
        await _worker.start()
        # Keep running until shutdown
        while not _worker._shutdown:
            await asyncio.sleep(1)
    except Exception as e:
        logger.error("worker_fatal_error", error=str(e))
        sys.exit(1)
    finally:
        await _worker.stop()


if __name__ == "__main__":
    asyncio.run(main())