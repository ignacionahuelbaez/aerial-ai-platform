"""
Prometheus metrics for Aerial AI Engine.

Provides standardized metrics for monitoring inference performance,
queue throughput, database operations, and system health.
"""

from collections.abc import Callable
from functools import wraps
import sys
from time import perf_counter
from typing import ParamSpec, TypeVar

from prometheus_client import Counter, Gauge, Histogram, Info, generate_latest
from prometheus_client.core import CollectorRegistry

from aerial.config import settings

# Create custom registry for this service
registry = CollectorRegistry()
if settings.metrics.enabled:
    from prometheus_client import REGISTRY
    # Use default registry in production for /metrics endpoint
    registry = REGISTRY

# Service info
SERVICE_INFO = Info(
    "aerial_engine_info",
    "Aerial AI Engine service information",
    registry=registry,
)
SERVICE_INFO.info({"version": "0.1.0", "component": "engine"})

# Job metrics
JOBS_CREATED = Counter(
    "aerial_jobs_created_total",
    "Total number of jobs created",
    ["source_type"],
    registry=registry,
)

JOBS_COMPLETED = Counter(
    "aerial_jobs_completed_total",
    "Total number of jobs completed",
    ["status"],  # success, failed, cancelled
    registry=registry,
)

JOBS_IN_PROGRESS = Gauge(
    "aerial_jobs_in_progress",
    "Number of jobs currently being processed",
    registry=registry,
)

JOB_PROCESSING_DURATION = Histogram(
    "aerial_job_processing_duration_seconds",
    "Job processing duration in seconds",
    ["source_type"],
    buckets=[1, 5, 10, 30, 60, 120, 300, 600, 1800, 3600],
    registry=registry,
)

# Frame metrics
FRAMES_PROCESSED = Counter(
    "aerial_frames_processed_total",
    "Total number of frames processed",
    ["job_id", "status"],  # success, failed, skipped
    registry=registry,
)

FRAME_PROCESSING_DURATION = Histogram(
    "aerial_frame_processing_duration_seconds",
    "Frame processing duration in seconds",
    ["stage"],  # ingest, preprocess, inference, tracking, postprocess, geo, storage
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
    registry=registry,
)

# Inference metrics
INFERENCE_DURATION = Histogram(
    "aerial_inference_duration_seconds",
    "Model inference duration in seconds",
    ["model", "device", "batch_size"],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
    registry=registry,
)

INFERENCE_BATCH_SIZE = Histogram(
    "aerial_inference_batch_size",
    "Inference batch size distribution",
    ["model"],
    buckets=[1, 2, 4, 8, 16, 32],
    registry=registry,
)

GPU_MEMORY_USED = Gauge(
    "aerial_gpu_memory_used_bytes",
    "GPU memory used in bytes",
    ["device"],
    registry=registry,
)

GPU_UTILIZATION = Gauge(
    "aerial_gpu_utilization_percent",
    "GPU utilization percentage",
    ["device"],
    registry=registry,
)

# Detection metrics
DETECTIONS_TOTAL = Counter(
    "aerial_detections_total",
    "Total number of detections",
    ["model", "class_name"],
    registry=registry,
)

DETECTIONS_PER_FRAME = Histogram(
    "aerial_detections_per_frame",
    "Number of detections per frame",
    buckets=[0, 1, 2, 5, 10, 20, 50, 100, 200],
    registry=registry,
)

CONFIDENCE_DISTRIBUTION = Histogram(
    "aerial_detection_confidence",
    "Detection confidence score distribution",
    ["class_name"],
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99],
    registry=registry,
)

# Tracking metrics
TRACKS_ACTIVE = Gauge(
    "aerial_tracks_active",
    "Number of currently active tracks",
    ["job_id"],
    registry=registry,
)

TRACKS_CREATED = Counter(
    "aerial_tracks_created_total",
    "Total number of tracks created",
    ["class_name"],
    registry=registry,
)

TRACKS_LOST = Counter(
    "aerial_tracks_lost_total",
    "Total number of tracks lost",
    ["class_name", "reason"],  # timeout, left_frame, low_confidence
    registry=registry,
)

TRACK_DURATION = Histogram(
    "aerial_track_duration_seconds",
    "Track duration in seconds",
    ["class_name"],
    buckets=[1, 5, 10, 30, 60, 120, 300, 600],
    registry=registry,
)

# Geo-registration metrics
GEO_REGISTRATION_DURATION = Histogram(
    "aerial_geo_registration_duration_seconds",
    "Geo-registration processing duration",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25],
    registry=registry,
)

GEO_UNCERTAINTY = Histogram(
    "aerial_geo_uncertainty_meters",
    "Geo-registration uncertainty in meters",
    buckets=[0.5, 1, 2, 5, 10, 20, 50, 100],
    registry=registry,
)

# Event metrics
EVENTS_EMITTED = Counter(
    "aerial_events_emitted_total",
    "Total number of events emitted",
    ["event_type"],  # detection_new, track_start, track_lost, zone_enter, zone_exit
    registry=registry,
)

# Queue metrics
QUEUE_DEPTH = Gauge(
    "aerial_queue_depth",
    "Current queue depth",
    ["queue_name"],
    registry=registry,
)

QUEUE_PROCESSING_DURATION = Histogram(
    "aerial_queue_processing_duration_seconds",
    "Time spent processing queue items",
    ["queue_name"],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
    registry=registry,
)

# Database metrics
DB_QUERY_DURATION = Histogram(
    "aerial_db_query_duration_seconds",
    "Database query duration",
    ["operation", "table"],
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
    registry=registry,
)

DB_POOL_USAGE = Gauge(
    "aerial_db_pool_usage",
    "Database connection pool usage",
    ["state"],  # idle, used, overflow
    registry=registry,
)

# Error metrics
ERRORS_TOTAL = Counter(
    "aerial_errors_total",
    "Total number of errors",
    ["component", "error_type"],
    registry=registry,
)

P = ParamSpec("P")
R = TypeVar("R")


def track_duration(metric: Histogram, labels: dict[str, str] | None = None) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator to track function execution duration."""

    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @wraps(func)
        def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            start = perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                duration = perf_counter() - start
                try:
                    metric.labels(**(labels or {})).observe(duration)
                except Exception as e:
                    print(f"METRICS ERROR in {metric._name}: {e}", file=sys.stderr)
                    import traceback
                    traceback.print_exc()
                    raise

        @wraps(func)
        async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            start = perf_counter()
            try:
                return await func(*args, **kwargs)
            finally:
                duration = perf_counter() - start
                try:
                    metric.labels(**(labels or {})).observe(duration)
                except Exception as e:
                    print(f"METRICS ERROR in {metric._name}: {e}", file=sys.stderr)
                    import traceback
                    traceback.print_exc()
                    raise

        import asyncio
        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return sync_wrapper

    return decorator


def increment_counter(metric: Counter, labels: dict[str, str] | None = None, value: float = 1.0) -> None:
    """Increment a counter metric."""
    metric.labels(**(labels or {})).inc(value)


def set_gauge(metric: Gauge, value: float, labels: dict[str, str] | None = None) -> None:
    """Set a gauge metric value."""
    metric.labels(**(labels or {})).set(value)


def observe_histogram(metric: Histogram, value: float, labels: dict[str, str] | None = None) -> None:
    """Observe a histogram metric."""
    metric.labels(**(labels or {})).observe(value)


def get_metrics() -> bytes:
    """Get Prometheus metrics in text format."""
    return generate_latest(registry)
