"""
Prometheus metrics for Aerial API.
"""

from functools import wraps
from time import perf_counter
from typing import Callable, ParamSpec, TypeVar

from prometheus_client import Counter, Gauge, Histogram, generate_latest
from prometheus_client.core import CollectorRegistry

from aerial_api.config import settings

registry = CollectorRegistry()
if settings.environment != "development":
    from prometheus_client import REGISTRY
    registry = REGISTRY

# HTTP Metrics
HTTP_REQUESTS = Counter(
    "aerial_http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"],
    registry=registry,
)

HTTP_DURATION = Histogram(
    "aerial_http_request_duration_seconds",
    "HTTP request duration",
    ["method", "endpoint"],
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0],
    registry=registry,
)

HTTP_IN_PROGRESS = Gauge(
    "aerial_http_requests_in_progress",
    "HTTP requests currently in progress",
    ["method", "endpoint"],
    registry=registry,
)

# WebSocket Metrics
WS_CONNECTIONS = Gauge(
    "aerial_ws_connections_active",
    "Active WebSocket connections",
    ["stream_id"],
    registry=registry,
)

WS_MESSAGES = Counter(
    "aerial_ws_messages_total",
    "WebSocket messages",
    ["direction", "type"],  # sent/received, event_type
    registry=registry,
)

# Job Metrics
API_JOBS_CREATED = Counter(
    "aerial_api_jobs_created_total",
    "Jobs created via API",
    ["source_type"],
    registry=registry,
)

API_JOB_ERRORS = Counter(
    "aerial_api_job_errors_total",
    "Job creation errors",
    ["error_type"],
    registry=registry,
)

# Export Metrics
EXPORT_REQUESTS = Counter(
    "aerial_export_requests_total",
    "Export requests",
    ["format", "status"],
    registry=registry,
)

# Event Metrics (shared with ai-engine for consistency)
EVENTS_EMITTED = Counter(
    "aerial_events_emitted_total",
    "Total number of events emitted",
    ["event_type"],  # detection_new, track_start, track_lost, zone_enter, zone_exit
    registry=registry,
)

P = ParamSpec("P")
R = TypeVar("R")


def track_http(metric: Histogram, labels: dict[str, str] | None = None):
    def decorator(func: Callable[P, R]) -> Callable[P, R]:
        @wraps(func)
        async def async_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            start = perf_counter()
            try:
                return await func(*args, **kwargs)
            finally:
                metric.labels(**(labels or {})).observe(perf_counter() - start)

        @wraps(func)
        def sync_wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            start = perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                metric.labels(**(labels or {})).observe(perf_counter() - start)

        import asyncio
        return async_wrapper if asyncio.iscoroutinefunction(func) else sync_wrapper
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
    return generate_latest(registry)