"""
Structured logging configuration for Aerial AI Engine.

Uses structlog for JSON-structured logs with correlation IDs,
context binding, and consistent field naming across services.
"""

import logging
import sys
from contextvars import ContextVar
from typing import Any

import structlog
from structlog.types import EventDict, Processor

from aerial.config import settings

# Context variable for correlation ID propagation
correlation_id_var: ContextVar[str | None] = ContextVar("correlation_id", default=None)


def add_correlation_id(_: Any, __: str, event_dict: EventDict) -> EventDict:
    """Add correlation ID from context variable to log event."""
    cid = correlation_id_var.get()
    if cid:
        event_dict["correlation_id"] = cid
    return event_dict


def add_service_info(_: Any, __: str, event_dict: EventDict) -> EventDict:
    """Add service identification fields."""
    event_dict["service"] = "aerial-engine"
    event_dict["version"] = "0.1.0"
    return event_dict


def add_severity_level(_: Any, __: str, event_dict: EventDict) -> EventDict:
    """Ensure severity level is present."""
    if "level" not in event_dict:
        event_dict["level"] = "info"
    return event_dict


def setup_logging() -> None:
    """Configure structlog with JSON output for production, pretty for dev."""
    shared_processors: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        add_correlation_id,
        add_service_info,
        add_severity_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True, key="timestamp"),
        structlog.processors.add_log_level,
        structlog.processors.StackInfoRenderer(),
        structlog.dev.set_exc_info,
    ]

    if settings.is_dev:
        # Pretty console output for development
        processors = shared_processors + [
            structlog.dev.ConsoleRenderer(colors=True),
        ]
    else:
        # JSON output for production
        processors = shared_processors + [
            structlog.processors.dict_tracebacks,
            structlog.processors.JSONRenderer(),
        ]

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, settings.logging.level.upper())
        ),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
        cache_logger_on_first_use=True,
    )

    # Configure standard library logging to use structlog
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, settings.logging.level.upper()),
    )

    # Reduce noise from verbose libraries
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("asyncpg").setLevel(logging.WARNING)
    logging.getLogger("redis").setLevel(logging.WARNING)
    logging.getLogger("torch").setLevel(logging.WARNING)
    logging.getLogger("ultralytics").setLevel(logging.WARNING)


def get_logger(name: str | None = None) -> structlog.BoundLogger:
    """Get a structured logger instance."""
    return structlog.get_logger(name)


class CorrelationContext:
    """Context manager for setting correlation ID."""

    def __init__(self, correlation_id: str):
        self.correlation_id = correlation_id
        self.token: structlog.contextvars.Token | None = None

    def __enter__(self):
        self.token = correlation_id_var.set(self.correlation_id)
        structlog.contextvars.bind_contextvars(correlation_id=self.correlation_id)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.token:
            correlation_id_var.reset(self.token)
        structlog.contextvars.clear_contextvars()


def bind_context(**kwargs: Any) -> None:
    """Bind key-value pairs to current logging context."""
    structlog.contextvars.bind_contextvars(**kwargs)


def clear_context() -> None:
    """Clear all context variables."""
    structlog.contextvars.clear_contextvars()