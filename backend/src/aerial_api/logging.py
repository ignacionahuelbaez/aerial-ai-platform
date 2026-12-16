"""
Structured logging for Aerial API.
"""

import logging
import sys
from contextvars import ContextVar
from typing import Any

import structlog

from aerial_api.config import settings

correlation_id_var: ContextVar[str | None] = ContextVar("correlation_id", default=None)


def add_correlation_id(_: Any, __: str, event_dict: dict) -> dict:
    cid = correlation_id_var.get()
    if cid:
        event_dict["correlation_id"] = cid
    return event_dict


def add_service_info(_: Any, __: str, event_dict: dict) -> dict:
    event_dict["service"] = "aerial-api"
    event_dict["version"] = "0.1.0"
    return event_dict


def setup_logging() -> None:
    shared = [
        structlog.contextvars.merge_contextvars,
        add_correlation_id,
        add_service_info,
        structlog.processors.TimeStamper(fmt="iso", utc=True, key="timestamp"),
        structlog.processors.add_log_level,
    ]

    if settings.is_dev:
        processors = shared + [structlog.dev.ConsoleRenderer(colors=True)]
    else:
        processors = shared + [
            structlog.processors.dict_tracebacks,
            structlog.processors.JSONRenderer(),
        ]

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, settings.log_level.upper())
        ),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(file=sys.stdout),
        cache_logger_on_first_use=True,
    )

    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, settings.log_level.upper()),
    )

    for lib in ["uvicorn", "uvicorn.access", "sqlalchemy", "redis", "httpx"]:
        logging.getLogger(lib).setLevel(logging.WARNING)


def get_logger(name: str | None = None) -> structlog.BoundLogger:
    return structlog.get_logger(name)