"""
Async database connection management for Aerial AI Engine.

Uses SQLAlchemy 2.0 with asyncpg for high-performance PostgreSQL access.
Includes connection pooling, health checks, and graceful shutdown.
"""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from aerial.config import settings
from aerial.logging import get_logger

logger = get_logger(__name__)

# Global engine and session factory
_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def get_engine() -> AsyncEngine:
    """Get or create the global async engine."""
    global _engine
    if _engine is None:
        _engine = create_async_engine(
            settings.database.url,
            echo=settings.is_dev,
            pool_size=settings.database.pool_size,
            max_overflow=settings.database.max_overflow,
            pool_timeout=settings.database.pool_timeout,
            pool_recycle=settings.database.pool_recycle,
            pool_pre_ping=True,
            connect_args={
                "server_settings": {
                    "application_name": "aerial-engine",
                    "timezone": "UTC",
                },
                "command_timeout": 60,
            },
        )
        logger.info("database_engine_created", pool_size=settings.database.pool_size)
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    """Get or create the global session factory."""
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            get_engine(),
            class_=AsyncSession,
            expire_on_commit=False,
            autoflush=False,
        )
    return _session_factory


@asynccontextmanager
async def get_session() -> AsyncGenerator[AsyncSession, None]:
    """Get a database session with automatic commit/rollback."""
    session_factory = get_session_factory()
    async with session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


async def init_db() -> None:
    """Initialize database: create tables, extensions, verify connection."""
    engine = get_engine()

    # Test connection and enable PostGIS
    async with engine.begin() as conn:
        # Enable PostGIS extension
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis;"))
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS postgis_raster;"))
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS pgrouting;"))

        # Verify PostGIS version
        result = await conn.execute(text("SELECT PostGIS_Version();"))
        version = result.scalar()
        logger.info("postgis_enabled", version=version)

        # Create schema
        await conn.execute(text("CREATE SCHEMA IF NOT EXISTS perception;"))

    logger.info("database_initialized")


async def close_db() -> None:
    """Close database connections gracefully."""
    global _engine, _session_factory
    if _engine:
        await _engine.dispose()
        _engine = None
        _session_factory = None
        logger.info("database_closed")


async def health_check() -> dict:
    """Check database connectivity and return status."""
    try:
        async with get_session() as session:
            result = await session.execute(text("SELECT 1 as alive, now() as server_time;"))
            row = result.first()
            return {
                "status": "healthy",
                "alive": row.alive == 1,
                "server_time": row.server_time.isoformat() if row.server_time else None,
            }
    except Exception as e:
        logger.exception("database_health_check_failed", error=str(e))
        return {"status": "unhealthy", "error": str(e)}


# For testing with NullPool
def create_test_engine(database_url: str | None = None) -> AsyncEngine:
    """Create engine for testing (uses NullPool)."""
    url = database_url or settings.database.url.replace("+asyncpg", "")
    return create_async_engine(
        url,
        poolclass=NullPool,
        connect_args={"server_settings": {"timezone": "UTC"}},
    )
