"""
Configuration management for Aerial API.
"""

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class DatabaseSettings(BaseSettings):
    """PostgreSQL + PostGIS connection settings.
    
    IMPORTANT: For production, POSTGRES_PASSWORD must be set via environment variable.
    The default 'CHANGE_ME_IN_PRODUCTION' is ONLY for local development.
    """
    host: str = "localhost"
    port: int = 5432
    user: str = "aerial"
    password: str = Field(
        default="CHANGE_ME_IN_PRODUCTION",
        description="PostgreSQL password. MUST be overridden via POSTGRES_PASSWORD env var in production."
    )
    name: str = "aerial"
    pool_size: int = 20
    max_overflow: int = 10

    @property
    def url(self) -> str:
        return f"postgresql+asyncpg://{self.user}:{self.password}@{self.host}:{self.port}/{self.name}"


class RedisSettings(BaseSettings):
    """Redis connection settings for queue, cache, pub/sub.
    
    NOTE: For production, set REDIS_PASSWORD environment variable.
    The default None (no password) is ONLY for local development.
    """
    host: str = "localhost"
    port: int = 6379
    db: int = 0
    password: str | None = Field(
        default=None,
        description="Redis password. Set via REDIS_PASSWORD env var in production."
    )

    @property
    def url(self) -> str:
        auth = f":{self.password}@" if self.password else ""
        return f"redis://{auth}{self.host}:{self.port}/{self.db}"


class StorageSettings(BaseSettings):
    local_path: Path = Path("./data/uploads")
    max_file_size: int = 500 * 1024 * 1024  # 500MB
    allowed_extensions: list[str] = [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".mp4", ".mov", ".avi"]

    @field_validator("local_path", mode="before")
    @classmethod
    def expand_path(cls, v: str | Path | None) -> Path | None:
        if v is None:
            return None
        return Path(v).expanduser().resolve()


class Settings(BaseSettings):
    """Main API settings.
    
    PRODUCTION CHECKLIST (see docs/deployment.md for details):
    - Set POSTGRES_PASSWORD (required, no default)
    - Set REDIS_PASSWORD (recommended)
    - Set JWT_SECRET for auth (if enabling)
    - Set CORS_ORIGINS to your domain(s)
    - Set ENVIRONMENT=production
    - Set DEBUG=false
    - Configure reverse proxy with TLS, rate limiting, CSP headers
    """
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="ignore",
    )

    # Environment
    environment: Literal["development", "staging", "production"] = "development"
    debug: bool = False
    log_level: str = "INFO"
    api_prefix: str = "/api/v1"

    # CORS - Restrictive by default for safety
    # Override via CORS_ORIGINS env var in production (comma-separated)
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"],
        description="Allowed CORS origins. Set CORS_ORIGINS env var (comma-separated) in production."
    )

    database: DatabaseSettings = DatabaseSettings()
    redis: RedisSettings = RedisSettings()
    storage: StorageSettings = StorageSettings()

    # Job processing
    job_queue_name: str = "aerial:jobs"
    max_concurrent_jobs: int = 4

    @property
    def is_dev(self) -> bool:
        return self.environment == "development"


settings = Settings()


def get_settings() -> Settings:
    return settings