"""
Configuration management for Aerial AI Engine.

Uses Pydantic Settings for type-safe configuration from environment variables,
.env files, and secrets. Supports profiles: development, staging, production.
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
    pool_size: int = 10
    max_overflow: int = 20
    pool_timeout: int = 30
    pool_recycle: int = 3600

    @property
    def url(self) -> str:
        return f"postgresql+asyncpg://{self.user}:{self.password}@{self.host}:{self.port}/{self.name}"

    @property
    def url_sync(self) -> str:
        return f"postgresql://{self.user}:{self.password}@{self.host}:{self.port}/{self.name}"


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
    max_connections: int = 50
    socket_timeout: float = 5.0
    socket_connect_timeout: float = 5.0

    @property
    def url(self) -> str:
        auth = f":{self.password}@" if self.password else ""
        return f"redis://{auth}{self.host}:{self.port}/{self.db}"


class ModelSettings(BaseSettings):
    """Model registry and inference settings."""
    model_path: Path = Path("models")
    default_model: str = "yolov11m"
    device: Literal["cuda", "cpu", "auto"] = "auto"
    half_precision: bool = True  # FP16
    tensorrt_enabled: bool = False
    tensorrt_precision: Literal["fp32", "fp16", "int8"] = "fp16"
    batch_size: int = 1
    max_batch_size: int = 8
    warmup_iterations: int = 3

    @field_validator("model_path", mode="before")
    @classmethod
    def expand_model_path(cls, v: str | Path | None) -> Path | None:
        if v is None:
            return None
        return Path(v).expanduser().resolve()


class InferenceSettings(BaseSettings):
    """Inference pipeline settings."""
    confidence_threshold: float = 0.25
    iou_threshold: float = 0.45
    max_det: int = 300
    classes: list[int] | None = None  # None = all classes
    letterbox: bool = True
    tile_size: int = 640
    tile_overlap: float = 0.2
    sahi_enabled: bool = True


class TrackingSettings(BaseSettings):
    """ByteTrack tracking settings."""
    enabled: bool = True
    tracker_type: Literal["bytetrack", "botsort"] = "bytetrack"
    track_buffer: int = 30
    match_thresh: float = 0.8
    min_box_area: float = 10.0
    mot20: bool = False


class GeoSettings(BaseSettings):
    """Geo-registration settings."""
    enabled: bool = True
    default_camera_model: Literal["pinhole", "fisheye"] = "pinhole"
    default_altitude_m: float = 100.0
    dem_path: Path | None = None
    uncertainty_propagation: bool = True

    @field_validator("dem_path", mode="before")
    @classmethod
    def expand_dem_path(cls, v: str | Path | None) -> Path | None:
        if v is None:
            return None
        return Path(v).expanduser().resolve()


class QueueSettings(BaseSettings):
    """Job queue settings."""
    job_queue_name: str = "aerial:jobs"
    frame_queue_prefix: str = "aerial:frames"
    event_channel: str = "aerial:events"
    job_timeout: int = 3600  # seconds
    frame_timeout: int = 300
    max_retries: int = 3
    retry_delay: int = 60


class LoggingSettings(BaseSettings):
    """Structured logging settings."""
    level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    json_format: bool = True
    include_timestamp: bool = True
    correlation_id_header: str = "x-correlation-id"


class MetricsSettings(BaseSettings):
    """Prometheus metrics settings."""
    enabled: bool = True
    port: int = 9090
    path: str = "/metrics"
    namespace: str = "aerial"
    subsystem: str = "engine"


class Settings(BaseSettings):
    """Main application settings.
    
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

    # CORS - Restrictive by default for safety
    # Override via CORS_ORIGINS env var in production (comma-separated)
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"],
        description="Allowed CORS origins. Set CORS_ORIGINS env var (comma-separated) in production."
    )

    # Sub-settings
    database: DatabaseSettings = DatabaseSettings()
    redis: RedisSettings = RedisSettings()
    models: ModelSettings = ModelSettings()
    inference: InferenceSettings = InferenceSettings()
    tracking: TrackingSettings = TrackingSettings()
    geo: GeoSettings = GeoSettings()
    queue: QueueSettings = QueueSettings()
    logging: LoggingSettings = LoggingSettings()
    metrics: MetricsSettings = MetricsSettings()

    # GPU
    gpu_device_id: int = 0
    gpu_memory_fraction: float = 0.9

    @property
    def is_dev(self) -> bool:
        return self.environment == "development"

    @property
    def is_prod(self) -> bool:
        return self.environment == "production"


# Global settings instance
settings = Settings()


def get_settings() -> Settings:
    """Dependency injection helper for FastAPI."""
    return settings
