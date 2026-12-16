"""
Main FastAPI application for Aerial API.
"""

import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from aerial_api.config import settings
from aerial_api.database import init_db, close_db
from aerial_api.logging import setup_logging, get_logger
from aerial_api.metrics import HTTP_REQUESTS, HTTP_DURATION, HTTP_IN_PROGRESS, track_http
from aerial_api.api.routes import jobs, models, streams, zones, health

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    setup_logging()
    logger.info("api_starting", environment=settings.environment)
    await init_db()
    logger.info("api_started")

    yield

    # Shutdown
    logger.info("api_stopping")
    await close_db()
    logger.info("api_stopped")


app = FastAPI(
    title="Aerial AI Platform API",
    description="REST API and WebSocket server for aerial imagery perception",
    version="0.1.0",
    docs_url="/docs" if settings.debug else None,
    redoc_url="/redoc" if settings.debug else None,
    lifespan=lifespan,
)

# CORS - Secure configuration
# allow_credentials=False when origins is not a specific list (security best practice)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=len(settings.cors_origins) == 1 and settings.cors_origins[0] != "*",
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    max_age=3600,
)

# Request metrics middleware
@app.middleware("http")
async def metrics_middleware(request, call_next):
    method = request.method
    path = request.url.path
    HTTP_IN_PROGRESS.labels(method=method, endpoint=path).inc()
    start = asyncio.get_event_loop().time()

    try:
        response = await call_next(request)
        return response
    finally:
        duration = asyncio.get_event_loop().time() - start
        HTTP_DURATION.labels(method=method, endpoint=path).observe(duration)
        HTTP_REQUESTS.labels(method=method, endpoint=path, status=response.status_code).inc()
        HTTP_IN_PROGRESS.labels(method=method, endpoint=path).dec()


# Exception handlers
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error("unhandled_exception", path=request.url.path, error=str(exc))
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"},
    )


# Include routers
app.include_router(health.router)
app.include_router(jobs.router, prefix=settings.api_prefix)
app.include_router(models.router, prefix=settings.api_prefix)
app.include_router(streams.router, prefix=settings.api_prefix)
app.include_router(zones.router, prefix=settings.api_prefix)


@app.get("/")
async def root():
    return {
        "service": "Aerial AI Platform API",
        "version": "0.1.0",
        "docs": "/docs",
        "health": "/healthz",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "aerial_api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=settings.debug,
        log_config=None,  # We use structlog
    )