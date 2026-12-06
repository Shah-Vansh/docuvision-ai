"""API entry point.

Run in development with:
    uv run uvicorn docuvision.main:create_app --factory --reload

The application factory means importing this module never requires configuration,
which keeps tests and tooling independent of the environment.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from docuvision import __version__, models  # noqa: F401 - registers every table
from docuvision.auth.router import router as auth_router
from docuvision.core.body_limit import BodyLimitMiddleware, BodyLimitRule
from docuvision.core.config import API_PREFIX, Settings, get_settings
from docuvision.core.db import Database, get_database
from docuvision.core.errors import register_error_handlers
from docuvision.core.logging import RequestContextMiddleware, configure_logging, get_logger
from docuvision.core.ratelimit import FailureLimiter
from docuvision.core.storage import LocalStorage
from docuvision.documents.router import MULTIPART_OVERHEAD_BYTES
from docuvision.documents.router import router as documents_router

DEFAULT_MAX_BODY_BYTES = 1024 * 1024

logger = get_logger(__name__)
system_router = APIRouter(tags=["system"])


@system_router.get("/health")
async def health() -> dict[str, str]:
    """Liveness: the process is up. Does not touch dependencies."""
    return {"status": "ok", "version": __version__}


@system_router.get("/ready", responses={503: {"description": "A dependency is unavailable"}})
async def ready(database: Annotated[Database, Depends(get_database)]) -> JSONResponse:
    """Readiness: dependencies the API needs are reachable."""
    checks = {"database": await database.is_reachable()}
    all_ok = all(checks.values())
    if not all_ok:
        logger.warning("readiness_failed", checks=checks)
    return JSONResponse(
        status_code=status.HTTP_200_OK if all_ok else status.HTTP_503_SERVICE_UNAVAILABLE,
        content={"status": "ok" if all_ok else "unavailable", "checks": checks},
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.database = Database(settings)
        logger.info("api_started", environment=settings.app_env.value, version=__version__)
        try:
            yield
        finally:
            await app.state.database.dispose()
            logger.info("api_stopped")

    app = FastAPI(
        title="DocuVision API",
        version=__version__,
        lifespan=lifespan,
        docs_url=f"{API_PREFIX}/docs",
        openapi_url=f"{API_PREFIX}/openapi.json",
        redoc_url=None,
        form_limits={"max_files": 1, "max_fields": 10},
    )
    app.state.settings = settings
    app.state.login_limiter = FailureLimiter(
        settings.login_max_failures, settings.login_failure_window_seconds
    )
    app.state.storage = LocalStorage(settings.storage_root)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID"],
    )
    # JSON bodies are small; only the upload endpoint accepts more.
    app.add_middleware(
        BodyLimitMiddleware,
        default_max_bytes=DEFAULT_MAX_BODY_BYTES,
        rules=(
            BodyLimitRule(
                "POST",
                f"{API_PREFIX}/documents",
                settings.max_upload_bytes + MULTIPART_OVERHEAD_BYTES,
            ),
        ),
    )
    # Added last, so it runs first: every response, even a 413, gets a request id.
    app.add_middleware(RequestContextMiddleware)
    register_error_handlers(app)

    app.include_router(system_router, prefix=API_PREFIX)
    app.include_router(auth_router, prefix=API_PREFIX)
    app.include_router(documents_router, prefix=API_PREFIX)
    return app
