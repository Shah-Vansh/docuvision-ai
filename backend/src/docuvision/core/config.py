"""Application settings loaded from environment variables.

In development, values also come from the single project-wide `.env` file in the
repository root (shared with the frontend). Real environment variables take precedence,
which is how containers and production configure the application.
"""

from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# Repository root (backend/src/docuvision/core/config.py -> four levels up).
PROJECT_ROOT = Path(__file__).resolve().parents[4]
ENV_FILE = PROJECT_ROOT / ".env"
MIN_JWT_SECRET_LENGTH = 32
API_PREFIX = "/api/v1"

# Preprocessing option names (implemented in docuvision.vision.preprocess).
PreprocessStep = Literal["perspective", "orient", "deskew", "denoise", "contrast", "binarize"]
BinarizeMethod = Literal["sauvola", "otsu", "adaptive"]


class Environment(StrEnum):
    DEVELOPMENT = "development"
    TEST = "test"
    PRODUCTION = "production"


class LogFormat(StrEnum):
    CONSOLE = "console"
    JSON = "json"


class DatabaseSettings(BaseSettings):
    """Only the database connection: enough for tools such as Alembic."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
        validate_default=True,
    )

    # Secret because it contains the database password; never logged.
    database_url: SecretStr
    db_pool_size: int = Field(default=5, ge=1, le=50)

    @field_validator("database_url")
    @classmethod
    def _require_asyncpg_driver(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().startswith("postgresql+asyncpg://"):
            raise ValueError("DATABASE_URL must use the 'postgresql+asyncpg://' scheme")
        return value


class Settings(DatabaseSettings):
    """All runtime configuration. Nothing environment-specific is hardcoded elsewhere."""

    app_env: Environment = Environment.DEVELOPMENT
    log_level: str = "INFO"
    log_format: LogFormat = LogFormat.CONSOLE

    storage_root: Path = Path("var/storage")
    models_root: Path = Path("models")
    data_root: Path | None = None

    cors_origins: Annotated[list[str], NoDecode] = ["http://localhost:5173"]

    # Uploads. Pixel limit guards against decompression bombs (tiny file, huge image).
    max_upload_bytes: int = Field(default=20 * 1024 * 1024, ge=1)
    max_pages: int = Field(default=50, ge=1)
    max_image_pixels: int = Field(default=40_000_000, ge=1)

    # Worker and pipeline.
    render_dpi: int = Field(default=200, ge=72, le=600)
    ocr_threads: int = Field(default=4, ge=1, le=64)
    # Clean-up before OCR, comma-separated: perspective, orient, deskew, denoise, contrast,
    # binarize. Empty means none. Steps always run in that order. `orient` needs the
    # doc-orientation model (python -m docuvision.inference.fetch).
    # Chosen from the Phase 2 benchmark (docs/reports/phase-02-preprocessing.md).
    preprocess_steps: Annotated[list[PreprocessStep], NoDecode] = [
        "perspective",
        "orient",
        "deskew",
    ]
    preprocess_binarize: BinarizeMethod = "sauvola"
    # Layout regions (title, paragraph, table, ...) and reading order. Needs the layout
    # model (python -m docuvision.inference.fetch); off = one region per page, as before.
    layout: bool = True
    worker_poll_seconds: float = Field(default=1.0, gt=0)
    job_heartbeat_seconds: float = Field(default=15.0, gt=0)
    # A running job without a heartbeat for this long is treated as crashed.
    job_stale_seconds: float = Field(default=300.0, gt=0)

    # Authentication. The secret signs access tokens; the app refuses to start without it.
    jwt_secret: SecretStr
    access_token_ttl_minutes: int = Field(default=15, ge=1, le=60)
    refresh_token_ttl_days: int = Field(default=7, ge=1, le=30)
    # Browsers treat http://localhost as secure, so this stays true in development too.
    refresh_cookie_secure: bool = True
    # Failed logins allowed per email and client address within the window.
    login_max_failures: int = Field(default=5, ge=1)
    login_failure_window_seconds: int = Field(default=900, ge=1)

    @field_validator("storage_root", "models_root", "data_root")
    @classmethod
    def _resolve_from_project_root(cls, value: Path | None) -> Path | None:
        """Relative paths mean 'relative to the repository root', whatever the cwd."""
        if value is None or value.is_absolute():
            return value
        return PROJECT_ROOT / value

    @field_validator("jwt_secret")
    @classmethod
    def _require_strong_jwt_secret(cls, value: SecretStr) -> SecretStr:
        if len(value.get_secret_value()) < MIN_JWT_SECRET_LENGTH:
            raise ValueError(f"JWT_SECRET must be at least {MIN_JWT_SECRET_LENGTH} characters")
        return value

    @field_validator("cors_origins", "preprocess_steps", mode="before")
    @classmethod
    def _split_comma_list(cls, value: object) -> object:
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value

    @field_validator("log_level")
    @classmethod
    def _normalise_log_level(cls, value: str) -> str:
        level = value.upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(f"invalid log level: {value}")
        return level


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings (read once, then cached)."""
    return Settings()  # values come from the environment
