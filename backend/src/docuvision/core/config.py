"""Application settings loaded from environment variables.

In development, values also come from the single project-wide `.env` file in the
repository root (shared with the frontend). Real environment variables take precedence,
which is how containers and production configure the application.
"""

from enum import StrEnum
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# Repository root (backend/src/docuvision/core/config.py -> four levels up).
PROJECT_ROOT = Path(__file__).resolve().parents[4]
ENV_FILE = PROJECT_ROOT / ".env"


class Environment(StrEnum):
    DEVELOPMENT = "development"
    TEST = "test"
    PRODUCTION = "production"


class LogFormat(StrEnum):
    CONSOLE = "console"
    JSON = "json"


class Settings(BaseSettings):
    """All runtime configuration. Nothing environment-specific is hardcoded elsewhere."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
        validate_default=True,
    )

    app_env: Environment = Environment.DEVELOPMENT
    log_level: str = "INFO"
    log_format: LogFormat = LogFormat.CONSOLE

    # Secret because it contains the database password; never logged.
    database_url: SecretStr
    db_pool_size: int = Field(default=5, ge=1, le=50)

    storage_root: Path = Path("var/storage")
    models_root: Path = Path("models")
    data_root: Path | None = None

    cors_origins: Annotated[list[str], NoDecode] = ["http://localhost:5173"]

    @field_validator("storage_root", "models_root", "data_root")
    @classmethod
    def _resolve_from_project_root(cls, value: Path | None) -> Path | None:
        """Relative paths mean 'relative to the repository root', whatever the cwd."""
        if value is None or value.is_absolute():
            return value
        return PROJECT_ROOT / value

    @field_validator("database_url")
    @classmethod
    def _require_asyncpg_driver(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().startswith("postgresql+asyncpg://"):
            raise ValueError("DATABASE_URL must use the 'postgresql+asyncpg://' scheme")
        return value

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, value: object) -> object:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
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
