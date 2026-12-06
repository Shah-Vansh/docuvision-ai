"""Shared test fixtures.

Unit and API tests run without any external service. Tests marked `integration`
use the database in TEST_DATABASE_URL (read from the environment or the project
`.env`) and are skipped, with a visible reason, when it is not configured.
"""

import os
from collections.abc import Iterator

import pytest
from dotenv import dotenv_values
from fastapi.testclient import TestClient

from docuvision.core.config import ENV_FILE, Settings
from docuvision.main import create_app

UNREACHABLE_DB = "postgresql+asyncpg://nobody:nothing@127.0.0.1:1/none"


def _test_database_url() -> str | None:
    return os.environ.get("TEST_DATABASE_URL") or dotenv_values(ENV_FILE).get("TEST_DATABASE_URL")


def make_settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "app_env": "test",
        "database_url": UNREACHABLE_DB,
        "log_format": "console",
        "log_level": "WARNING",
    }
    values.update(overrides)
    # _env_file=None: tests never read the developer's .env implicitly.
    return Settings(_env_file=None, **values)  # type: ignore[arg-type,call-arg]


@pytest.fixture
def client() -> Iterator[TestClient]:
    """API client whose database is deliberately unreachable."""
    with TestClient(create_app(make_settings())) as test_client:
        yield test_client


@pytest.fixture
def test_database_url() -> str:
    url = _test_database_url()
    if not url:
        pytest.skip("TEST_DATABASE_URL is not configured")
    return url


@pytest.fixture
def db_client(test_database_url: str) -> Iterator[TestClient]:
    """API client connected to the real test database."""
    with TestClient(create_app(make_settings(database_url=test_database_url))) as test_client:
        yield test_client
