"""Shared test fixtures.

Unit and API tests run without any external service. Tests marked `integration`
use the database in TEST_DATABASE_URL (read from the environment or the project
`.env`) and are skipped, with a visible reason, when it is not configured.
"""

import asyncio
import os
from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from dotenv import dotenv_values
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from docuvision.core.config import ENV_FILE, PROJECT_ROOT, Settings
from docuvision.main import create_app

UNREACHABLE_DB = "postgresql+asyncpg://nobody:nothing@127.0.0.1:1/none"
TEST_JWT_SECRET = "test-only-jwt-secret-0123456789abcdef"


def _test_database_url() -> str | None:
    return os.environ.get("TEST_DATABASE_URL") or dotenv_values(ENV_FILE).get("TEST_DATABASE_URL")


def make_settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "app_env": "test",
        "database_url": UNREACHABLE_DB,
        "log_format": "console",
        "log_level": "WARNING",
        "jwt_secret": TEST_JWT_SECRET,
        # The test client talks plain http://testserver, which would drop Secure cookies.
        "refresh_cookie_secure": False,
        # No downloaded models in CI: tests that need them inject fakes or use @models.
        "preprocess_steps": "deskew",
        "layout": False,
    }
    values.update(overrides)
    # _env_file=None: tests never read the developer's .env implicitly.
    return Settings(_env_file=None, **values)  # type: ignore[arg-type,call-arg]


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    """API client whose database is deliberately unreachable."""
    with TestClient(create_app(make_settings(storage_root=tmp_path))) as test_client:
        yield test_client


def make_alembic_config(database_url: str) -> Config:
    config = Config(toml_file=str(PROJECT_ROOT / "backend" / "pyproject.toml"))
    config.attributes["database_url"] = database_url
    return config


@pytest.fixture(scope="session")
def test_database_url() -> str:
    """The test database, migrated to the latest schema once per test run."""
    url = _test_database_url()
    if not url:
        pytest.skip("TEST_DATABASE_URL is not configured")
    command.upgrade(make_alembic_config(url), "head")
    return url


async def _truncate_all(database_url: str) -> None:
    engine = create_async_engine(database_url)
    try:
        async with engine.begin() as conn:
            # Every table references users directly or indirectly, so CASCADE empties all.
            await conn.execute(text("TRUNCATE users CASCADE"))
    finally:
        await engine.dispose()


@pytest.fixture
def clean_database(test_database_url: str) -> str:
    asyncio.run(_truncate_all(test_database_url))
    return test_database_url


def make_db_client(database_url: str, storage_root: Path, **overrides: object) -> TestClient:
    settings = make_settings(database_url=database_url, storage_root=storage_root, **overrides)
    return TestClient(create_app(settings))


@pytest.fixture
def db_client(clean_database: str, tmp_path: Path) -> Iterator[TestClient]:
    """API client connected to an empty, fully migrated test database."""
    with make_db_client(clean_database, tmp_path) as test_client:
        yield test_client


def signed_in_headers(client: TestClient, email: str) -> dict[str, str]:
    """Register a user and return an Authorization header for them."""
    password = "a long enough passphrase"
    client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": password, "full_name": email.split("@")[0]},
    )
    response = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def run_sql(database_url: str, sql: str) -> list[tuple[object, ...]]:
    async def go() -> list[tuple[object, ...]]:
        engine = create_async_engine(database_url)
        try:
            async with engine.begin() as conn:
                result = await conn.execute(text(sql))
                return [tuple(row) for row in result] if result.returns_rows else []
        finally:
            await engine.dispose()

    return asyncio.run(go())
