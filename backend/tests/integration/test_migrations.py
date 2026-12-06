"""Migrations apply cleanly, reverse cleanly and match the ORM models.

These run against TEST_DATABASE_URL and leave it migrated to head.
"""

import asyncio
from collections.abc import Iterator

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import create_async_engine

from docuvision.core.config import PROJECT_ROOT

pytestmark = pytest.mark.integration

BACKEND_DIR = PROJECT_ROOT / "backend"


def _alembic_config(database_url: str) -> Config:
    config = Config(toml_file=str(BACKEND_DIR / "pyproject.toml"))
    config.attributes["database_url"] = database_url
    return config


@pytest.fixture
def alembic_config(test_database_url: str) -> Iterator[Config]:
    config = _alembic_config(test_database_url)
    command.upgrade(config, "head")
    yield config
    command.upgrade(config, "head")


def test_downgrade_to_base_and_upgrade_again(alembic_config: Config) -> None:
    command.downgrade(alembic_config, "base")
    command.upgrade(alembic_config, "head")


def test_models_match_migrations(alembic_config: Config) -> None:
    # Raises if autogenerate would produce a new migration (models drifted).
    command.check(alembic_config)


def test_schema_defaults_and_constraints(test_database_url: str, alembic_config: Config) -> None:
    async def scenario() -> None:
        engine = create_async_engine(test_database_url)
        try:
            async with engine.connect() as conn:
                transaction = await conn.begin()
                user_id = await conn.scalar(
                    text(
                        "INSERT INTO users (email, password_hash, full_name) "
                        "VALUES ('Case@Example.com', 'x', 'Test') RETURNING id"
                    )
                )
                assert user_id is not None
                assert user_id.version == 7

                role = await conn.scalar(
                    text("SELECT role FROM users WHERE id = :id"), {"id": user_id}
                )
                assert role == "user"

                # citext: the unique email check ignores case.
                nested = await conn.begin_nested()
                with pytest.raises(IntegrityError):
                    await conn.execute(
                        text(
                            "INSERT INTO users (email, password_hash, full_name) "
                            "VALUES ('case@example.com', 'x', 'Other')"
                        )
                    )
                await nested.rollback()

                nested = await conn.begin_nested()
                with pytest.raises(IntegrityError):
                    await conn.execute(
                        text("UPDATE users SET role = 'root' WHERE id = :id"), {"id": user_id}
                    )
                await nested.rollback()

                await transaction.rollback()
        finally:
            await engine.dispose()

    asyncio.run(scenario())
