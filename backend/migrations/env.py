"""Alembic migration environment (async, asyncpg).

The database URL comes from DATABASE_URL (environment or the root .env), the same
setting the app uses; no other application settings are required. Tests pass their own URL through
`config.attributes["database_url"]`.
"""

import asyncio

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import create_async_engine

# Import every module that defines tables so their metadata is registered.
from docuvision.auth import models as _auth_models  # noqa: F401
from docuvision.core import audit as _audit_models  # noqa: F401
from docuvision.core.config import DatabaseSettings
from docuvision.core.db import Base
from docuvision.documents import models as _document_models  # noqa: F401
from docuvision.jobs import models as _job_models  # noqa: F401

config = context.config
target_metadata = Base.metadata


def _database_url() -> str:
    override = config.attributes.get("database_url")
    if isinstance(override, str):
        return override
    return DatabaseSettings().database_url.get_secret_value()  # type: ignore[call-arg]


def run_migrations_offline() -> None:
    """Emit SQL to stdout instead of executing it (`alembic upgrade head --sql`)."""
    context.configure(
        url=_database_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_server_default=True,
    )
    with context.begin_transaction():
        context.run_migrations()


def _run_migrations(connection: Connection) -> None:
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_server_default=True,
    )
    with context.begin_transaction():
        context.run_migrations()


async def run_migrations_online() -> None:
    engine = create_async_engine(_database_url(), poolclass=pool.NullPool)
    async with engine.connect() as connection:
        await connection.run_sync(_run_migrations)
    await engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    asyncio.run(run_migrations_online())
