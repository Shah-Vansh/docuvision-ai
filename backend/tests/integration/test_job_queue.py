"""The PostgreSQL job queue under real concurrency."""

import asyncio
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import timedelta

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from docuvision.jobs.queue import JobQueue, retry_delay

pytestmark = pytest.mark.integration


@asynccontextmanager
async def sessions(database_url: str) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(database_url, pool_size=10)
    try:
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()


async def seed_jobs(factory: async_sessionmaker[AsyncSession], count: int) -> list[uuid.UUID]:
    """One user and one document with `count` queued jobs; returns job ids in queue order."""
    async with factory() as session, session.begin():
        user_id = await session.scalar(
            text(
                "INSERT INTO users (email, password_hash, full_name) "
                "VALUES ('queue@example.com', 'x', 'Q') RETURNING id"
            )
        )
        document_id = await session.scalar(
            text(
                "INSERT INTO documents (owner_id, original_filename, content_type, size_bytes, "
                "sha256, storage_key) VALUES (:u, 'a.pdf', 'application/pdf', 1, 'x', "
                "'originals/a.pdf') RETURNING id"
            ),
            {"u": user_id},
        )
        ids = []
        for i in range(count):
            job_id = await session.scalar(
                text(
                    "INSERT INTO jobs (document_id, kind, run_after) "
                    "VALUES (:d, 'process_document', now() - make_interval(secs => :age)) "
                    "RETURNING id"
                ),
                {"d": document_id, "age": count - i},
            )
            ids.append(job_id)
        return ids


async def job_row(
    factory: async_sessionmaker[AsyncSession], job_id: uuid.UUID
) -> dict[str, object]:
    async with factory() as session:
        row = await session.execute(
            text(
                "SELECT status, attempts, locked_by, last_error, "
                "run_after > now() AS delayed FROM jobs WHERE id = :id"
            ),
            {"id": job_id},
        )
        return dict(row.mappings().one())


def run(
    clean_database: str, scenario: Callable[[async_sessionmaker[AsyncSession]], Awaitable[None]]
) -> None:
    async def main() -> None:
        async with sessions(clean_database) as factory:
            await scenario(factory)

    asyncio.run(main())


def test_claims_oldest_job_first(clean_database: str) -> None:
    async def scenario(factory: async_sessionmaker[AsyncSession]) -> None:
        ids = await seed_jobs(factory, 2)
        queue = JobQueue(factory, "w1")

        first = await queue.claim()

        assert first is not None
        assert first.id == ids[0]
        assert first.attempt == 1
        row = await job_row(factory, ids[0])
        assert row["status"] == "running"
        assert row["locked_by"] == "w1"

    run(clean_database, scenario)


def test_concurrent_workers_never_get_the_same_job(clean_database: str) -> None:
    async def scenario(factory: async_sessionmaker[AsyncSession]) -> None:
        ids = await seed_jobs(factory, 20)
        workers = [JobQueue(factory, f"w{i}") for i in range(6)]

        async def drain(queue: JobQueue) -> list[uuid.UUID]:
            claimed = []
            while (job := await queue.claim()) is not None:
                claimed.append(job.id)
                await asyncio.sleep(0)  # let the other workers interleave
            return claimed

        results = await asyncio.gather(*(drain(q) for q in workers))

        everything = [job_id for claimed in results for job_id in claimed]
        assert len(everything) == len(set(everything)) == 20
        assert set(everything) == set(ids)

    run(clean_database, scenario)


def test_empty_queue_returns_none(clean_database: str) -> None:
    async def scenario(factory: async_sessionmaker[AsyncSession]) -> None:
        assert await JobQueue(factory, "w1").claim() is None

    run(clean_database, scenario)


def test_failed_attempt_is_retried_later_then_gives_up(clean_database: str) -> None:
    async def scenario(factory: async_sessionmaker[AsyncSession]) -> None:
        [job_id] = await seed_jobs(factory, 1)
        queue = JobQueue(factory, "w1")

        for attempt in (1, 2):
            job = await queue.claim()
            assert job is not None
            assert job.attempt == attempt
            assert await queue.fail(job, "RuntimeError: boom") == "queued"
            row = await job_row(factory, job_id)
            assert row["status"] == "queued"
            assert row["delayed"]  # backoff: not claimable straight away
            assert await queue.claim() is None
            async with factory() as session, session.begin():
                await session.execute(text("UPDATE jobs SET run_after = now()"))

        last = await queue.claim()
        assert last is not None
        assert last.is_last_attempt
        assert await queue.fail(last, "RuntimeError: boom") == "failed"
        row = await job_row(factory, job_id)
        assert row["status"] == "failed"
        assert row["attempts"] == 3
        assert row["last_error"] == "RuntimeError: boom"

    run(clean_database, scenario)


def test_non_retryable_failure_fails_at_once(clean_database: str) -> None:
    async def scenario(factory: async_sessionmaker[AsyncSession]) -> None:
        [job_id] = await seed_jobs(factory, 1)
        queue = JobQueue(factory, "w1")
        job = await queue.claim()
        assert job is not None

        assert await queue.fail(job, "missing file", retry=False) == "failed"
        assert (await job_row(factory, job_id))["status"] == "failed"

    run(clean_database, scenario)


def test_crashed_jobs_are_recovered(clean_database: str) -> None:
    async def scenario(factory: async_sessionmaker[AsyncSession]) -> None:
        live, crashed = await seed_jobs(factory, 2)
        queue = JobQueue(factory, "w1")
        await queue.claim()
        await queue.claim()
        # One worker died ten minutes ago; the other is still sending heartbeats.
        async with factory() as session, session.begin():
            await session.execute(
                text("UPDATE jobs SET heartbeat_at = now() - interval '10 minutes' WHERE id = :id"),
                {"id": crashed},
            )

        recovered = await queue.recover_stale(timedelta(minutes=5))

        assert [(r.id, r.status) for r in recovered] == [(crashed, "queued")]
        assert (await job_row(factory, crashed))["status"] == "queued"
        assert (await job_row(factory, live))["status"] == "running"

    run(clean_database, scenario)


def test_job_that_keeps_crashing_ends_failed(clean_database: str) -> None:
    async def scenario(factory: async_sessionmaker[AsyncSession]) -> None:
        [job_id] = await seed_jobs(factory, 1)
        async with factory() as session, session.begin():
            await session.execute(
                text(
                    "UPDATE jobs SET status = 'running', attempts = max_attempts, "
                    "heartbeat_at = now() - interval '1 hour' WHERE id = :id"
                ),
                {"id": job_id},
            )

        recovered = await JobQueue(factory, "w1").recover_stale(timedelta(minutes=5))

        assert [r.status for r in recovered] == ["failed"]
        assert (await job_row(factory, job_id))["status"] == "failed"

    run(clean_database, scenario)


def test_retry_delay_grows_and_is_capped() -> None:
    assert retry_delay(1) == timedelta(seconds=30)
    assert retry_delay(2) == timedelta(seconds=60)
    assert retry_delay(3) == timedelta(seconds=120)
    assert retry_delay(20) == timedelta(minutes=15)
