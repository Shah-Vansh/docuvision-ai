"""PostgreSQL job queue: claim, heartbeat, finish, retry and crash recovery.

Claiming uses SELECT … FOR UPDATE SKIP LOCKED: concurrent workers never receive the
same job and never wait for each other. Each operation is its own short transaction.
"""

import uuid
from dataclasses import dataclass
from datetime import timedelta

from sqlalchemy import case, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from docuvision.jobs.models import Job

RETRY_BASE_SECONDS = 30
RETRY_MAX_SECONDS = 15 * 60
_ERROR_MAX_LENGTH = 2000


@dataclass(frozen=True, slots=True)
class ClaimedJob:
    id: uuid.UUID
    document_id: uuid.UUID
    kind: str
    attempt: int
    max_attempts: int

    @property
    def is_last_attempt(self) -> bool:
        return self.attempt >= self.max_attempts


@dataclass(frozen=True, slots=True)
class RecoveredJob:
    id: uuid.UUID
    document_id: uuid.UUID
    kind: str
    status: str  # "queued" (will run again) or "failed" (attempts used up)


def retry_delay(attempt: int) -> timedelta:
    """Exponential backoff: 30 s, 60 s, 120 s, … capped at 15 minutes."""
    return timedelta(seconds=min(RETRY_BASE_SECONDS * 2 ** (attempt - 1), RETRY_MAX_SECONDS))


class JobQueue:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession], worker_id: str):
        self._sessions = session_factory
        self.worker_id = worker_id

    async def claim(self) -> ClaimedJob | None:
        """Take the oldest due job, or None when there is nothing to do."""
        async with self._sessions() as session, session.begin():
            job = await session.scalar(
                select(Job)
                .where(Job.status == "queued", Job.run_after <= func.now())
                .order_by(Job.run_after, Job.id)
                .limit(1)
                .with_for_update(skip_locked=True)
            )
            if job is None:
                return None
            job.status = "running"
            job.attempts += 1
            job.locked_by = self.worker_id
            job.locked_at = func.now()
            job.heartbeat_at = func.now()
            return ClaimedJob(job.id, job.document_id, job.kind, job.attempts, job.max_attempts)

    async def heartbeat(self, job_id: uuid.UUID) -> None:
        await self._update(job_id, heartbeat_at=func.now(), only_if_running=True)

    async def succeed(self, job_id: uuid.UUID) -> None:
        # The row may already be gone (a purge deletes its own document and jobs).
        await self._update(
            job_id,
            status="succeeded",
            finished_at=func.now(),
            last_error=None,
            locked_by=None,
            locked_at=None,
        )

    async def fail(self, job: ClaimedJob, error: str, *, retry: bool = True) -> str:
        """Record a failed attempt. Returns the new status: "queued" or "failed"."""
        message = error[:_ERROR_MAX_LENGTH]
        if retry and not job.is_last_attempt:
            await self._update(
                job.id,
                status="queued",
                # Database time, like every other timestamp the queue compares.
                run_after=func.now() + retry_delay(job.attempt),
                last_error=message,
                locked_by=None,
                locked_at=None,
                heartbeat_at=None,
            )
            return "queued"
        await self._update(
            job.id,
            status="failed",
            finished_at=func.now(),
            last_error=message,
            locked_by=None,
            locked_at=None,
        )
        return "failed"

    async def recover_stale(self, stale_after: timedelta) -> list[RecoveredJob]:
        """Re-queue jobs whose worker stopped sending heartbeats (crash, kill, power loss).

        A job that keeps killing its worker would loop forever, so recovery also counts
        as an attempt: once attempts are used up it is marked failed instead.
        """
        exhausted = Job.attempts >= Job.max_attempts
        async with self._sessions() as session, session.begin():
            rows = await session.execute(
                update(Job)
                .where(
                    Job.status == "running",
                    Job.heartbeat_at < func.now() - stale_after,
                )
                .values(
                    status=case((exhausted, "failed"), else_="queued"),
                    finished_at=case((exhausted, func.now()), else_=None),
                    last_error="Worker stopped responding; job recovered.",
                    locked_by=None,
                    locked_at=None,
                    heartbeat_at=None,
                    run_after=func.now(),
                )
                .returning(Job.id, Job.document_id, Job.kind, Job.status)
            )
            return [RecoveredJob(*row) for row in rows]

    async def _update(
        self, job_id: uuid.UUID, *, only_if_running: bool = False, **values: object
    ) -> None:
        query = update(Job).where(Job.id == job_id)
        if only_if_running:
            query = query.where(Job.status == "running")
        async with self._sessions() as session, session.begin():
            await session.execute(query.values(**values))
