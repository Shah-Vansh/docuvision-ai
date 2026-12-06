"""Worker entry point: claims jobs from PostgreSQL and runs them.

Run in development with:
    uv run python -m docuvision.worker

One job runs at a time per worker (OCR already uses several CPU threads); start more
workers to process more documents in parallel. Ctrl+C finishes the current job and
exits; pressing it again stops immediately (the job is recovered later).
"""

import asyncio
import contextlib
import os
import signal
import socket
from datetime import timedelta
from types import FrameType

import structlog

from docuvision import __version__, models  # noqa: F401 - registers every table
from docuvision.core.config import Settings, get_settings
from docuvision.core.db import Database
from docuvision.core.logging import configure_logging, get_logger
from docuvision.core.storage import LocalStorage, Storage
from docuvision.documents.processing import DocumentProcessor, SourceFileMissingError
from docuvision.jobs.queue import ClaimedJob, JobQueue
from docuvision.ocr.engine import OcrEngine, RapidOcrEngine
from docuvision.vision.orientation import OrientationModel

logger = get_logger(__name__)

RECOVERY_INTERVAL_SECONDS = 60.0


def default_worker_id() -> str:
    return f"{socket.gethostname()}:{os.getpid()}"


class Worker:
    def __init__(
        self,
        settings: Settings,
        *,
        database: Database | None = None,
        storage: Storage | None = None,
        ocr: OcrEngine | None = None,
        orientation: OrientationModel | None = None,
        worker_id: str | None = None,
    ) -> None:
        self.settings = settings
        self.database = database or Database(settings)
        storage = storage or LocalStorage(settings.storage_root)
        self.queue = JobQueue(self.database.session_factory, worker_id or default_worker_id())
        self.processor = DocumentProcessor(
            self.database.session_factory,
            storage,
            settings,
            ocr or RapidOcrEngine(threads=settings.ocr_threads),
            orientation,
        )

    async def run_once(self) -> bool:
        """Claim and run one job. Returns False when the queue had nothing due."""
        job = await self.queue.claim()
        if job is None:
            return False

        structlog.contextvars.bind_contextvars(job_id=str(job.id), job_kind=job.kind)
        heartbeat = asyncio.create_task(self._heartbeat(job))
        try:
            logger.info("job_started", attempt=job.attempt, document_id=str(job.document_id))
            await self._dispatch(job)
            await self.queue.succeed(job.id)
            logger.info("job_succeeded")
        except Exception as exc:
            await self._handle_failure(job, exc)
        finally:
            heartbeat.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await heartbeat
            structlog.contextvars.unbind_contextvars("job_id", "job_kind")
        return True

    async def _dispatch(self, job: ClaimedJob) -> None:
        if job.kind == "process_document":
            await self.processor.process(job.document_id)
        elif job.kind == "purge":
            await self.processor.purge(job.document_id)
        else:
            raise ValueError(f"no handler for job kind {job.kind!r}")

    async def _handle_failure(self, job: ClaimedJob, exc: Exception) -> None:
        # Type and short message only: never document content.
        error = f"{type(exc).__name__}: {str(exc)[:500]}"
        retryable = not isinstance(exc, SourceFileMissingError | ValueError)
        status = await self.queue.fail(job, error, retry=retryable)
        logger.exception("job_failed", attempt=job.attempt, next_status=status)
        if job.kind == "process_document":
            if status == "queued":
                await self.processor.set_status(job.document_id, "queued")
            else:
                await self.processor.set_status(job.document_id, "failed", "PROCESSING_FAILED")

    async def _heartbeat(self, job: ClaimedJob) -> None:
        while True:
            await asyncio.sleep(self.settings.job_heartbeat_seconds)
            try:
                await self.queue.heartbeat(job.id)
            except Exception:  # a missed beat is not fatal; recovery has a wide margin
                logger.warning("heartbeat_failed", exc_info=True)

    async def recover_stale_jobs(self) -> int:
        recovered = await self.queue.recover_stale(
            timedelta(seconds=self.settings.job_stale_seconds)
        )
        for job in recovered:
            logger.warning("job_recovered", job_id=str(job.id), new_status=job.status)
            if job.kind == "process_document":
                if job.status == "failed":
                    await self.processor.set_status(job.document_id, "failed", "PROCESSING_FAILED")
                else:
                    await self.processor.set_status(job.document_id, "queued")
        return len(recovered)

    async def run(self, stop: asyncio.Event) -> None:
        logger.info("worker_started", worker_id=self.queue.worker_id, version=__version__)
        loop = asyncio.get_running_loop()
        next_recovery = 0.0
        while not stop.is_set():
            try:
                if loop.time() >= next_recovery:
                    await self.recover_stale_jobs()
                    next_recovery = loop.time() + RECOVERY_INTERVAL_SECONDS
                if await self.run_once():
                    continue  # more work may be waiting
            except Exception:  # e.g. database briefly unavailable: wait and try again
                logger.exception("worker_loop_error")
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(stop.wait(), timeout=self.settings.worker_poll_seconds)
        logger.info("worker_stopped")

    async def close(self) -> None:
        await self.database.dispose()


async def _main(settings: Settings) -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()

    def request_stop(signum: int, frame: FrameType | None) -> None:
        logger.info("worker_stopping", signal=signum)
        loop.call_soon_threadsafe(stop.set)
        # A second Ctrl+C interrupts immediately.
        signal.signal(signal.SIGINT, signal.default_int_handler)

    signal.signal(signal.SIGINT, request_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, request_stop)

    worker = Worker(settings)
    try:
        await worker.run(stop)
    finally:
        await worker.close()


def main() -> None:
    settings = get_settings()
    configure_logging(settings)
    with contextlib.suppress(KeyboardInterrupt):
        asyncio.run(_main(settings))


if __name__ == "__main__":
    main()
