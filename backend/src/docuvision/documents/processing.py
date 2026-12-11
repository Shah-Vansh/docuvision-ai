"""Background work on documents: run the pipeline, and purge deleted documents.

Runs in the worker process. Each page is saved as soon as it is done, so progress is
visible while a long document is processed, and one bad page never fails the others.
"""

import asyncio
import uuid
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from docuvision.core.audit import record_audit
from docuvision.core.config import Settings
from docuvision.core.logging import get_logger
from docuvision.core.storage import Storage
from docuvision.documents.models import Document, Page
from docuvision.inference.registry import verified_weights
from docuvision.ocr.engine import OcrEngine
from docuvision.pipeline import PIPELINE_VERSION
from docuvision.pipeline.page import PageOutput, process_image, process_pdf_page
from docuvision.pipeline.schemas import Script
from docuvision.pipeline.script import languages_for
from docuvision.vision.layout import LayoutModel, OnnxLayoutDetector
from docuvision.vision.orientation import OnnxOrientationClassifier, OrientationModel
from docuvision.vision.preprocess import PreprocessConfig

logger = get_logger(__name__)

PAGE_IMAGE_QUALITY = 85
ORIENTATION_MODEL = "doc-orientation"
LAYOUT_MODEL = "layout"


class SourceFileMissingError(Exception):
    """The stored original is gone; retrying cannot help."""


def page_image_key(document_id: uuid.UUID, page_number: int) -> str:
    return f"pages/{document_id.hex}/{page_number:04d}.jpg"


def load_orientation_model(settings: Settings) -> OnnxOrientationClassifier:
    """Checks the weights against their card now (fail fast); loads them on first use."""
    _, path = verified_weights(settings.models_root, ORIENTATION_MODEL)
    return OnnxOrientationClassifier(path, threads=settings.ocr_threads)


def load_layout_model(settings: Settings) -> OnnxLayoutDetector:
    """Checks the weights against their card now (fail fast); loads them on first use."""
    _, path = verified_weights(settings.models_root, LAYOUT_MODEL)
    return OnnxLayoutDetector(path, threads=settings.ocr_threads)


class DocumentProcessor:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        storage: Storage,
        settings: Settings,
        ocr: OcrEngine,
        orientation: OrientationModel | None = None,
        layout: LayoutModel | None = None,
    ) -> None:
        self._sessions = session_factory
        self._storage = storage
        self._settings = settings
        self._ocr = ocr
        self._preprocess = PreprocessConfig(
            steps=tuple(settings.preprocess_steps),
            binarize_method=settings.preprocess_binarize,
        )
        if orientation is None and "orient" in settings.preprocess_steps:
            orientation = load_orientation_model(settings)
        self._orientation = orientation
        if layout is None and settings.layout:
            layout = load_layout_model(settings)
        self._layout = layout

    # ------------------------------------------------------------------ processing

    async def process(self, document_id: uuid.UUID) -> None:
        async with self._sessions() as session:
            document = await session.get(Document, document_id)
            if document is None or document.deleted_at is not None:
                logger.info("processing_skipped", document_id=str(document_id))
                return

            source = self._storage.path(document.storage_key)
            if not source.is_file():
                raise SourceFileMissingError(document.storage_key)

            document.status = "processing"
            document.error_code = None
            document.pipeline_version = PIPELINE_VERSION
            # A retry starts clean: results of an earlier attempt are replaced, not added to.
            await session.execute(delete(Page).where(Page.document_id == document.id))
            await session.commit()

            page_count = document.page_count or 1
            scripts: set[Script] = set()
            failed = 0
            for page_number in range(1, page_count + 1):
                output = await self._process_page(session, document, source, page_number)
                if output is None:
                    failed += 1
                else:
                    scripts |= output.scripts

                await session.refresh(document, ["deleted_at"])
                if document.deleted_at is not None:
                    logger.info("processing_stopped_deleted", document_id=str(document.id))
                    return

            if failed == 0:
                document.status = "completed"
            elif failed == page_count:
                document.status = "failed"
                document.error_code = "ALL_PAGES_FAILED"
            else:
                document.status = "partial"
                document.error_code = "SOME_PAGES_FAILED"
            document.languages = languages_for(scripts)
            document.processed_at = datetime.now(UTC)
            await session.commit()
            logger.info(
                "document_processed",
                document_id=str(document.id),
                status=document.status,
                pages=page_count,
                failed_pages=failed,
            )

    async def _process_page(
        self, session: AsyncSession, document: Document, source: Path, page_number: int
    ) -> PageOutput | None:
        try:
            output = await asyncio.to_thread(
                self._run_page, source, document.content_type, page_number
            )
            key = page_image_key(document.id, page_number)
            await asyncio.to_thread(self._save_image, output.image, key)
        except Exception as exc:
            logger.exception(
                "page_failed",
                document_id=str(document.id),
                page=page_number,
                error_type=type(exc).__name__,
            )
            session.add(
                Page(
                    document_id=document.id,
                    page_number=page_number,
                    status="failed",
                    error_code="PAGE_FAILED",
                )
            )
            await session.commit()
            return None

        result = output.result
        session.add(
            Page(
                document_id=document.id,
                page_number=page_number,
                width=result.width,
                height=result.height,
                dpi=result.dpi,
                has_text_layer=output.has_text_layer,
                image_key=key,
                status="completed",
                timings=output.timings,
                result=result.model_dump(mode="json"),
            )
        )
        await session.commit()
        logger.info(
            "page_processed",
            document_id=str(document.id),
            page=page_number,
            source=result.source,
            timings=output.timings,
        )
        return output

    def _run_page(self, source: Path, content_type: str, page_number: int) -> PageOutput:
        settings = self._settings
        if content_type == "application/pdf":
            return process_pdf_page(
                source,
                page_number,
                dpi=settings.render_dpi,
                max_pixels=settings.max_image_pixels,
                ocr=self._ocr,
                preprocess_config=self._preprocess,
                orientation_model=self._orientation,
                layout_model=self._layout,
            )
        return process_image(
            source,
            max_pixels=settings.max_image_pixels,
            ocr=self._ocr,
            preprocess_config=self._preprocess,
            orientation_model=self._orientation,
            layout_model=self._layout,
        )

    def _save_image(self, image: Image.Image, key: str) -> None:
        temp = self._storage.new_temp_path()
        try:
            image.save(temp, format="JPEG", quality=PAGE_IMAGE_QUALITY, optimize=True)
            self._storage.put(key, temp)
        finally:
            temp.unlink(missing_ok=True)

    async def set_status(
        self, document_id: uuid.UUID, status: str, error_code: str | None = None
    ) -> None:
        """Used by the worker when a whole attempt fails (retry pending or given up)."""
        async with self._sessions() as session:
            document = await session.get(Document, document_id)
            if document is None or document.deleted_at is not None:
                return
            document.status = status
            document.error_code = error_code
            await session.commit()

    # ------------------------------------------------------------------ purge

    async def purge(self, document_id: uuid.UUID) -> None:
        """Delete a soft-deleted document's files, then its rows (pages and jobs cascade)."""
        async with self._sessions() as session:
            document = await session.get(Document, document_id)
            if document is None or document.deleted_at is None:
                return
            image_keys = await session.scalars(
                select(Page.image_key).where(
                    Page.document_id == document.id, Page.image_key.is_not(None)
                )
            )
            keys = [document.storage_key, *(k for k in image_keys if k)]
            for key in keys:
                await asyncio.to_thread(self._storage.delete, key)

            record_audit(
                session,
                "document.purged",
                user_id=document.owner_id,
                entity_type="document",
                entity_id=document.id,
                details={"files": len(keys)},
            )
            await session.delete(document)
            await session.commit()
            logger.info("document_purged", document_id=str(document_id), files=len(keys))
