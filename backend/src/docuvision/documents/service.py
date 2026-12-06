"""Document upload, listing, retrieval and deletion.

Every query is scoped to the requesting user, and deleted documents are invisible:
another user's document and a missing one both produce the same 404.
"""

import asyncio
import base64
import hashlib
import json
import unicodedata
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePath
from typing import BinaryIO

from sqlalchemy import Select, and_, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from docuvision.auth.models import User
from docuvision.core.audit import record_audit
from docuvision.core.config import Settings
from docuvision.core.errors import AppError
from docuvision.core.logging import get_logger
from docuvision.core.storage import Storage
from docuvision.documents.exceptions import (
    DocumentNotFoundError,
    EmptyFileError,
    FileTooLargeError,
    PageNotFoundError,
)
from docuvision.documents.inspection import SNIFF_BYTES, FileKind, count_pages, detect_kind
from docuvision.documents.models import Document, Page
from docuvision.jobs.models import Job

logger = get_logger(__name__)

_CHUNK_SIZE = 1024 * 1024
_MAX_FILENAME_LENGTH = 255


class InvalidCursorError(AppError):
    code = "INVALID_CURSOR"
    message = "The pagination cursor is invalid."


@dataclass(frozen=True, slots=True)
class DocumentFilters:
    status: str | None = None
    doc_type: str | None = None
    language: str | None = None
    created_from: datetime | None = None
    created_to: datetime | None = None


@dataclass(frozen=True, slots=True)
class StoredFile:
    """A validated upload sitting in temporary storage."""

    temp_path: Path
    kind: FileKind
    size_bytes: int
    sha256: str
    page_count: int


def sanitise_filename(name: str | None) -> str:
    """A display-only name: no directories, control characters or excessive length."""
    base = PurePath((name or "").replace("\\", "/")).name
    cleaned = "".join(ch for ch in base if unicodedata.category(ch)[0] != "C").strip()
    cleaned = unicodedata.normalize("NFC", cleaned)
    if not cleaned or cleaned in {".", ".."}:
        return "document"
    return cleaned[:_MAX_FILENAME_LENGTH]


def encode_cursor(created_at: datetime, document_id: uuid.UUID) -> str:
    raw = json.dumps([created_at.isoformat(), str(document_id)]).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def decode_cursor(cursor: str) -> tuple[datetime, uuid.UUID]:
    try:
        padded = cursor + "=" * (-len(cursor) % 4)
        created_at, document_id = json.loads(base64.urlsafe_b64decode(padded))
        return datetime.fromisoformat(created_at), uuid.UUID(document_id)
    except (ValueError, TypeError) as exc:
        raise InvalidCursorError() from exc


class DocumentService:
    def __init__(self, session: AsyncSession, settings: Settings, storage: Storage):
        self._session = session
        self._settings = settings
        self._storage = storage

    # ------------------------------------------------------------------ upload

    async def upload(
        self, owner: User, source: BinaryIO, filename: str | None, ip: str | None
    ) -> tuple[Document, Job]:
        """Validate and store a file, then queue it for processing."""
        stored = await asyncio.to_thread(self._receive, source)
        # A random key unrelated to any user input or database id.
        storage_key = f"originals/{uuid.uuid4().hex}.{stored.kind.extension}"
        try:
            self._storage.put(storage_key, stored.temp_path)

            document = Document(
                owner_id=owner.id,
                original_filename=sanitise_filename(filename),
                content_type=stored.kind.content_type,
                size_bytes=stored.size_bytes,
                sha256=stored.sha256,
                storage_key=storage_key,
                page_count=stored.page_count,
                status="queued",
            )
            self._session.add(document)
            await self._session.flush()  # the job's foreign key needs the document row
            job = Job(document_id=document.id, kind="process_document")
            self._session.add(job)
            record_audit(
                self._session,
                "document.uploaded",
                user_id=owner.id,
                entity_type="document",
                entity_id=document.id,
                details={"size_bytes": stored.size_bytes, "page_count": stored.page_count},
                ip=ip,
            )
            await self._session.commit()
        except BaseException:
            # Never leave an orphaned file behind when the database write fails.
            stored.temp_path.unlink(missing_ok=True)
            self._storage.delete(storage_key)
            raise

        await self._session.refresh(document)
        await self._session.refresh(job)
        logger.info(
            "document_uploaded",
            document_id=str(document.id),
            kind=stored.kind.name,
            size_bytes=stored.size_bytes,
            page_count=stored.page_count,
        )
        return document, job

    def _receive(self, source: BinaryIO) -> StoredFile:
        """Copy the upload to a temporary file while hashing and checking it (blocking)."""
        temp_path = self._storage.new_temp_path()
        try:
            head = source.read(SNIFF_BYTES)
            if not head:
                raise EmptyFileError()
            kind = detect_kind(head)

            digest = hashlib.sha256(head)
            size = len(head)
            limit = self._settings.max_upload_bytes
            with temp_path.open("wb") as target:
                target.write(head)
                while chunk := source.read(_CHUNK_SIZE):
                    size += len(chunk)
                    if size > limit:
                        raise FileTooLargeError(
                            f"The file is larger than {limit // (1024 * 1024)} MB.",
                            details={"max_bytes": limit},
                        )
                    digest.update(chunk)
                    target.write(chunk)

            page_count = count_pages(
                temp_path,
                kind,
                max_pages=self._settings.max_pages,
                max_image_pixels=self._settings.max_image_pixels,
            )
            return StoredFile(temp_path, kind, size, digest.hexdigest(), page_count)
        except BaseException:
            temp_path.unlink(missing_ok=True)
            raise

    # ------------------------------------------------------------------ reading

    async def get(self, owner: User, document_id: uuid.UUID) -> Document:
        document = await self._session.scalar(self._owned(owner).where(Document.id == document_id))
        if document is None:
            raise DocumentNotFoundError()
        return document

    async def list_documents(
        self, owner: User, filters: DocumentFilters, *, limit: int, cursor: str | None
    ) -> tuple[list[Document], str | None]:
        """Newest first, with keyset pagination (stable while new uploads arrive)."""
        query = self._owned(owner)
        if filters.status:
            query = query.where(Document.status == filters.status)
        if filters.doc_type:
            query = query.where(Document.doc_type == filters.doc_type)
        if filters.language:
            query = query.where(Document.languages.contains([filters.language]))
        if filters.created_from:
            query = query.where(Document.created_at >= filters.created_from)
        if filters.created_to:
            query = query.where(Document.created_at < filters.created_to)
        if cursor:
            created_at, document_id = decode_cursor(cursor)
            query = query.where(
                or_(
                    Document.created_at < created_at,
                    and_(Document.created_at == created_at, Document.id < document_id),
                )
            )

        query = query.order_by(Document.created_at.desc(), Document.id.desc()).limit(limit + 1)
        rows = list(await self._session.scalars(query))
        next_cursor = None
        if len(rows) > limit:
            rows = rows[:limit]
            last = rows[-1]
            next_cursor = encode_cursor(last.created_at, last.id)
        return rows, next_cursor

    async def pages_completed(self, document: Document) -> int:
        count = await self._session.scalar(
            select(func.count())
            .select_from(Page)
            .where(Page.document_id == document.id, Page.status == "completed")
        )
        return count or 0

    def file_path(self, document: Document) -> Path:
        path = self._storage.path(document.storage_key)
        if not path.is_file():
            logger.error("document_file_missing", document_id=str(document.id))
            raise DocumentNotFoundError()
        return path

    async def get_page(self, owner: User, document_id: uuid.UUID, page_number: int) -> Page:
        document = await self.get(owner, document_id)
        page = await self._session.scalar(
            select(Page).where(Page.document_id == document.id, Page.page_number == page_number)
        )
        if page is None:
            raise PageNotFoundError()
        return page

    def page_image_path(self, page: Page) -> Path:
        if page.image_key is None:
            raise PageNotFoundError()
        path = self._storage.path(page.image_key)
        if not path.is_file():
            logger.error("page_image_missing", page_id=str(page.id))
            raise PageNotFoundError()
        return path

    # ------------------------------------------------------------------ deletion

    async def delete(self, owner: User, document_id: uuid.UUID, ip: str | None) -> None:
        """Hide the document now; a background job removes its files later."""
        document = await self.get(owner, document_id)
        document.deleted_at = datetime.now(UTC)
        self._session.add(Job(document_id=document.id, kind="purge"))
        record_audit(
            self._session,
            "document.deleted",
            user_id=owner.id,
            entity_type="document",
            entity_id=document.id,
            ip=ip,
        )
        await self._session.commit()

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _owned(owner: User) -> Select[Document]:
        return select(Document).where(Document.owner_id == owner.id, Document.deleted_at.is_(None))
