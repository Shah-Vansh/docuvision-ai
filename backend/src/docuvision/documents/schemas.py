"""Response bodies for the documents endpoints."""

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    original_filename: str
    content_type: str
    size_bytes: int
    sha256: str
    page_count: int | None
    status: str
    doc_type: str | None
    doc_type_confidence: float | None
    languages: list[str]
    error_code: str | None
    created_at: datetime
    updated_at: datetime
    processed_at: datetime | None


class JobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    kind: str
    status: str
    created_at: datetime


class UploadResponse(BaseModel):
    document: DocumentResponse
    job: JobResponse


class DocumentStatusResponse(BaseModel):
    """Small payload for polling while a document is processed."""

    id: uuid.UUID
    status: str
    page_count: int | None
    pages_completed: int
    error_code: str | None
    updated_at: datetime


class DocumentListResponse(BaseModel):
    items: list[DocumentResponse]
    next_cursor: str | None


class PageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    page_number: int
    status: str
    width: int | None
    height: int | None
    dpi: int | None
    rotation_applied: int
    has_text_layer: bool
    error_code: str | None
    timings: dict[str, int]
    result: dict[str, Any] | None
