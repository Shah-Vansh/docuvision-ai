"""Tables for documents and their pages."""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from docuvision.core.db import Base, Timestamps, UUIDPrimaryKey

DOCUMENT_STATUSES = ("uploaded", "queued", "processing", "completed", "partial", "failed")
DOCUMENT_TYPES = ("invoice", "receipt", "form", "generic")
PAGE_STATUSES = ("pending", "completed", "failed")


class Document(UUIDPrimaryKey, Timestamps, Base):
    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint(f"status IN {DOCUMENT_STATUSES}", name="status_valid"),
        CheckConstraint(f"doc_type IS NULL OR doc_type IN {DOCUMENT_TYPES}", name="doc_type_valid"),
        CheckConstraint("size_bytes > 0", name="size_positive"),
        Index(
            "ix_documents_owner_recent",
            "owner_id",
            text("created_at DESC"),
            postgresql_where=text("deleted_at IS NULL"),
        ),
        Index("ix_documents_owner_sha256", "owner_id", "sha256"),
    )

    owner_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False
    )
    original_filename: Mapped[str] = mapped_column(Text, nullable=False)
    content_type: Mapped[str] = mapped_column(Text, nullable=False)
    size_bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    sha256: Mapped[str] = mapped_column(Text, nullable=False)
    storage_key: Mapped[str] = mapped_column(Text, unique=True, nullable=False)
    page_count: Mapped[int | None] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'uploaded'"))
    doc_type: Mapped[str | None] = mapped_column(Text)
    doc_type_confidence: Mapped[float | None] = mapped_column(Float)
    languages: Mapped[list[str]] = mapped_column(
        ARRAY(Text), nullable=False, server_default=text("'{}'")
    )
    pipeline_version: Mapped[str | None] = mapped_column(Text)
    error_code: Mapped[str | None] = mapped_column(Text)
    processed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class Page(UUIDPrimaryKey, Base):
    __tablename__ = "pages"
    __table_args__ = (
        UniqueConstraint("document_id", "page_number", name="uq_pages_document_page"),
        CheckConstraint(f"status IN {PAGE_STATUSES}", name="status_valid"),
        CheckConstraint("page_number >= 1", name="page_number_positive"),
        CheckConstraint("rotation_applied IN (0, 90, 180, 270)", name="rotation_valid"),
    )

    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)
    dpi: Mapped[int | None] = mapped_column(Integer)
    rotation_applied: Mapped[int] = mapped_column(
        SmallInteger, nullable=False, server_default=text("0")
    )
    skew_angle: Mapped[float | None] = mapped_column(Float)
    has_text_layer: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false")
    )
    image_key: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(Text, nullable=False, server_default=text("'pending'"))
    error_code: Mapped[str | None] = mapped_column(Text)
    # Milliseconds spent in each pipeline stage, e.g. {"render": 120, "ocr": 2300}.
    timings: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=text("'{}'::jsonb")
    )
    # Full page result: regions > lines > words with boxes, script, confidence, source.
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
