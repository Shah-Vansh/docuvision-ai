"""HTTP endpoints for documents (/api/v1/documents/...)."""

import uuid
from datetime import datetime
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, File, Path, Query, Request, UploadFile, status
from fastapi.responses import FileResponse

from docuvision.auth.dependencies import CurrentUser
from docuvision.core.dependencies import client_ip
from docuvision.documents.dependencies import get_document_service
from docuvision.documents.schemas import (
    DocumentListResponse,
    DocumentResponse,
    DocumentStatusResponse,
    JobResponse,
    PageResponse,
    UploadResponse,
)
from docuvision.documents.service import DocumentFilters, DocumentService

# Room for multipart boundaries and part headers on top of the file itself.
MULTIPART_OVERHEAD_BYTES = 64 * 1024

router = APIRouter(prefix="/documents", tags=["documents"])

Service = Annotated[DocumentService, Depends(get_document_service)]
DocumentStatus = Literal["uploaded", "queued", "processing", "completed", "partial", "failed"]
DocumentType = Literal["invoice", "receipt", "form", "generic"]

_NOT_FOUND: dict[int | str, dict[str, Any]] = {
    401: {"description": "Not authenticated"},
    404: {"description": "No such document for this user"},
}


@router.post(
    "",
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        413: {"description": "File larger than the upload limit"},
        415: {"description": "Not a PDF, PNG or JPEG file"},
        422: {"description": "Empty, damaged, encrypted, too many pages or too many pixels"},
    },
)
async def upload_document(
    request: Request,
    user: CurrentUser,
    service: Service,
    file: Annotated[UploadFile, File(description="PDF, PNG or JPEG")],
) -> UploadResponse:
    """Upload a file. It is checked immediately, then processed in the background."""
    document, job = await service.upload(user, file.file, file.filename, client_ip(request))
    return UploadResponse(
        document=DocumentResponse.model_validate(document),
        job=JobResponse.model_validate(job),
    )


@router.get("", responses={401: {"description": "Not authenticated"}})
async def list_documents(
    user: CurrentUser,
    service: Service,
    status_: Annotated[DocumentStatus | None, Query(alias="status")] = None,
    doc_type: DocumentType | None = None,
    language: Annotated[str | None, Query(max_length=16)] = None,
    created_from: Annotated[datetime | None, Query(alias="from")] = None,
    created_to: Annotated[datetime | None, Query(alias="to")] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    cursor: Annotated[str | None, Query(max_length=200)] = None,
) -> DocumentListResponse:
    filters = DocumentFilters(
        status=status_,
        doc_type=doc_type,
        language=language,
        created_from=created_from,
        created_to=created_to,
    )
    documents, next_cursor = await service.list_documents(user, filters, limit=limit, cursor=cursor)
    return DocumentListResponse(
        items=[DocumentResponse.model_validate(d) for d in documents], next_cursor=next_cursor
    )


@router.get("/{document_id}", responses=_NOT_FOUND)
async def get_document(
    document_id: uuid.UUID, user: CurrentUser, service: Service
) -> DocumentResponse:
    return DocumentResponse.model_validate(await service.get(user, document_id))


@router.get("/{document_id}/status", responses=_NOT_FOUND)
async def get_document_status(
    document_id: uuid.UUID, user: CurrentUser, service: Service
) -> DocumentStatusResponse:
    document = await service.get(user, document_id)
    return DocumentStatusResponse(
        id=document.id,
        status=document.status,
        page_count=document.page_count,
        pages_completed=await service.pages_completed(document),
        error_code=document.error_code,
        updated_at=document.updated_at,
    )


@router.get(
    "/{document_id}/file",
    response_class=FileResponse,
    responses={**_NOT_FOUND, 200: {"description": "The original file"}},
)
async def download_document(
    document_id: uuid.UUID, user: CurrentUser, service: Service
) -> FileResponse:
    document = await service.get(user, document_id)
    return FileResponse(
        service.file_path(document),
        media_type=document.content_type,
        filename=document.original_filename,
        # Always download, never render inline, and forbid content-type guessing.
        content_disposition_type="attachment",
        headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private, no-store"},
    )


Page = Annotated[int, Path(ge=1, le=10_000, description="1-based page number")]


@router.get("/{document_id}/pages/{page_number}", responses=_NOT_FOUND)
async def get_page(
    document_id: uuid.UUID, page_number: Page, user: CurrentUser, service: Service
) -> PageResponse:
    """The processing result of one page: lines with boxes, confidence, script and source."""
    return PageResponse.model_validate(await service.get_page(user, document_id, page_number))


@router.get(
    "/{document_id}/pages/{page_number}/image",
    response_class=FileResponse,
    responses={**_NOT_FOUND, 200: {"description": "JPEG of the page as processed"}},
)
async def get_page_image(
    document_id: uuid.UUID, page_number: Page, user: CurrentUser, service: Service
) -> FileResponse:
    page = await service.get_page(user, document_id, page_number)
    return FileResponse(
        service.page_image_path(page),
        media_type="image/jpeg",
        headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private, max-age=300"},
    )


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT, responses=_NOT_FOUND)
async def delete_document(
    document_id: uuid.UUID, request: Request, user: CurrentUser, service: Service
) -> None:
    await service.delete(user, document_id, client_ip(request))
