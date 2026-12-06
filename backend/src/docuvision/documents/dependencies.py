"""Dependencies for the documents feature."""

from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from docuvision.core.config import Settings
from docuvision.core.db import get_session
from docuvision.core.dependencies import get_app_settings
from docuvision.core.storage import Storage
from docuvision.documents.service import DocumentService


def get_storage(request: Request) -> Storage:
    storage: Storage = request.app.state.storage
    return storage


def get_document_service(
    session: Annotated[AsyncSession, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    storage: Annotated[Storage, Depends(get_storage)],
) -> DocumentService:
    return DocumentService(session, settings, storage)
