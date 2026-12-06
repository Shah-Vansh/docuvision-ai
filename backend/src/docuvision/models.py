"""Imports every module that defines tables, so the metadata is complete.

Foreign keys between features (documents -> users) only resolve when both tables are
registered. Any process that touches the database (API, worker, migrations) imports
this module once.
"""

from docuvision.auth.models import RefreshToken, User
from docuvision.core.audit import AuditLog
from docuvision.core.db import Base
from docuvision.documents.models import Document, Page
from docuvision.jobs.models import Job

__all__ = ["AuditLog", "Base", "Document", "Job", "Page", "RefreshToken", "User"]
