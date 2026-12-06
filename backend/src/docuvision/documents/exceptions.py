"""Client-facing errors raised by the documents feature."""

from fastapi import status

from docuvision.core.errors import AppError, NotFoundError


class DocumentNotFoundError(NotFoundError):
    message = "Document not found."


class PageNotFoundError(NotFoundError):
    message = "Page not found or not processed yet."


class UnsupportedFileTypeError(AppError):
    status_code = status.HTTP_415_UNSUPPORTED_MEDIA_TYPE
    code = "UNSUPPORTED_FILE_TYPE"
    message = "Only PDF, PNG and JPEG files are supported."


class FileTooLargeError(AppError):
    status_code = status.HTTP_413_CONTENT_TOO_LARGE
    code = "FILE_TOO_LARGE"
    message = "The file is larger than the allowed maximum."


class InvalidDocumentError(AppError):
    """The file has the right type but cannot be accepted (see `code`)."""

    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT
    code = "INVALID_DOCUMENT"
    message = "The file is damaged or cannot be read."


class EmptyFileError(InvalidDocumentError):
    code = "EMPTY_FILE"
    message = "The file is empty."


class EncryptedPdfError(InvalidDocumentError):
    code = "ENCRYPTED_PDF"
    message = "Password-protected PDFs are not supported. Remove the password and try again."


class TooManyPagesError(InvalidDocumentError):
    code = "TOO_MANY_PAGES"
    message = "The document has more pages than the allowed maximum."


class ImageTooLargeError(InvalidDocumentError):
    code = "IMAGE_TOO_LARGE"
    message = "The image dimensions are larger than the allowed maximum."
