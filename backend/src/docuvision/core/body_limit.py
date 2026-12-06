"""Request body size limits, enforced while the body streams in.

A request whose Content-Length is over the limit is refused before any of it is read;
one without Content-Length (chunked) is cut off as soon as it passes the limit. Both
answers use the normal error envelope.
"""

from dataclasses import dataclass

from fastapi import HTTPException, status
from fastapi.responses import JSONResponse
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from docuvision.core.errors import error_body

TOO_LARGE_MESSAGE = "The request body is too large."


@dataclass(frozen=True, slots=True)
class BodyLimitRule:
    """A different limit for one endpoint (exact method and path)."""

    method: str
    path: str
    max_bytes: int


class RequestBodyTooLargeError(HTTPException):
    def __init__(self) -> None:
        super().__init__(status.HTTP_413_CONTENT_TOO_LARGE, TOO_LARGE_MESSAGE)


class BodyLimitMiddleware:
    def __init__(
        self, app: ASGIApp, default_max_bytes: int, rules: tuple[BodyLimitRule, ...] = ()
    ) -> None:
        self.app = app
        self.default_max_bytes = default_max_bytes
        self.rules = {
            (rule.method.upper(), rule.path.rstrip("/")): rule.max_bytes for rule in rules
        }

    def _limit_for(self, scope: Scope) -> int:
        key = (scope["method"].upper(), scope["path"].rstrip("/"))
        return self.rules.get(key, self.default_max_bytes)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        limit = self._limit_for(scope)
        declared = Headers(scope=scope).get("content-length")
        if declared is not None and declared.isdigit() and int(declared) > limit:
            response = JSONResponse(
                error_body("PAYLOAD_TOO_LARGE", TOO_LARGE_MESSAGE, {"max_bytes": limit}),
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                headers={"Connection": "close"},
            )
            await response(scope, receive, send)
            return

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    # An HTTPException passes through body parsing unchanged and is
                    # rendered by the normal error handler.
                    raise RequestBodyTooLargeError()
            return message

        await self.app(scope, limited_receive, send)
