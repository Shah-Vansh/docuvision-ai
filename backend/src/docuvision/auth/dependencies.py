"""Dependencies that give routes the auth service and the signed-in user."""

from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from docuvision.auth.models import User
from docuvision.auth.security import InvalidTokenError, decode_access_token
from docuvision.auth.service import AuthService, ClientInfo
from docuvision.core.config import Settings
from docuvision.core.db import get_session
from docuvision.core.dependencies import client_ip, get_app_settings
from docuvision.core.errors import ForbiddenError, UnauthorizedError
from docuvision.core.ratelimit import FailureLimiter

# auto_error=False: missing credentials go through our error envelope, not FastAPI's.
_bearer = HTTPBearer(auto_error=False, description="Access token from /auth/login")


def get_login_limiter(request: Request) -> FailureLimiter:
    limiter: FailureLimiter = request.app.state.login_limiter
    return limiter


def get_auth_service(
    session: Annotated[AsyncSession, Depends(get_session)],
    settings: Annotated[Settings, Depends(get_app_settings)],
    limiter: Annotated[FailureLimiter, Depends(get_login_limiter)],
) -> AuthService:
    return AuthService(session, settings, limiter)


def get_client_info(request: Request) -> ClientInfo:
    return ClientInfo(ip=client_ip(request), user_agent=request.headers.get("user-agent"))


async def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
    service: Annotated[AuthService, Depends(get_auth_service)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> User:
    if credentials is None:
        raise UnauthorizedError()
    try:
        claims = decode_access_token(
            credentials.credentials, secret=settings.jwt_secret.get_secret_value()
        )
    except InvalidTokenError as exc:
        raise UnauthorizedError("The access token is invalid or has expired.") from exc

    # Checked on every request so a disabled account loses access immediately.
    user = await service.get_active_user(claims.user_id)
    if user is None:
        raise UnauthorizedError("The access token is invalid or has expired.")
    return user


async def require_admin(user: Annotated[User, Depends(get_current_user)]) -> User:
    if user.role != "admin":
        raise ForbiddenError()
    return user


CurrentUser = Annotated[User, Depends(get_current_user)]
AdminUser = Annotated[User, Depends(require_admin)]
