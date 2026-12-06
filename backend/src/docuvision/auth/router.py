"""HTTP endpoints for accounts and sessions (/api/v1/auth/...)."""

from typing import Annotated, Any

from fastapi import APIRouter, Cookie, Depends, Response, status

from docuvision.auth.dependencies import CurrentUser, get_auth_service, get_client_info
from docuvision.auth.schemas import LoginRequest, RegisterRequest, TokenResponse, UserResponse
from docuvision.auth.service import AuthService, ClientInfo, IssuedTokens
from docuvision.core.config import API_PREFIX, Settings
from docuvision.core.dependencies import get_app_settings
from docuvision.core.errors import UnauthorizedError

REFRESH_COOKIE_NAME = "refresh_token"
# The browser sends the cookie only to auth endpoints, never to the rest of the API.
REFRESH_COOKIE_PATH = f"{API_PREFIX}/auth"

router = APIRouter(prefix="/auth", tags=["auth"])

Service = Annotated[AuthService, Depends(get_auth_service)]
Client = Annotated[ClientInfo, Depends(get_client_info)]
AppSettings = Annotated[Settings, Depends(get_app_settings)]
RefreshCookie = Annotated[str | None, Cookie(alias=REFRESH_COOKIE_NAME)]

_ERRORS_401: dict[int | str, dict[str, Any]] = {401: {"description": "Not authenticated"}}


def _token_response(response: Response, tokens: IssuedTokens, settings: Settings) -> TokenResponse:
    response.set_cookie(
        REFRESH_COOKIE_NAME,
        tokens.refresh_token,
        max_age=tokens.refresh_max_age,
        path=REFRESH_COOKIE_PATH,
        httponly=True,  # unreadable from JavaScript, so XSS cannot steal it
        secure=settings.refresh_cookie_secure,
        samesite="strict",  # not sent on cross-site requests (CSRF protection)
    )
    response.headers["Cache-Control"] = "no-store"
    return TokenResponse(access_token=tokens.access_token, expires_in=tokens.access_expires_in)


def _clear_refresh_cookie(response: Response, settings: Settings) -> None:
    response.delete_cookie(
        REFRESH_COOKIE_NAME,
        path=REFRESH_COOKIE_PATH,
        httponly=True,
        secure=settings.refresh_cookie_secure,
        samesite="strict",
    )


@router.post(
    "/register",
    status_code=status.HTTP_201_CREATED,
    responses={409: {"description": "Email already registered"}},
)
async def register(body: RegisterRequest, service: Service, client: Client) -> UserResponse:
    user = await service.register(body, client)
    return UserResponse.model_validate(user)


@router.post(
    "/login",
    responses={**_ERRORS_401, 429: {"description": "Too many failed attempts"}},
)
async def login(
    body: LoginRequest,
    response: Response,
    service: Service,
    client: Client,
    settings: AppSettings,
) -> TokenResponse:
    tokens = await service.login(body.email, body.password, client)
    return _token_response(response, tokens, settings)


@router.post("/refresh", responses=_ERRORS_401)
async def refresh(
    response: Response,
    service: Service,
    client: Client,
    settings: AppSettings,
    refresh_token: RefreshCookie = None,
) -> TokenResponse:
    if not refresh_token:
        raise UnauthorizedError("No active session.")
    tokens = await service.refresh(refresh_token, client)
    return _token_response(response, tokens, settings)


@router.post("/logout", status_code=status.HTTP_204_NO_CONTENT)
async def logout(
    response: Response,
    service: Service,
    client: Client,
    settings: AppSettings,
    refresh_token: RefreshCookie = None,
) -> None:
    await service.logout(refresh_token, client)
    _clear_refresh_cookie(response, settings)


@router.get("/me", responses=_ERRORS_401)
async def me(user: CurrentUser) -> UserResponse:
    return UserResponse.model_validate(user)
