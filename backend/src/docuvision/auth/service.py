"""Account and session logic: registration, login, refresh rotation, logout."""

import asyncio
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from docuvision.auth.models import RefreshToken, User
from docuvision.auth.schemas import RegisterRequest
from docuvision.auth.security import (
    burn_password_check,
    create_access_token,
    hash_password,
    hash_refresh_token,
    new_refresh_token,
    password_needs_rehash,
    verify_password,
)
from docuvision.core.audit import record_audit
from docuvision.core.config import Settings
from docuvision.core.errors import ConflictError, RateLimitedError, UnauthorizedError
from docuvision.core.logging import get_logger
from docuvision.core.ratelimit import FailureLimiter

logger = get_logger(__name__)

# One message for unknown email, wrong password and disabled account, so a login
# attempt never reveals which accounts exist.
LOGIN_FAILED_MESSAGE = "Incorrect email or password."
SESSION_EXPIRED_MESSAGE = "Your session has expired. Please sign in again."
_USER_AGENT_MAX_LENGTH = 512


@dataclass(frozen=True, slots=True)
class ClientInfo:
    ip: str | None
    user_agent: str | None


@dataclass(frozen=True, slots=True)
class IssuedTokens:
    access_token: str
    access_expires_in: int
    refresh_token: str
    refresh_max_age: int


class AuthService:
    def __init__(self, session: AsyncSession, settings: Settings, limiter: FailureLimiter):
        self._session = session
        self._settings = settings
        self._limiter = limiter

    # ------------------------------------------------------------------ accounts

    async def register(self, data: RegisterRequest, client: ClientInfo) -> User:
        if await self._find_user_by_email(data.email) is not None:
            raise ConflictError("An account with this email already exists.")

        user = User(
            email=data.email,
            password_hash=await asyncio.to_thread(hash_password, data.password),
            full_name=data.full_name,
        )
        self._session.add(user)
        try:
            await self._session.flush()
        except IntegrityError as exc:  # a concurrent registration won the race
            await self._session.rollback()
            raise ConflictError("An account with this email already exists.") from exc

        record_audit(
            self._session,
            "user.registered",
            user_id=user.id,
            entity_type="user",
            entity_id=user.id,
            ip=client.ip,
        )
        await self._session.commit()
        await self._session.refresh(user)
        logger.info("user_registered", user_id=str(user.id))
        return user

    async def get_active_user(self, user_id: uuid.UUID) -> User | None:
        user = await self._session.get(User, user_id)
        if user is None or not user.is_active:
            return None
        return user

    # ------------------------------------------------------------------ sessions

    async def login(self, email: str, password: str, client: ClientInfo) -> IssuedTokens:
        limiter_key = f"{email.lower()}|{client.ip}"
        retry_after = self._limiter.retry_after(limiter_key)
        if retry_after:
            raise RateLimitedError(retry_after)

        user = await self._find_user_by_email(email)
        if user is None:
            await asyncio.to_thread(burn_password_check, password)
            valid = False
        else:
            # Hashing is CPU-bound by design; a worker thread keeps the event loop free.
            valid = (
                await asyncio.to_thread(verify_password, user.password_hash, password)
                and user.is_active
            )

        if user is None or not valid:
            self._limiter.record_failure(limiter_key)
            record_audit(
                self._session,
                "auth.login_failed",
                user_id=user.id if user else None,
                ip=client.ip,
            )
            await self._session.commit()
            raise UnauthorizedError(LOGIN_FAILED_MESSAGE)

        self._limiter.reset(limiter_key)
        if password_needs_rehash(user.password_hash):
            user.password_hash = await asyncio.to_thread(hash_password, password)
        user.last_login_at = datetime.now(UTC)

        tokens = self._issue_tokens(user, family_id=uuid.uuid4(), client=client)
        record_audit(self._session, "auth.login", user_id=user.id, ip=client.ip)
        await self._session.commit()
        return tokens

    async def refresh(self, refresh_token: str, client: ClientInfo) -> IssuedTokens:
        """Exchange a refresh token for new tokens; the old one stops working."""
        stored = await self._session.scalar(
            select(RefreshToken)
            .where(RefreshToken.token_hash == hash_refresh_token(refresh_token))
            .with_for_update()
        )
        if stored is None:
            raise UnauthorizedError(SESSION_EXPIRED_MESSAGE)

        now = datetime.now(UTC)
        if stored.revoked_at is not None:
            # An already-used token came back: it was probably stolen. End every session
            # that descends from the same login, for the thief and the real user alike.
            await self._session.execute(
                update(RefreshToken)
                .where(RefreshToken.family_id == stored.family_id)
                .where(RefreshToken.revoked_at.is_(None))
                .values(revoked_at=now)
            )
            record_audit(
                self._session,
                "auth.refresh_reuse_detected",
                user_id=stored.user_id,
                details={"family_id": str(stored.family_id)},
                ip=client.ip,
            )
            await self._session.commit()
            logger.warning("refresh_token_reuse_detected", user_id=str(stored.user_id))
            raise UnauthorizedError(SESSION_EXPIRED_MESSAGE)

        if stored.expires_at <= now:
            raise UnauthorizedError(SESSION_EXPIRED_MESSAGE)

        user = await self.get_active_user(stored.user_id)
        if user is None:
            raise UnauthorizedError(SESSION_EXPIRED_MESSAGE)

        stored.revoked_at = now
        tokens = self._issue_tokens(user, family_id=stored.family_id, client=client)
        await self._session.commit()
        return tokens

    async def logout(self, refresh_token: str | None, client: ClientInfo) -> None:
        """Revoke the presented refresh token. Safe to call repeatedly."""
        if not refresh_token:
            return
        stored = await self._session.scalar(
            select(RefreshToken).where(RefreshToken.token_hash == hash_refresh_token(refresh_token))
        )
        if stored is None or stored.revoked_at is not None:
            return
        stored.revoked_at = datetime.now(UTC)
        record_audit(self._session, "auth.logout", user_id=stored.user_id, ip=client.ip)
        await self._session.commit()

    # ------------------------------------------------------------------ helpers

    async def _find_user_by_email(self, email: str) -> User | None:
        # email is CITEXT, so this comparison ignores case.
        return await self._session.scalar(select(User).where(User.email == email))

    def _issue_tokens(
        self, user: User, *, family_id: uuid.UUID, client: ClientInfo
    ) -> IssuedTokens:
        access_ttl = timedelta(minutes=self._settings.access_token_ttl_minutes)
        refresh_ttl = timedelta(days=self._settings.refresh_token_ttl_days)

        refresh_token = new_refresh_token()
        self._session.add(
            RefreshToken(
                user_id=user.id,
                token_hash=hash_refresh_token(refresh_token),
                family_id=family_id,
                expires_at=datetime.now(UTC) + refresh_ttl,
                user_agent=(client.user_agent or "")[:_USER_AGENT_MAX_LENGTH] or None,
            )
        )
        access_token = create_access_token(
            user.id, secret=self._settings.jwt_secret.get_secret_value(), ttl=access_ttl
        )
        return IssuedTokens(
            access_token=access_token,
            access_expires_in=int(access_ttl.total_seconds()),
            refresh_token=refresh_token,
            refresh_max_age=int(refresh_ttl.total_seconds()),
        )
