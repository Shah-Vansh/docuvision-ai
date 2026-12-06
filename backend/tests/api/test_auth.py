"""Auth endpoints against the real test database."""

import asyncio
from http.cookies import SimpleCookie

import pytest
from fastapi.testclient import TestClient
from httpx2 import Response
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from tests.conftest import make_db_client

pytestmark = pytest.mark.integration

AUTH = "/api/v1/auth"
EMAIL = "asha@example.com"
PASSWORD = "a long enough passphrase"


def register(client: TestClient, email: str = EMAIL, password: str = PASSWORD) -> Response:
    return client.post(
        f"{AUTH}/register", json={"email": email, "password": password, "full_name": "Asha"}
    )


def login(client: TestClient, email: str = EMAIL, password: str = PASSWORD) -> Response:
    return client.post(f"{AUTH}/login", json={"email": email, "password": password})


def bearer(response: Response) -> dict[str, str]:
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def refresh_with(client: TestClient, refresh_token: str) -> Response:
    """Send one specific refresh token, ignoring whatever the cookie jar holds."""
    client.cookies.clear()
    return client.post(f"{AUTH}/refresh", headers={"Cookie": f"refresh_token={refresh_token}"})


def run_sql(database_url: str, sql: str) -> list[tuple[object, ...]]:
    async def go() -> list[tuple[object, ...]]:
        engine = create_async_engine(database_url)
        try:
            async with engine.begin() as conn:
                result = await conn.execute(text(sql))
                return [tuple(row) for row in result] if result.returns_rows else []
        finally:
            await engine.dispose()

    return asyncio.run(go())


# ---------------------------------------------------------------- registration


def test_register_returns_profile_without_secrets(db_client: TestClient) -> None:
    response = register(db_client)

    assert response.status_code == 201
    body = response.json()
    assert body["email"] == EMAIL
    assert body["role"] == "user"
    assert "password" not in str(body)


def test_register_rejects_duplicate_email_ignoring_case(db_client: TestClient) -> None:
    register(db_client)

    response = register(db_client, email="ASHA@Example.com")

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "CONFLICT"


def test_register_rejects_short_password(db_client: TestClient) -> None:
    response = register(db_client, password="short")

    assert response.status_code == 422
    assert "short" not in response.text  # submitted values are never echoed


# ---------------------------------------------------------------- login


def test_login_returns_access_token_and_secure_refresh_cookie(clean_database: str) -> None:
    with make_db_client(clean_database, refresh_cookie_secure=True) as client:
        register(client)
        response = login(client)

    assert response.status_code == 200
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["expires_in"] == 15 * 60
    assert response.headers["cache-control"] == "no-store"

    cookie = SimpleCookie(response.headers["set-cookie"])["refresh_token"]
    assert cookie["httponly"]
    assert cookie["secure"]
    assert cookie["samesite"].lower() == "strict"
    assert cookie["path"] == "/api/v1/auth"


def test_me_returns_current_user(db_client: TestClient) -> None:
    register(db_client)
    tokens = login(db_client)

    response = db_client.get(f"{AUTH}/me", headers=bearer(tokens))

    assert response.status_code == 200
    assert response.json()["email"] == EMAIL


def test_login_failures_look_identical(db_client: TestClient) -> None:
    register(db_client)

    wrong_password = login(db_client, password="not the right passphrase")
    unknown_email = login(db_client, email="nobody@example.com")

    assert wrong_password.status_code == unknown_email.status_code == 401
    assert wrong_password.json()["error"]["message"] == unknown_email.json()["error"]["message"]


def test_login_is_rate_limited_after_repeated_failures(clean_database: str) -> None:
    with make_db_client(clean_database, login_max_failures=3) as client:
        register(client)
        for _ in range(3):
            assert login(client, password="wrong passphrase!!").status_code == 401

        blocked = login(client)  # even the right password is refused while blocked

    assert blocked.status_code == 429
    assert int(blocked.headers["retry-after"]) > 0
    assert blocked.json()["error"]["code"] == "RATE_LIMITED"


def test_login_and_failure_are_audited(db_client: TestClient, clean_database: str) -> None:
    register(db_client)
    login(db_client, password="wrong passphrase!!")
    login(db_client)

    actions = [row[0] for row in run_sql(clean_database, "SELECT action FROM audit_log")]

    assert sorted(actions) == ["auth.login", "auth.login_failed", "user.registered"]


# ---------------------------------------------------------------- access tokens


def test_me_requires_a_token(db_client: TestClient) -> None:
    response = db_client.get(f"{AUTH}/me")

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_me_rejects_a_forged_token(db_client: TestClient) -> None:
    response = db_client.get(f"{AUTH}/me", headers={"Authorization": "Bearer not.a.jwt"})

    assert response.status_code == 401


def test_disabled_account_loses_access_immediately(
    db_client: TestClient, clean_database: str
) -> None:
    register(db_client)
    tokens = login(db_client)

    run_sql(clean_database, "UPDATE users SET is_active = false")

    assert db_client.get(f"{AUTH}/me", headers=bearer(tokens)).status_code == 401


# ---------------------------------------------------------------- refresh and logout


def test_refresh_rotates_the_token(db_client: TestClient) -> None:
    register(db_client)
    first = login(db_client).cookies["refresh_token"]

    response = refresh_with(db_client, first)

    assert response.status_code == 200
    assert response.json()["access_token"]
    second = response.cookies["refresh_token"]
    assert second != first


def test_reusing_a_rotated_token_revokes_the_whole_family(db_client: TestClient) -> None:
    register(db_client)
    first = login(db_client).cookies["refresh_token"]
    second = refresh_with(db_client, first).cookies["refresh_token"]

    reuse = refresh_with(db_client, first)  # e.g. an attacker replaying a stolen token

    assert reuse.status_code == 401
    # The legitimate latest token is revoked too: everyone must sign in again.
    assert refresh_with(db_client, second).status_code == 401


def test_refresh_without_cookie_is_rejected(db_client: TestClient) -> None:
    assert db_client.post(f"{AUTH}/refresh").status_code == 401


def test_logout_revokes_the_refresh_token(db_client: TestClient) -> None:
    register(db_client)
    token = login(db_client).cookies["refresh_token"]

    response = db_client.post(f"{AUTH}/logout")

    assert response.status_code == 204
    assert refresh_with(db_client, token).status_code == 401


def test_logout_without_session_is_harmless(db_client: TestClient) -> None:
    assert db_client.post(f"{AUTH}/logout").status_code == 204
