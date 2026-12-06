"""FastAPI dependencies shared by every feature."""

import ipaddress

from fastapi import Request

from docuvision.core.config import Settings


def get_app_settings(request: Request) -> Settings:
    """The settings the application was created with (tests can inject their own)."""
    settings: Settings = request.app.state.settings
    return settings


def client_ip(request: Request) -> str | None:
    """Client IP as seen by the server (run uvicorn with --proxy-headers behind a proxy).

    None when the peer is not an IP address (a Unix socket, or the test client).
    """
    if request.client is None:
        return None
    try:
        return str(ipaddress.ip_address(request.client.host))
    except ValueError:
        return None
