"""
Figma API helper — handles auth, errors, and token decryption.

Usage:
    from src.utils.figma_client import figma_fetch, get_figma_token

    data = await figma_fetch(user_id, db, "/files/abc123?depth=2")
"""

import logging

import httpx
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.data.database import FigmaConnection
from src.utils.crypto import decrypt_token

logger = logging.getLogger(__name__)

FIGMA_API_BASE = "https://api.figma.com/v1"


class FigmaError(Exception):
    """Base class for Figma-related errors."""

    def __init__(self, code: str, message: str, status_code: int = 500):
        self.code = code
        self.message = message
        self.status_code = status_code
        super().__init__(message)


class FigmaNotConnected(FigmaError):
    def __init__(self):
        super().__init__("FIGMA_NOT_CONNECTED", "Figma not connected", 401)


class FigmaTokenInvalid(FigmaError):
    def __init__(self):
        super().__init__("FIGMA_TOKEN_INVALID", "Figma token expired. Please reconnect.", 403)


class FigmaRateLimited(FigmaError):
    def __init__(self):
        super().__init__("FIGMA_RATE_LIMITED", "Too many requests. Try again in a few seconds.", 429)


class FigmaAPIError(FigmaError):
    def __init__(self, status: int):
        super().__init__(f"FIGMA_API_ERROR:{status}", f"Figma API error (HTTP {status})", 502)


async def get_figma_token(user_id: str, db: AsyncSession) -> str:
    """Look up and decrypt the Figma access token for a user."""
    result = await db.execute(
        select(FigmaConnection).where(FigmaConnection.user_id == user_id)
    )
    conn = result.scalar_one_or_none()
    if not conn:
        raise FigmaNotConnected()
    return decrypt_token(conn.access_token)


async def figma_fetch(user_id: str, db: AsyncSession, path: str, **kwargs) -> dict:
    """
    Authenticated GET request to the Figma REST API.

    Raises typed FigmaError subclasses for known failure modes.
    """
    token = await get_figma_token(user_id, db)

    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.get(
            f"{FIGMA_API_BASE}{path}",
            headers={"Authorization": f"Bearer {token}"},
            **kwargs,
        )

    if resp.status_code in (401, 403):
        raise FigmaTokenInvalid()
    if resp.status_code == 429:
        raise FigmaRateLimited()
    if not resp.is_success:
        raise FigmaAPIError(resp.status_code)

    return resp.json()
