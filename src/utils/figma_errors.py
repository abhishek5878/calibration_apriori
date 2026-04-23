"""
Centralised error handler for Figma routes.

Usage:
    from src.utils.figma_errors import handle_figma_error

    try:
        ...
    except Exception as exc:
        return handle_figma_error(exc)
"""

import logging

from fastapi.responses import JSONResponse

from src.utils.figma_client import FigmaError

logger = logging.getLogger(__name__)


def handle_figma_error(exc: Exception) -> JSONResponse:
    """Convert a FigmaError (or generic exception) into a JSON error response."""
    if isinstance(exc, FigmaError):
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.message, "code": exc.code},
        )

    # Generic / unexpected error
    logger.error("Unexpected Figma route error", exc_info=exc)
    return JSONResponse(
        status_code=500,
        content={"error": "Something went wrong", "code": str(exc)},
    )
