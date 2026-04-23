"""
Apriori API Server

Endpoints:

  POST /api/v1/auth/signup                - Create Firebase Auth user + Firestore profile
  POST /api/v1/assets/upload              - Upload product-flow images to Firebase Storage
  GET  /api/v1/assets/                    - List current user's uploaded assets
  POST /api/v1/simulations/dag/run        - Run a DAG flow simulation (streaming NDJSON)
  GET  /api/v1/figma/connection           - Check Figma connection status
  GET  /api/v1/figma/auth/initiate        - Initiate Figma OAuth flow
  GET  /api/v1/figma/callback             - Figma OAuth callback
  DELETE /api/v1/figma/connection          - Disconnect Figma
  GET  /api/v1/figma/files/{key}          - Get pages in a Figma file
  GET  /api/v1/figma/files/{key}/pages/{page} - Get frames in a page
  POST /api/v1/figma/export               - Export frame images from Figma
  POST /api/v1/figma/project-source       - Confirm frames + upload to Cloudinary
  GET  /health                            - Health check

Run locally:
  uvicorn app:app --reload --port 8000

Environment variables required:
  OPENROUTER_API_KEY             - OpenRouter API key for LLM calls
  FIREBASE_SERVICE_ACCOUNT_PATH  - Path to Firebase service account JSON key
    OR
  FIREBASE_SERVICE_ACCOUNT_JSON  - Raw JSON string of the service account key
  FIREBASE_STORAGE_BUCKET        - e.g. your-project.appspot.com
  CLOUDINARY_CLOUD_NAME          - Cloudinary cloud name
  CLOUDINARY_API_KEY             - Cloudinary API key
  CLOUDINARY_API_SECRET          - Cloudinary API secret
"""

import asyncio
import logging
import uuid as uuid_lib
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from src.utils.config import LOG_LEVEL, LOG_FORMAT
from src.utils.logging_config import REQUEST_ID_CTX, setup_logging

setup_logging(log_level=LOG_LEVEL, log_format=LOG_FORMAT)
logger = logging.getLogger(__name__)

from src.api.routes.auth import router as auth_router
from src.api.routes.assets import router as assets_router
from src.api.routes.simulation import router as simulation_router
from src.api.routes.figma import router as figma_router
from src.api.routes.calibration import router as calibration_router
from src.data.embedding_index import persona_embedding_index, persona_embedding_index_us
from src.data.loader import data_loader
from src.data.database import init_db, close_db


# ---------------------------------------------------------------------------
# Lifespan: pre-load embedding index + DuckDB connection at startup
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, persona_embedding_index.load)
    await loop.run_in_executor(None, persona_embedding_index_us.load)  # no-op if _us.npy not built yet
    try:
        data_loader.connect()
        logger.info("DuckDB connected")
    except Exception as e:
        logger.error("DuckDB connect failed", exc_info=True)
    # Initialize Neon PostgreSQL (Figma integration)
    try:
        await init_db()
    except Exception as e:
        logger.error("Neon DB init failed (Figma features disabled)", exc_info=True)
    yield
    await close_db()
    data_loader.close()


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Apriori Simulation API",
    version="1.0.0",
    description=(
        "AI-powered consumer simulation engine. "
        "Run ad creative or product-flow simulations against synthetic Indian personas "
        "to predict real-user reactions before launch."
    ),
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------

class RequestIDMiddleware(BaseHTTPMiddleware):
    """Assigns a UUID request ID to every request; propagates via ContextVar."""

    async def dispatch(self, request: Request, call_next):
        rid = request.headers.get("X-Request-ID") or uuid_lib.uuid4().hex
        token = REQUEST_ID_CTX.set(rid)
        try:
            response = await call_next(request)
            response.headers["X-Request-ID"] = rid
            return response
        finally:
            REQUEST_ID_CTX.reset(token)


class GlobalExceptionMiddleware(BaseHTTPMiddleware):
    """Catches unhandled exceptions, logs them, returns JSON 500."""

    async def dispatch(self, request: Request, call_next):
        try:
            return await call_next(request)
        except Exception:
            logger.error(
                "Unhandled exception",
                exc_info=True,
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "request_id": REQUEST_ID_CTX.get("-"),
                },
            )
            return JSONResponse(
                status_code=500,
                content={"detail": "Internal server error"},
            )


# Starlette wraps middleware in reverse add order — GlobalException runs outermost.
app.add_middleware(GlobalExceptionMiddleware)
app.add_middleware(RequestIDMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "https://apriori.work",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------

API_PREFIX = "/api/v1"

app.include_router(auth_router, prefix=API_PREFIX)
app.include_router(assets_router, prefix=API_PREFIX)
app.include_router(simulation_router, prefix=API_PREFIX)
app.include_router(figma_router, prefix=API_PREFIX)
app.include_router(calibration_router, prefix=API_PREFIX)


# ---------------------------------------------------------------------------
# Health check
# ---------------------------------------------------------------------------

@app.get("/health", tags=["Health"])
async def health():
    return {"status": "ok", "service": "apriori-api"}


@app.get("/", tags=["Health"])
async def root():
    return {
        "service": "Apriori Simulation API",
        "version": "1.0.0",
        "docs": "/docs",
    }
