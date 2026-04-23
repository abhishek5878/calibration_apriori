"""
Async SQLAlchemy engine + session factory for Neon PostgreSQL.

Usage:
    from src.data.database import get_db, init_db, close_db

    # In route:
    async def my_route(db: AsyncSession = Depends(get_db)):
        ...
"""

import logging
from typing import AsyncGenerator

from sqlalchemy import Column, DateTime, String, Text, func
from sqlalchemy.dialects.postgresql import JSON
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from src.utils.config import DATABASE_URL

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Engine + session factory (created lazily on first init_db call)
# ---------------------------------------------------------------------------

_engine = None
_async_session_factory = None


class Base(DeclarativeBase):
    """Declarative base for all SQLAlchemy models."""
    pass


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

class FigmaConnection(Base):
    __tablename__ = "figma_connections"

    id = Column(String, primary_key=True)                # cuid-like
    user_id = Column(String, unique=True, nullable=False, index=True)
    access_token = Column(Text, nullable=False)           # encrypted
    figma_user_id = Column(String, nullable=False)
    figma_user_email = Column(String, nullable=False)
    figma_user_name = Column(String, nullable=False)
    scopes = Column(String, nullable=False)
    connected_at = Column(DateTime(timezone=True), server_default=func.now())
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class FigmaProjectSource(Base):
    __tablename__ = "figma_project_sources"

    id = Column(String, primary_key=True)                # cuid-like
    project_id = Column(String, unique=True, nullable=False, index=True)
    figma_file_key = Column(String, nullable=False)
    figma_file_name = Column(String, nullable=False)
    figma_page_id = Column(String, nullable=False)
    figma_page_name = Column(String, nullable=False)
    selected_frames = Column(JSON, nullable=False)        # list of frame dicts
    last_synced_at = Column(DateTime(timezone=True), server_default=func.now())
    created_at = Column(DateTime(timezone=True), server_default=func.now())


# ---------------------------------------------------------------------------
# Lifecycle
# ---------------------------------------------------------------------------

async def init_db():
    """Create engine, session factory, and ensure tables exist."""
    global _engine, _async_session_factory

    if not DATABASE_URL:
        logger.warning("DATABASE_URL not set — Figma integration DB disabled")
        return

    # Convert standard postgresql:// to postgresql+asyncpg:// if needed
    url = DATABASE_URL
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+asyncpg://", 1)

    # Remove channel_binding param which asyncpg doesn't support
    if "channel_binding=require" in url:
        url = url.replace("&channel_binding=require", "").replace("?channel_binding=require&", "?").replace("?channel_binding=require", "")

    _engine = create_async_engine(
        url,
        echo=False,
        pool_size=5,
        max_overflow=10,
        pool_pre_ping=True,
    )
    _async_session_factory = async_sessionmaker(
        _engine, class_=AsyncSession, expire_on_commit=False
    )

    # Create tables if they don't exist
    async with _engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    logger.info("Neon PostgreSQL connected — Figma tables ready")


async def close_db():
    """Dispose engine on shutdown."""
    global _engine
    if _engine:
        await _engine.dispose()
        logger.info("Neon PostgreSQL connection closed")


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency — yields an async session, auto-commits on success."""
    if _async_session_factory is None:
        raise RuntimeError("Database not initialized. Is DATABASE_URL set?")
    async with _async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
