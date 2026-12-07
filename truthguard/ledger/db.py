"""Database engine, session factory, and session context helpers."""

from __future__ import annotations

import logging
import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

logger = logging.getLogger(__name__)


def _load_env() -> None:
    """Load environment variables from .env in CWD or truthguard package root."""
    load_dotenv()
    pkg_env = Path(__file__).resolve().parent.parent / ".env"
    if pkg_env.exists():
        load_dotenv(dotenv_path=pkg_env, override=False)


_load_env()


def get_database_url() -> str:
    """Return the configured DATABASE_URL or raise a clear configuration error."""
    _load_env()
    url = os.getenv("DATABASE_URL")
    if not url:
        raise RuntimeError(
            "DATABASE_URL environment variable is not set. "
            "Configure it in .env or the environment."
        )
    return url


def create_db_engine(url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine for the given or configured DATABASE_URL."""
    db_url = url or get_database_url()
    return create_engine(db_url, pool_pre_ping=True, future=True)


engine: Engine = create_db_engine()
SessionLocal = sessionmaker(
    bind=engine,
    autocommit=False,
    autoflush=False,
    expire_on_commit=False,
    class_=Session,
)


@contextmanager
def get_session() -> Generator[Session, None, None]:
    """Yield a transactional SQLAlchemy Session, rolling back on error."""
    session = SessionLocal()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a SQLAlchemy Session."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
