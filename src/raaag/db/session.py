"""SQLAlchemy engine and session factory helpers."""

import os

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker


def create_session_factory(
    database_url: str | None = None,
) -> sessionmaker[Session]:
    """Create a synchronous session factory from DATABASE_URL or an explicit URL."""
    url = database_url or os.environ.get(
        "DATABASE_URL",
        "postgresql+psycopg://raaag:replace-this-password@127.0.0.1:5432/raaag",
    )
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg://", 1)
    return sessionmaker(bind=create_engine(url, pool_pre_ping=True), expire_on_commit=False)


def session_engine(factory: sessionmaker[Session]) -> Engine:
    """Return the Engine bound to a session factory."""
    bind = factory.kw.get("bind")
    if not isinstance(bind, Engine):
        raise ValueError("session factory has no SQLAlchemy Engine binding")
    return bind
