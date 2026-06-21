"""Database engine and session helpers."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from quant_platform.config.models import DatabaseSettings
from quant_platform.database.models import Base


def create_database_engine(settings: DatabaseSettings) -> Engine:
    """Create a SQLAlchemy engine from validated database settings."""

    if settings.backend == "sqlite":
        Path(settings.sqlite_path).parent.mkdir(parents=True, exist_ok=True)
        return create_engine(
            settings.sqlalchemy_url,
            echo=settings.echo_sql,
            future=True,
            connect_args={"check_same_thread": False},
        )
    return create_engine(settings.sqlalchemy_url, echo=settings.echo_sql, future=True)


@contextmanager
def session_scope(session_factory: sessionmaker[Session]) -> Iterator[Session]:
    """Provide a transactional session scope."""

    session = session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


class DatabaseManager:
    """Small facade for engine, sessions, and schema management."""

    def __init__(self, settings: DatabaseSettings) -> None:
        self.settings = settings
        self.engine = create_database_engine(settings)
        self.session_factory = sessionmaker(
            bind=self.engine,
            autoflush=False,
            expire_on_commit=False,
            future=True,
        )

    def create_all(self) -> None:
        """Create all ORM tables."""

        Base.metadata.create_all(self.engine)

    def drop_all(self) -> None:
        """Drop all ORM tables."""

        Base.metadata.drop_all(self.engine)

    @contextmanager
    def session(self) -> Iterator[Session]:
        """Open a transactional session."""

        with session_scope(self.session_factory) as session:
            yield session

