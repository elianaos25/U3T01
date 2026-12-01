"""Conexión a PostgreSQL + pgvector, sesiones y creación idempotente del esquema."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from backend.config import settings

engine = create_engine(
    settings.database_url,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=5,
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)

# Lock consultivo para que api y worker no creen el esquema al mismo tiempo al arrancar.
_SCHEMA_LOCK_ID = 730_001


class Base(DeclarativeBase):
    pass


def get_db() -> Iterator[Session]:
    """Dependencia de FastAPI: una sesión por petición."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def session_scope() -> Iterator[Session]:
    """Sesión transaccional para el worker y los scripts: commit si todo va bien, rollback si falla."""
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def _check_vector_dims(conn) -> None:
    """Si la tabla ya existía con otra dimensión (p. ej. se cambió de modelo), falla con un mensaje claro.

    En pgvector, atttypmod de una columna vector(D) es exactamente D.
    """
    from backend.models import EMBEDDING_SPECS

    rows = conn.execute(text(
        "SELECT attname, atttypmod FROM pg_attribute "
        "WHERE attrelid = 'chunks'::regclass AND attnum > 0 AND NOT attisdropped"
    )).all()
    actual = {name: mod for name, mod in rows}
    for spec in EMBEDDING_SPECS.values():
        found = actual.get(spec.column)
        if found is not None and found != spec.dim:
            raise RuntimeError(
                f"La columna chunks.{spec.column} es vector({found}) pero el .env pide {spec.dim}. "
                "Ajusta *_MODEL_DIM o recrea la base: docker compose down -v"
            )


def init_db() -> None:
    """Crea extensión, tablas e índices (HNSW coseno) si no existen. Es seguro llamarla varias veces."""
    from backend import models  # noqa: F401  (registra las tablas en Base.metadata)

    with engine.begin() as conn:
        conn.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": _SCHEMA_LOCK_ID})
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        Base.metadata.create_all(conn)
        _check_vector_dims(conn)
