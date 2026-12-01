"""Esquema relacional + vectorial (Parte 2).

documents: un registro por archivo subido, con su ciclo de vida
    queued -> processing -> completed | failed
    is_active controla si participa en las búsquedas (desactivar NO borra vectores;
    reactivar NO re-procesa ni re-calcula embeddings).

chunks: un registro por fragmento con un vector por modelo, cada uno con su dimensión exacta
    y un índice HNSW con vector_cosine_ops (operador <=>). Al borrar un documento,
    ON DELETE CASCADE elimina sus chunks y, con ellos, sus vectores.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.config import settings
from backend.database import Base

DOCUMENT_STATUSES = ("queued", "processing", "completed", "failed")


@dataclass(frozen=True)
class EmbeddingSpec:
    key: str          # nombre corto usado en la API y en el benchmark
    column: str       # columna vector(D) en chunks
    model_id: str
    dim: int
    query_prefix: str = ""
    passage_prefix: str = ""


EMBEDDING_SPECS: dict[str, EmbeddingSpec] = {
    "custom": EmbeddingSpec("custom", "emb_custom", settings.custom_model_id, settings.custom_model_dim),
    "symmetric": EmbeddingSpec("symmetric", "emb_symmetric", settings.symmetric_model_id, settings.symmetric_model_dim),
    "e5": EmbeddingSpec("e5", "emb_e5", settings.e5_model_id, settings.e5_model_dim,
                        query_prefix="query: ", passage_prefix="passage: "),
}

# HNSW: m=16, ef_construction=64 (valores por defecto de pgvector, adecuados para < 100k vectores).
HNSW_PARAMS = {"m": 16, "ef_construction": 64}


class Document(Base):
    __tablename__ = "documents"
    __table_args__ = (
        CheckConstraint(
            "status IN ('queued','processing','completed','failed')", name="ck_documents_status"
        ),
        Index("ix_documents_active_status", "is_active", "status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    filename: Mapped[str] = mapped_column(String(512), nullable=False)
    storage_path: Mapped[str] = mapped_column(String(1024), nullable=False)
    content_type: Mapped[str | None] = mapped_column(String(128))
    file_size_bytes: Mapped[int | None] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(16), nullable=False, server_default="queued")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="true")
    error_message: Mapped[str | None] = mapped_column(Text)
    num_chunks: Mapped[int] = mapped_column(Integer, nullable=False, server_default="0")
    processing_ms: Mapped[int | None] = mapped_column(Integer)  # costo del ciclo de vida (reporte Parte 6)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )

    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "filename": self.filename,
            "content_type": self.content_type,
            "file_size_bytes": self.file_size_bytes,
            "status": self.status,
            "is_active": self.is_active,
            "error_message": self.error_message,
            "num_chunks": self.num_chunks,
            "processing_ms": self.processing_ms,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "chunk_index", name="uq_chunks_document_index"),
        *(
            Index(
                f"ix_chunks_{s.column}_hnsw",
                s.column,
                postgresql_using="hnsw",
                postgresql_with=HNSW_PARAMS,
                postgresql_ops={s.column: "vector_cosine_ops"},
            )
            for s in EMBEDDING_SPECS.values()
        ),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    chunk_text: Mapped[str] = mapped_column(Text, nullable=False)
    word_start: Mapped[int] = mapped_column(Integer, nullable=False)
    word_end: Mapped[int] = mapped_column(Integer, nullable=False)
    n_words: Mapped[int] = mapped_column(Integer, nullable=False)

    emb_custom = mapped_column(Vector(EMBEDDING_SPECS["custom"].dim), nullable=False)
    emb_symmetric = mapped_column(Vector(EMBEDDING_SPECS["symmetric"].dim), nullable=False)
    emb_e5 = mapped_column(Vector(EMBEDDING_SPECS["e5"].dim), nullable=False)

    document: Mapped[Document] = relationship(back_populates="chunks")
