"""Búsqueda vectorial por distancia coseno (operador <=> de pgvector) sobre documentos activos."""
from __future__ import annotations

import time

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from backend.embedders import embed_query
from backend.models import EMBEDDING_SPECS, Chunk, Document

# Con filtro (is_active) el índice HNSW puede devolver menos de k filas si muchos candidatos se
# descartan. pgvector >= 0.8 sigue explorando el grafo (iterative scan) hasta completar k.
HNSW_EF_SEARCH = 100


def search(db: Session, query: str, config: str = "e5", top_k: int = 5) -> dict:
    if not query or not query.strip():
        raise ValueError("La consulta está vacía")
    top_k = max(1, min(int(top_k), 50))

    t0 = time.perf_counter()
    cfg, qvec = embed_query(query, config)
    t_embed = time.perf_counter() - t0

    col = getattr(Chunk, EMBEDDING_SPECS[cfg.model_key].column)
    distance = col.cosine_distance(qvec).label("distance")
    stmt = (
        select(Chunk.document_id, Document.filename, Chunk.chunk_index, Chunk.chunk_text, distance)
        .join(Document, Document.id == Chunk.document_id)
        .where(Document.is_active.is_(True), Document.status == "completed")
        .order_by(distance)
        .limit(top_k)
    )
    db.execute(text(f"SET LOCAL hnsw.ef_search = {HNSW_EF_SEARCH}"))
    db.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))
    t1 = time.perf_counter()
    rows = db.execute(stmt).all()
    t_db = time.perf_counter() - t1
    db.rollback()  # cierra la transacción de lectura (y los SET LOCAL)

    return {
        "query": query,
        "config": cfg.name,
        "config_description": cfg.description,
        "correct_config": cfg.correct,
        "top_k": top_k,
        "timing_ms": {"embed": round(t_embed * 1000, 1), "db": round(t_db * 1000, 1)},
        "results": [
            {
                "rank": i + 1,
                "score": round(1.0 - float(r.distance), 4),   # similitud coseno
                "document_id": r.document_id,
                "filename": r.filename,
                "chunk_index": r.chunk_index,
                "chunk_text": r.chunk_text,
            }
            for i, r in enumerate(rows)
        ],
    }
