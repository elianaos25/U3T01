"""Worker de ingesta asíncrona (Redis + RQ).

Flujo por documento:
  queued -> processing -> extraer texto -> chunking -> embeddings con los 3 modelos (batch)
         -> inserción de chunks y vectores -> completed
  Cualquier error -> failed + error_message (el documento queda visible en la interfaz).

Ejecutar:  python -m backend.worker
Se usa SimpleWorker (sin fork) para que los modelos se carguen una sola vez y se reutilicen.
"""
from __future__ import annotations

import logging
import time

from redis import Redis
from rq import Queue, SimpleWorker
from sqlalchemy import delete

from backend.chunking import chunk_text, extract_text
from backend.config import settings
from backend.database import init_db, session_scope
from backend.embedders import embed_passages, preload_all
from backend.models import EMBEDDING_SPECS, Chunk, Document

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [worker] %(message)s")
log = logging.getLogger("worker")

JOB_FUNC = "backend.worker.process_document"


def get_queue() -> Queue:
    return Queue(settings.queue_name, connection=Redis.from_url(settings.redis_url))


def enqueue_document(document_id: int) -> str:
    job = get_queue().enqueue(JOB_FUNC, document_id, job_timeout=1800, result_ttl=3600, failure_ttl=86400)
    return job.id


def _set_status(document_id: int, status: str, **fields) -> bool:
    with session_scope() as db:
        doc = db.get(Document, document_id)
        if doc is None:
            return False
        doc.status = status
        for k, v in fields.items():
            setattr(doc, k, v)
        return True


def process_document(document_id: int) -> dict:
    t0 = time.perf_counter()
    with session_scope() as db:
        doc = db.get(Document, document_id)
        if doc is None:
            log.info("Documento %s eliminado antes de procesarse; se omite", document_id)
            return {"document_id": document_id, "status": "skipped"}
        path, filename = doc.storage_path, doc.filename
        doc.status, doc.error_message = "processing", None

    try:
        text = extract_text(path)
        pieces = chunk_text(text, settings.chunk_size_words, settings.chunk_overlap_words)
        log.info("%s: %d palabras -> %d chunks", filename, len(text.split()), len(pieces))

        vectors = embed_passages([p.text for p in pieces])

        with session_scope() as db:
            doc = db.get(Document, document_id)
            if doc is None:  # se eliminó mientras se calculaban los embeddings
                return {"document_id": document_id, "status": "skipped"}
            # Idempotente: si es un re-procesamiento, se reemplazan los chunks anteriores.
            db.execute(delete(Chunk).where(Chunk.document_id == document_id))
            db.add_all(
                Chunk(
                    document_id=document_id,
                    chunk_index=p.chunk_index,
                    chunk_text=p.text,
                    word_start=p.word_start,
                    word_end=p.word_end,
                    n_words=p.n_words,
                    **{spec.column: vectors[key][i] for key, spec in EMBEDDING_SPECS.items()},
                )
                for i, p in enumerate(pieces)
            )
            doc.status = "completed"
            doc.num_chunks = len(pieces)
            doc.processing_ms = int((time.perf_counter() - t0) * 1000)
        log.info("%s: completed en %.1f s", filename, time.perf_counter() - t0)
        return {"document_id": document_id, "status": "completed", "chunks": len(pieces)}

    except Exception as exc:
        log.exception("%s: failed", filename)
        _set_status(
            document_id, "failed",
            error_message=f"{type(exc).__name__}: {exc}"[:2000],
            processing_ms=int((time.perf_counter() - t0) * 1000),
        )
        return {"document_id": document_id, "status": "failed", "error": str(exc)}


def main() -> None:
    init_db()
    log.info("Precargando los 3 modelos de embeddings...")
    preload_all()
    log.info("Modelos listos. Escuchando la cola '%s'", settings.queue_name)
    redis = Redis.from_url(settings.redis_url)
    SimpleWorker([Queue(settings.queue_name, connection=redis)], connection=redis).work(with_scheduler=False)


if __name__ == "__main__":
    main()
