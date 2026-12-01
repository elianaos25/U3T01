"""API de U3T01: documentos (ciclo de vida), búsqueda vectorial por modelo y agente RAG.

Endpoints
  GET    /health
  GET    /models                       configuraciones de búsqueda disponibles
  POST   /documents                    subir 1..n archivos -> queued (+ job en Redis)
  GET    /documents                    listado con estados
  GET    /documents/{id}
  PATCH  /documents/{id}/active        {"is_active": bool}  (no re-procesa)
  POST   /documents/{id}/reprocess     vuelve a encolar (p. ej. tras un fallo)
  DELETE /documents/{id}               borra documento, chunks y vectores (CASCADE) y el archivo
  GET    /documents/{id}/chunks        chunks de un documento (sin vectores)
  GET    /stats                        conteos de documentos, chunks y vectores
  POST   /search                       {"query", "model", "top_k"}
  POST   /agent                        {"question", "search_model"?}
"""
from __future__ import annotations

import logging
import re
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.chunking import SUPPORTED_EXTENSIONS
from backend.config import settings
from backend.database import get_db, init_db
from backend.embedders import SEARCH_CONFIGS, preload_all
from backend.models import EMBEDDING_SPECS, Chunk, Document
from backend.worker import enqueue_document

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [api] %(message)s")
log = logging.getLogger("api")

MAX_UPLOAD_MB = 50


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    settings.upload_dir.mkdir(parents=True, exist_ok=True)
    # Precarga de modelos en segundo plano: la API responde de inmediato y la primera búsqueda no espera.
    threading.Thread(target=_warmup, daemon=True).start()
    yield


def _warmup() -> None:
    try:
        preload_all()
        log.info("Modelos de consulta cargados")
    except Exception:
        log.exception("No se pudieron precargar los modelos (se intentará en la primera búsqueda)")


app = FastAPI(title="U3T01 Vector Search & RAG Agent", version="1.0.0", lifespan=lifespan)


# ---------------------------------------------------------------- esquemas
class ActivePatch(BaseModel):
    is_active: bool


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    model: str = "e5"
    top_k: int = Field(default=5, ge=1, le=50)


class AgentRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    search_model: str | None = None


def _get_doc(db: Session, document_id: int) -> Document:
    doc = db.get(Document, document_id)
    if doc is None:
        raise HTTPException(404, f"Documento {document_id} no existe")
    return doc


def _safe_name(name: str) -> str:
    name = Path(name or "documento").name
    return re.sub(r"[^\w.\-]+", "_", name, flags=re.UNICODE)[:200] or "documento"


# ---------------------------------------------------------------- endpoints
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/models")
def list_models():
    return [
        {
            "name": c.name,
            "description": c.description,
            "correct": c.correct,
            "model_id": EMBEDDING_SPECS[c.model_key].model_id,
            "dim": EMBEDDING_SPECS[c.model_key].dim,
            "query_prefix": c.query_prefix,
            "passage_prefix": EMBEDDING_SPECS[c.model_key].passage_prefix,
        }
        for c in SEARCH_CONFIGS.values()
    ]


@app.post("/documents", status_code=202)
def upload_documents(files: list[UploadFile] = File(...), db: Session = Depends(get_db)):
    created = []
    for f in files:
        ext = Path(f.filename or "").suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise HTTPException(415, f"{f.filename}: formato no soportado ({sorted(SUPPORTED_EXTENSIONS)})")
        data = f.file.read()
        if not data:
            raise HTTPException(400, f"{f.filename}: archivo vacío")
        if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(413, f"{f.filename}: excede {MAX_UPLOAD_MB} MB")
        dest = settings.upload_dir / f"{uuid.uuid4().hex}_{_safe_name(f.filename)}"
        dest.write_bytes(data)
        doc = Document(
            filename=Path(f.filename).name,
            storage_path=str(dest),
            content_type=f.content_type,
            file_size_bytes=len(data),
            status="queued",
        )
        db.add(doc)
        db.commit()
        db.refresh(doc)
        try:
            enqueue_document(doc.id)
        except Exception as exc:
            doc.status, doc.error_message = "failed", f"No se pudo encolar: {exc}"
            db.commit()
        created.append(doc.to_dict())
    return created


@app.get("/documents")
def list_documents(db: Session = Depends(get_db)):
    docs = db.scalars(select(Document).order_by(Document.created_at.desc())).all()
    return [d.to_dict() for d in docs]


@app.get("/documents/{document_id}")
def get_document(document_id: int, db: Session = Depends(get_db)):
    return _get_doc(db, document_id).to_dict()


@app.patch("/documents/{document_id}/active")
def set_active(document_id: int, body: ActivePatch, db: Session = Depends(get_db)):
    """Sólo cambia la bandera: los chunks y vectores se conservan; reactivar NO re-procesa."""
    doc = _get_doc(db, document_id)
    doc.is_active = body.is_active
    db.commit()
    db.refresh(doc)
    return doc.to_dict()


@app.post("/documents/{document_id}/reprocess", status_code=202)
def reprocess(document_id: int, db: Session = Depends(get_db)):
    doc = _get_doc(db, document_id)
    if doc.status in ("queued", "processing"):
        raise HTTPException(409, "El documento ya está en proceso")
    if not Path(doc.storage_path).exists():
        raise HTTPException(410, "El archivo original ya no existe; vuelve a subirlo")
    doc.status, doc.error_message = "queued", None
    db.commit()
    enqueue_document(doc.id)
    db.refresh(doc)
    return doc.to_dict()


@app.delete("/documents/{document_id}")
def delete_document(document_id: int, db: Session = Depends(get_db)):
    doc = _get_doc(db, document_id)
    n_chunks = db.scalar(select(func.count()).select_from(Chunk).where(Chunk.document_id == document_id))
    path = Path(doc.storage_path)
    db.delete(doc)          # ON DELETE CASCADE elimina chunks y vectores en PostgreSQL
    db.commit()
    path.unlink(missing_ok=True)
    return {"deleted_document_id": document_id, "deleted_chunks": n_chunks,
            "deleted_vectors": n_chunks * len(EMBEDDING_SPECS)}


@app.get("/documents/{document_id}/chunks")
def document_chunks(document_id: int, db: Session = Depends(get_db)):
    _get_doc(db, document_id)
    rows = db.execute(
        select(Chunk.chunk_index, Chunk.n_words, Chunk.chunk_text)
        .where(Chunk.document_id == document_id).order_by(Chunk.chunk_index)
    ).all()
    return [{"chunk_index": r.chunk_index, "n_words": r.n_words, "chunk_text": r.chunk_text} for r in rows]


@app.get("/stats")
def stats(db: Session = Depends(get_db)):
    by_status = dict(db.execute(select(Document.status, func.count()).group_by(Document.status)).all())
    active = db.scalar(select(func.count()).select_from(Document).where(Document.is_active.is_(True)))
    total_docs = db.scalar(select(func.count()).select_from(Document))
    n_chunks = db.scalar(select(func.count()).select_from(Chunk))
    searchable = db.scalar(
        select(func.count()).select_from(Chunk).join(Document)
        .where(Document.is_active.is_(True), Document.status == "completed")
    )
    return {
        "documents_total": total_docs,
        "documents_active": active,
        "documents_by_status": by_status,
        "chunks_total": n_chunks,
        "chunks_searchable": searchable,
        "vectors_total": n_chunks * len(EMBEDDING_SPECS),
        "vectors_by_model": {k: {"column": s.column, "dim": s.dim, "count": n_chunks}
                             for k, s in EMBEDDING_SPECS.items()},
    }


@app.post("/search")
def search_endpoint(body: SearchRequest, db: Session = Depends(get_db)):
    from backend.search import search

    if body.model not in SEARCH_CONFIGS:
        raise HTTPException(400, f"Modelo desconocido '{body.model}'. Opciones: {list(SEARCH_CONFIGS)}")
    try:
        return search(db, body.query, config=body.model, top_k=body.top_k)
    except ValueError as exc:
        raise HTTPException(400, str(exc))


@app.post("/agent")
def agent_endpoint(body: AgentRequest, db: Session = Depends(get_db)):
    from backend.agent import run_agent

    if body.search_model and body.search_model not in SEARCH_CONFIGS:
        raise HTTPException(400, f"Modelo desconocido '{body.search_model}'")
    try:
        return run_agent(db, body.question, search_config=body.search_model)
    except RuntimeError as exc:
        raise HTTPException(503, str(exc))
