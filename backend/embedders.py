"""Los tres modelos de embeddings y sus configuraciones de búsqueda (Parte 4).

Modelos (uno por columna vector de la tabla chunks):
  custom     -> modelo propio U2T02 (simétrico, sin prefijos)
  symmetric  -> modelo preentrenado simétrico (sin prefijos)
  e5         -> intfloat/multilingual-e5-base, ASIMÉTRICO:
                 chunks se codifican con "passage: " y consultas con "query: "

Configuraciones de búsqueda (lo que se elige en la interfaz y se compara en el benchmark):
  custom, symmetric, e5                     -> configuraciones correctas
  e5_wrong_noprefix  -> consulta SIN prefijo contra pasajes con "passage: "   (error típico: olvidar el prefijo)
  e5_wrong_inverted  -> consulta con "passage: " (prefijos invertidos)
Las configuraciones incorrectas reutilizan los vectores guardados de los chunks; sólo cambia
cómo se codifica la consulta, así que no requieren re-procesar el corpus.
"""
from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass

import numpy as np

from backend.config import settings
from backend.models import EMBEDDING_SPECS, EmbeddingSpec

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SearchConfig:
    name: str
    model_key: str          # clave en EMBEDDING_SPECS (columna a consultar)
    query_prefix: str
    description: str
    correct: bool = True


SEARCH_CONFIGS: dict[str, SearchConfig] = {
    "custom": SearchConfig("custom", "custom", "", "U2T02 (modelo propio, simétrico)"),
    "symmetric": SearchConfig("symmetric", "symmetric", "", "Preentrenado simétrico (modelo base de U2T02)"),
    "e5": SearchConfig("e5", "e5", "query: ", "E5 asimétrico correcto (query: / passage:)"),
    "e5_wrong_noprefix": SearchConfig(
        "e5_wrong_noprefix", "e5", "", "E5 incorrecto: consulta sin prefijo", correct=False),
    "e5_wrong_inverted": SearchConfig(
        "e5_wrong_inverted", "e5", "passage: ", "E5 incorrecto: prefijos invertidos", correct=False),
}

_models: dict[str, "SentenceTransformer"] = {}  # noqa: F821
_lock = threading.Lock()


def get_model(key: str):
    """Carga perezosa y única por proceso (thread-safe)."""
    if key in _models:
        return _models[key]
    with _lock:
        if key not in _models:
            from sentence_transformers import SentenceTransformer

            spec: EmbeddingSpec = EMBEDDING_SPECS[key]
            if not spec.model_id:
                raise RuntimeError(f"Falta el id del modelo '{key}' en .env")
            log.info("Cargando modelo %s (%s)", key, spec.model_id)
            model = SentenceTransformer(spec.model_id, device="cpu", token=os.getenv("HF_TOKEN") or None)
            model.max_seq_length = settings.max_seq_length
            got = model.get_sentence_embedding_dimension()
            if got != spec.dim:
                raise RuntimeError(f"{spec.model_id} produce {got} dimensiones pero el .env dice {spec.dim}")
            _models[key] = model
    return _models[key]


def preload_all() -> None:
    for key in EMBEDDING_SPECS:
        get_model(key)


def _encode(key: str, texts: list[str]) -> np.ndarray:
    return get_model(key).encode(
        texts,
        batch_size=settings.embed_batch_size,
        normalize_embeddings=True,   # coseno == producto punto; coherente con vector_cosine_ops
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)


def embed_passages(texts: list[str]) -> dict[str, np.ndarray]:
    """Embeddings de los chunks con los 3 modelos, en batch. Devuelve {model_key: matriz (n, dim)}."""
    out = {}
    for key, spec in EMBEDDING_SPECS.items():
        out[key] = _encode(key, [spec.passage_prefix + t for t in texts])
    return out


def embed_query(query: str, config: str) -> tuple[SearchConfig, np.ndarray]:
    if config not in SEARCH_CONFIGS:
        raise KeyError(f"Configuración desconocida '{config}'. Opciones: {list(SEARCH_CONFIGS)}")
    cfg = SEARCH_CONFIGS[config]
    vec = _encode(cfg.model_key, [cfg.query_prefix + query.strip()])[0]
    return cfg, vec
