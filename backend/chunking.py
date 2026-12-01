"""Extracción de texto y chunking (Parte 1).

Estrategia declarada: VENTANAS DESLIZANTES DE PALABRAS CON SUPERPOSICIÓN.
  - Tamaño: CHUNK_SIZE_WORDS (120 por defecto); superposición: CHUNK_OVERLAP_WORDS (30).
  - Paso entre ventanas = tamaño - superposición = 90 palabras.

Por qué:
  1. Límite de los modelos: los dos MiniLM se usan con max_seq_length=256 tokens. 120 palabras en
     español/inglés son ≈150-190 tokens de subpalabras, así que ningún chunk se trunca y los tres
     modelos ven exactamente el mismo texto (comparación justa en el benchmark).
  2. La superposición del 25 % evita que una idea que cruza la frontera entre ventanas quede partida
     y sin recuperar: cada frontera aparece completa en al menos un chunk.
  3. Contar palabras (y no caracteres) no corta palabras a la mitad y es independiente del formato.
  4. Es determinista y reproducible: el mismo archivo siempre produce los mismos chunk_index,
     lo que permite que los juicios de relevancia de evaluation/ sigan siendo válidos.
Costo aceptado: ≈33 % más chunks (y vectores) que sin superposición, y algunas ventanas cortan
oraciones; el reporte analiza ese costo en almacenamiento.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}


class ExtractionError(ValueError):
    pass


@dataclass(frozen=True)
class TextChunk:
    chunk_index: int
    text: str
    word_start: int   # índice de la primera palabra (inclusive)
    word_end: int     # índice de la última palabra (exclusive)

    @property
    def n_words(self) -> int:
        return self.word_end - self.word_start


def _clean(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)   # palabras cortadas con guion al final de línea (PDF)
    return re.sub(r"\s+", " ", text).strip()


def extract_text(path: str | Path) -> str:
    """Devuelve el texto plano de un PDF, DOCX, TXT o MD."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ExtractionError(f"Formato no soportado: {ext}. Usa {sorted(SUPPORTED_EXTENSIONS)}")

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:  # pragma: no cover
                raise ExtractionError("El PDF está cifrado") from exc
        raw = "\n".join(page.extract_text() or "" for page in reader.pages)
    elif ext == ".docx":
        import docx

        d = docx.Document(str(path))
        parts = [p.text for p in d.paragraphs]
        for table in d.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text for cell in row.cells))
        raw = "\n".join(parts)
    else:
        raw = path.read_bytes().decode("utf-8", errors="replace")

    text = _clean(raw)
    if len(text.split()) < 5:
        hint = " Si es un PDF escaneado como imagen, conviértelo a texto seleccionable (OCR)." if ext == ".pdf" else ""
        raise ExtractionError(f"El documento no tiene texto suficiente (menos de 5 palabras).{hint}")
    return text


def chunk_text(text: str, size: int = 120, overlap: int = 30) -> list[TextChunk]:
    """Ventanas de `size` palabras que avanzan `size - overlap` palabras.

    La última ventana termina exactamente al final del texto. Si el resto que quedaría después
    de la penúltima ventana es menor que la superposición (ya está contenido en ella), no se crea
    una ventana adicional.
    """
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("Se requiere size > 0 y 0 <= overlap < size")
    words = text.split()
    if not words:
        return []
    step = size - overlap
    chunks: list[TextChunk] = []
    start = 0
    while True:
        end = min(start + size, len(words))
        chunks.append(TextChunk(len(chunks), " ".join(words[start:end]), start, end))
        if end >= len(words):
            break
        start += step
        if len(words) - start <= overlap:  # el resto ya está completo dentro del chunk anterior
            break
    return chunks
