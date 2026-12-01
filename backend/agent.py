"""Agente RAG con tool calling (Parte 7).

- Cliente `openai` apuntando a cualquier API compatible (OPENAI_BASE_URL / OPENAI_API_KEY / LLM_MODEL).
- Una herramienta: search_documents(query, top_k) -> busca SOLO en documentos activos y completados.
- Bucle while con límite MAX_TOOL_CALLS = 4; al alcanzarlo se obliga al modelo a responder.
- temperature = 0.1, top_k por defecto = 5.
- Cada afirmación basada en el corpus debe citarse como [Documento: <nombre>, Chunk #<indice>];
  las citas se verifican contra los chunks que realmente devolvió la herramienta.
"""
from __future__ import annotations

import json
import re
import time

from openai import OpenAI
from sqlalchemy.orm import Session

from backend.config import settings
from backend.search import search

MAX_TOOL_CALLS = 4
TEMPERATURE = 0.1
DEFAULT_TOP_K = 5
MAX_ITERATIONS = MAX_TOOL_CALLS + 2   # salvaguarda adicional contra bucles infinitos

SYSTEM_PROMPT = """Eres un asistente de investigación que responde EXCLUSIVAMENTE con base en los documentos del corpus del usuario.

Reglas obligatorias:
1. Antes de responder cualquier pregunta sobre el contenido del corpus, llama a la herramienta `search_documents`. Puedes reformular la consulta y volver a buscar (máximo 4 búsquedas en total) si los resultados no bastan, por ejemplo buscando en el otro idioma (español/inglés).
2. Cada afirmación basada en el corpus debe terminar con su cita en el formato EXACTO:
   [Documento: <nombre_del_archivo>, Chunk #<indice>]
   usando el nombre de archivo y el índice tal como los devuelve la herramienta. Si una afirmación se apoya en varios fragmentos, pon una cita por fragmento.
3. Nunca inventes citas, nombres de archivo, índices, cifras ni datos que no estén en los fragmentos recuperados.
4. Si los fragmentos no contienen la información, responde: "No encontré información suficiente en los documentos activos para responder esto." y explica qué buscaste. No completes con conocimiento general.
5. Si los fragmentos se contradicen, dilo y cita ambos.
6. Responde en el idioma de la pregunta, de forma breve y directa."""

TOOLS = [{
    "type": "function",
    "function": {
        "name": "search_documents",
        "description": (
            "Busca por similitud semántica los fragmentos (chunks) más relevantes en los documentos "
            "ACTIVOS del corpus. Devuelve nombre de archivo, índice de chunk, score coseno y texto."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Consulta de búsqueda en lenguaje natural."},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 10, "default": DEFAULT_TOP_K,
                          "description": "Número de fragmentos a recuperar."},
            },
            "required": ["query"],
        },
    },
}]

CITATION_RE = re.compile(r"\[Documento:\s*([^\],]+?)\s*,\s*Chunk\s*#\s*(\d+)\s*\]", re.IGNORECASE)


def _client() -> OpenAI:
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY no está configurada en .env")
    return OpenAI(base_url=settings.openai_base_url, api_key=settings.openai_api_key, timeout=120)


def _run_tool(db: Session, args: dict, search_config: str) -> dict:
    query = str(args.get("query", "")).strip()
    top_k = max(1, min(int(args.get("top_k") or DEFAULT_TOP_K), 10))
    res = search(db, query, config=search_config, top_k=top_k)
    return {
        "query": query,
        "top_k": top_k,
        "results": [
            {"documento": r["filename"], "chunk": r["chunk_index"], "score": r["score"], "texto": r["chunk_text"]}
            for r in res["results"]
        ],
    }


def run_agent(db: Session, question: str, search_config: str | None = None) -> dict:
    search_config = search_config or settings.agent_search_model
    client = _client()
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    trace: list[dict] = []
    retrieved: dict[tuple[str, int], dict] = {}
    tool_calls_used = 0
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    answer = ""
    t0 = time.perf_counter()

    iteration = 0
    while iteration < MAX_ITERATIONS:
        iteration += 1
        limit_reached = tool_calls_used >= MAX_TOOL_CALLS
        resp = client.chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            tools=TOOLS,
            tool_choice="none" if limit_reached else "auto",
            temperature=TEMPERATURE,
        )
        if resp.usage:
            usage["prompt_tokens"] += resp.usage.prompt_tokens or 0
            usage["completion_tokens"] += resp.usage.completion_tokens or 0
        msg = resp.choices[0].message

        if not msg.tool_calls:
            answer = msg.content or ""
            break

        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in msg.tool_calls
            ],
        })
        for tc in msg.tool_calls:
            step = {"step": len(trace) + 1, "tool": tc.function.name, "arguments": tc.function.arguments}
            if tc.function.name != "search_documents":
                payload = {"error": f"Herramienta desconocida: {tc.function.name}"}
            elif tool_calls_used >= MAX_TOOL_CALLS:
                payload = {"error": f"Límite de {MAX_TOOL_CALLS} búsquedas alcanzado. Responde con lo ya recuperado."}
            else:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                    payload = _run_tool(db, args, search_config)
                    tool_calls_used += 1
                    for r in payload["results"]:
                        retrieved[(r["documento"], r["chunk"])] = r
                    step["results"] = [
                        {"filename": r["documento"], "chunk_index": r["chunk"], "score": r["score"]}
                        for r in payload["results"]
                    ]
                except Exception as exc:
                    payload = {"error": f"{type(exc).__name__}: {exc}"}
            if "error" in payload:
                step["error"] = payload["error"]
            trace.append(step)
            messages.append({"role": "tool", "tool_call_id": tc.id,
                             "content": json.dumps(payload, ensure_ascii=False)})
    else:
        answer = answer or "El agente no produjo una respuesta final dentro del límite de iteraciones."

    citations = []
    seen = set()
    for name, idx in CITATION_RE.findall(answer):
        key = (name.strip(), int(idx))
        if key in seen:
            continue
        seen.add(key)
        src = retrieved.get(key)
        citations.append({
            "filename": key[0],
            "chunk_index": key[1],
            "verified": src is not None,   # False = cita que no proviene de un chunk recuperado
            "chunk_text": src["texto"] if src else None,
        })

    return {
        "question": question,
        "answer": answer,
        "citations": citations,
        "n_citations": len(citations),
        "n_unverified_citations": sum(not c["verified"] for c in citations),
        "tool_calls": trace,
        "n_tool_calls": tool_calls_used,
        "inference_provider": settings.inference_provider,
        "llm_model": settings.llm_model,
        "search_config": search_config,
        "temperature": TEMPERATURE,
        "usage": usage,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }
