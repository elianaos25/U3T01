"""Comparación búsqueda directa vs. Agente RAG (Parte 7).

Para cada consulta ejecuta /search (top-5, misma configuración de embeddings que el agente) y /agent,
y genera evaluation/results/agent_vs_search.md con:
  - top-5 de la búsqueda directa,
  - respuesta del agente, sus citas (verificadas contra los chunks recuperados) y su traza de tool calls,
  - métricas automáticas: # tool calls, citas verificadas, chunks citados fuera del top-5 directo, latencia,
  - una rúbrica para que el equipo califique (correctitud, fundamentación, completitud, preferencia).

Uso:  docker compose exec api python -m evaluation.agent_vs_search [--ids q01 q04 q06 q13 q20 q21]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "agent_vs_search.md"
# Mezcla deliberada: conceptual (es/en), cross-lingual, factual, paráfrasis y una consulta fuera del corpus.
DEFAULT_IDS = ["q01", "q04", "q06", "q09", "q13", "q20", "q21"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--ids", nargs="+", default=DEFAULT_IDS)
    ap.add_argument("--model", default="e5", help="configuración de embeddings para ambos sistemas")
    args = ap.parse_args()
    api = args.api.rstrip("/")

    gt = {q["id"]: q for q in json.loads((HERE / "queries_ground_truth.json").read_text(encoding="utf-8"))["queries"]}
    queries = [gt[i] for i in args.ids]
    if len(queries) < 5:
        raise SystemExit("Se requieren al menos 5 consultas.")

    md = ["# Búsqueda directa vs. Agente RAG", "",
          f"Embeddings: `{args.model}` en ambos sistemas · búsqueda top-5 · agente: MAX_TOOL_CALLS = 4, temperature = 0.1, top_k = 5.", ""]
    summary = []
    for q in queries:
        t0 = time.perf_counter()
        s = requests.post(f"{api}/search", json={"query": q["query"], "model": args.model, "top_k": 5}, timeout=300)
        s.raise_for_status()
        s = s.json()
        t_search = (time.perf_counter() - t0) * 1000
        a = requests.post(f"{api}/agent", json={"question": q["query"], "search_model": args.model}, timeout=600)
        a.raise_for_status()
        a = a.json()

        top5 = {(r["filename"], r["chunk_index"]) for r in s["results"]}
        relevant = {(r["filename"], r["chunk_index"]) for r in q.get("relevant", [])}
        cited = {(c["filename"], c["chunk_index"]) for c in a["citations"]}
        outside = cited - top5
        search_hits = len(top5 & relevant)
        cited_relevant = len(cited & relevant)
        summary.append([q["id"], q["type"], q["language"],
                        f"{search_hits}/{len(relevant)}" if relevant else "sin juicios",
                        a["n_tool_calls"], a["n_citations"], a["n_unverified_citations"],
                        f"{cited_relevant}/{len(cited)}" if relevant and cited else "—",
                        len(outside), f"{t_search:.0f}", f"{a['latency_ms']:.0f}"])

        md += [f"## {q['id']} · {q['query']}", f"Tipo: {q['type']} · idioma: {q['language']}", "",
               "### Búsqueda directa (top-5)", "| # | Score | Documento | Chunk | Fragmento |", "|---|---|---|---|---|"]
        for r in s["results"]:
            snippet = r["chunk_text"][:220].replace("|", "/") + ("…" if len(r["chunk_text"]) > 220 else "")
            mark = " ✅" if (r["filename"], r["chunk_index"]) in relevant else ""
            md.append(f"| {r['rank']} | {r['score']:.3f} | {r['filename']} | {r['chunk_index']}{mark} | {snippet} |")
        md += ["", f"### Agente RAG ({a.get('inference_provider', '—')} · `{a['llm_model']}`)", "",
               a["answer"].strip(), "", "**Tool calls**"]
        for step in a["tool_calls"]:
            res = ", ".join(f"{r['filename']}#{r['chunk_index']}" for r in step.get("results", []))
            md.append(f"{step['step']}. `{step['tool']}({step['arguments']})` → {res or step.get('error', 'sin resultados')}")
        md += ["", "**Citas**"]
        md += [f"- {c['filename']} · Chunk #{c['chunk_index']} — {'verificada' if c['verified'] else 'NO verificada'}"
               + (" · fuera del top-5 directo" if (c['filename'], c['chunk_index']) in outside else "")
               for c in a["citations"]] or ["- (sin citas)"]
        md += ["", "**Evaluación del equipo** (1 = malo … 5 = excelente)", "",
               "| Criterio | Búsqueda directa | Agente RAG |", "|---|---|---|",
               "| Correctitud de la información |  |  |", "| Fundamentación / citas correctas |  |  |",
               "| Completitud de la respuesta |  |  |", "| Esfuerzo del usuario para obtener la respuesta |  |  |",
               "| **Preferido y por qué** |  |  |", ""]
        print(f"{q['id']}: {a['n_tool_calls']} tool calls, {a['n_citations']} citas, {a['latency_ms'] / 1000:.1f} s")

    table = ["## Resumen", "",
             "| Consulta | Tipo | Idioma | Relevantes en top-5 directo | Tool calls | Citas | Citas no verificadas | Citas relevantes | Citas fuera del top-5 | Latencia búsqueda (ms) | Latencia agente (ms) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    table += ["| " + " | ".join(str(c) for c in row) + " |" for row in summary]
    md[4:4] = table + [""]
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nReporte en {OUT}")


if __name__ == "__main__":
    main()
