"""Análisis de la base vectorial (Parte 6): vectores, tamaños, EXPLAIN y costos del ciclo de vida.

Ejecutar dentro del contenedor (usa la conexión del backend):
    docker compose exec api python -m evaluation.db_explain
Salida: evaluation/results/db_explain.md

Incluye:
  1. Conteo de documentos (por estado / activos), chunks y vectores por modelo.
  2. Tamaño de tablas, TOAST e índices (HNSW por modelo) y bytes por vector (real vs. teórico 4·D + 8).
  3. EXPLAIN (ANALYZE, BUFFERS) de la búsqueda top-5 por cada columna vectorial:
       a) sin filtro is_active      b) con filtro is_active = TRUE (JOIN documents)
     en dos modos: plan elegido por el planificador y con el índice HNSW forzado (enable_seqscan = off).
     Con pocos miles de filas el planificador suele preferir el escaneo secuencial: es correcto y se discute.
  4. Costo del ciclo de vida medido con EXPLAIN ANALYZE dentro de una transacción que se revierte
     (no modifica datos): desactivar (UPDATE is_active) vs. eliminar (DELETE + CASCADE), y costo de ingesta
     registrado por el worker (processing_ms).
"""
from __future__ import annotations

from pathlib import Path

from sqlalchemy import text

from backend.database import engine
from backend.models import EMBEDDING_SPECS

OUT = Path(__file__).resolve().parent / "results" / "db_explain.md"


def q(conn, sql: str, **params):
    return conn.execute(text(sql), params).all()


def table(header, rows) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def explain(conn, sql: str, force_index: bool) -> str:
    with conn.begin_nested() if conn.in_transaction() else conn.begin():
        conn.execute(text("SET LOCAL hnsw.ef_search = 100"))
        conn.execute(text("SET LOCAL hnsw.iterative_scan = strict_order"))
        if force_index:
            conn.execute(text("SET LOCAL enable_seqscan = off"))
        rows = conn.execute(text(f"EXPLAIN (ANALYZE, BUFFERS, FORMAT TEXT) {sql}")).all()
        conn.execute(text("RESET enable_seqscan"))
    return "\n".join(r[0] for r in rows)


def main() -> None:
    md: list[str] = ["# Análisis de la base vectorial (PostgreSQL + pgvector)", ""]
    with engine.connect() as conn:
        version = q(conn, "SELECT extversion FROM pg_extension WHERE extname = 'vector'")[0][0]
        pg = q(conn, "SHOW server_version")[0][0]
        md.append(f"PostgreSQL {pg} · pgvector {version}")

        # 1. Conteos -----------------------------------------------------------------
        n_docs = q(conn, "SELECT count(*) FROM documents")[0][0]
        by_status = q(conn, "SELECT status, count(*), count(*) FILTER (WHERE is_active) FROM documents GROUP BY status ORDER BY status")
        n_chunks = q(conn, "SELECT count(*) FROM chunks")[0][0]
        n_search = q(conn, "SELECT count(*) FROM chunks c JOIN documents d ON d.id = c.document_id "
                           "WHERE d.is_active AND d.status = 'completed'")[0][0]
        md += ["", "## 1. Documentos, chunks y vectores",
               table(["Estado", "Documentos", "Activos"], by_status),
               "", f"Documentos: **{n_docs}** · chunks: **{n_chunks}** · chunks buscables (activos y completados): **{n_search}**", ""]
        rows = []
        for key, s in EMBEDDING_SPECS.items():
            avg_bytes = q(conn, f"SELECT coalesce(avg(pg_column_size({s.column})), 0) FROM chunks")[0][0]
            rows.append([key, s.model_id, s.column, s.dim, n_chunks, 4 * s.dim + 8, f"{float(avg_bytes):.0f}",
                         f"{n_chunks * (4 * s.dim + 8) / 1024:.1f}"])
        md.append(table(["Modelo", "Id", "Columna", "Dim", "Vectores", "Bytes/vector teórico (4·D+8)",
                         "Bytes/vector medido", "KB de vectores (teórico)"], rows))
        md.append(f"\nTotal de vectores almacenados: **{n_chunks * len(EMBEDDING_SPECS)}** "
                  f"({len(EMBEDDING_SPECS)} por chunk).")

        # 2. Tamaños -----------------------------------------------------------------
        sizes = q(conn, """
            SELECT c.relname,
                   pg_size_pretty(pg_relation_size(c.oid)) AS heap,
                   pg_size_pretty(coalesce(pg_total_relation_size(c.reltoastrelid), 0)) AS toast,
                   pg_size_pretty(pg_indexes_size(c.oid)) AS indexes,
                   pg_size_pretty(pg_total_relation_size(c.oid)) AS total
            FROM pg_class c WHERE c.relname IN ('documents', 'chunks') ORDER BY c.relname""")
        idx = q(conn, """
            SELECT i.indexname, pg_size_pretty(pg_relation_size(format('%I', i.indexname)::regclass)), i.indexdef
            FROM pg_indexes i WHERE i.tablename IN ('documents', 'chunks') ORDER BY pg_relation_size(format('%I', i.indexname)::regclass) DESC""")
        md += ["", "## 2. Tamaño en disco",
               table(["Tabla", "Heap", "TOAST", "Índices", "Total"], sizes), "",
               table(["Índice", "Tamaño", "Definición"], [[a, b, f"`{c}`"] for a, b, c in idx])]

        # 3. EXPLAIN -----------------------------------------------------------------
        md += ["", "## 3. EXPLAIN (ANALYZE, BUFFERS) de la búsqueda top-5",
               "El vector de consulta es el de un chunk existente (no se necesita cargar modelos)."]
        if n_chunks == 0:
            md.append("\n_No hay chunks: sube y procesa documentos antes de ejecutar este script._")
        for key, s in EMBEDDING_SPECS.items():
            if n_chunks == 0:
                break
            vec = q(conn, f"SELECT {s.column}::text FROM chunks ORDER BY id LIMIT 1")[0][0]
            lit = f"'{vec}'::vector({s.dim})"
            sql_nofilter = (f"SELECT c.id, c.document_id, c.chunk_index, c.{s.column} <=> {lit} AS distance "
                            f"FROM chunks c ORDER BY c.{s.column} <=> {lit} LIMIT 5")
            sql_filter = (f"SELECT c.id, c.document_id, c.chunk_index, c.{s.column} <=> {lit} AS distance "
                          f"FROM chunks c JOIN documents d ON d.id = c.document_id "
                          f"WHERE d.is_active = TRUE AND d.status = 'completed' "
                          f"ORDER BY c.{s.column} <=> {lit} LIMIT 5")
            md.append(f"\n### {key} — `{s.column}` vector({s.dim})")
            for label, sql in (("Sin filtro is_active", sql_nofilter), ("Con filtro is_active = TRUE", sql_filter)):
                for force in (False, True):
                    mode = "índice HNSW forzado (enable_seqscan = off)" if force else "plan del planificador"
                    md += [f"\n**{label} · {mode}**", "```", explain(conn, sql, force), "```"]

        # 4. Ciclo de vida -------------------------------------------------------------
        md += ["", "## 4. Costo del ciclo de vida"]
        ingest = q(conn, """
            SELECT count(*), round(avg(processing_ms)), round(sum(processing_ms)::numeric / nullif(sum(num_chunks), 0), 1),
                   min(processing_ms), max(processing_ms)
            FROM documents WHERE status = 'completed'""")[0]
        md.append(table(["Docs completados", "ms promedio por documento", "ms por chunk (3 modelos)", "Mín ms", "Máx ms"], [ingest]))
        target = q(conn, "SELECT id, filename, num_chunks FROM documents WHERE status = 'completed' "
                         "ORDER BY num_chunks DESC LIMIT 1")
        if target:
            doc_id, fname, nch = target[0]
            md.append(f"\nMedición sobre el documento más grande: #{doc_id} `{fname}` ({nch} chunks, "
                      f"{nch * len(EMBEDDING_SPECS)} vectores). Ambas operaciones se ejecutan y se REVIERTEN (ROLLBACK).")
            for label, sql in (
                ("Desactivar (UPDATE is_active = FALSE)", f"UPDATE documents SET is_active = FALSE WHERE id = {doc_id}"),
                ("Reactivar (UPDATE is_active = TRUE)", f"UPDATE documents SET is_active = TRUE WHERE id = {doc_id}"),
                ("Eliminar (DELETE + ON DELETE CASCADE)", f"DELETE FROM documents WHERE id = {doc_id}"),
            ):
                trans = conn.begin() if not conn.in_transaction() else conn.begin_nested()
                plan = "\n".join(r[0] for r in conn.execute(text(f"EXPLAIN (ANALYZE, BUFFERS) {sql}")).all())
                trans.rollback()
                md += [f"\n**{label}**", "```", plan, "```"]
            md.append("\nDesactivar/reactivar modifica una sola fila de `documents` y conserva los vectores, por lo "
                      "que reactivar no vuelve a pagar el costo de ingesta de la tabla anterior. Eliminar "
                      "borra en cascada todos los chunks y sus entradas en los índices HNSW.")

    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:12]))
    print(f"\nReporte completo en {OUT}")


if __name__ == "__main__":
    main()
