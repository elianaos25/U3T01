"""Interfaz web de U3T01 (Parte 3): documentos, búsqueda por modelo y agente RAG."""
from __future__ import annotations

import os
import time

import pandas as pd
import requests
import streamlit as st

API = os.getenv("BACKEND_URL", "http://localhost:8000").rstrip("/")
STATUS_ICON = {"queued": "🕓 queued", "processing": "⚙️ processing", "completed": "✅ completed", "failed": "❌ failed"}

st.set_page_config(page_title="U3T01 · Vector Search & RAG", page_icon="🔎", layout="wide")


def api(method: str, path: str, **kw):
    try:
        r = requests.request(method, f"{API}{path}", timeout=kw.pop("timeout", 30), **kw)
    except requests.RequestException as exc:
        st.error(f"No se pudo conectar con el backend ({API}): {exc}")
        return None
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        st.error(f"Error {r.status_code}: {detail}")
        return None
    return r.json()


@st.cache_data(ttl=60)
def get_models():
    return api("GET", "/models") or []


# ------------------------------------------------------------------ barra lateral
with st.sidebar:
    st.header("U3T01")
    st.caption("From Documents to Vector Search & RAG Agent")
    health = api("GET", "/health", timeout=5)
    st.write("Backend:", "🟢 en línea" if health else "🔴 sin conexión")
    stats = api("GET", "/stats", timeout=10) if health else None
    if stats:
        c1, c2 = st.columns(2)
        c1.metric("Documentos", stats["documents_total"])
        c2.metric("Activos", stats["documents_active"])
        c1.metric("Chunks", stats["chunks_total"])
        c2.metric("Vectores", stats["vectors_total"])
        st.caption(f"Chunks buscables (activos y completados): {stats['chunks_searchable']}")

tab_docs, tab_search, tab_agent = st.tabs(["📄 Documentos", "🔎 Búsqueda", "🤖 Agente RAG"])

# ------------------------------------------------------------------ documentos
with tab_docs:
    st.subheader("Subir documentos")
    files = st.file_uploader("PDF, DOCX, TXT o MD", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True)
    if st.button("Subir y procesar", type="primary", disabled=not files):
        payload = [("files", (f.name, f.getvalue(), f.type or "application/octet-stream")) for f in files]
        res = api("POST", "/documents", files=payload, timeout=120)
        if res:
            st.success(f"{len(res)} documento(s) en cola. El worker los procesará en segundo plano.")

    st.divider()
    head, btn, auto = st.columns([3, 1, 1])
    head.subheader("Documentos")
    if btn.button("🔄 Refrescar"):
        st.rerun()
    auto_refresh = auto.toggle("Auto (3 s)", value=True, help="Refresca mientras haya documentos en cola o procesando")

    docs = api("GET", "/documents") or []
    if not docs:
        st.info("Aún no hay documentos.")
    else:
        df = pd.DataFrame(docs)
        df["estado"] = df["status"].map(STATUS_ICON)
        df["activo"] = df["is_active"].map({True: "sí", False: "no"})
        df["tamaño KB"] = (df["file_size_bytes"].fillna(0) / 1024).round(1)
        df["proceso s"] = (df["processing_ms"].fillna(0) / 1000).round(1)
        st.dataframe(
            df[["id", "filename", "estado", "activo", "num_chunks", "tamaño KB", "proceso s", "updated_at", "error_message"]],
            hide_index=True, use_container_width=True,
        )

        st.markdown("**Acciones**")
        for d in docs:
            c = st.columns([4, 2, 1.4, 1.4, 1.2])
            c[0].write(f"**#{d['id']}** {d['filename']}")
            c[1].write(STATUS_ICON[d["status"]] + ("" if d["is_active"] else " · inactivo"))
            label = "Desactivar" if d["is_active"] else "Activar"
            if c[2].button(label, key=f"act{d['id']}"):
                if api("PATCH", f"/documents/{d['id']}/active", json={"is_active": not d["is_active"]}):
                    st.rerun()
            if d["status"] == "failed" and c[3].button("Reintentar", key=f"rep{d['id']}"):
                if api("POST", f"/documents/{d['id']}/reprocess"):
                    st.rerun()
            if c[4].button("🗑️", key=f"del{d['id']}", help="Eliminar documento, chunks y vectores"):
                st.session_state["confirm_delete"] = d["id"]

        target = st.session_state.get("confirm_delete")
        if target is not None:
            st.warning(f"¿Eliminar definitivamente el documento #{target} con todos sus chunks y vectores?")
            y, n = st.columns(2)
            if y.button("Sí, eliminar", type="primary"):
                res = api("DELETE", f"/documents/{target}")
                st.session_state.pop("confirm_delete")
                if res:
                    st.success(f"Eliminados: {res['deleted_chunks']} chunks y {res['deleted_vectors']} vectores")
                    time.sleep(1)
                st.rerun()
            if n.button("Cancelar"):
                st.session_state.pop("confirm_delete")
                st.rerun()

        with st.expander("Ver chunks de un documento"):
            sel = st.selectbox("Documento", [d["id"] for d in docs if d["status"] == "completed"],
                               format_func=lambda i: next(x["filename"] for x in docs if x["id"] == i))
            if sel is not None:
                chunks = api("GET", f"/documents/{sel}/chunks") or []
                st.dataframe(pd.DataFrame(chunks), hide_index=True, use_container_width=True)

        pending = any(d["status"] in ("queued", "processing") for d in docs)
        if auto_refresh and pending:
            time.sleep(3)
            st.rerun()

# ------------------------------------------------------------------ búsqueda
with tab_search:
    st.subheader("Búsqueda semántica")
    models = get_models()
    names = [m["name"] for m in models] or ["e5"]
    desc = {m["name"]: f"{m['name']} — {m['description']} ({m['dim']}d)" for m in models}
    with st.form("search"):
        q = st.text_input("Consulta", placeholder="¿Qué diferencia hay entre cobertura y uso de Internet?")
        c1, c2 = st.columns([3, 1])
        model = c1.selectbox("Modelo / configuración", names, index=names.index("e5") if "e5" in names else 0,
                             format_func=lambda n: desc.get(n, n))
        top_k = c2.slider("top_k", 1, 20, 5)
        compare = st.checkbox("Comparar las 5 configuraciones lado a lado")
        go = st.form_submit_button("Buscar", type="primary")

    if go and q.strip():
        targets = names if compare else [model]
        cols = st.columns(len(targets)) if compare else [st.container()]
        for col, m in zip(cols, targets):
            res = api("POST", "/search", json={"query": q, "model": m, "top_k": top_k}, timeout=120)
            if not res:
                continue
            with col:
                badge = "" if res["correct_config"] else " ⚠️ configuración incorrecta"
                st.markdown(f"**{m}**{badge}  \n<small>embed {res['timing_ms']['embed']} ms · "
                            f"db {res['timing_ms']['db']} ms</small>", unsafe_allow_html=True)
                if not res["results"]:
                    st.info("Sin resultados (¿no hay documentos activos y completados?)")
                for r in res["results"]:
                    with st.expander(f"#{r['rank']} · {r['score']:.4f} · {r['filename']} · chunk {r['chunk_index']}",
                                     expanded=not compare and r["rank"] <= 3):
                        st.write(r["chunk_text"])

# ------------------------------------------------------------------ agente
with tab_agent:
    st.subheader("Agente RAG con tool calling")
    st.caption("Busca en los documentos activos (máx. 4 llamadas a search_documents, temperature 0.1, top_k 5) "
               "y cita cada afirmación como [Documento: nombre, Chunk #i].")
    with st.form("agent"):
        question = st.text_area("Pregunta", height=90)
        smodel = st.selectbox("Embeddings que usa la herramienta", [n for n in names if not n.startswith("e5_wrong")],
                              index=0 if "e5" not in names else [n for n in names if not n.startswith("e5_wrong")].index("e5"))
        ask = st.form_submit_button("Preguntar", type="primary")

    if ask and question.strip():
        with st.spinner("El agente está buscando y redactando..."):
            res = api("POST", "/agent", json={"question": question, "search_model": smodel}, timeout=300)
        if res:
            st.markdown("#### Respuesta")
            st.markdown(res["answer"])
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Tool calls", res["n_tool_calls"])
            m2.metric("Citas", res["n_citations"])
            m3.metric("Citas no verificadas", res["n_unverified_citations"])
            m4.metric("Latencia", f"{res['latency_ms'] / 1000:.1f} s")
            st.caption(f"Proveedor: {res.get('inference_provider', '—')} · model tag: {res['llm_model']} · embeddings: {res['search_config']} · "
                       f"tokens: {res['usage']['prompt_tokens']} + {res['usage']['completion_tokens']}")

            st.markdown("#### Citas")
            if res["citations"]:
                for c in res["citations"]:
                    ok = "✅ verificada" if c["verified"] else "⚠️ no proviene de un chunk recuperado"
                    with st.expander(f"{c['filename']} · Chunk #{c['chunk_index']} — {ok}"):
                        st.write(c["chunk_text"] or "—")
            else:
                st.info("La respuesta no contiene citas.")

            st.markdown("#### Traza de tool calls")
            for step in res["tool_calls"]:
                with st.expander(f"Paso {step['step']}: {step['tool']}({step['arguments']})"):
                    if "error" in step:
                        st.error(step["error"])
                    if step.get("results"):
                        st.dataframe(pd.DataFrame(step["results"]), hide_index=True, use_container_width=True)
