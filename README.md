# U3T01 — From Documents to Vector Search & RAG Agent

**Equipo:** Eliana Lorely Osorio Martínez (2309169)

Sistema de ingesta de documentos → chunking → embeddings con 3 modelos → PostgreSQL + pgvector →
búsqueda semántica comparativa → agente RAG con tool calling y citas.

## Estructura

```
U3T01_RAG/
├── u2t02/                      # Modelo propio (fine-tuning + publicación en HF Hub)
│   ├── train_u2t02.py
│   ├── requirements_u2t02.txt
│   ├── data/train_triplets.jsonl   (48 tríadas es/en/cruzadas)
│   ├── data/eval_triplets.jsonl    (12 tríadas, temas no vistos)
│   └── README.md               # model card (la genera train_u2t02.py con las métricas reales)
├── db/init.sql                 # CREATE EXTENSION vector
├── backend/
│   ├── Dockerfile
│   ├── config.py               # lee .env
│   ├── database.py             # engine, sesiones, init_db() idempotente
│   ├── models.py               # documents + chunks (vector(D) por modelo, HNSW coseno)
│   ├── chunking.py             # extracción PDF/DOCX/TXT/MD + ventanas de 120 palabras (overlap 30)
│   ├── embedders.py            # 3 modelos + 5 configuraciones de consulta (2 de E5 incorrectas)
│   ├── worker.py               # Redis + RQ: queued → processing → completed | failed
│   ├── search.py               # búsqueda coseno (<=>) sólo sobre documentos activos
│   ├── agent.py                # agente RAG con tool calling y citas verificadas
│   └── main.py                 # API FastAPI
├── frontend/app.py             # Streamlit: documentos, búsqueda por modelo, agente
├── evaluation/
│   ├── queries_ground_truth.json   # 21 consultas + protocolo de juicios
│   ├── benchmark.py            # pool → apply → run (Recall@5, MRR@5, nDCG@5)
│   ├── db_explain.py           # vectores, tamaños, EXPLAIN ANALYZE, costos de ciclo de vida
│   └── agent_vs_search.py      # búsqueda directa vs. agente (7 consultas)
├── report/REPORTE_U3T01.md     # plantilla del reporte técnico (Partes 1-7)
├── corpus/                     # 7 reportes públicos (PDF no versionados; ligas en corpus/README.md)
├── docker-compose.yml
├── requirements.txt
├── .env.example
└── .gitignore
```

## 1. Entrenar y publicar U2T02

Funciona en CPU (≈2-5 min) o en Google Colab (GPU T4, < 1 min).

```bash
cd u2t02
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu   # en Colab, omitir
pip install -r requirements_u2t02.txt
export HF_TOKEN=hf_xxx                                   # token con permiso de escritura
export HF_REPO_ID=<tu-usuario-hf>/u2t02-sentence-embedder
python train_u2t02.py              # entrena, evalúa antes/después, genera README.md y publica
python train_u2t02.py --no-push    # sólo entrena y evalúa
```

En PowerShell: `$env:HF_TOKEN="hf_xxx"`. El token nunca se escribe en el código.

## 2. Levantar el stack

```bash
cp .env.example .env      # completa CUSTOM_MODEL_ID, POSTGRES_PASSWORD, OPENAI_API_KEY, LLM_MODEL
docker compose up -d --build
```

| Servicio | URL |
|---|---|
| API (FastAPI, docs) | http://localhost:8000/docs |
| Interfaz web | http://localhost:8501 |
| PostgreSQL | localhost:5432 |

Requisitos de disco: ≈6 GB (imágenes Docker ≈2.5 GB + caché de los 3 modelos ≈2 GB + base de datos).
El primer arranque descarga los modelos (varios minutos); sigue el progreso con `docker compose logs -f worker`.

## 3. Evaluación (con el corpus ya cargado y en `completed`)

```bash
docker compose exec api python -m evaluation.benchmark pool     # candidatos a juzgar
docker compose exec api python -m evaluation.judging export     # juez_1.csv y juez_2.csv (sin retrieved_by, orden aleatorio)
#   -> cada juez llena la columna "relevante" (1/0) de su CSV en evaluation/judging/
docker compose exec api python -m evaluation.judging merge      # acuerdos -> final; desacuerdos.csv
#   -> el equipo llena "final" en evaluation/judging/desacuerdos.csv
docker compose exec api python -m evaluation.judging resolve    # aplica las decisiones al pool
docker compose exec api python -m evaluation.benchmark apply    # acuerdo y kappa
docker compose exec api python -m evaluation.benchmark run      # tabla comparativa
docker compose exec api python -m evaluation.db_explain         # vectores, tamaños, EXPLAIN
docker compose exec api python -m evaluation.agent_vs_search    # requiere OPENAI_API_KEY
```

Los resultados quedan en `evaluation/results/` y se pegan en `report/REPORTE_U3T01.md`.

## Decisiones de diseño (resumen)

- **Esquema:** una fila por chunk con tres columnas `vector(D)` (384 / 384 / 768), cada una con índice
  HNSW `vector_cosine_ops`. Las dimensiones salen del `.env`; si no coinciden con la tabla existente,
  `init_db()` falla con un mensaje claro en lugar de corromper datos.
- **Ciclo de vida:** `queued → processing → completed | failed`. `is_active=false` excluye el documento de
  las búsquedas sin borrar vectores; reactivar no re-procesa. Borrar elimina chunks y vectores por
  `ON DELETE CASCADE`.
- **Modelo simétrico = modelo base de U2T02**, para que el benchmark aísle el efecto del fine-tuning.
- **E5:** `passage: ` en chunks y `query: ` en consultas (configuración correcta); la configuración
  incorrecta (consulta sin prefijo o con `passage: `) se evalúa en el benchmark.
