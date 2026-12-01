---
language:
- es
- en
license: apache-2.0
library_name: sentence-transformers
pipeline_tag: sentence-similarity
base_model: sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
tags:
- sentence-transformers
- sentence-similarity
- feature-extraction
- retrieval
- rag
- digital-economy
- telecommunications
---

# u2t02-sentence-embedder

Sentence embedder ajustado (fine-tuning ligero) a partir de
[`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2) para el dominio
**economía digital, telecomunicaciones e inteligencia artificial** en **español e inglés**.
Es el modelo propio (U2T02) usado como uno de los tres embedders del sistema de búsqueda
vectorial y agente RAG del proyecto **U3T01: From Documents to Vector Search & RAG Agent**
(PostgreSQL + pgvector).

| Propiedad | Valor |
|---|---|
| Dimensión del embedding | **384** |
| Longitud máxima de secuencia | 256 tokens |
| Pooling | media de tokens (heredado del modelo base) |
| Normalización recomendada | L2 (usar similitud coseno / operador `<=>` de pgvector) |
| Prefijos | **No** usa prefijos: modelo simétrico (consulta y fragmento se codifican igual) |

## Uso

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("elianaStacks/u2t02-sentence-embedder")
emb = model.encode(
    ["¿Qué mide la cobertura 4G?", "Population covered by a 4G/LTE network"],
    normalize_embeddings=True,
)
print(emb.shape, float(emb[0] @ emb[1]))
```

## Datos de entrenamiento

- **48 tríadas** (ancla, positivo, negativo difícil) escritas para el dominio: conectividad (4G/5G,
  fibra, espectro), asequibilidad, comercio y servicios TIC, I+D y patentes, brecha digital,
  preparación para IA (marco 4C) y conceptos de recuperación de información (embeddings, pgvector,
  chunking, RAG, métricas).
- Mezcla de pares **es-es, en-en y cruzados es-en**. Los negativos son *difíciles*: mismo
  subtema, distinto significado (p. ej. cobertura vs. uso de Internet).
- Archivos: `data/train_triplets.jsonl`; evaluación en `data/eval_triplets.jsonl`
  (**12 tríadas con temas no vistos** en entrenamiento: IXP, neutralidad de red, satélites LEO,
  cables submarinos, datos abiertos, reranking, IVFFlat, etc.).

## Procedimiento

| Hiperparámetro | Valor |
|---|---|
| Pérdida | `MultipleNegativesRankingLoss` (negativos en batch + negativo difícil) |
| Épocas | 3 |
| Batch size | 16 (muestreador `NO_DUPLICATES`) |
| Learning rate | 3e-05 con warmup 10 % |
| Semilla | 42 |
| Hardware | CPU |
| Tiempo de entrenamiento | 99.6 s |
| Fecha | 2026-12-01 |

## Evaluación (similitud coseno antes / después)

Conjunto de evaluación: 12 tríadas de temas no vistos. En `Acc@1` y `MRR` cada consulta
compite contra los 24 textos (positivos y negativos) del conjunto.

| Métrica | Modelo base | U2T02 (ajustado) | Cambio |
|---|---|---|---|
| Coseno medio ancla-positivo | 0.6014 | 0.6139 | +0.0125 |
| Coseno medio ancla-negativo difícil | 0.3067 | 0.2900 | -0.0167 |
| Margen (pos - neg) | 0.2948 | 0.3239 | +0.0291 |
| Exactitud de tríadas | 0.9167 | 0.9167 | +0.0000 |
| Acc@1 (recuperación) | 0.9167 | 0.8333 | -0.0834 |
| MRR (recuperación) | 0.9583 | 0.9167 | -0.0416 |

Verificación de pares (coseno, modelo ajustado):

| Texto A | Texto B | Coseno |
|---|---|---|
| ¿Qué mide la cobertura 4G? | Population covered by at least a 4G/LTE mobile network | 0.5160 |
| búsqueda semántica con embeddings | semantic search retrieves passages by meaning | 0.7152 |
| gasto en investigación y desarrollo | receta de pastel de chocolate con nueces | -0.0354 |

## Limitaciones

- Dataset pequeño (48 tríadas): el ajuste especializa el espacio vectorial en el vocabulario del
  dominio, pero no sustituye un entrenamiento con miles de pares; puede perder algo de
  rendimiento general fuera del dominio.
- Evaluación con 12 tríadas: útil para verificar la dirección del cambio, no para afirmar
  diferencias pequeñas con significancia estadística. La evaluación de recuperación definitiva se
  hace en U3T01 (Recall@5, MRR@5, nDCG@5 sobre el corpus real).
- Fragmentos más largos que 256 tokens se truncan: el chunking de U3T01 se diseñó para
  quedar por debajo de ese límite.
