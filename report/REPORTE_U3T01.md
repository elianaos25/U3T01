# U3T01 — From Documents to Vector Search & RAG Agent

**Equipo:**

| Integrante | Matrícula | Rol principal |
|---|---|---|
| Eliana Lorely Osorio Martínez | 2309169 | Desarrollo completo (pipeline, base vectorial, interfaz, agente), juicios de relevancia y reporte |

**Repositorio:** _(pegar aquí la URL del repositorio)_
**Modelo U2T02 en Hugging Face:** https://huggingface.co/elianaStacks/u2t02-sentence-embedder
**Fecha:** 1 de diciembre de 2026

> Todas las cifras de este reporte provienen de ejecuciones reales de los scripts de `evaluation/`
> (salidas completas en `evaluation/results/`).

---

## Resumen ejecutivo

Se construyó un sistema RAG completo: ingesta asíncrona (FastAPI + Redis/RQ) de 7 reportes públicos de economía
digital y telecomunicaciones (1,315 chunks), almacenados en PostgreSQL + pgvector con tres embeddings por chunk
(3,945 vectores), una interfaz Streamlit y un agente con tool calling (`gpt-4o-mini`) que cita cada afirmación.
Sobre 18 consultas evaluables, la configuración con mejor nDCG@5 fue, contra lo esperado, **E5 sin prefijo de
consulta (0.700)**, seguida de U2T02 (0.661), E5 bien configurado (0.652) y el simétrico (0.644). Las diferencias
son pequeñas frente al ruido de 18 consultas, y la ventaja de la configuración "incorrecta" se concentra en
consultas cortas y de palabras clave. El fine-tuning de U2T02 mejoró ligeramente al modelo base en español
(+0.075 nDCG@5) y empeoró en inglés (−0.056). La principal limitación es el tamaño del benchmark y el acuerdo bajo
entre jueces (kappa = 0.18).

---

## Parte 1 — Corpus y estrategia de chunking

### 1.1 Corpus

Siete reportes públicos de organismos oficiales (4 en inglés, 3 en español). Las ligas de descarga están en
`corpus/README.md`.

| # | Archivo | Idioma | Organismo / tipo | Palabras | Chunks |
|---|---|---|---|---|---|
| 1 | `01_ITU_Facts_and_Figures_2024_en.pdf` | en | ITU, informe estadístico | 10,481 | 117 |
| 2 | `02_GSMA_Mobile_Internet_Connectivity_2025_Overview_en.pdf` | en | GSMA, informe de industria | 10,642 | 118 |
| 3 | `03_GSMA_Mobile_Money_2024_Executive_Summary_en.pdf` | en | GSMA, resumen ejecutivo | 3,255 | 36 |
| 4 | `04_ITU_Informe_Conectividad_Global_2022_Resumen_es.pdf` | es | ITU, resumen del informe | 6,072 | 68 |
| 5 | `05_ITU_Global_Connectivity_Report_2022_en.pdf` | en | ITU, informe completo | 74,669 | 830 |
| 6 | `06_INEGI_ENDUTIH_2024_es.pdf` | es | INEGI, encuesta nacional | 4,977 | 55 |
| 7 | `07_CEPAL_Avances_en_el_desarrollo_de_las_TIC_es.pdf` | es | CEPAL, capítulo de libro | 8,172 | 91 |
| | **Total** | | | **118,268** | **1,315** |

Los documentos 4 y 5 son el mismo informe en dos idiomas, lo que permite probar recuperación cross-lingual.

### 1.2 Estrategia declarada: ventanas deslizantes de palabras con superposición

| Parámetro | Valor |
|---|---|
| Unidad | palabras (separadas por espacios, tras normalizar el texto extraído) |
| Tamaño de ventana | 120 palabras (`CHUNK_SIZE_WORDS`) |
| Superposición | 30 palabras, 25 % (`CHUNK_OVERLAP_WORDS`) |
| Paso | 90 palabras |
| Metadatos guardados | `chunk_index`, `chunk_text`, `word_start`, `word_end`, `n_words` |

**Justificación.**
1. *Ajuste al modelo más restrictivo.* Los modelos MiniLM se usan con `max_seq_length = 256`; 120 palabras ≈ 150-190
   tokens, así que ningún chunk se trunca y los tres modelos indexan exactamente el mismo texto. Sin esto, la
   comparación entre modelos estaría sesgada por truncamiento.
2. *Superposición del 25 %.* Una idea que cruza la frontera entre dos ventanas aparece completa en al menos una.
3. *Determinismo.* El mismo archivo produce siempre los mismos `chunk_index`, condición para que los juicios de
   relevancia de la Parte 5 sean reutilizables.

**Costo.** La superposición aumenta ≈33 % el número de chunks y vectores, y las ventanas cortan oraciones, tablas y
pies de figura. En este corpus, el corte de tablas y leyendas de gráficas produce chunks dominados por números y
etiquetas, y aparece en los casos de fallo (Parte 6.6) y en un error del agente (Parte 7.2).

**Alternativas descartadas.** El chunking por párrafos o encabezados da tamaños muy irregulares en PDFs (los
párrafos extraídos de tablas y columnas son poco fiables), y el chunking semántico es más costoso y no
determinista.

---

## Parte 2 — Esquema, ciclo de vida y pipeline asíncrono

### 2.1 Esquema

```
documents(id PK, filename, storage_path, content_type, file_size_bytes,
          status CHECK IN (queued, processing, completed, failed),
          is_active BOOLEAN DEFAULT TRUE, error_message, num_chunks, processing_ms,
          created_at, updated_at)

chunks(id PK, document_id FK → documents.id ON DELETE CASCADE, chunk_index, chunk_text,
       word_start, word_end, n_words,
       emb_custom    vector(384)  -- U2T02
       emb_symmetric vector(384)  -- simétrico preentrenado
       emb_e5        vector(768)  -- E5 ("passage: ")
       UNIQUE(document_id, chunk_index))

Índices: HNSW (m=16, ef_construction=64) con vector_cosine_ops en cada columna vectorial;
         B-tree en chunks.document_id y en documents(is_active, status).
```

**Decisión: una tabla con tres columnas `vector(D)` en lugar de una tabla por modelo.** Ventajas: el texto del
chunk se guarda una sola vez, un solo JOIN con `documents` sirve para las tres búsquedas, y borrar un documento
elimina en cascada los tres embeddings. Desventajas: cada fila es más ancha y los tres modelos deben procesarse
juntos (agregar un cuarto modelo exige una migración).

**Tipo de columna.** Se usa `vector(D)` de pgvector (float32, 4 bytes por dimensión + 8 de cabecera), con la
dimensión fijada por modelo para que la base rechace vectores de tamaño incorrecto. Medido: **1,540 bytes** por
vector de 384 dimensiones y **3,076 bytes** por vector de 768 (teórico: 1,544 y 3,080). `halfvec` (float16) reduciría
el almacenamiento a la mitad, pero con 1,315 chunks (≈ 9.3 MB de vectores en total) no compensa la pérdida de
precisión. Las tres dimensiones están por debajo del límite de 2,000 dimensiones de HNSW para `vector`.

### 2.2 Ciclo de vida

```
upload → queued ──(worker toma el job de Redis)──> processing
       → extraer texto → chunking → embeddings 3 modelos (batch) → INSERT chunks
       → completed            (cualquier excepción → failed + error_message)

activo ⇄ inactivo : UPDATE documents.is_active (no toca chunks ni vectores; no re-procesa)
eliminar          : DELETE documents → CASCADE chunks (vectores e índices) + borrar archivo
```

Toda búsqueda (interfaz, API, agente y benchmark) filtra `is_active = TRUE AND status = 'completed'`.

### 2.3 Evidencia de funcionamiento

**(a) Ingesta asíncrona en curso.** Al subir los 7 documentos, la tabla (con refresco automático cada 3 s) muestra
dos en `completed`, uno en `processing` (el worker lo está procesando) y cuatro en `queued` (esperando en Redis).
El worker procesa un job a la vez, en orden de llegada.

![Documentos en queued, processing y completed](capturas/a_queued_processing.png)

**(b) Ingesta terminada.** Los 7 documentos en `completed`, cada uno con sus botones **Desactivar** y eliminar (🗑️).

![Documentos en completed con sus acciones](capturas/b_completed.png)

**(c) y (d) Desactivar y reactivar.** Verificado con la misma API que usa la interfaz
(`PATCH /documents/{id}/active` y `POST /search` con `e5`, top-5), con la consulta "¿Cuántos hogares en México
tenían acceso a internet en 2024?" sobre el documento #9 `06_INEGI_ENDUTIH_2024_es.pdf`:

| Estado del documento #9 | Top-5 recuperado (documento#chunk) | `processing_ms` |
|---|---|---|
| Activo | 06#47, 06#28, 06#27, 06#30, 06#29 | 47,716 |
| Desactivado | 04#58, 07#30, 07#38, 04#19, 04#17 (**ningún chunk del documento 06**) | 47,716 |
| Reactivado | 06#47, 06#28, 06#27, 06#30, 06#29 (**idéntico al original**) | 47,716 (**sin re-procesar**) |

Al desactivarlo, el documento deja de aparecer en la búsqueda. Al reactivarlo vuelve con los mismos chunks y el
mismo `processing_ms`, porque sólo cambia `is_active` y los vectores nunca se borraron.

**(e) Eliminar.** Se subió un documento de prueba (`prueba_eliminacion.txt`, #11), que pasó a `completed` con 6
chunks. Al eliminarlo, la API respondió `{"deleted_document_id": 11, "deleted_chunks": 6, "deleted_vectors": 18}`:
6 chunks × 3 modelos = 18 vectores borrados en cascada. El corpus volvió a tener 7 documentos.

---

## Parte 3 — Interfaz web

Interfaz en **Streamlit** (`frontend/app.py`, http://localhost:8501) que sólo habla con la API FastAPI
(`BACKEND_URL`); no accede directamente a la base de datos.

| Requisito | Implementación |
|---|---|
| 1. Subir documentos al pipeline | `file_uploader` (PDF, DOCX, TXT, MD, varios a la vez) → `POST /documents` → crea el job en Redis y responde 202 |
| 2. Ver cada documento y su estado | tabla con `status`, número de chunks, tiempo de procesamiento y botón **Refrescar** (`GET /documents`) |
| 3. Desactivar y reactivar | botón por documento → `PATCH /documents/{id}/active`; sólo cambia `is_active` |
| 4. Eliminar | botón con confirmación → `DELETE /documents/{id}` (CASCADE de chunks y vectores) |
| 5. Buscar | consulta + selector de modelo (`custom`, `symmetric`, `e5` y las dos configuraciones incorrectas de E5) + `top_k`; cada resultado muestra documento, chunk, score coseno y texto (`POST /search`) |
| Extra: agente | pestaña con la pregunta, la respuesta, las citas verificadas y la traza de cada tool call (`POST /agent`) |
| Extra: reintento | los documentos `failed` tienen botón **Reintentar** (`POST /documents/{id}/reprocess`) |

Las configuraciones incorrectas de E5 aparecen en el selector para poder inspeccionarlas, aunque la consigna sólo
exige que estén en el benchmark.

---

## Parte 4 — Modelos y configuraciones

| Configuración | Modelo | Dim | Prefijo chunk | Prefijo consulta | ¿Correcta? |
|---|---|---|---|---|---|
| `custom` | U2T02 (`elianaStacks/u2t02-sentence-embedder`, fine-tuning de paraphrase-multilingual-MiniLM-L12-v2) | 384 | — | — | Sí |
| `symmetric` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 384 | — | — | Sí |
| `e5` | `intfloat/multilingual-e5-base` | 768 | `passage: ` | `query: ` | Sí |
| `e5_wrong_noprefix` | `intfloat/multilingual-e5-base` | 768 | `passage: ` | (ninguno) | **No** |
| `e5_wrong_inverted` | `intfloat/multilingual-e5-base` | 768 | `passage: ` | `passage: ` | **No** |

**Por qué el simétrico es el modelo base de U2T02:** así la diferencia `custom − symmetric` aísla el efecto del
fine-tuning. Es multilingüe, lo que corresponde a un corpus en español e inglés.

**Decisión de E5: documentos como `passage:` y consultas como `query:`.** La model card de E5 indica que en
recuperación asimétrica (pregunta corta → pasaje largo) las consultas llevan `query: ` y los textos que se
recuperan llevan `passage: `. E5 se entrenó de forma contrastiva con pares marcados así, y el prefijo le indica en
qué "lado" del espacio colocar el texto. Nuestros chunks son los pasajes que responden y lo que el usuario escribe
son preguntas, por lo que ésa es la asignación correcta. Las dos configuraciones incorrectas conservan los chunks
con `passage: ` (no se re-indexa) y sólo cambian el prefijo de la consulta.

### 4.1 Modelo U2T02

Evaluación en 12 tríadas no vistas (`u2t02/metrics.json`):

| Métrica | Base | U2T02 | Cambio |
|---|---|---|---|
| Coseno medio ancla–positivo | 0.6014 | 0.6139 | +0.0125 |
| Coseno medio ancla–negativo | 0.3067 | 0.2900 | −0.0167 |
| Margen (pos − neg) | 0.2948 | 0.3239 | +0.0291 |
| Exactitud de tríada | 0.9167 | 0.9167 | 0.0000 |
| Acc@1 (contra 24 candidatos) | 0.9167 | 0.8333 | −0.0833 |
| MRR | 0.9583 | 0.9167 | −0.0417 |

Hiperparámetros: 48 tríadas (español, inglés y cruzadas, con negativos difíciles), `MultipleNegativesRankingLoss`,
3 épocas, batch 16, lr 3e-5, semilla 42. Hardware: CPU. Tiempo de entrenamiento: 99.6 s.

El fine-tuning separó mejor positivos de negativos (margen +0.029), pero empeoró el ranking: con 12 tríadas de
evaluación, el cambio de Acc@1 equivale a **una** ancla que pasó del primer al segundo lugar.

---

## Parte 5 — Protocolo de evaluación

- **Consultas:** 21 en `evaluation/queries_ground_truth.json` (11 en español, 10 en inglés). Tipos: conceptual (9),
  factual (4), cross-lingual (3), keyword (3), paráfrasis (1) y fuera del corpus (1, q21). Se escribieron como las
  escribiría un analista de economía digital. Ocho consultas originales (q04, q06, q07, q10, q15, q18, q19, q20) se
  reescribieron **antes** de generar el pool, porque el corpus final no contenía su respuesta; se conservó el idioma
  y el tipo de cada una.
- **Unidad de relevancia:** chunk (`filename` + `chunk_index`), juicio binario.
- **Criterio escrito:** un chunk es relevante si contiene información que responde la consulta, total o
  parcialmente, de forma directa (el dato, la explicación o la definición que se pide). No lo es si sólo menciona el
  tema o palabras de la consulta. El idioma no importa. Un dato de otro país u otro año no es relevante.
- **Pooling:** unión de los top-5 de las 5 configuraciones → **261 chunks** (12.4 por consulta).
- **Jueces** (equipo de una persona):
  - **Juez 1:** Eliana Osorio, los 261 chunks, en una página de juicio que no muestra qué configuración recuperó
    cada chunk y presenta los chunks de cada consulta en orden aleatorio.
  - **Juez 2:** `gpt-4o-mini` (temperature = 0, salida JSON con juicio y razón), los mismos 261 chunks, con el mismo
    criterio escrito y también sin ver qué configuración los recuperó (`evaluation/judging.py llm`).
- **Resolución de desacuerdos:** la juez humana revisó los 114 desacuerdos viendo ambos juicios y la razón del LLM,
  y decidió el valor final (`evaluation/judging.py resolve`).
- **Métricas:** **nDCG@5** como métrica principal, con Recall@5 y MRR@5 (promedio macro sobre las consultas con al
  menos un relevante). nDCG@5 premia poner los relevantes arriba y admite varios relevantes por consulta (la
  mediana es 6.5). Recall@5 importa porque el agente recibe exactamente esos 5 chunks como contexto, y MRR@5 mide
  cuánto baja un usuario humano hasta el primer resultado útil.

| Chunks juzgados | Promedio por consulta | Acuerdo inicial | Kappa de Cohen | Desacuerdos resueltos |
|---|---|---|---|---|
| 261 | 12.4 | 56.3 % (147/261) | 0.18 | 114 (96 a favor del juicio del LLM, 18 a favor del juicio humano inicial) |

El kappa de 0.18 es un acuerdo leve. La juez humana marcó 187 chunks como relevantes y el LLM 109: el desacuerdo
fue casi siempre sobre la "relevancia parcial" (en 96 de los 114 casos la humana había marcado 1 y el LLM 0). Al
revisar, la humana adoptó la lectura más estricta en esos 96 casos. Resultado final: **115 chunks relevantes**.
Tres consultas quedaron sin ningún relevante y se excluyen de las métricas: q13 (5G vs. 4G en latencia y
capacidad), q16 (licitación de espectro) y q21 (fuera del corpus, por diseño).

**Limitación del pooling:** sólo se juzgó lo que alguna configuración puso en su top-5. Un chunk que responde pero
que ninguna configuración recuperó cuenta como "no relevante", así que Recall@5 está medido contra el pool y no
contra todo el corpus. La Parte 6.6 documenta un caso concreto (q05).

---

## Parte 6 — Resultados y análisis

### 6.1 Tabla comparativa

18 consultas evaluadas (`evaluation/results/benchmark_summary.md`):

| Configuración | Recall@5 | MRR@5 | nDCG@5 | Consultas con ≥1 acierto | Latencia media (ms) |
|---|---|---|---|---|---|
| custom (U2T02) | 0.471 | 0.796 | 0.661 | 16/18 | 191 |
| symmetric | 0.448 | 0.796 | 0.644 | 16/18 | 81 |
| e5 (correcto) | 0.486 | 0.782 | 0.652 | 17/18 | 212 |
| e5_wrong_noprefix | **0.561** | **0.801** | **0.700** | **18/18** | 65 |
| e5_wrong_inverted | 0.517 | 0.741 | 0.660 | 17/18 | 68 |

La latencia es de la petición completa a la API (codificar la consulta + búsqueda). Las configuraciones se
ejecutaron en el orden de la tabla, y las primeras pagan el calentamiento de los modelos, así que la latencia no
debe leerse como una diferencia entre modelos.

**Ganador global:** E5 sin prefijo de consulta, que gana en las tres métricas. Sin embargo, la distancia entre la
primera y la última configuración es de 0.056 nDCG@5 con 18 consultas, y la mitad de la ventaja de
`e5_wrong_noprefix` sobre `e5` viene de una sola consulta (q05: +0.431). Sin q05, la ventaja baja de +0.047 a
+0.024. No es un resultado concluyente.

### 6.2 Ganadores por tipo de consulta, por idioma y por longitud

| Tipo | n | custom | symmetric | e5 | e5_wrong_noprefix | e5_wrong_inverted | Ganador |
|---|---|---|---|---|---|---|---|
| conceptual | 8 | 0.768 | 0.756 | 0.780 | 0.789 | 0.735 | e5_wrong_noprefix |
| cross-lingual | 3 | 0.510 | 0.518 | 0.512 | 0.636 | 0.693 | e5_wrong_inverted |
| factual | 4 | 0.761 | 0.761 | 0.639 | 0.626 | 0.706 | custom, symmetric |
| keyword | 2 | 0.340 | 0.366 | 0.208 | 0.434 | 0.215 | e5_wrong_noprefix |
| paraphrase | 1 | 0.509 | 0.214 | 1.000 | 1.000 | 0.655 | e5, e5_wrong_noprefix |

| Idioma | n | custom | symmetric | e5 | e5_wrong_noprefix | e5_wrong_inverted | Ganador |
|---|---|---|---|---|---|---|---|
| en | 8 | 0.717 | **0.773** | 0.635 | 0.663 | 0.624 | symmetric |
| es | 10 | 0.616 | 0.541 | 0.667 | **0.729** | 0.688 | e5_wrong_noprefix |

| Longitud (corte en la mediana) | n | custom | symmetric | e5 | e5_wrong_noprefix | e5_wrong_inverted |
|---|---|---|---|---|---|---|
| Cortas (≤ 9 palabras) | 8 | 0.505 | 0.548 | 0.474 | **0.569** | 0.492 |
| Largas (> 9 palabras) | 10 | 0.786 | 0.721 | 0.795 | **0.804** | 0.794 |

**Análisis.**
- **Las consultas largas son mucho más fáciles para todos** (≈0.72-0.80 frente a ≈0.47-0.57). En las largas, las
  cuatro configuraciones con E5 o U2T02 quedan a menos de 0.02 entre sí; las diferencias reales están en las cortas.
- **Inglés: gana el simétrico (0.773) y E5 queda último entre los correctos (0.635).** Lo explican las consultas
  factuales en inglés: en q02 ("What share of the population uses the Internet in Mexico?") los modelos MiniLM
  ponen en el lugar 1 el chunk del INEGI en español, mientras que E5 pone primero un chunk en inglés sobre uso de
  Internet por edad en Noruega y deja los chunks del INEGI en los lugares 23 y 37. E5 dio más peso a coincidir en
  tema e idioma que a la entidad "Mexico/México".
- **Español: gana E5 (0.667 correcto, 0.729 sin prefijo) y el simétrico queda último (0.541).** E5 (768
  dimensiones, entrenado con mucho más texto multilingüe de recuperación) distingue mejor las preguntas
  conceptuales y de paráfrasis en español (q20: E5 = 1.000, simétrico = 0.214).
- **Factual:** ganan los MiniLM (0.761), por el efecto descrito en q02. **Keyword:** todos son débiles (≤ 0.434);
  los modelos densos no son buenos para consultas tipo "FTTH fibre deployment" o "canasta de datos móviles 2 % del
  INB per cápita", donde importan siglas y cifras exactas.

### 6.3 Costo de la configuración incorrecta de E5

| Configuración | ΔRecall@5 | ΔMRR@5 | ΔnDCG@5 | ΔnDCG@5 relativo | Consultas que empeoran | Consultas que mejoran |
|---|---|---|---|---|---|---|
| e5_wrong_noprefix | +0.075 | +0.019 | +0.047 | +7.2 % | 2 | 8 |
| e5_wrong_inverted | +0.031 | −0.042 | +0.007 | +1.1 % | 6 | 9 |

**En promedio, configurar mal E5 no costó nada en este benchmark; omitir el prefijo incluso mejoró.** Esto
contradice la model card y tiene tres explicaciones compatibles:
1. **Las consultas son largas y redactadas como texto** (mediana de 9 palabras, preguntas completas). Sin prefijo,
   la consulta se parece más a un pasaje y el modelo la trata casi simétricamente. El prefijo `query:` está pensado
   para consultas cortas tipo buscador.
2. **El sesgo del pooling favorece a las configuraciones parecidas entre sí:** las tres configuraciones de E5
   comparten los vectores de los chunks y recuperan conjuntos muy parecidos, así que lo que encuentra una está
   juzgado para las otras.
3. **El tamaño de la muestra:** 18 consultas, y una sola (q05) aporta la mitad de la diferencia.

**El costo no es igual en todas las consultas.** Invertir los prefijos es la configuración más inestable:
- Hunde consultas concretas: **q11** "FTTH fibre deployment" pasa de 0.416 a **0.000**, **q20** (paráfrasis) de
  1.000 a 0.655, **q12** de 0.384 a 0.147 y **q08** de 0.869 a 0.661.
- Pero mejora otras: q03 +0.277, q05 +0.431, q14 +0.200.

Omitir el prefijo sólo empeora q08 (−0.214) y q02 (−0.051).

La lección práctica es que **el error es silencioso**: las tres configuraciones devuelven scores de 0.82-0.84 y
resultados plausibles. Sin un benchmark propio no se puede saber cuál conviene; con éste, la diferencia promedio
no justifica apartarse de la configuración documentada, pero sí muestra que el prefijo invertido es arriesgado.

### 6.4 U2T02 frente a su modelo base

ΔnDCG@5 (custom − symmetric) por consulta: mejora en 5, empeora en 5 e iguala en 8. Global: +0.017.

| Mejora | Δ | Empeora | Δ |
|---|---|---|---|
| q20 paráfrasis, es | +0.295 | q09 cross-lingual, en | −0.155 |
| q06 conceptual, es | +0.199 | q04 conceptual, en | −0.131 |
| q01 conceptual, es | +0.131 | q17 conceptual, en (dinero móvil) | −0.106 |
| q03 cross-lingual, es | +0.131 | q11 keyword, en | −0.053 |
| q02 factual, en | +0.027 | q19 factual, en | −0.027 |

**Análisis.** U2T02 gana en **español** (0.616 frente a 0.541) y pierde en **inglés** (0.717 frente a 0.773). Las 48
tríadas de entrenamiento eran sobre economía digital y telecomunicaciones (el mismo dominio), pero:
1. **Eran pocas y escritas a mano**, con anclas cortas y muchas en español. El modelo aprendió a acercar las
   preguntas en español a sus respuestas, a costa de desplazar consultas en inglés que el modelo base ya resolvía
   bien.
2. **No cubrían subtemas del corpus final** como dinero móvil (q17), financiamiento rural (q09) o fibra óptica
   (q11), justo donde pierde.
3. **Con tan pocos datos el ajuste es ruidoso:** en la evaluación de tríadas, Acc@1 y MRR ya empeoraban, señal de
   que 3 épocas sobre 48 ejemplos movieron el espacio de forma poco controlada.

En cualquier caso, la mejora global (+0.017) está dentro del ruido; el fine-tuning no cambió el modelo de manera
sustancial en la recuperación real.

**Qué cambiaría al reentrenarlo:**
1. Generar pares consulta → chunk a partir del **corpus real** (por ejemplo, preguntas generadas por un LLM para
   cada chunk y revisadas a mano) en lugar de tríadas escritas sin ver los documentos.
2. Minar **negativos difíciles con el propio índice**: chunks con score alto que los jueces marcaron como no
   relevantes (por ejemplo, los chunks de leyendas de gráficas de q05).
3. Equilibrar **inglés, español y pares cruzados**, ya que perdió justamente en inglés y en q09 (cross-lingual).
4. Reservar parte del ground truth como validación y usar early stopping, para no sobreajustar con pocos ejemplos.

### 6.5 Base de datos: vectores, tamaño, EXPLAIN y costos del ciclo de vida

`evaluation/results/db_explain.md` (PostgreSQL 16.10, pgvector 0.8.0):

| Concepto | Valor |
|---|---|
| Documentos / chunks / vectores totales | 7 / 1,315 / **3,945** (3 por chunk) |
| Bytes por vector 384d / 768d (teórico vs. medido) | 1,544 / 3,080 teórico; **1,540 / 3,076** medido |
| Tamaño tabla `chunks` | heap 1,176 kB + TOAST 10 MB + índices 10 MB = **22 MB** |
| Tamaño de cada índice HNSW | custom 2,648 kB · symmetric 2,648 kB · e5 5,288 kB |
| Búsqueda top-5 sin filtro (planificador) | Seq Scan + top-N heapsort: 3.9 ms (e5); 19.6 ms (custom, primera consulta con caché fría) |
| Búsqueda top-5 sin filtro (HNSW forzado) | Index Scan HNSW: 74.6 ms (e5), 97.2 ms (custom) |
| Búsqueda top-5 con filtro `is_active` (planificador) | Nested Loop + sort: 3.7 ms (custom), 4.3 ms (e5) |
| Búsqueda top-5 con filtro (HNSW forzado) | el mismo plan sin HNSW: 3.9 ms (custom), 4.1 ms (e5) |
| Desactivar / reactivar | 7.2 ms / 0.06 ms (UPDATE de una fila de `documents`) |
| Eliminar (con CASCADE) | 134.7 ms para el documento más grande (830 chunks, 2,490 vectores) |
| Costo de ingesta (CPU) | 138.9 s por documento en promedio (42.7 s a 577.8 s); **739 ms por chunk** con los 3 modelos |

**Análisis de EXPLAIN.**
- **Una consulta exacta cuesta ≈ 4 ms:** con 1,315 filas el planificador elige un **Seq Scan** que calcula la
  distancia coseno contra todos los chunks, más un top-N heapsort (memoria: 25 kB). Es búsqueda exacta y es la
  decisión correcta: leer ≈ 4,100 buffers en memoria es más barato que recorrer el grafo HNSW.
- **Forzar el índice HNSW** (`enable_seqscan = off`) lee menos buffers (821-880 frente a ≈ 4,100), pero tarda
  **74-97 ms**: con tan pocos vectores, el costo del recorrido del grafo no se amortiza. HNSW empezaría a convenir
  con decenas o cientos de miles de vectores, y entonces la búsqueda sería aproximada.
- **Con el filtro `is_active = TRUE`** el plan cambia: usa el índice B-tree `ix_documents_active_status` para
  encontrar los 7 documentos activos, luego `ix_chunks_document_id` para sus chunks (Nested Loop), y ordena por
  distancia. **No usa HNSW ni aunque se fuerce**, porque el orden por distancia se aplica después del JOIN. A esta
  escala es igual de rápido (≈ 4 ms). A gran escala habría que llevar el filtro al índice (columna `is_active`
  desnormalizada en `chunks` con índice parcial, o las búsquedas iterativas de pgvector 0.8), porque un filtro
  aplicado después del top-k de HNSW puede devolver menos de k resultados.
- **TOAST:** los 10 MB de TOAST son principalmente los vectores de 768 dimensiones (3 kB), que superan el umbral de
  ≈ 2 kB por fila y se guardan fuera de línea.

**Análisis del ciclo de vida.** Desactivar o reactivar es un `UPDATE` de una fila (milisegundos) y no toca chunks
ni vectores; re-procesar el mismo documento costaría lo que su ingesta (hasta 578 s para el documento más grande en
CPU). Eliminar escala con el número de chunks: el trigger de la llave foránea borra en cascada 830 filas y sus
entradas en los tres índices HNSW (134 ms). La ingesta es la operación dominante: ≈ 0.74 s por chunk, sobre todo
por calcular tres embeddings en CPU.

### 6.6 Casos de fallo

**Fallo 1 — el chunk correcto existe pero ninguna configuración lo devuelve.**
Consulta q05 (keyword, es): "canasta de datos móviles 2% del INB per cápita" · nDCG@5: custom = symmetric = e5 =
**0.000**; e5_wrong_noprefix = e5_wrong_inverted = 0.431.

| Rank (e5) | Chunk recuperado | ¿Relevante? |
|---|---|---|
| 1 | `05_ITU_Global_Connectivity_Report_2022_en.pdf#238`: leyenda de un mapa "Entry-level data-only mobile-broadband basket prices (% of GNI p.c.), 2021 … 0-2, 2-5, 5-10, >10" | No |
| 2-5 | chunks del INEGI y de CEPAL con cifras de acceso | No |

El único chunk juzgado como relevante (`01_ITU_Facts_and_Figures_2024_en.pdf#11`) aparece en el lugar 7 con e5 y en el
4 con las configuraciones incorrectas. Pero el corpus tiene **tres chunks que explican la meta del 2 % del INB per
cápita** (`02_GSMA…#95`, `05_ITU…#235` y `05_ITU…#241`), y **ninguno aparece en el top-50 de ninguna configuración**
con la consulta en español. Como ninguna configuración los puso en su top-5, ni siquiera entraron al pool de
juicios.

**Causa probable:** cruce de idioma combinado con siglas y cifras. La consulta usa "INB" y "canasta" (términos en
español) y los chunks dicen "GNI" y "basket" en inglés. Los modelos densos no relacionan la sigla INB con GNI, y la
consulta queda más cerca de chunks con números y porcentajes (leyendas, tablas) que de los párrafos explicativos.
Prueba: con la misma consulta **en inglés** ("entry-level mobile data basket 2% of GNI per capita"), `05_ITU…#241`
sube al **lugar 5** con U2T02 y al 7 con E5.

**Cómo se corregiría:**
- búsqueda híbrida (BM25 + vectores), para que "2%" y "GNI/INB" pesen como términos exactos;
- un glosario de siglas para expandir la consulta (INB ↔ GNI);
- no indexar leyendas de figuras como chunks normales.

El agente puede compensarlo, porque su system prompt le permite reformular la consulta en el otro idioma.

**Fallo 2 — el chunk correcto existe, los modelos MiniLM no lo devuelven y E5 lo pone abajo.**
Consulta q14 (cross-lingual, es): "¿Qué riesgos de ciberseguridad enfrentan los operadores de telecomunicaciones?"
· nDCG@5: custom = symmetric = **0.000**; e5 = 0.431.

| Rank (custom) | Chunk recuperado | ¿Relevante? |
|---|---|---|
| 1 | `02_GSMA…#76`: "High levels of reported safety and security concerns tend to correlate with high levels of mobile internet adoption…" | No: habla de preocupaciones de seguridad de los **usuarios**, no de riesgos para los operadores |
| 2-5 | chunks de GSMA e ITU sobre barreras de uso | No |

El único relevante, `04_ITU_Informe_Conectividad_Global_2022_Resumen_es.pdf#56` (sobre cómo la pandemia expuso a los
operadores a nuevos riesgos), no aparece en el top-50 de U2T02 ni del simétrico. E5 lo pone en el lugar 4, y las
dos configuraciones incorrectas en el 2.

**Causa probable:**
- La palabra "seguridad" domina la representación de la consulta en los modelos de 384 dimensiones, y éstos
  recuperan cualquier chunk sobre seguridad sin distinguir **quién** enfrenta el riesgo.
- El chunk relevante habla de riesgos de forma indirecta (pandemia, presión sobre las redes) y sólo menciona la
  ciberseguridad al final, con la información partida entre dos ventanas.
- Este caso también mostró desacuerdo entre jueces: la humana había marcado `02_GSMA#76` como relevante, el LLM no,
  y la decisión final fue 0.

**Cómo se corregiría:**
- chunks más cortos o alineados a párrafos en los resúmenes ejecutivos, para que el tema "riesgos para operadores"
  no quede diluido;
- reranking con un cross-encoder sobre el top-20, que sí puede distinguir el sujeto de la oración;
- en el modelo propio, negativos difíciles del tipo "seguridad de usuarios" frente a "seguridad de operadores".

---

## Parte 7 — Agente RAG

### 7.1 Declaración del agente

| Elemento | Valor |
|---|---|
| Cliente | `openai` (API compatible con OpenAI vía `OPENAI_BASE_URL`) |
| **Inference provider** | OpenAI (`https://api.openai.com/v1`) |
| **Model tag** | `gpt-4o-mini` (valor exacto de `LLM_MODEL`) |
| Manejo de la API key | variable de entorno `OPENAI_API_KEY` en `.env` (excluido por `.gitignore` y `.dockerignore`); no aparece en el código ni en este reporte |
| Herramienta | `search_documents(query: str, top_k: int = 5)` → sólo documentos activos y completados |
| Embeddings de la herramienta | `e5` (configuración correcta, `AGENT_SEARCH_MODEL=e5`) |
| Bucle | `while` con `MAX_TOOL_CALLS = 4`; al alcanzarlo se fuerza `tool_choice = "none"` |
| `temperature` | 0.1 |
| `top_k` | 5 (el modelo puede pedir entre 1 y 10) |
| Formato de cita | `[Documento: <nombre>, Chunk #<indice>]` en cada afirmación basada en el corpus |
| Verificación de citas | cada cita se contrasta con los chunks que la herramienta devolvió; las que no coinciden se marcan como no verificadas |
| Abstención | si no hay evidencia: "No encontré información suficiente en los documentos activos…" |

**System prompt completo** (`backend/agent.py`, `SYSTEM_PROMPT`):

```
Eres un asistente de investigación que responde EXCLUSIVAMENTE con base en los documentos del corpus del usuario.

Reglas obligatorias:
1. Antes de responder cualquier pregunta sobre el contenido del corpus, llama a la herramienta `search_documents`. Puedes reformular la consulta y volver a buscar (máximo 4 búsquedas en total) si los resultados no bastan, por ejemplo buscando en el otro idioma (español/inglés).
2. Cada afirmación basada en el corpus debe terminar con su cita en el formato EXACTO:
   [Documento: <nombre_del_archivo>, Chunk #<indice>]
   usando el nombre de archivo y el índice tal como los devuelve la herramienta. Si una afirmación se apoya en varios fragmentos, pon una cita por fragmento.
3. Nunca inventes citas, nombres de archivo, índices, cifras ni datos que no estén en los fragmentos recuperados.
4. Si los fragmentos no contienen la información, responde: "No encontré información suficiente en los documentos activos para responder esto." y explica qué buscaste. No completes con conocimiento general.
5. Si los fragmentos se contradicen, dilo y cita ambos.
6. Responde en el idioma de la pregunta, de forma breve y directa.
```

### 7.2 Comparación búsqueda directa vs. agente (7 consultas)

`evaluation/results/agent_vs_search.md` (búsqueda directa y herramienta con `e5`, top-5):

| Consulta | Relevantes en top-5 directo | Tool calls | Citas (no verificadas) | Citas en chunks relevantes | Latencia búsqueda / agente | Preferido |
|---|---|---|---|---|---|---|
| q01 conceptual, es | 5/8 | 1 | 3 (0) | 3/3 | 74 ms / 7.1 s | Agente |
| q04 conceptual, en | 5/8 | 1 | 3 (0) | 3/3 | 68 ms / 5.3 s | Empate |
| q06 conceptual, es | 3/8 | 1 | 2 (0) | 2/2 | 56 ms / 5.0 s | Agente |
| q09 cross-lingual, en | 2/7 | 1 | 2 (0) | 1/2 | 48 ms / 5.3 s | Búsqueda directa |
| q13 conceptual, en (sin relevantes en el corpus) | 0 | 2 | 0 | — | 155 ms / 3.5 s | Agente (abstención) |
| q20 paráfrasis, es | 5/5 | 1 | 1 (0) | 1/1 | 72 ms / 4.0 s | Empate |
| q21 fuera del corpus, en | 0 | 1 | 0 | — | 90 ms / 2.5 s | Agente (abstención) |

**Dónde aportó el agente:**
- **Síntesis de varios chunks (q01, q06).** En q01, la búsqueda directa devuelve 5 chunks relevantes, pero el
  usuario tiene que leerlos todos. El agente los resume en cuatro causas (ingresos, educación, asequibilidad, falta
  de sensibilización) a partir de 3 chunks de dos documentos y dos idiomas, y las 3 citas son verificadas y
  relevantes.
- **Abstención (q13, q21).** Ésta es la diferencia más importante. Para q21 ("precio de un smartphone 5G en
  Finlandia en 2035") la búsqueda directa devuelve 5 resultados con scores de **0.82-0.83**, indistinguibles de
  los de una consulta con respuesta. El agente busca y responde que no hay información suficiente. En q13 incluso
  **reformuló la búsqueda en español** (2 tool calls) antes de abstenerse, que es lo correcto: ningún chunk del pool
  se juzgó relevante.

**Dónde bastaba la búsqueda directa:**
- **q04 y q20.** El primer resultado ya contiene la respuesta: la definición de conectividad universal y
  significativa en q04, y la lista de estados con más y menos usuarios en q20. El agente sólo la reformatea, con
  55 a 78 veces más latencia.
- **q09, donde el agente fue peor.** Respondió **en español a una pregunta en inglés**, violando la regla 6 del
  system prompt. Se apoyó en un chunk juzgado no relevante (#66, una introducción de capítulo) y generalizó un caso
  de Marruecos (#561) como "algunos países". Leer los resultados directos era más fiable.

**Error observado en una prueba manual (fuera de las 7 consultas).** Ante "¿Qué proporción de la población usa
Internet en México?", el agente respondió "En 2024, el 75.6 % de la población…". La cifra correcta de 2024 en el
mismo documento es 83.1 %; 75.6 % aparece en el chunk #9 separada del año al que corresponde, porque la ventana
cortó la gráfica. La cita era "verificada" (el chunk existe y fue recuperado), pero la afirmación era falsa. **La
verificación de citas comprueba procedencia, no exactitud.**

**Costo:** el agente tarda de 2.5 a 7.1 s y consume ≈ 2,000 tokens de entrada por respuesta, frente a 50-155 ms de la
búsqueda directa.

---

## Conclusiones y limitaciones

1. **No hay un ganador claro.** Las cinco configuraciones quedan entre 0.644 y 0.700 de nDCG@5. Lo que más pesa en
   el resultado es el **tipo y la longitud de la consulta**: las largas rinden ≈ 0.72-0.80 en todas y las cortas o
   de palabras clave ≈ 0.47-0.57. Para un sistema real, lo que más mejoraría es la búsqueda híbrida para siglas y
   cifras, no cambiar de modelo denso.
2. **El idioma decide entre modelos:** el simétrico es mejor en inglés y E5 en español. U2T02 mejoró al modelo
   base en español, pero a costa del inglés; con 48 tríadas escritas a mano, el fine-tuning no aportó una mejora
   robusta.
3. **La configuración "incorrecta" de E5 no fue peor en promedio.** El error es silencioso y su efecto varía mucho
   entre consultas (el prefijo invertido llevó q11 de 0.416 a 0.000). Sin un benchmark propio no se puede saber si
   una configuración está mal.
4. **El agente aporta sobre todo en síntesis y en abstención**, pero puede contestar en el idioma equivocado o
   atribuir mal una cifra con una cita "verificada".

**Limitaciones:**
- corpus pequeño (7 documentos, uno de ellos con el 63 % de los chunks);
- 18 consultas evaluables, así que las diferencias de pocas centésimas no son estadísticamente concluyentes;
- un solo juez humano y un LLM como segundo juez, con acuerdo leve (kappa = 0.18);
- juicios binarios a nivel de chunk;
- el pool sólo contiene lo que alguna configuración recuperó, así que Recall@5 está sobreestimado (ver q05).

## Declaración de uso de IA

Se usó un asistente de IA (Claude Code) como apoyo para escribir y depurar el código del pipeline, la API, la
interfaz y los scripts de evaluación; para seleccionar y descargar el corpus de fuentes oficiales; para reescribir
las consultas sin respuesta en el corpus y para redactar este reporte a partir de las salidas reales de los
scripts. Además, `gpt-4o-mini` actuó como segundo juez de relevancia, según el protocolo de la Parte 5. Los juicios
del juez 1 y la resolución de los 114 desacuerdos los hizo la autora. Todas las cifras se verificaron contra los
archivos de `evaluation/results/`.
