"""U2T02 - Fine-tuning ligero de un sentence embedder para el corpus de U3T01.

Dominio: economía digital, telecomunicaciones e IA (español / inglés, con pares cruzados).

Pasos:
  1. Carga tríadas (ancla, positivo, negativo difícil) de data/train_triplets.jsonl.
  2. Evalúa el modelo base en data/eval_triplets.jsonl (temas NO vistos en entrenamiento).
  3. Fine-tuning de 3 épocas con MultipleNegativesRankingLoss (negativos en batch + negativo difícil).
  4. Vuelve a evaluar, guarda metrics.json y genera la model card README.md con las cifras reales.
  5. Publica en Hugging Face Hub (HF_TOKEN y HF_REPO_ID se leen de variables de entorno) y
     verifica que el modelo publicado carga y produce la misma dimensión.

Uso:
  python train_u2t02.py                 # entrena, evalúa y publica
  python train_u2t02.py --no-push       # sólo entrena y evalúa (sin token)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
from datetime import date
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
    losses,
)
from sentence_transformers.training_args import BatchSamplers

HERE = Path(__file__).resolve().parent
DEFAULT_BASE = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def load_dotenv_if_present() -> None:
    """Carga ../.env si existe, sin sobrescribir variables ya definidas."""
    env = HERE.parent / ".env"
    if not env.exists():
        return
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate(model: SentenceTransformer, triplets: list[dict]) -> dict:
    """Similitud coseno antes/después + métricas de recuperación sobre las tríadas de evaluación.

    - mean_cos_pos / mean_cos_neg: similitud media ancla-positivo y ancla-negativo difícil.
    - margin: diferencia entre ambas (lo que el fine-tuning debe aumentar).
    - triplet_accuracy: % de tríadas con cos(ancla, pos) > cos(ancla, neg).
    - acc_at_1 / mrr: cada ancla compite contra TODOS los positivos y negativos del conjunto (2N candidatos).
    """
    enc = lambda xs: model.encode(xs, normalize_embeddings=True, convert_to_numpy=True, batch_size=32)
    a = enc([t["anchor"] for t in triplets])
    p = enc([t["positive"] for t in triplets])
    n = enc([t["negative"] for t in triplets])
    pos, neg = (a * p).sum(1), (a * n).sum(1)
    sims = a @ np.vstack([p, n]).T
    idx = np.arange(len(a))
    correct = sims[idx, idx][:, None]
    ranks = (sims > correct).sum(1) + 1
    return {
        "n_eval": int(len(a)),
        "mean_cos_pos": round(float(pos.mean()), 4),
        "mean_cos_neg": round(float(neg.mean()), 4),
        "margin": round(float((pos - neg).mean()), 4),
        "triplet_accuracy": round(float((pos > neg).mean()), 4),
        "acc_at_1": round(float((ranks == 1).mean()), 4),
        "mrr": round(float((1.0 / ranks).mean()), 4),
    }


def sanity_pairs(model: SentenceTransformer) -> list[dict]:
    """Pares de verificación rápida (incluye uno cruzado es-en y uno no relacionado)."""
    pairs = [
        ("¿Qué mide la cobertura 4G?", "Population covered by at least a 4G/LTE mobile network"),
        ("búsqueda semántica con embeddings", "semantic search retrieves passages by meaning"),
        ("gasto en investigación y desarrollo", "receta de pastel de chocolate con nueces"),
    ]
    out = []
    for s1, s2 in pairs:
        e = model.encode([s1, s2], normalize_embeddings=True)
        out.append({"text_a": s1, "text_b": s2, "cosine": round(float(e[0] @ e[1]), 4)})
    return out


MODEL_CARD = """---
language:
- es
- en
license: apache-2.0
library_name: sentence-transformers
pipeline_tag: sentence-similarity
base_model: {base_model}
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
[`{base_model}`](https://huggingface.co/{base_model}) para el dominio
**economía digital, telecomunicaciones e inteligencia artificial** en **español e inglés**.
Es el modelo propio (U2T02) usado como uno de los tres embedders del sistema de búsqueda
vectorial y agente RAG del proyecto **U3T01: From Documents to Vector Search & RAG Agent**
(PostgreSQL + pgvector).

| Propiedad | Valor |
|---|---|
| Dimensión del embedding | **{dim}** |
| Longitud máxima de secuencia | {max_seq} tokens |
| Pooling | media de tokens (heredado del modelo base) |
| Normalización recomendada | L2 (usar similitud coseno / operador `<=>` de pgvector) |
| Prefijos | **No** usa prefijos: modelo simétrico (consulta y fragmento se codifican igual) |

## Uso

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("{repo_id}")
emb = model.encode(
    ["¿Qué mide la cobertura 4G?", "Population covered by a 4G/LTE network"],
    normalize_embeddings=True,
)
print(emb.shape, float(emb[0] @ emb[1]))
```

## Datos de entrenamiento

- **{n_train} tríadas** (ancla, positivo, negativo difícil) escritas para el dominio: conectividad (4G/5G,
  fibra, espectro), asequibilidad, comercio y servicios TIC, I+D y patentes, brecha digital,
  preparación para IA (marco 4C) y conceptos de recuperación de información (embeddings, pgvector,
  chunking, RAG, métricas).
- Mezcla de pares **es-es, en-en y cruzados es-en**. Los negativos son *difíciles*: mismo
  subtema, distinto significado (p. ej. cobertura vs. uso de Internet).
- Archivos: `data/train_triplets.jsonl`; evaluación en `data/eval_triplets.jsonl`
  (**{n_eval} tríadas con temas no vistos** en entrenamiento: IXP, neutralidad de red, satélites LEO,
  cables submarinos, datos abiertos, reranking, IVFFlat, etc.).

## Procedimiento

| Hiperparámetro | Valor |
|---|---|
| Pérdida | `MultipleNegativesRankingLoss` (negativos en batch + negativo difícil) |
| Épocas | {epochs} |
| Batch size | {batch_size} (muestreador `NO_DUPLICATES`) |
| Learning rate | {lr} con warmup 10 % |
| Semilla | {seed} |
| Hardware | {device} |
| Tiempo de entrenamiento | {train_seconds} s |
| Fecha | {today} |

## Evaluación (similitud coseno antes / después)

Conjunto de evaluación: {n_eval} tríadas de temas no vistos. En `Acc@1` y `MRR` cada consulta
compite contra los {n_cand} textos (positivos y negativos) del conjunto.

| Métrica | Modelo base | U2T02 (ajustado) | Cambio |
|---|---|---|---|
{metrics_rows}

Verificación de pares (coseno, modelo ajustado):

| Texto A | Texto B | Coseno |
|---|---|---|
{sanity_rows}

## Limitaciones

- Dataset pequeño ({n_train} tríadas): el ajuste especializa el espacio vectorial en el vocabulario del
  dominio, pero no sustituye un entrenamiento con miles de pares; puede perder algo de
  rendimiento general fuera del dominio.
- Evaluación con {n_eval} tríadas: útil para verificar la dirección del cambio, no para afirmar
  diferencias pequeñas con significancia estadística. La evaluación de recuperación definitiva se
  hace en U3T01 (Recall@5, MRR@5, nDCG@5 sobre el corpus real).
- Fragmentos más largos que {max_seq} tokens se truncan: el chunking de U3T01 se diseñó para
  quedar por debajo de ese límite.
"""

METRIC_LABELS = {
    "mean_cos_pos": "Coseno medio ancla-positivo",
    "mean_cos_neg": "Coseno medio ancla-negativo difícil",
    "margin": "Margen (pos - neg)",
    "triplet_accuracy": "Exactitud de tríadas",
    "acc_at_1": "Acc@1 (recuperación)",
    "mrr": "MRR (recuperación)",
}


def build_card(**kw) -> str:
    before, after = kw.pop("before"), kw.pop("after")
    rows = []
    for k, label in METRIC_LABELS.items():
        d = after[k] - before[k]
        rows.append(f"| {label} | {before[k]:.4f} | {after[k]:.4f} | {d:+.4f} |")
    sanity_rows = "\n".join(f"| {s['text_a']} | {s['text_b']} | {s['cosine']:.4f} |" for s in kw.pop("sanity"))
    return MODEL_CARD.format(metrics_rows="\n".join(rows), sanity_rows=sanity_rows, **kw)


def push(out_dir: Path, repo_id: str, token: str, private: bool) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        folder_path=str(out_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message="U2T02: fine-tuned sentence embedder + model card",
        ignore_patterns=["checkpoints/*", "*.pt"],
    )
    print(f"[hub] publicado en https://huggingface.co/{repo_id}")


def main() -> None:
    load_dotenv_if_present()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", default=os.getenv("U2T02_BASE_MODEL", DEFAULT_BASE))
    ap.add_argument("--repo-id", default=os.getenv("HF_REPO_ID"), help="usuario/u2t02-sentence-embedder")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--max-seq-length", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", default=str(HERE / "output" / "u2t02-sentence-embedder"))
    ap.add_argument("--private", action="store_true", help="crear el repo del Hub como privado")
    ap.add_argument("--no-push", action="store_true", help="no publicar en Hugging Face Hub")
    args = ap.parse_args()

    token = os.getenv("HF_TOKEN")
    if not args.no_push and (not token or not args.repo_id):
        raise SystemExit(
            "Para publicar define HF_TOKEN y HF_REPO_ID (p. ej. en .env) o usa --no-push."
        )

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train = load_jsonl(HERE / "data" / "train_triplets.jsonl")
    evals = load_jsonl(HERE / "data" / "eval_triplets.jsonl")
    overlap = {t["anchor"] for t in train} & {t["anchor"] for t in evals}
    assert not overlap, f"Anclas repetidas entre train y eval: {overlap}"
    print(f"[data] {len(train)} tríadas de entrenamiento, {len(evals)} de evaluación | device={device_name}")

    model = SentenceTransformer(args.base_model, device=device)
    model.max_seq_length = args.max_seq_length
    dim = model.get_sentence_embedding_dimension()

    before = evaluate(model, evals)
    print("[eval] modelo base:", before)

    train_ds = Dataset.from_dict({
        "anchor": [t["anchor"] for t in train],
        "positive": [t["positive"] for t in train],
        "negative": [t["negative"] for t in train],
    })
    targs = SentenceTransformerTrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=0.1,
        fp16=(device == "cuda"),
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        seed=args.seed,
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        loss=losses.MultipleNegativesRankingLoss(model),
    )
    t0 = time.time()
    trainer.train()
    train_seconds = round(time.time() - t0, 1)

    after = evaluate(model, evals)
    sanity = sanity_pairs(model)
    print("[eval] modelo ajustado:", after)
    for s in sanity:
        print(f"[check] cos={s['cosine']:.4f} | {s['text_a']} <> {s['text_b']}")

    shutil.rmtree(out_dir / "checkpoints", ignore_errors=True)
    model.save(str(out_dir))

    metrics = {
        "base_model": args.base_model,
        "repo_id": args.repo_id,
        "embedding_dim": dim,
        "max_seq_length": args.max_seq_length,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "seed": args.seed,
        "device": device_name,
        "train_seconds": train_seconds,
        "n_train": len(train),
        "before": before,
        "after": after,
        "sanity_pairs": sanity,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    card = build_card(
        base_model=args.base_model,
        repo_id=args.repo_id or "u2t02-sentence-embedder",
        dim=dim,
        max_seq=args.max_seq_length,
        n_train=len(train),
        n_eval=len(evals),
        n_cand=2 * len(evals),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        device=device_name,
        train_seconds=train_seconds,
        today=date.today().isoformat(),
        before=before,
        after=after,
        sanity=sanity,
    )
    (out_dir / "README.md").write_text(card, encoding="utf-8")
    (HERE / "README.md").write_text(card, encoding="utf-8")       # copia versionada en el repo
    (HERE / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[save] modelo y model card en {out_dir}")
    print(f"[info] usa CUSTOM_MODEL_DIM={dim} en .env")

    if args.no_push:
        print("[hub] --no-push: no se publicó.")
        return

    push(out_dir, args.repo_id, token, args.private)
    reloaded = SentenceTransformer(args.repo_id, device=device, token=token)
    e = reloaded.encode(["prueba de carga desde el Hub"], normalize_embeddings=True)
    assert e.shape[1] == dim, "La dimensión del modelo publicado no coincide"
    print(f"[hub] verificación OK: {args.repo_id} carga y produce vectores de {e.shape[1]} dimensiones")


if __name__ == "__main__":
    main()
