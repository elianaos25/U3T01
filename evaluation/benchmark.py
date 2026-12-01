"""Benchmark de recuperación (Partes 5 y 6): Recall@5, MRR@5 y nDCG@5 por configuración.

Configuraciones: custom (U2T02), symmetric, e5 (correcto), e5_wrong_noprefix, e5_wrong_inverted.
Consulta la API (/search), así que sólo necesita `requests`.

Subcomandos:
  pool   crea evaluation/judgments_pool.json con la unión de los top-5 de todas las configuraciones
  apply  copia los juicios final=1 de judgments_pool.json al campo 'relevant' de queries_ground_truth.json
  run    calcula las métricas y escribe evaluation/results/benchmark_{summary.md,per_query.csv,results.json}

Ejecutar dentro del contenedor:  docker compose exec api python -m evaluation.benchmark run
o desde tu máquina:             python evaluation/benchmark.py run --api http://localhost:8000
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
GT_PATH = HERE / "queries_ground_truth.json"
POOL_PATH = HERE / "judgments_pool.json"
RESULTS = HERE / "results"
CONFIGS = ["custom", "symmetric", "e5", "e5_wrong_noprefix", "e5_wrong_inverted"]
K = 5


# ------------------------------------------------------------------ utilidades
def load_gt() -> dict:
    return json.loads(GT_PATH.read_text(encoding="utf-8"))


def search(api: str, query: str, config: str, k: int = K) -> dict:
    r = requests.post(f"{api}/search", json={"query": query, "model": config, "top_k": k}, timeout=300)
    r.raise_for_status()
    return r.json()


def key(filename: str, chunk_index: int) -> str:
    return f"{filename}#{int(chunk_index)}"


def recall_at_k(ranked: list[str], relevant: set[str], k: int = K) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant)


def mrr_at_k(ranked: list[str], relevant: set[str], k: int = K) -> float:
    for i, doc in enumerate(ranked[:k], start=1):
        if doc in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int = K) -> float:
    dcg = sum(1.0 / math.log2(i + 1) for i, d in enumerate(ranked[:k], start=1) if d in relevant)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / idcg if idcg else 0.0


def cohen_kappa(a: list[int], b: list[int]) -> float | None:
    if not a:
        return None
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


# ------------------------------------------------------------------ pool
def cmd_pool(api: str) -> None:
    gt = load_gt()
    old = {}
    if POOL_PATH.exists():  # conserva juicios ya hechos si se vuelve a generar el pool
        for q in json.loads(POOL_PATH.read_text(encoding="utf-8"))["queries"]:
            for c in q["candidates"]:
                old[(q["id"], key(c["filename"], c["chunk_index"]))] = c
    out = {"instructions": "Llena judge_1, judge_2 y final con 0 o 1. No mires 'retrieved_by' al juzgar.", "queries": []}
    total = 0
    for q in gt["queries"]:
        cands: dict[str, dict] = {}
        for cfg in CONFIGS:
            for r in search(api, q["query"], cfg)["results"]:
                k_ = key(r["filename"], r["chunk_index"])
                c = cands.setdefault(k_, {
                    "filename": r["filename"], "chunk_index": r["chunk_index"], "chunk_text": r["chunk_text"],
                    "judge_1": None, "judge_2": None, "final": None, "retrieved_by": [],
                })
                c["retrieved_by"].append(cfg)
        for k_, c in cands.items():
            prev = old.get((q["id"], k_))
            if prev:
                c.update({f: prev.get(f) for f in ("judge_1", "judge_2", "final")})
        total += len(cands)
        out["queries"].append({"id": q["id"], "query": q["query"], "candidates": list(cands.values())})
        print(f"{q['id']}: {len(cands)} chunks candidatos")
    POOL_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n{total} chunks a juzgar ({total / len(gt['queries']):.1f} por consulta) -> {POOL_PATH}")


# ------------------------------------------------------------------ apply
def cmd_apply() -> None:
    gt = load_gt()
    pool = json.loads(POOL_PATH.read_text(encoding="utf-8"))
    by_id = {q["id"]: q for q in pool["queries"]}
    j1, j2, missing, judged = [], [], 0, 0
    for q in gt["queries"]:
        p = by_id.get(q["id"])
        if not p:
            continue
        rel = []
        for c in p["candidates"]:
            if c.get("judge_1") is not None and c.get("judge_2") is not None:
                j1.append(int(c["judge_1"]))
                j2.append(int(c["judge_2"]))
            if c.get("final") is None:
                missing += 1
                continue
            judged += 1
            if int(c["final"]) == 1:
                rel.append({"filename": c["filename"], "chunk_index": c["chunk_index"]})
        q["relevant"] = rel
    agree = sum(a == b for a, b in zip(j1, j2)) / len(j1) if j1 else None
    gt["judgment_stats"] = {
        "chunks_judged": judged,
        "chunks_without_final": missing,
        "chunks_with_two_judges": len(j1),
        "initial_agreement": round(agree, 4) if agree is not None else None,
        "cohen_kappa": round(cohen_kappa(j1, j2), 4) if j1 else None,
        "disagreements_resolved": sum(a != b for a, b in zip(j1, j2)),
    }
    GT_PATH.write_text(json.dumps(gt, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(gt["judgment_stats"], indent=2))
    if missing:
        print(f"AVISO: {missing} candidatos sin 'final'; no cuentan como relevantes.", file=sys.stderr)


# ------------------------------------------------------------------ run
def fmt(x: float) -> str:
    return f"{x:.3f}"


def md_table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def cmd_run(api: str) -> None:
    gt = load_gt()
    queries = [q for q in gt["queries"] if q["relevant"]]
    skipped = [q["id"] for q in gt["queries"] if not q["relevant"]]
    if not queries:
        sys.exit("No hay consultas con juicios de relevancia. Ejecuta 'pool' y 'apply' primero.")

    per_query = []
    latency = defaultdict(list)
    for q in queries:
        rel = {key(r["filename"], r["chunk_index"]) for r in q["relevant"]}
        for cfg in CONFIGS:
            t0 = time.perf_counter()
            res = search(api, q["query"], cfg)
            latency[cfg].append((time.perf_counter() - t0) * 1000)
            ranked = [key(r["filename"], r["chunk_index"]) for r in res["results"]]
            per_query.append({
                "query_id": q["id"], "query": q["query"], "language": q["language"], "type": q["type"],
                "config": cfg, "n_relevant": len(rel),
                "recall@5": recall_at_k(ranked, rel), "mrr@5": mrr_at_k(ranked, rel), "ndcg@5": ndcg_at_k(ranked, rel),
                "first_hit_rank": next((i for i, d in enumerate(ranked, 1) if d in rel), None),
                "top5": ranked,
            })

    def agg(rows, metric):
        return statistics.mean(r[metric] for r in rows) if rows else float("nan")

    by_cfg = {c: [r for r in per_query if r["config"] == c] for c in CONFIGS}
    summary = [{
        "config": c,
        "recall@5": agg(by_cfg[c], "recall@5"),
        "mrr@5": agg(by_cfg[c], "mrr@5"),
        "ndcg@5": agg(by_cfg[c], "ndcg@5"),
        "queries_with_hit": sum(r["mrr@5"] > 0 for r in by_cfg[c]),
        "mean_latency_ms": statistics.mean(latency[c]),
    } for c in CONFIGS]

    # Ganadores por tipo de consulta e idioma (nDCG@5)
    def winners(field: str) -> list[list]:
        rows = []
        for value in sorted({q[field] for q in queries}):
            sub = [r for r in per_query if r[field] == value]
            scores = {c: agg([r for r in sub if r["config"] == c], "ndcg@5") for c in CONFIGS}
            best = max(scores.values())
            rows.append([value, len(sub) // len(CONFIGS)] + [fmt(scores[c]) for c in CONFIGS]
                        + [", ".join(c for c in CONFIGS if math.isclose(scores[c], best))])
        return rows

    # Costo de la configuración incorrecta de E5
    e5 = {r["query_id"]: r for r in by_cfg["e5"]}
    wrong_rows = []
    for w in ("e5_wrong_noprefix", "e5_wrong_inverted"):
        diffs = [r["ndcg@5"] - e5[r["query_id"]]["ndcg@5"] for r in by_cfg[w]]
        s_w = next(s for s in summary if s["config"] == w)
        s_c = next(s for s in summary if s["config"] == "e5")
        wrong_rows.append([
            w,
            f"{s_w['recall@5'] - s_c['recall@5']:+.3f}",
            f"{s_w['mrr@5'] - s_c['mrr@5']:+.3f}",
            f"{s_w['ndcg@5'] - s_c['ndcg@5']:+.3f}",
            f"{(s_w['ndcg@5'] - s_c['ndcg@5']) / s_c['ndcg@5'] * 100:+.1f} %" if s_c["ndcg@5"] else "n/a",
            sum(d < -1e-9 for d in diffs), sum(d > 1e-9 for d in diffs),
        ])

    # U2T02 vs. su modelo base (efecto del fine-tuning)
    sym = {r["query_id"]: r for r in by_cfg["symmetric"]}
    ft = [(r["query_id"], r["type"], r["language"], r["ndcg@5"] - sym[r["query_id"]]["ndcg@5"]) for r in by_cfg["custom"]]

    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "benchmark_per_query.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in per_query[0] if k != "top5"] + ["top5"])
        w.writeheader()
        for r in per_query:
            w.writerow({**r, "top5": " | ".join(r["top5"])})
    (RESULTS / "benchmark_results.json").write_text(
        json.dumps({"summary": summary, "per_query": per_query, "skipped_queries": skipped}, indent=2, ensure_ascii=False),
        encoding="utf-8")

    stats = gt.get("judgment_stats", {})
    md = [
        "# Benchmark de recuperación (k = 5)",
        f"Consultas evaluadas: **{len(queries)}** (excluidas por no tener relevantes: {', '.join(skipped) or 'ninguna'}). "
        f"Chunks juzgados: {stats.get('chunks_judged', 'n/d')}; acuerdo inicial entre jueces: "
        f"{stats.get('initial_agreement', 'n/d')}; kappa de Cohen: {stats.get('cohen_kappa', 'n/d')}.",
        "", "## Tabla comparativa",
        md_table(["Configuración", "Recall@5", "MRR@5", "nDCG@5", "Consultas con ≥1 acierto", "Latencia media (ms)"],
                 [[s["config"], fmt(s["recall@5"]), fmt(s["mrr@5"]), fmt(s["ndcg@5"]),
                   f"{s['queries_with_hit']}/{len(queries)}", f"{s['mean_latency_ms']:.0f}"] for s in summary]),
        "", "## Ganador por tipo de consulta (nDCG@5)",
        md_table(["Tipo", "n"] + CONFIGS + ["Ganador"], winners("type")),
        "", "## Ganador por idioma de la consulta (nDCG@5)",
        md_table(["Idioma", "n"] + CONFIGS + ["Ganador"], winners("language")),
        "", "## Costo de configurar mal E5 (diferencia contra E5 correcto)",
        md_table(["Configuración", "ΔRecall@5", "ΔMRR@5", "ΔnDCG@5", "ΔnDCG@5 relativo", "Consultas que empeoran", "Consultas que mejoran"],
                 wrong_rows),
        "", "## U2T02 vs. modelo base (ΔnDCG@5 por consulta, custom − symmetric)",
        md_table(["Consulta", "Tipo", "Idioma", "ΔnDCG@5"], [[q, t, l, f"{d:+.3f}"] for q, t, l, d in ft]),
        "", f"Mejora en {sum(d > 1e-9 for *_, d in ft)} consultas, empeora en {sum(d < -1e-9 for *_, d in ft)}, "
            f"igual en {sum(abs(d) <= 1e-9 for *_, d in ft)}.",
        "", "## Consultas con peor resultado (candidatas a análisis de fallos)",
        md_table(["Consulta", "Configuración", "nDCG@5", "Top-5 recuperado"],
                 [[r["query_id"], r["config"], fmt(r["ndcg@5"]), "<br>".join(r["top5"])]
                  for r in sorted([r for r in per_query if r["config"] in ("custom", "symmetric", "e5")],
                                  key=lambda r: r["ndcg@5"])[:6]]),
    ]
    (RESULTS / "benchmark_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:6]))
    print(f"\nResultados completos en {RESULTS}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["pool", "apply", "run"])
    ap.add_argument("--api", default="http://localhost:8000")
    args = ap.parse_args()
    if args.command == "pool":
        cmd_pool(args.api.rstrip("/"))
    elif args.command == "apply":
        cmd_apply()
    else:
        cmd_run(args.api.rstrip("/"))


if __name__ == "__main__":
    main()
