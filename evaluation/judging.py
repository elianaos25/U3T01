"""Juicios de relevancia con hojas de cálculo (Parte 5), sin editar judgments_pool.json a mano.

Flujo (después de `python -m evaluation.benchmark pool`):

  export   crea evaluation/judging/juez_1.csv y juez_2.csv: una fila por (consulta, chunk) candidato.
           Cada juez ve el chunk SIN la columna retrieved_by y en un orden aleatorio distinto
           dentro de cada consulta (semillas fijas), para que no sepa qué configuración lo recuperó.
           Cada juez escribe 1 (responde la consulta) o 0 (no la responde) en la columna "relevante".
  llm      (opcional, equipo de una persona) llena juez_2.csv con un LLM como segundo juez
           independiente: mismo criterio, temperature=0, sin ver retrieved_by ni los juicios humanos.
           Añade la columna razon_llm, que se muestra en desacuerdos.csv para resolverlos.
  merge   lee ambas hojas, copia judge_1 y judge_2 al pool, fija final donde coinciden y escribe
           evaluation/judging/desacuerdos.csv con los casos en que difieren.
  resolve  lee la columna "final" de desacuerdos.csv (decidida por discusión o por un tercer
           integrante) y la copia al pool.

Después: `python -m evaluation.benchmark apply` y `python -m evaluation.benchmark run`.

Formato: CSV separado por ";" y codificado en UTF-8 con BOM, para que Excel en español lo abra
con columnas y acentos correctos. En Google Sheets: Archivo > Importar > separador "punto y coma".

Ejecutar dentro del contenedor:  docker compose exec api python -m evaluation.judging export
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
POOL_PATH = HERE / "judgments_pool.json"
OUT = HERE / "judging"
SEP = ";"
ENC = "utf-8-sig"
SEEDS = {1: 101, 2: 202}
COLS = ["item", "query_id", "consulta", "documento", "chunk", "texto_del_chunk", "relevante"]


def load_pool() -> dict:
    if not POOL_PATH.exists():
        sys.exit("No existe judgments_pool.json: corre primero `python -m evaluation.benchmark pool`.")
    return json.loads(POOL_PATH.read_text(encoding="utf-8"))


def save_pool(pool: dict) -> None:
    POOL_PATH.write_text(json.dumps(pool, ensure_ascii=False, indent=2), encoding="utf-8")


def ckey(qid: str, filename: str, chunk_index) -> tuple[str, str, int]:
    return (qid, filename, int(chunk_index))


def parse_label(value: str, where: str) -> int | None:
    v = (value or "").strip()
    if v == "":
        return None
    if v in ("0", "1"):
        return int(v)
    sys.exit(f"Valor inválido {v!r} en {where}: usa 1 (relevante) o 0 (no relevante).")


def read_sheet(path: Path) -> list[dict]:
    if not path.exists():
        sys.exit(f"No encuentro {path}.")
    with path.open(encoding=ENC, newline="") as f:
        header = f.readline()  # el encabezado no contiene texto libre: decide el separador
        f.seek(0)
        sep = SEP if header.count(SEP) >= header.count(",") else ","  # tolera que Excel lo guarde con ","
        return list(csv.DictReader(f, delimiter=sep))


# ---------------------------------------------------------------- subcomandos
def cmd_export(_args) -> None:
    pool = load_pool()
    OUT.mkdir(exist_ok=True)
    for judge, seed in SEEDS.items():
        rng = random.Random(seed)
        path = OUT / f"juez_{judge}.csv"
        if path.exists() and not _args.force:
            sys.exit(f"{path.name} ya existe; usa --force para sobrescribirlo (perderías los juicios).")
        n = 0
        with path.open("w", encoding=ENC, newline="") as f:
            w = csv.writer(f, delimiter=SEP)
            w.writerow(COLS)
            for q in pool["queries"]:
                cands = list(q["candidates"])
                rng.shuffle(cands)
                for c in cands:
                    n += 1
                    w.writerow([n, q["id"], q["query"], c["filename"], c["chunk_index"],
                                " ".join(c["chunk_text"].split()), ""])
        print(f"{path.relative_to(HERE.parent)}: {n} chunks")
    print("\nCada juez llena la columna 'relevante' con 1 o 0, de forma independiente, y guarda el CSV.")


CRITERION = (
    "Un chunk es RELEVANTE (1) si contiene información que responde la consulta, total o "
    "parcialmente, de forma directa: el dato, la explicación o la definición que se pide. "
    "NO es relevante (0) si sólo menciona el tema, palabras de la consulta o un contexto cercano "
    "sin responder lo que se pregunta. El idioma del chunk no importa."
)


def cmd_llm(args) -> None:
    import os
    from concurrent.futures import ThreadPoolExecutor

    from openai import OpenAI

    path = OUT / "juez_2.csv"
    rows = read_sheet(path)
    if any((r.get("relevante") or "").strip() for r in rows) and not args.force:
        sys.exit("juez_2.csv ya tiene juicios; usa --force para que el LLM los reemplace.")
    client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL") or None)
    model = args.model or os.getenv("LLM_MODEL", "gpt-4o-mini")
    system = (
        "Eres un juez de relevancia para evaluar un sistema de búsqueda. " + CRITERION +
        ' Responde sólo con JSON: {"relevante": 0 o 1, "razon": "<máximo 20 palabras en español>"}.'
    )

    def judge(r: dict) -> tuple[int, str]:
        user = f"Consulta: {r['consulta']}\n\nChunk ({r['documento']}, #{r['chunk']}):\n{r['texto_del_chunk']}"
        err: Exception | str = "respuesta sin 'relevante' válido"
        for _ in range(3):
            try:
                out = client.chat.completions.create(
                    model=model, temperature=0, response_format={"type": "json_object"},
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                )
                d = json.loads(out.choices[0].message.content)
                v = int(d["relevante"])
                if v in (0, 1):
                    return v, str(d.get("razon", "")).strip()
            except Exception as e:  # noqa: BLE001 - se reintenta y, si persiste, se reporta
                err = e
        sys.exit(f"El LLM no pudo juzgar el item {r['item']}: {err}")

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(judge, rows))
    for r, (v, why) in zip(rows, results):
        r["relevante"], r["razon_llm"] = str(v), why
    with path.open("w", encoding=ENC, newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS + ["razon_llm"], delimiter=SEP, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    n1 = sum(v for v, _ in results)
    print(f"{path.relative_to(HERE.parent)}: {len(rows)} chunks juzgados por {model} "
          f"(relevantes: {n1}, no relevantes: {len(rows) - n1})")


def cmd_merge(_args) -> None:
    pool = load_pool()
    labels = {}
    reasons = {}
    for judge in (1, 2):
        path = OUT / f"juez_{judge}.csv"
        for r in read_sheet(path):
            k = ckey(r["query_id"], r["documento"], r["chunk"])
            labels.setdefault(k, {})[judge] = parse_label(r["relevante"], f"{path.name}, item {r['item']}")
            if r.get("razon_llm"):
                reasons[k] = r["razon_llm"]

    total = agree = 0
    missing: list[str] = []
    disagreements = []
    for q in pool["queries"]:
        for c in q["candidates"]:
            total += 1
            lab = labels.get(ckey(q["id"], c["filename"], c["chunk_index"]), {})
            j1, j2 = lab.get(1), lab.get(2)
            c["judge_1"], c["judge_2"] = j1, j2
            if j1 is None or j2 is None:
                missing.append(f"{q['id']} {c['filename']}#{c['chunk_index']}")
                c["final"] = None
            elif j1 == j2:
                agree += 1
                c["final"] = j1
            else:
                c["final"] = None
                disagreements.append((q, c))
    save_pool(pool)

    path = OUT / "desacuerdos.csv"
    with path.open("w", encoding=ENC, newline="") as f:
        w = csv.writer(f, delimiter=SEP)
        w.writerow(["query_id", "consulta", "documento", "chunk", "texto_del_chunk", "juez_1", "juez_2",
                    "razon_juez_2", "final"])
        for q, c in disagreements:
            w.writerow([q["id"], q["query"], c["filename"], c["chunk_index"],
                        " ".join(c["chunk_text"].split()), c["judge_1"], c["judge_2"],
                        reasons.get(ckey(q["id"], c["filename"], c["chunk_index"]), ""), ""])

    print(f"Chunks en el pool: {total} | coinciden: {agree} | desacuerdos: {len(disagreements)} "
          f"| sin juicio de algún juez: {len(missing)}")
    if missing:
        print("Faltan juicios en:", *missing[:10], "..." if len(missing) > 10 else "", sep="\n  ")
    if disagreements:
        print(f"\nResuelvan los desacuerdos llenando 'final' (1/0) en {path.relative_to(HERE.parent)} "
              "y luego corran `python -m evaluation.judging resolve`.")
    else:
        print("\nSin desacuerdos: ya pueden correr `python -m evaluation.benchmark apply`.")


def cmd_resolve(_args) -> None:
    pool = load_pool()
    path = OUT / "desacuerdos.csv"
    finals = {}
    for r in read_sheet(path):
        v = parse_label(r["final"], f"desacuerdos.csv, {r['query_id']} {r['documento']}#{r['chunk']}")
        if v is not None:
            finals[ckey(r["query_id"], r["documento"], r["chunk"])] = v
    applied = pending = 0
    for q in pool["queries"]:
        for c in q["candidates"]:
            if c.get("judge_1") is not None and c.get("judge_2") is not None and c["judge_1"] != c["judge_2"]:
                v = finals.get(ckey(q["id"], c["filename"], c["chunk_index"]))
                if v is None:
                    pending += 1
                else:
                    c["final"] = v
                    applied += 1
    save_pool(pool)
    print(f"Desacuerdos resueltos: {applied} | pendientes: {pending}")
    if not pending:
        print("Listo: corran `python -m evaluation.benchmark apply`.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="crea juez_1.csv y juez_2.csv")
    e.add_argument("--force", action="store_true", help="sobrescribe hojas existentes")
    l = sub.add_parser("llm", help="llena juez_2.csv con un LLM como segundo juez")
    l.add_argument("--model", help="por defecto, LLM_MODEL del .env")
    l.add_argument("--force", action="store_true", help="reemplaza juicios existentes en juez_2.csv")
    sub.add_parser("merge", help="junta las hojas de los dos jueces en el pool")
    sub.add_parser("resolve", help="aplica las decisiones de desacuerdos.csv")
    args = ap.parse_args()
    {"export": cmd_export, "llm": cmd_llm, "merge": cmd_merge, "resolve": cmd_resolve}[args.cmd](args)


if __name__ == "__main__":
    main()
