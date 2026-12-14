"""Whole conversations with the real model: follow-ups, choices the user imposes, data that do not exist, two languages.

    uv run python tests/banco_agente/conversations.py --name conv-1 [--only professional-tests]

Each turn has a check on what the agent did (not on its wording). Every answer is printed so that it can be read.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

from correr_statqa import Cliente  # noqa: E402

from data_board.agent import ChartAgent  # noqa: E402
from data_board.profile import load_dataset  # noqa: E402
from data_board.protocol.language import detect  # noqa: E402
from data_board.settings import Settings  # noqa: E402

BANK, EXAMPLES = HERE / "datos", HERE.parents[1] / "examples" / "data"


def test(*names):
    return lambda r: any(t["test"] in names for t in r.tests)


def spec(**want):
    """The fitted model has these values in its specification."""
    return lambda r: (r.modelo_resultado or {}).get("estado") == "ok" and all(
        _plain((r.modelo_resultado["spec"] or {}).get(k)) == v for k, v in want.items())


def _plain(v):
    return sorted(p["col"] if isinstance(p, dict) else p for p in v) if isinstance(v, list) and v and isinstance(v[0], (dict, str)) else v


def chart(kind, *cols):
    return lambda r: any(s.type == kind and set(cols) <= {s.encoding.x, *(s.encoding.y or []), s.encoding.group} for s, _ in r.charts)


def said(*words):
    return lambda r: any(w in r.message.lower() for w in words)


def both(*checks):
    return lambda r: all(c(r) for c in checks)


def compared(r):
    return bool(r.results) and r.results[-1].estado == "ok" and (r.modelo or {}).get("accion") == "comparar"


missing = lambda r: bool(r.missing)  # noqa: E731
computed = lambda r: bool(r.queries or r.tables or r.direct)  # noqa: E731

CONVERSATIONS = {
    "sales-es": (EXAMPLES / "ventas.csv", [
        ("¿Qué región vende más?", computed),
        ("¿Y por producto?", computed),
        ("enséñame la evolución mensual del importe", chart("line", "fecha", "importe")),
        ("¿qué porcentaje del importe viene de Norte?", computed),
        ("crea una columna con el importe por unidad", lambda r: len(r.columns) == 1),
        ("¿difiere entre productos?", test("anova", "kruskal")),
        ("¿cuál es el margen de beneficio de cada producto?", missing),
        ("haz un resumen del estado de los datos: ¿hay errores?", lambda r: any(q["op"] in ("quality", "missing") for q in r.queries)),
    ]),
    "professional-tests": (BANK / "datasets_mtcars.csv", [
        ("¿el consumo (mpg) es distinto entre automáticos y manuales (am)?", test("t_welch", "mann_whitney")),
        ("hazlo con Mann-Whitney", test("mann_whitney")),
        ("ahora con una t de Student con varianzas iguales", lambda r: any(t.get("varianzas_iguales") for t in r.tests)),
        ("correlación de Pearson entre mpg y hp", test("pearson")),
        ("y controlando por wt", test("parcial")),
        ("¿mpg sigue una distribución normal? usa Shapiro", test("shapiro")),
        ("¿cuántos coches harían falta para detectar un efecto mediano entre am 0 y 1?", test("potencia")),
    ]),
    "professional-models": (BANK / "datasets_mtcars.csv", [
        ("ajusta una regresión lineal de mpg con wt, hp y qsec", spec(modelo="lineal", predictores=["hp", "qsec", "wt"])),
        ("quita qsec", spec(modelo="lineal", predictores=["hp", "wt"])),
        ("usa el logaritmo de hp", spec(modelo="lineal", predictores=["hp", "wt"])),
        ("añade la interacción entre wt y hp", lambda r: bool((r.modelo_resultado or {}).get("spec", {}).get("interacciones"))),
        ("¿cuánto consumiría un coche con wt 3 y hp 120?", lambda r: bool((r.modelo_resultado or {}).get("prediccion"))),
        ("compáralo con un modelo gamma con wt y hp", compared),
        ("¿cuál de los dos me recomiendas?", computed),
    ]),
    "series-en": (BANK / "datasets_AirPassengers.csv", [
        ("forecast the next 12 months", lambda r: bool(((r.modelo_resultado or {}).get("prediccion") or {}).get("puntos"))),
        ("I prefer an ARIMA(2,1,1) with seasonal (0,1,1)", spec(modelo="arima", orden=[2, 1, 1], estacional=[0, 1, 1])),
        ("compare it with exponential smoothing", compared),
        ("which month is usually the busiest?", computed),
        ("is the series stationary?", test("estacionariedad")),
    ]),
    "flowers-en": (BANK / "datasets_iris.csv", [
        ("which species has the longest petals?", computed),
        ("are the differences significant?", test("anova", "kruskal")),
        ("show petal length against petal width by species", chart("scatter", "Petal.Length", "Petal.Width")),
        ("what about the colour of the flowers?", missing),
        ("gracias, ahora explícame en español qué significa el tamaño del efecto de antes", said("efecto")),
    ]),
}


def run(name: str, llm) -> list[dict]:
    path, turns = CONVERSATIONS[name]
    ds, agent, rows = load_dataset(path), ChartAgent(llm), []
    print(f"\n===== {name} ({path.stem})", flush=True)
    for text, check in turns:
        t0, first = time.perf_counter(), []
        row = {"conversation": name, "request": text}
        try:
            r = agent.ask(text, ds, [], None, [])
            plan_s = time.perf_counter() - t0
            if r.analyze or r.brief:
                out = agent.analyze(text, ds, r, on_text=lambda _t: first or first.append(time.perf_counter()))
                r.message, r.verificacion = out.message, out.verificacion
            ds = r.dataset or ds
            end = time.perf_counter()
            row |= {"ok": bool(check(r)) and not r.errors, "language": detect(r.message).code == detect(text).code,
                    "plan_s": plan_s, "first_text_s": (first[0] if first else end) - t0, "total_s": end - t0,
                    "tests": r.tests, "model": r.modelo, "queries": r.queries, "charts": r.templates, "errors": r.errors,
                    "missing": r.missing, "direct": r.direct, "columns": r.columns, "answer": r.message,
                    "checked": (r.verificacion or {}).get("modo")}
        except Exception as exc:  # noqa: BLE001 - a crash is a result of the bench
            row |= {"ok": False, "crash": f"{type(exc).__name__}: {exc}"[:300]}
        rows.append(row)
        did = [t["test"] for t in r.tests] if "crash" not in row else row["crash"]
        print(f"[{'ok' if row['ok'] else 'FAIL'}] {row.get('total_s', 0):5.1f} s  {text}\n      {did} {row.get('model') or ''} "
              f"{row.get('queries') or ''}\n      > {row.get('answer')}", flush=True)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--only", nargs="*", choices=list(CONVERSATIONS))
    ap.add_argument("--effort", default="off")
    a = ap.parse_args()
    client = Cliente(Settings.load())
    client.esfuerzo = a.effort
    rows = [r for name in a.only or CONVERSATIONS for r in run(name, client)]
    folder = HERE / "salidas" / a.name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "conversations.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    mean = lambda k: sum(r.get(k) or 0 for r in rows) / len(rows)  # noqa: E731
    print(f"\n{a.name}: {sum(r['ok'] for r in rows)}/{len(rows)} turns ok, language {sum(r.get('language', False) for r in rows)}/{len(rows)}, "
          f"plan {mean('plan_s'):.1f} s, first text {mean('first_text_s'):.1f} s, whole turn {mean('total_s'):.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
