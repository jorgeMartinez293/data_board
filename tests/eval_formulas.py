"""Evalúa el paso de columnas calculadas con Qwen real contra un banco (casos.json + CSV).

    uv run python tests/eval_formulas.py examples/formulas/lote1 [--only c01,c02] [--out resultados.json]

No es un test de pytest (necesita el modelo arrancado). Escribe resultados.json en el lote.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import date, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_board.formula_agent import plan_column  # noqa: E402
from data_board.llm import LLMClient  # noqa: E402
from data_board.profile import load_dataset  # noqa: E402
from data_board.settings import Settings  # noqa: E402

_BOOL = {"true": True, "false": False, "sí": True, "si": True, "no": False, "1": True, "0": False}


def same(got, exp, tol: float) -> bool:
    if exp is None or (isinstance(exp, float) and math.isnan(exp)):
        return got is None or (isinstance(got, float) and math.isnan(got))
    if got is None:
        return False
    if isinstance(exp, bool):
        g = got if isinstance(got, bool) else _BOOL.get(str(got).strip().lower())
        return g is exp
    if isinstance(exp, (int, float)):
        if isinstance(got, bool) or not isinstance(got, (int, float)):
            try:
                got = float(got)
            except (TypeError, ValueError):
                return False
        return abs(got - exp) <= max(tol * abs(exp), 1e-6)
    if isinstance(got, (date, datetime)):
        got = got.isoformat()
    return str(got).strip().casefold() == str(exp).strip().casefold()


def run_case(client, base: Path, case: dict, cache: dict) -> dict:
    path = base / case["csv"]
    if path not in cache:
        cache[path] = load_dataset(path).df
    df = cache[path]
    t0 = time.perf_counter()
    try:
        res = plan_column(client, df, case["peticion"])
    except Exception as exc:  # noqa: BLE001
        return {"id": case["id"], "ok": False, "fallo": f"excepción: {exc}", "segundos": 0}
    r = {"id": case["id"], "tipo": case["tipo"], "peticion": case["peticion"], "accion": res["accion"],
         "mensaje": res["mensaje"], "intentos": res["intentos"], "segundos": round(time.perf_counter() - t0, 1),
         "raw": res["raw"]}
    if res["op"] is not None:
        r["formula"] = res["op"].formula
        r["columna"] = res["op"].column
    pv = res["preview"]
    want = {"directa": "crear", "indirecta": "crear", "innecesaria": "no_hace_falta", "imposible": "faltan_datos"}[case["tipo"]]
    if res["accion"] != want:
        r.update(ok=False, fallo=f"acción {res['accion']} (se esperaba {want})")
        return r
    if want != "crear":
        r["ok"] = True
        return r
    if not pv or not pv["ok"]:
        r.update(ok=False, fallo="fórmula inválida: " + "; ".join(pv["problems"] if pv else ["sin fórmula"]))
        return r
    got = res["op"].apply(df)[res["op"].column].to_list()
    exp = case["esperado"]["valores"]
    tol = case["esperado"].get("tolerancia_relativa", 0.001)
    bad = [i + 1 for i, (g, e) in enumerate(zip(got, exp)) if not same(g, e, tol)]
    if len(got) != len(exp):
        bad = bad or [-1]
    r["ok"] = not bad
    if bad:
        i = bad[0] - 1
        r["fallo"] = (f"{len(bad)} filas distintas (p. ej. fila {bad[0]}: sale {got[i]!r}, se esperaba {exp[i]!r})"
                      if i >= 0 else "número de filas distinto")
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("lote")
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default="resultados.json")
    args = ap.parse_args()
    base = Path(args.lote)
    cases = json.loads((base / "casos.json").read_text(encoding="utf-8"))
    if args.only:
        keep = set(args.only.split(","))
        cases = [c for c in cases if c["id"] in keep]
    client = LLMClient(Settings.load())
    cache: dict = {}
    results = []
    for c in cases:
        r = run_case(client, base, c, cache)
        results.append(r)
        mark = "✔" if r["ok"] else "✘"
        print(f"{mark} {r['id']} [{c['tipo']}] {r.get('formula', r.get('accion'))} {r.get('fallo', '')}", flush=True)
    ok = sum(r["ok"] for r in results)
    print(f"\n{ok}/{len(results)} = {100 * ok / max(len(results), 1):.1f}%")
    (base / args.out).write_text(json.dumps({"aciertos": ok, "total": len(results), "casos": results},
                                            ensure_ascii=False, indent=1, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
