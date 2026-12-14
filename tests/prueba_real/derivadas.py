"""Cantidades derivadas entre columnas (diferencia, ratio, % de variación, total) con Qwen real.

Caso de jorge (14-dic): «¿Qué provincias tienen mayor diferencia entre garaje y vivienda?» dio dos gráficos con el mismo
título que solo mostraban la media de cada columna, sin ninguna resta. Aquí se mide si el plan crea UNA columna
calculada con las dos columnas y el gráfico la usa.

Se corre A MANO en el Mac, con Strata encendido:

    uv run python tests/prueba_real/derivadas.py                 # 5 repeticiones por caso, con respuesta
    uv run python tests/prueba_real/derivadas.py -n 3 --sin-respuesta --etiqueta base

Escribe ~/.data_board/prueba_derivadas/<fecha>-<etiqueta>.json con cada plan, la fórmula y la respuesta.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import traceback
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

from data_board.agent import ChartAgent
from data_board.formulas import bracket_columns, parse
from data_board.llm import LLMClient
from data_board.profile import load_dataset
from data_board.settings import Settings

DATOS = RAIZ / "examples" / "data"
RP = Path("~/.data_board/workspaces/20261214-215147-aa3980/data/RP_ComprvResid_2007-2t2026.limpio.csv").expanduser()

# (csv, petición, columnas que deben entrar en la fórmula (o varias opciones), operación, eje x esperado[, petición previa])
GV = [{"gar-pm2", "viv-pm2"}, {"gar-imp", "viv-imp"}]     # precio por m² o importe: las dos lecturas valen
CASOS = [
    ("rp", "¿Qué provincias tienen mayor diferencia entre garaje y vivienda?", GV, "-", "prv"),
    ("rp", "¿Qué provincias tienen mayor diferencia entre vivienda y trastero?", [{"tras-pm2", "viv-pm2"}, {"tras-imp", "viv-imp"}], "-", "prv"),
    ("rp", "¿En qué comunidades es más caro el m² de vivienda respecto al de garaje? Dame el ratio", {"gar-pm2", "viv-pm2"}, "/", "ca"),
    ("rp", "porcentaje de variación entre el precio del m² del trastero y el de la vivienda por comunidad", {"tras-pm2", "viv-pm2"}, "/", "ca"),
    ("rp", "compraventas totales por comunidad sumando viviendas, garajes y trasteros", {"viv-num", "gar-num", "tras-num"}, "+", "ca"),
    ("liga.csv", "¿qué equipos tienen mayor diferencia entre goles a favor y en contra?", {"goles_favor", "goles_contra"}, "-", "equipo"),
    ("liga.csv", "puntos por millón de presupuesto de cada equipo", {"puntos", "presupuesto_m"}, "/", "equipo"),
    # el caso real de jorge: con el gráfico de la pregunta anterior en el tablero y la conversación
    ("rp", "¿Qué provincias tienen mayor diferencia entre garaje y vivienda?", GV, "-", "prv",
     "precio medio vivienda por provincia"),
]


def _cols(node) -> set[str]:
    return {node.value} if node.kind == "col" else set().union(*(_cols(a) for a in node.args)) if node.args else set()


def _ys(t: dict) -> list[str]:
    y = t.get("y")
    return [y] if isinstance(y, str) else [c for c in y or [] if isinstance(c, str)]


def puntuar(plan, ds, cols: set[str], op: str, x: str) -> dict:
    """ok: hay un gráfico con eje x esperado cuya y es una columna calculada que usa esas columnas con esa operación;
    titulos: ningún par de gráficos comparte título; partes: algún gráfico pinta solo una de las columnas de origen."""
    formulas = {f["column"]: f["formula"] for f in (plan.dataset or ds).formulas}
    names = list((plan.dataset or ds).df.columns)

    def deriva(c: str, seen=()) -> set[str]:
        if c not in formulas or c in seen:
            return {c}
        try:
            used = _cols(parse(bracket_columns(formulas[c], names)))
        except Exception:
            return set()
        return set().union(*(deriva(u, (*seen, c)) for u in used))

    def tiene_op(c: str) -> bool:
        f = formulas.get(c, "")
        return op in f or any(tiene_op(u) for u in formulas if u != c and u in f)

    opciones = cols if isinstance(cols, list) else [cols]
    buenos = [t for t in plan.templates if isinstance(t, dict) and t.get("x") == x
              and any(y in formulas and any(o <= deriva(y) for o in opciones) and tiene_op(y) for y in _ys(t))]
    titulos = [t.get("title") for t in plan.templates if isinstance(t, dict)]
    partes = [t.get("title") for t in plan.templates if isinstance(t, dict) and _ys(t) and any(set(_ys(t)) <= o for o in opciones)]
    usada = next((y for t in buenos for y in _ys(t) if y in formulas), None)
    return {"ok": bool(buenos), "titulos_repetidos": len(titulos) != len(set(titulos)), "partes": partes,
            "formula": formulas.get(usada) if usada else None, "abs": bool(usada and re.search(r"\babs\(", formulas[usada])),
            "graficos": [{k: t.get(k) for k in ("type", "title", "x", "y", "agg", "sort")} for t in plan.templates if isinstance(t, dict)],
            "columnas": plan.columns}


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("-n", type=int, default=5)
    a.add_argument("--sin-respuesta", action="store_true")
    a.add_argument("--etiqueta", default="run")
    a.add_argument("--solo", type=int, nargs="*", help="índices de CASOS")
    args = a.parse_args()
    llm = LLMClient(Settings.load())
    salida = Path("~/.data_board/prueba_derivadas").expanduser()
    salida.mkdir(parents=True, exist_ok=True)
    fichero = salida / f"{time.strftime('%Y%m%d-%H%M')}-{args.etiqueta}.json"
    filas = []
    cache = {}
    casos = [(i, c) for i, c in enumerate(CASOS) if args.solo is None or i in args.solo]
    total = len(casos) * args.n
    k = 0
    for i, (csv, texto, cols, op, x, *previa) in casos:
        path = RP if csv == "rp" else DATOS / csv
        if not path.exists():
            print(f"falta {path}: salto el caso {i}")
            continue
        ds = cache.setdefault(str(path), load_dataset(path))
        for rep in range(args.n):
            k += 1
            t0 = time.time()
            fila = {"caso": i, "rep": rep, "texto": texto}
            try:
                agent = ChartAgent(llm, max_retries=2)
                tablero, ids = [], []
                if previa:
                    antes = agent.ask(previa[0], ds, [], None, [])
                    agent.analyze(previa[0], antes.dataset or ds, antes)
                    for j, t in enumerate(t for t in antes.templates if isinstance(t, dict)):
                        tablero.append(f'c{j + 1} [{t.get("type")}] {t.get("title")} (x={t.get("x")}, y={t.get("y")}) drawn for "{previa[0]}"')
                        ids.append(f"c{j + 1}")
                plan = agent.ask(texto, ds, tablero, None, ids)
                fila.update(puntuar(plan, ds, cols, op, x))
                fila["errores"] = plan.errors
                if not args.sin_respuesta:
                    out = agent.analyze(texto, plan.dataset or ds, plan)
                    fila["respuesta"] = out.message
            except Exception as exc:  # noqa: BLE001
                fila.update(ok=False, error=f"{type(exc).__name__}: {exc}", traza=traceback.format_exc()[-800:])
            fila["s"] = round(time.time() - t0, 1)
            filas.append(fila)
            print(f"[{k}/{total}] caso {i} rep {rep}: {'OK ' if fila.get('ok') else 'MAL'} {fila.get('formula')} "
                  f"titulos_rep={fila.get('titulos_repetidos')} partes={fila.get('partes')} {fila['s']} s", flush=True)
            fichero.write_text(json.dumps(filas, ensure_ascii=False, indent=1))
    print("\nResumen")
    for i, (csv, texto, *_r) in casos:
        f = [r for r in filas if r["caso"] == i]
        if f:
            print(f"  {i}. {sum(r.get('ok', False) for r in f)}/{len(f)} ok · abs {sum(r.get('abs', False) for r in f)} · "
                  f"títulos repetidos {sum(r.get('titulos_repetidos', False) for r in f)} · {texto}")
    print(f"  TOTAL {sum(r.get('ok', False) for r in filas)}/{len(filas)}  -> {fichero}")


if __name__ == "__main__":
    main()
