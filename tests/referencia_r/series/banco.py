"""Banco de la fase S1: motor Python (statsforecast / statsmodels) frente a R (`forecast`) con rolling origin.

    uv run python tests/referencia_r/series/banco.py [--modelos auto_arima,ets] [--solo nombre,...]

Para cada serie y modelo se hace rolling origin (12 orígenes, ventana creciente, horizonte `horizonte_defecto`)
con los dos motores, reajustando la selección automática en cada origen. Guarda `resultados.json` y escribe un
resumen con la regla de la puerta a R: un modelo pasa a R si su MASE medio es más de un 5 % peor que el de R o
si falla en más del 2 % de los ajustes.

Necesita R con `forecast` y `jsonlite` (en la nube: apt install r-cran-forecast r-cran-jsonlite).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

AQUI = Path(__file__).parent
sys.path.insert(0, str(AQUI.parents[2]))

from data_board.modelos import series as S  # noqa: E402

UMBRAL_MASE = 0.05
UMBRAL_FALLOS = 0.02


def sinteticas() -> dict[str, dict]:
    """Series con verdad conocida (semilla fija)."""
    from statsmodels.tsa.arima_process import arma_generate_sample

    rng = np.random.default_rng(20261213)
    out = {}
    out["arma11_150"] = {"y": 50 + arma_generate_sample([1, -0.6], [1, 0.4], 150, scale=2,
                                                        distrvs=rng.standard_normal), "m": 1}
    out["ima_deriva_200"] = {"y": 100 + np.cumsum(0.3 + arma_generate_sample([1], [1, 0.5], 200,
                                                                             distrvs=rng.standard_normal)), "m": 1}
    t = np.arange(730)
    out["diaria_m7_730"] = {"y": 200 + 0.05 * t + 15 * np.sin(2 * np.pi * t / 7) + 8 * (t % 7 == 5)
                            + arma_generate_sample([1, -0.5], [1], 730, scale=5, distrvs=rng.standard_normal), "m": 7}
    t = np.arange(24 * 60)
    out["horaria_m24_1440"] = {"y": 50 + 20 * np.sin(2 * np.pi * (t - 6) / 24) ** 2
                               + arma_generate_sample([1, -0.7], [1], len(t), scale=3, distrvs=rng.standard_normal),
                               "m": 24}
    t = np.arange(52 * 6)
    out["semanal_m52_312"] = {"y": 1000 + 2 * t + 120 * np.cos(2 * np.pi * t / 52.18)
                              + rng.normal(0, 30, len(t)), "m": 52}
    t = np.arange(120)
    out["mensual_mult_120"] = {"y": (100 + 1.5 * t) * (1 + 0.25 * np.sin(2 * np.pi * t / 12))
                               * np.exp(rng.normal(0, 0.03, len(t))), "m": 12}
    t = np.arange(30)
    out["mensual_corta_30"] = {"y": 80 + 0.8 * t + 10 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 3, 30), "m": 12}
    t = np.arange(80)
    out["trimestral_80"] = {"y": 500 + 3 * t + np.tile([20, -10, 35, -45], 20) + rng.normal(0, 8, 80), "m": 4}
    return {k: {"y": np.asarray(v["y"], float).round(4).tolist(), "m": v["m"]} for k, v in out.items()}


def banco() -> dict[str, dict]:
    clas = json.loads((AQUI / "datos" / "clasicas.json").read_text())
    sint = sinteticas()
    (AQUI / "datos" / "sinteticas.json").write_text(json.dumps(sint))
    return {**clas, **sint}


def medir(nombre, d, modelo, motor) -> dict:
    y, m = np.asarray(d["y"], float), int(d["m"])
    h = S.horizonte_defecto(len(y), m)
    t0 = time.perf_counter()
    try:
        r = S.rolling(y, m, {"modelo": modelo}, h, motor=motor)
        met = r.metricas(y)
        met["descripciones"] = r.descripciones
        met["errores_ajuste"] = r.fallos[:3]
    except Exception as e:  # noqa: BLE001
        met = {"origenes": S.ORIGENES, "fallos": S.ORIGENES, "error": str(e)[:300]}
    met["segundos"] = round(time.perf_counter() - t0, 2)
    met["h"] = h
    return met


def resumen(res: dict) -> str:
    lineas = ["| modelo | series | MASE Python | MASE R | Python/R | media geom. de Python/R por serie | fallos Python | fallos R | s Python | s R | puerta |",
              "|---|---|---|---|---|---|---|---|---|---|---|"]
    detalle = []
    for modelo, por_serie in res.items():
        comunes = [n for n, v in por_serie.items() if "mase" in v.get("python", {}) and "mase" in v.get("r", {})]
        mp = np.mean([por_serie[n]["python"]["mase"] for n in comunes]) if comunes else float("nan")
        mr = np.mean([por_serie[n]["r"]["mase"] for n in comunes]) if comunes else float("nan")
        tot = sum(v["python"].get("origenes", 0) for v in por_serie.values())
        fp = sum(v["python"].get("fallos", 0) for v in por_serie.values())
        fr = sum(v["r"].get("fallos", 0) for v in por_serie.values())
        sp = sum(v["python"].get("segundos", 0) for v in por_serie.values())
        sr = sum(v["r"].get("segundos", 0) for v in por_serie.values())
        ratio = mp / mr if mr else float("nan")
        geo = float(np.exp(np.mean([np.log(por_serie[n]["python"]["mase"] / por_serie[n]["r"]["mase"])
                                    for n in comunes]))) if comunes else float("nan")
        puerta = "R" if (ratio > 1 + UMBRAL_MASE or (tot and fp / tot > UMBRAL_FALLOS)) else "Python"
        lineas.append(f"| {modelo} | {len(comunes)} | {mp:.3f} | {mr:.3f} | {ratio:.3f} | {geo:.3f} | {fp}/{tot} | {fr}/{tot} "
                      f"| {sp:.0f} | {sr:.0f} | {puerta} |")
        detalle.append(f"\n### {modelo}\n\n| serie | n | m | h | MASE Python | MASE R | Python/R | modelo Python (último) | modelo R (último) |\n|---|---|---|---|---|---|---|---|---|")
        for n, v in por_serie.items():
            p, r = v["python"], v["r"]
            rt = (p.get("mase", np.nan) / r["mase"]) if r.get("mase") else np.nan
            dp = next((x for x in reversed(p.get("descripciones") or []) if x), p.get("error", "—"))
            dr = next((x for x in reversed(r.get("descripciones") or []) if x), r.get("error", "—"))
            detalle.append(f"| {n} | {v['n']} | {v['m']} | {p.get('h')} | {p.get('mase', np.nan):.3f} | "
                           f"{r.get('mase', np.nan):.3f} | {rt:.3f} | {dp} | {dr} |")
    return "\n".join(lineas + detalle) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelos", default="auto_arima,ets")
    ap.add_argument("--solo", default="")
    a = ap.parse_args()
    datos = banco()
    if a.solo:
        datos = {k: v for k, v in datos.items() if k in a.solo.split(",")}
    destino = AQUI / "resultados.json"
    res = json.loads(destino.read_text()) if destino.exists() else {}
    for modelo in a.modelos.split(","):
        res.setdefault(modelo, {})
        for nombre, d in datos.items():
            fila = {"n": len(d["y"]), "m": d["m"]}
            for motor in ("python", "r"):
                fila[motor] = medir(nombre, d, modelo, motor)
            res[modelo][nombre] = fila
            p, r = fila["python"], fila["r"]
            print(f"{modelo:11s} {nombre:18s} py {p.get('mase', float('nan')):.3f} ({p['segundos']}s)  "
                  f"R {r.get('mase', float('nan')):.3f} ({r['segundos']}s)", flush=True)
            destino.write_text(json.dumps(res, indent=1))
    (AQUI / "resumen.md").write_text(resumen(res))
    print(resumen(res))


if __name__ == "__main__":
    main()
