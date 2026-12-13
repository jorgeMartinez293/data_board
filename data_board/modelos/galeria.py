"""Galería de la vista de modelo: una página HTML autocontenida con todos los gráficos de varios modelos.

    uv run python -m data_board.modelos.galeria                       # datos de ejemplo
    uv run python -m data_board.modelos.galeria ventas.csv --respuesta importe --abrir
    uv run python -m data_board.modelos.galeria --series --abrir      # series temporales de ejemplo
    uv run python -m data_board.modelos.galeria ventas.csv --respuesta importe --fecha dia --abrir

Cada modelo es una fila con su conclusión y su juego completo de gráficos (sin descarte), y al final una
comparación con los candidatos en columnas. Es una herramienta de revisión, como la de la etapa 7.
"""

from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path

import numpy as np
import polars as pl

from ..stats.galeria import TAMANOS, html
from ..stats.multiplicidad import Familia
from .graficos import vista_comparacion, vista_modelo
from .motor import Almacen, ejecutar_modelo


def datos_demo(n: int = 400, semilla: int = 11) -> pl.DataFrame:
    rng = np.random.default_rng(semilla)
    temp = rng.normal(22, 6, n)
    zona = rng.choice(["Centro", "Norte", "Sur"], n)
    pob = rng.uniform(2000, 9000, n)
    ez = np.select([zona == "Norte", zona == "Sur"], [0.35, -0.25], 0)
    mu = np.exp(-6.5 + 0.06 * temp + ez + np.log(pob))
    return pl.DataFrame({
        "temperatura": temp, "zona": zona, "poblacion": pob,
        "incidencias": rng.negative_binomial(4, 4 / (4 + mu)),
        "baja": np.where(rng.random(n) < 1 / (1 + np.exp(-(-3.2 + 0.13 * temp + ez))), "sí", "no"),
        "gasto": 20 + 1.6 * temp + 6 * (zona == "Norte") + rng.normal(0, 0.25 * temp + 2, n),
        "tiempo_min": rng.gamma(3, np.exp(1.2 + 0.03 * temp + ez) / 3, n),
    })


PETICIONES_DEMO = [
    {"respuesta": "gasto", "predictores": ["temperatura", "zona"]},
    {"respuesta": "baja", "predictores": ["temperatura", "zona"]},
    {"respuesta": "incidencias", "predictores": ["temperatura", "zona"], "exposicion": "poblacion"},
    {"modo": "manual", "modelo": "gamma", "respuesta": "tiempo_min", "predictores": ["temperatura", "zona"]},
]
COMPARAR_DEMO = {"accion": "comparar", "respuesta": "incidencias", "exposicion": "poblacion",
                 "prediccion": {"variar": "temperatura"},
                 "candidatos": [{"modelo": "poisson", "predictores": ["temperatura", "zona"]},
                                {"modelo": "binomial_negativa", "predictores": ["temperatura", "zona"]}]}


def serie_demo(n: int = 132, semilla: int = 5) -> pl.DataFrame:
    """Mensual con tendencia, estacionalidad que crece con el nivel y ruido AR(1)."""
    import datetime as dt

    rng = np.random.default_rng(semilla)
    t = np.arange(n)
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = 0.5 * e[i - 1] + rng.normal(0, 6)
    nivel = 200 + 1.8 * t
    ventas = nivel * (1 + 0.18 * np.sin(2 * np.pi * t / 12) + 0.08 * np.cos(4 * np.pi * t / 12)) + e
    temp = 15 + 8 * np.sin(2 * np.pi * (t - 3) / 12) + rng.normal(0, 1.5, n)
    meses = pl.Series("mes", [dt.date(2014 + (i // 12), 1 + i % 12, 1) for i in t])
    return pl.DataFrame({"mes": meses, "ventas": ventas, "temperatura": temp})


PETICIONES_SERIE = [
    {"respuesta": "ventas", "fecha": "mes"},
    {"modo": "manual", "modelo": "ets", "respuesta": "ventas", "fecha": "mes"},
    {"modo": "manual", "modelo": "tslm", "respuesta": "ventas", "fecha": "mes"},
    {"respuesta": "ventas", "fecha": "mes", "predictores": ["temperatura"]},
]
COMPARAR_SERIE = {"accion": "comparar", "respuesta": "ventas", "fecha": "mes",
                  "candidatos": [{"modelo": "auto_arima"}, {"modelo": "ets"}]}


def calcular(df: pl.DataFrame, peticiones: list[dict], comparar: dict | None = None) -> list[dict]:
    alm, fam = Almacen(), Familia()
    salida = []
    for p in peticiones:
        r = ejecutar_modelo(df, p, almacen=alm, familia=fam)
        v = vista_modelo(r)
        salida.append({"peticion": p, "estado": r.estado, "motivo": r.motivo, "test": r.id or "modelo",
                       "nombre": v.get("titulo") or "Modelo", "frase": v.get("frase", ""), "graficos": v["graficos"]})
    if comparar:
        c = ejecutar_modelo(df, comparar, almacen=alm)
        v = vista_comparacion(c)
        graficos = list(v.get("cabecera", []))
        for fila in v.get("filas", [])[:3]:
            graficos += [g for g in fila["celdas"] if g]
        salida.append({"peticion": comparar, "estado": c.estado, "motivo": c.motivo, "test": c.id or "comparar",
                       "nombre": "Comparación: " + " frente a ".join(k["nombre"] for k in v.get("columnas", [])),
                       "frase": v.get("frase", ""), "graficos": graficos})
    return salida


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Galería de la vista de modelo (etapa 8).")
    ap.add_argument("csv", nargs="?")
    ap.add_argument("--respuesta", help="columna a predecir (con CSV); modo automático")
    ap.add_argument("--fecha", help="columna de fechas (con CSV): modelo de series")
    ap.add_argument("--series", action="store_true", help="demo de series temporales")
    ap.add_argument("--salida", default="galeria_modelos.html")
    ap.add_argument("--tam", default="m", choices=list(TAMANOS))
    ap.add_argument("--abrir", action="store_true")
    a = ap.parse_args(argv)
    if a.csv:
        from ..profile import load_dataset

        df = load_dataset(a.csv).df
        if not a.respuesta:
            ap.error("con un CSV hace falta --respuesta")
        pet = {"respuesta": a.respuesta, **({"fecha": a.fecha} if a.fecha else {})}
        pets, comp, titulo = [pet], None, f"Modelos de {Path(a.csv).name}"
    elif a.series:
        df, pets, comp, titulo = serie_demo(), PETICIONES_SERIE, COMPARAR_SERIE, "Galería de series (datos de ejemplo)"
    else:
        df, pets, comp, titulo = datos_demo(), PETICIONES_DEMO, COMPARAR_DEMO, "Galería de modelos (datos de ejemplo)"
    res = calcular(df, pets, comp)
    out = Path(a.salida).resolve()
    out.write_text(html(res, titulo, a.tam), encoding="utf-8")
    print(f"{sum(r['estado'] == 'ok' for r in res)}/{len(res)} modelos, {sum(len(r['graficos']) for r in res)} gráficos → {out}")
    if a.abrir:
        webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()
