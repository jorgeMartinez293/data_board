"""Selección de variables hacia atrás por AIC, como `step(direction = "backward")` de R.

Respeta la marginalidad: un predictor que forma parte de una interacción no se quita mientras la
interacción siga. Una categórica sale entera (todas sus ficticias). Se trabaja siempre sobre las mismas
filas (las completas para el modelo inicial), igual que R.
"""

from __future__ import annotations

import copy

import polars as pl

from ..stats.errores import NoAplica
from .ajuste import ajustar
from .diseno import Diseno
from .spec import SpecModelo


def _aic(df: pl.DataFrame, spec: SpecModelo, tipo_resp: str, modelo: str) -> float:
    d = Diseno.aprender(df, spec, tipo_resp)
    X, y, off, _ = d.matriz(df)
    return ajustar(modelo, X, y, d.nombres, off).aic


def _quitar(spec: SpecModelo, termino: str) -> SpecModelo:
    s = copy.deepcopy(spec)
    if ":" in termino:
        a, b = termino.split(":", 1)
        s.interacciones = [par for par in s.interacciones if par != [a, b]]
    else:
        s.predictores = [p for p in s.predictores if p.col != termino]
    return s


def _quitables(spec: SpecModelo) -> list[str]:
    en_inter = {c for par in spec.interacciones for c in par}
    out = [f"{a}:{b}" for a, b in spec.interacciones]
    out += [p.col for p in spec.predictores if p.col not in en_inter]
    return out


def hacia_atras(df: pl.DataFrame, spec: SpecModelo, tipo_resp: str, modelo: str) -> tuple[SpecModelo, list[dict]]:
    actual = copy.deepcopy(spec)
    aic_actual = _aic(df, actual, tipo_resp, modelo)
    pasos = [{"quitado": None, "aic": aic_actual}]
    while True:
        mejor, mejor_aic = None, aic_actual
        for t in _quitables(actual):
            cand = _quitar(actual, t)
            try:
                a = _aic(df, cand, tipo_resp, modelo)
            except NoAplica:
                continue
            if a < mejor_aic - 1e-9:
                mejor, mejor_aic = t, a
        if mejor is None:
            return actual, pasos
        actual = _quitar(actual, mejor)
        aic_actual = mejor_aic
        pasos.append({"quitado": mejor, "aic": aic_actual})
