"""Tablas que necesitan los gráficos de la vista de modelo y que no salen directas del ajuste.

Todo se calcula aquí (código), no en el navegador ni en Qwen: curvas de efecto parcial, ROC y calibración con
las predicciones fuera de muestra, matriz de confusión, residuos agrupados y rootograma.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy import stats

from .ajuste import Ajuste
from .catalogo import BINARIA, PUNTOS_PREDICCION
from .diseno import Diseno
from .spec import SpecModelo

MAX_EFECTOS = 6


def efectos_parciales(a: Ajuste, dis: Diseno, s: SpecModelo, sub: pl.DataFrame, nivel: float) -> list[dict]:
    """Curva (o puntos por nivel) de la media predicha al mover un predictor con el resto en su valor típico."""
    out = []
    tipicos: dict = {}
    for p in s.predictores:
        tipicos[p.col] = dis.niveles[p.col][0] if p.tipo == "categorica" else float(sub[p.col].cast(pl.Float64).mean())
    if s.exposicion:
        tipicos[s.exposicion] = float(sub[s.exposicion].cast(pl.Float64).median())
    for p in s.predictores[:MAX_EFECTOS]:
        if p.tipo == "categorica":
            valores = list(dis.niveles[p.col])
        else:
            lo, hi = dis.rango[p.col]
            valores = np.linspace(lo, hi, PUNTOS_PREDICCION).tolist()
        filas = [{**tipicos, p.col: v} for v in valores]
        nuevo = pl.DataFrame({c: [f[c] for f in filas] for c in filas[0]}, strict=False)
        for q in s.predictores:
            if q.tipo == "categorica":
                nuevo = nuevo.with_columns(pl.col(q.col).cast(pl.String))
        X, _, off, ok = dis.matriz(nuevo, con_respuesta=False)
        if not ok.all():
            continue
        pz = a.predecir(X, off, nivel)
        out.append({"col": p.col, "tipo": p.tipo, "x": valores, "media": pz["media"].tolist(),
                    "ic_inf": pz["ic_inf"].tolist(), "ic_sup": pz["ic_sup"].tolist(),
                    "fijados": {c: v for c, v in tipicos.items() if c != p.col}})
    return out


def roc(y: np.ndarray, p: np.ndarray, max_puntos: int = 200) -> dict:
    orden = np.argsort(-p, kind="mergesort")
    y, p = y[orden], p[orden]
    distintos = np.r_[np.flatnonzero(np.diff(p)), len(p) - 1]
    tp = np.cumsum(y)[distintos]
    fp = (distintos + 1) - tp
    P, N = max(1.0, y.sum()), max(1.0, len(y) - y.sum())
    tpr, fpr, umbral = np.r_[0, tp / P], np.r_[0, fp / N], np.r_[1.0, p[distintos]]
    if len(tpr) > max_puntos:
        idx = np.unique(np.linspace(0, len(tpr) - 1, max_puntos).round().astype(int))
        tpr, fpr, umbral = tpr[idx], fpr[idx], umbral[idx]
    j = tpr - fpr
    k = int(np.argmax(j))
    return {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "umbral": umbral.tolist(),
            "youden": {"umbral": float(umbral[k]), "fpr": float(fpr[k]), "tpr": float(tpr[k])}}


def calibracion(y: np.ndarray, p: np.ndarray, grupos: int = 10) -> list[dict]:
    """Deciles de probabilidad predicha: media predicha frente a proporción observada con IC de Wilson."""
    if len(y) < 2 * grupos:
        grupos = max(2, len(y) // 5)
    cortes = np.quantile(p, np.linspace(0, 1, grupos + 1))
    idx = np.clip(np.searchsorted(cortes, p, side="right") - 1, 0, grupos - 1)
    z = stats.norm.ppf(0.975)
    out = []
    for g in range(grupos):
        m = idx == g
        n = int(m.sum())
        if n == 0:
            continue
        k = float(y[m].sum())
        ph = k / n
        den = 1 + z**2 / n
        centro = (ph + z**2 / (2 * n)) / den
        rad = z * np.sqrt(ph * (1 - ph) / n + z**2 / (4 * n * n)) / den
        out.append({"predicho": float(p[m].mean()), "observado": ph, "ic": [float(centro - rad), float(centro + rad)], "n": n})
    return out


def confusion(y: np.ndarray, p: np.ndarray, umbral: float = 0.5) -> dict:
    c = p >= umbral
    return {"umbral": umbral, "vp": int(np.sum(c & (y == 1))), "fp": int(np.sum(c & (y == 0))),
            "fn": int(np.sum(~c & (y == 1))), "vn": int(np.sum(~c & (y == 0)))}


def residuos_agrupados(a: Ajuste) -> list[dict]:
    """Residuos agrupados por probabilidad ajustada (Gelman y Hill): media del residuo ± 2 errores típicos."""
    p, y = a.ajustados, a.y
    nb = int(np.clip(np.sqrt(len(y)), 5, 40))
    orden = np.argsort(p)
    out = []
    for trozo in np.array_split(orden, nb):
        if len(trozo) == 0:
            continue
        pm = float(p[trozo].mean())
        r = y[trozo] - p[trozo]
        out.append({"ajustado": pm, "residuo": float(r.mean()), "lim": float(2 * np.sqrt(max(pm * (1 - pm), 1e-12) / len(trozo))),
                    "n": int(len(trozo))})
    return out


def rootograma(a: Ajuste) -> dict | None:
    """Rootograma colgante: √frecuencia esperada (curva) y barras observadas colgando de ella."""
    if a.modelo not in ("poisson", "binomial_negativa"):
        return None
    y, mu = a.y.astype(int), a.ajustados
    tope = int(min(max(np.quantile(y, 0.99), 5), 60))
    k = np.arange(tope + 1)
    if a.modelo == "poisson":
        esperado = stats.poisson.pmf(k[:, None], mu[None, :]).sum(axis=1)
    else:
        th = a.theta
        esperado = stats.nbinom.pmf(k[:, None], th, (th / (th + mu))[None, :]).sum(axis=1)
    observado = np.bincount(np.clip(y, 0, tope + 1), minlength=tope + 2)[: tope + 1]
    return {"k": k.tolist(), "esperado": esperado.tolist(), "observado": observado.tolist(), "tope": tope}


def todas(a: Ajuste, dis: Diseno, s: SpecModelo, sub: pl.DataFrame, nivel: float, tipo: str,
          pred_fuera: dict | None) -> dict:
    t: dict = {"efectos": efectos_parciales(a, dis, s, sub, nivel), "n_coeficientes": int(a.X.shape[1])}
    if tipo == BINARIA:
        t["residuos_agrupados"] = residuos_agrupados(a)
        if pred_fuera is not None and len(np.unique(pred_fuera["y"])) == 2:
            y, p = np.asarray(pred_fuera["y"]), np.clip(np.asarray(pred_fuera["mu"]), 0, 1)
            t["roc"], t["calibracion"], t["confusion"] = roc(y, p), calibracion(y, p), confusion(y, p)
            t["roc"]["fuera_de_muestra"] = True
        else:  # sin validación: con las predicciones en la muestra (se dice en la tarjeta)
            t["roc"], t["calibracion"], t["confusion"] = (roc(a.y, a.ajustados), calibracion(a.y, a.ajustados),
                                                          confusion(a.y, a.ajustados))
            t["roc"]["fuera_de_muestra"] = False
    rg = rootograma(a)
    if rg:
        t["rootograma"] = rg
    return t
