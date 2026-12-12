"""Descripción de una variable: medidas, IC y atípicos."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
from scipy import stats

from . import formato as F
from . import remuestreo as R
from .comun import Peticion, muestra_info, nuevo
from .datos import PUNTOS_GRAFICO, Contexto, muestra, numerica, semilla
from .errores import NoAplica
from .resultado import Intervalo, ResultadoTest


def atipicos(a: np.ndarray) -> dict:
    """Dos reglas: Tukey (1,5 × IQR) y z robusta con MAD (|z| > 3,5)."""
    q1, q3 = np.quantile(a, [0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    tukey = (a < lo) | (a > hi)
    med = np.median(a)
    mad = np.median(np.abs(a - med)) * 1.4826
    z = np.zeros_like(a) if mad == 0 else (a - med) / mad
    robusto = np.abs(z) > 3.5
    orden = np.argsort(-np.abs(z))[:20]
    top = [{"valor": float(a[i]), "z_robusta": float(z[i]), "tukey": bool(tukey[i]), "mad": bool(robusto[i])}
           for i in orden if tukey[i] or robusto[i]]
    return {"tukey": int(tukey.sum()), "mad": int(robusto.sum()), "limites_tukey": [float(lo), float(hi)],
            "top": top}


def describir(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    if not pet.col:
        raise NoAplica("Falta la columna a describir (`col`).")
    a, nulos = numerica(df, pet.col)
    if len(a) < 3:
        raise NoAplica(f"«{pet.col}» tiene menos de 3 valores numéricos.")
    r = nuevo(pet, ctx, columnas={"valor": pet.col})
    seed = semilla(ctx.fichero_hash, "describir", pet.col)
    n = len(a)
    media, de = float(a.mean()), float(a.std(ddof=1))
    q = np.quantile(a, [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1])
    r.extra = {
        "n": n, "media": media, "de": de, "mediana": float(q[3]), "min": float(q[0]), "max": float(q[6]),
        "q1": float(q[2]), "q3": float(q[4]), "p5": float(q[1]), "p95": float(q[5]), "iqr": float(q[4] - q[2]),
        "asimetria": float(stats.skew(a)), "curtosis_exceso": float(stats.kurtosis(a)),
        "cv": float(de / media) if media else None, "atipicos": atipicos(a),
    }
    muestra_info(r, n, None, None, nulos)
    # IC de la media (t), con n ≥ 10
    if n >= 10:
        se = de / math.sqrt(n)
        t = stats.t.ppf(0.975, n - 1)
        r.ic = Intervalo("media", media, [media - t * se, media + t * se], metodo="t de Student")
    # IC bootstrap de mediana y desviación típica (sobre como mucho 5000 datos)
    m, hubo = muestra(a, 5000, seed)
    med_ic = R.ic_mediana(a, seed)
    if med_ic:
        r.intervalos.append(Intervalo("mediana", float(q[3]), [med_ic[0], med_ic[1]], metodo=med_ic[2]))
    de_ic = R.ic(lambda x: np.std(x, ddof=1), (m,), seed + 1)
    if de_ic:
        r.intervalos.append(Intervalo("desviación típica", de, [de_ic[0], de_ic[1]], metodo=de_ic[2]))
    if hubo:
        r.avisos.append(f"Los IC bootstrap usan una muestra reproducible de {F.num(len(m))} valores.")
    at = r.extra["atipicos"]
    r.texto.update({
        "media": F.num(media) + (" " + F.ic(*r.ic.ic) if r.ic else ""),
        "mediana": F.num(q[3]) + (" " + F.ic(med_ic[0], med_ic[1]) if med_ic else ""),
        "de": F.num(de), "rango": F.ic(q[0], q[6]),
        "asimetria": F.num(r.extra["asimetria"], 2), "curtosis": F.num(r.extra["curtosis_exceso"], 2),
        "atipicos": f"{at['tukey']} por la regla de Tukey, {at['mad']} por z robusta (MAD)",
    })
    r.conclusion = {"rechaza_h0": None, "plantilla": "descripcion",
                    "frase": (f"«{pet.col}» tiene media {r.texto['media']} y mediana {r.texto['mediana']}, con "
                              f"desviación típica {r.texto['de']}; {r.texto['atipicos']}.")}
    r.tablas = tablas_variable(a, seed)
    r.tablas["atipicos"] = at["top"]
    return r


def histograma(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bins de Freedman-Diaconis (como mucho 80; 30 si el IQR es 0)."""
    q1, q3 = np.quantile(a, [0.25, 0.75])
    cuentas, bordes = np.histogram(a, bins="fd" if q3 > q1 else 30)
    if len(cuentas) > 80:
        cuentas, bordes = np.histogram(a, bins=80)
    return cuentas, bordes


def tablas_variable(a: np.ndarray, seed: int) -> dict:
    """Tablas de los gráficos de una variable: histograma (con curva normal), caja, ECDF frente a la normal y
    una muestra de puntos. Las usan la descripción y los contrastes de una muestra."""
    cuentas, bordes = histograma(a)
    q = np.quantile(a, [0, 0.25, 0.5, 0.75, 1])
    iqr = q[3] - q[1]
    lim = [float(q[1] - 1.5 * iqr), float(q[3] + 1.5 * iqr)]
    dentro = a[(a >= lim[0]) & (a <= lim[1])]
    mu, sd = float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0
    xs = np.linspace(bordes[0], bordes[-1], 120)
    ancho = bordes[1] - bordes[0]
    puntos = muestra(a, PUNTOS_GRAFICO, seed + 7)[0]
    fuera = a[(a < lim[0]) | (a > lim[1])]
    return {
        "histograma": {"bordes": bordes.tolist(), "cuentas": cuentas.tolist()},
        "curva_normal": {"x": xs.tolist(), "y": (stats.norm.pdf(xs, mu, sd) * len(a) * ancho).tolist() if sd > 0
                         else [0.0] * len(xs)},
        "caja": {"min": float(q[0]), "q1": float(q[1]), "mediana": float(q[2]), "q3": float(q[3]), "max": float(q[4]),
                 "limites": lim, "bigote_lo": float(dentro.min()) if len(dentro) else float(q[1]),
                 "bigote_hi": float(dentro.max()) if len(dentro) else float(q[3]),
                 "atipicos": muestra(fuera, 200, seed + 8)[0].tolist(), "n_fuera": int(len(fuera))},
        "ecdf_normal": ecdf_contra(a, seed, lambda x: stats.norm.cdf(x, mu, sd) if sd > 0 else (x >= mu) * 1.0),
        "puntos": puntos.tolist(),
    }


def ecdf_contra(a: np.ndarray, seed: int, cdf, nombre: str = "normal") -> dict:
    """ECDF (como mucho 2000 puntos) frente a la función de distribución teórica, y la distancia máxima D."""
    x = np.sort(a)
    n = len(x)
    if n > PUNTOS_GRAFICO:
        idx = np.unique(np.linspace(0, n - 1, PUNTOS_GRAFICO).round().astype(int))
    else:
        idx = np.arange(n)
    emp = (np.arange(1, n + 1) / n)
    teo = np.asarray(cdf(x), dtype=float)
    d = float(np.max(np.maximum(np.abs(emp - teo), np.abs(emp - 1 / n - teo)))) if n else 0.0
    return {"x": x[idx].tolist(), "ecdf": emp[idx].tolist(), "teorica": teo[idx].tolist(), "d": d,
            "distribucion": nombre}
