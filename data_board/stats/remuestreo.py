"""Bootstrap y permutación: método transversal del motor.

Da intervalos donde no hay fórmula cerrada fiable (mediana, cuantiles, efectos de rangos, V de Cramér...) o
cuando fallan los supuestos. Siempre con semilla reproducible. Con n grande se bajan los remuestreos para no
pasar de unos 3 s por test.
"""

from __future__ import annotations

import warnings
from typing import Callable, Sequence

import numpy as np
from scipy import stats

B_DEFECTO = 9999
B_GRANDE = 2000
N_GRANDE = 1000  # por encima, B_GRANDE remuestreos


def n_remuestreos(n: int) -> int:
    return B_DEFECTO if n <= N_GRANDE else B_GRANDE


def metodo_texto(b: int, metodo: str = "BCa") -> str:
    return f"bootstrap {metodo}, B = {b}"


def ic(estadistico: Callable[..., float], muestras: Sequence[np.ndarray], seed: int, *, nivel: float = 0.95,
       emparejado: bool = False, vectorizado: bool = False, b: int | None = None,
       metodo: str = "BCa") -> tuple[float, float, str] | None:
    """IC bootstrap de `estadistico(*muestras)`. `emparejado` remuestrea las filas a la vez (pares x, y).
    Devuelve (lo, hi, descripción del método) o None si no se puede (muestra degenerada)."""
    n = max(len(m) for m in muestras)
    if n < 3:
        return None
    total = sum(len(m) for m in muestras)
    if metodo == "BCa" and total > 2000:
        metodo = "percentile"  # BCa necesita un jackknife de n evaluaciones: lento o demasiada memoria
    if metodo == "BCa" and len(muestras) > 1 and not emparejado:
        # con varias muestras independientes, el BCa de scipy infra-cubre (93 % en la simulación del banco);
        # el percentil da el 94,5 %
        metodo = "percentile"
    b = b or n_remuestreos(total)
    rng = np.random.default_rng(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            res = stats.bootstrap(tuple(muestras), estadistico, n_resamples=b, confidence_level=nivel,
                                  method=metodo, paired=emparejado, vectorized=vectorizado, rng=rng)
        except Exception:
            if metodo != "percentile":
                return ic(estadistico, muestras, seed, nivel=nivel, emparejado=emparejado,
                          vectorizado=vectorizado, b=b, metodo="percentile")
            return None
    lo, hi = float(res.confidence_interval.low), float(res.confidence_interval.high)
    if not (np.isfinite(lo) and np.isfinite(hi)):
        if metodo != "percentile":
            return ic(estadistico, muestras, seed, nivel=nivel, emparejado=emparejado, vectorizado=vectorizado,
                      b=b, metodo="percentile")
        return None
    return lo, hi, metodo_texto(b, "BCa" if metodo == "BCa" else "percentil")


def ic_filas(estadistico: Callable[[np.ndarray], float], filas: int, seed: int, *, nivel: float = 0.95,
             b: int | None = None) -> tuple[float, float, str] | None:
    """Bootstrap percentil remuestreando índices de fila; para estadísticos sobre varias columnas a la vez
    (V de Cramér, η² con grupos...). `estadistico` recibe el vector de índices."""
    if filas < 3:
        return None
    b = b or min(n_remuestreos(filas), B_GRANDE)
    rng = np.random.default_rng(seed)
    vals = np.empty(b)
    for i in range(b):
        vals[i] = estadistico(rng.integers(0, filas, size=filas))
    vals = vals[np.isfinite(vals)]
    if len(vals) < b * 0.9:
        return None
    a = (1 - nivel) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a)), metodo_texto(b, "percentil")


def ic_estratificado(estadistico: Callable[[list[np.ndarray]], float], grupos: list[np.ndarray], seed: int, *,
                     nivel: float = 0.95, b: int | None = None) -> tuple[float, float, str] | None:
    """Bootstrap percentil remuestreando dentro de cada grupo (mantiene los tamaños)."""
    n = sum(len(g) for g in grupos)
    b = b or min(n_remuestreos(n), B_GRANDE)
    if n > 20000:
        b = min(b, 300)
    rng = np.random.default_rng(seed)
    vals = np.empty(b)
    for i in range(b):
        vals[i] = estadistico([g[rng.integers(0, len(g), size=len(g))] for g in grupos])
    vals = vals[np.isfinite(vals)]
    if len(vals) < b * 0.9:
        return None
    a = (1 - nivel) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a)), metodo_texto(b, "percentil")


def permutacion(estadistico: Callable[..., float], muestras: Sequence[np.ndarray], seed: int, *,
                tipo: str = "independent", alternativa: str = "two-sided", b: int = 9999,
                vectorizado: bool = False) -> tuple[float, float]:
    """Test de permutación: (estadístico observado, p-valor)."""
    rng = np.random.default_rng(seed)
    res = stats.permutation_test(tuple(muestras), estadistico, permutation_type=tipo, n_resamples=b,
                                 alternative=alternativa, rng=rng, vectorized=vectorizado)
    return float(res.statistic), float(res.pvalue)


def dif_medias(x: np.ndarray, y: np.ndarray, axis: int = -1) -> np.ndarray:
    """Diferencia de medias vectorizada (para bootstrap y permutación rápidos)."""
    return np.mean(x, axis=axis) - np.mean(y, axis=axis)


def ic_epsilon2(grupos: list[np.ndarray], seed: int, *, nivel: float = 0.95, b: int = 1000
                ) -> tuple[float, float, str] | None:
    """Bootstrap estratificado de ε² (Kruskal-Wallis) sin reordenar en cada remuestreo: se ordena una vez y
    cada remuestreo se expresa como multiplicidades de los datos originales, así los rangos medios salen de
    sumas acumuladas en O(n)."""
    todos = np.concatenate(grupos)
    etiqueta = np.concatenate([np.full(len(g), i) for i, g in enumerate(grupos)])
    orden = np.argsort(todos, kind="stable")
    v, lab = todos[orden], etiqueta[orden]
    n, k = len(v), len(grupos)
    # bloques de valores repetidos en los datos originales
    nuevo_bloque = np.r_[True, v[1:] != v[:-1]]
    bloque = np.cumsum(nuevo_bloque) - 1
    nb = bloque[-1] + 1
    pos = [np.flatnonzero(lab == i) for i in range(k)]
    rng = np.random.default_rng(seed)
    vals = np.empty(b)
    for it in range(b):
        w = np.zeros(n)
        for p in pos:
            w += np.bincount(p[rng.integers(0, len(p), size=len(p))], minlength=n)
        wb = np.bincount(bloque, weights=w, minlength=nb)
        fin = np.cumsum(wb)
        rango_bloque = fin - wb + (wb + 1) / 2  # rango medio de cada bloque de empates
        r = rango_bloque[bloque]
        suma = np.bincount(lab, weights=w * r, minlength=k)
        cuenta = np.bincount(lab, weights=w, minlength=k)
        empates = (wb**3 - wb).sum()
        h = 12 / (n * (n + 1)) * (suma**2 / cuenta).sum() - 3 * (n + 1)
        corr = 1 - empates / (n**3 - n)
        h = h / corr if corr > 0 else np.nan
        vals[it] = h * (n + 1) / (n**2 - 1)
    vals = vals[np.isfinite(vals)]
    if len(vals) < b * 0.9:
        return None
    a = (1 - nivel) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a)), metodo_texto(b, "percentil")


def ic_mediana(v: np.ndarray, seed: int, *, nivel: float = 0.95) -> tuple[float, float, str] | None:
    """IC de la mediana: bootstrap con n ≤ 1000; con más, el intervalo por estadísticos de orden (binomial,
    sin supuestos de distribución), que con n grande coincide con el bootstrap y es instantáneo."""
    n = len(v)
    if n < 3:
        return None
    if n <= 1000:
        return ic(np.median, (v,), seed, nivel=nivel, vectorizado=True)
    x = np.sort(v)
    a = (1 - nivel) / 2
    j = int(stats.binom.ppf(a, n, 0.5))
    k = int(stats.binom.isf(a, n, 0.5))
    return float(x[max(j - 1, 0)]), float(x[min(k, n - 1)]), "estadísticos de orden (binomial)"
