"""Tamaños del efecto y su etiqueta de magnitud.

Umbrales fijos (pendiente de que jorge confirme si prefiere otros de su asignatura):
- d de Cohen, g de Hedges, d_z: 0,2 / 0,5 / 0,8 (Cohen, 1988)
- r, ρ, r biserial de rangos, r de rangos con signo: 0,1 / 0,3 / 0,5 (Cohen, 1988)
- η², ω², ε²: 0,01 / 0,06 / 0,14 (Cohen, 1988)
- W de Kendall: 0,1 / 0,3 / 0,5
- V de Cramér: los de w (0,1 / 0,3 / 0,5) divididos por √(min(filas, columnas) − 1) (Cohen, 1988)
- odds ratio: 1,68 / 3,47 / 6,71 (Chen, Cohen y Chen, 2010), simétrico para OR < 1
- h de Cohen (proporciones): 0,2 / 0,5 / 0,8
"""

from __future__ import annotations

import math

import numpy as np

UMBRALES = {
    "d": (0.2, 0.5, 0.8),
    "r": (0.1, 0.3, 0.5),
    "eta2": (0.01, 0.06, 0.14),
    "w_kendall": (0.1, 0.3, 0.5),
    "or": (1.68, 3.47, 6.71),
    "h": (0.2, 0.5, 0.8),
}

NOMBRES_MAGNITUD = ("despreciable", "pequeño", "mediano", "grande")


def magnitud(tipo: str, valor: float, *, gl_cramer: int = 1) -> str | None:
    if valor is None or not np.isfinite(valor):
        return None
    v = abs(valor)
    if tipo == "or":
        v = max(valor, 1 / valor) if valor > 0 else math.inf
        cortes = UMBRALES["or"]
    elif tipo == "cramer":
        k = math.sqrt(max(gl_cramer, 1))
        cortes = tuple(c / k for c in UMBRALES["r"])
    else:
        cortes = UMBRALES[tipo]
    i = sum(v >= c for c in cortes)
    return NOMBRES_MAGNITUD[i]


def hedges_g(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """g de Hedges (d con corrección de sesgo), y su IC 95 % aproximado (Hedges y Olkin)."""
    n1, n2 = len(a), len(b)
    sp = math.sqrt(((n1 - 1) * np.var(a, ddof=1) + (n2 - 1) * np.var(b, ddof=1)) / (n1 + n2 - 2))
    if sp == 0:
        return math.nan, math.nan, math.nan
    d = (np.mean(a) - np.mean(b)) / sp
    j = 1 - 3 / (4 * (n1 + n2) - 9)
    g = d * j
    se = math.sqrt((n1 + n2) / (n1 * n2) + g**2 / (2 * (n1 + n2)))
    return float(g), float(g - 1.96 * se), float(g + 1.96 * se)


def g_de(a: np.ndarray, b: np.ndarray) -> float:
    return hedges_g(a, b)[0]


def d_z(dif: np.ndarray) -> tuple[float, float, float]:
    """d_z para datos pareados: media de las diferencias / su desviación típica, IC aproximado."""
    n = len(dif)
    sd = np.std(dif, ddof=1)
    if sd == 0:
        return math.nan, math.nan, math.nan
    dz = float(np.mean(dif) / sd)
    se = math.sqrt(1 / n + dz**2 / (2 * n))
    return dz, dz - 1.96 * se, dz + 1.96 * se


def eta_omega(grupos: list[np.ndarray]) -> tuple[float, float]:
    todos = np.concatenate(grupos)
    media = todos.mean()
    ss_ent = sum(len(g) * (g.mean() - media) ** 2 for g in grupos)
    ss_tot = float(((todos - media) ** 2).sum())
    k, n = len(grupos), len(todos)
    if ss_tot == 0:
        return math.nan, math.nan
    ms_dentro = (ss_tot - ss_ent) / (n - k)
    eta2 = ss_ent / ss_tot
    omega2 = (ss_ent - (k - 1) * ms_dentro) / (ss_tot + ms_dentro)
    return float(eta2), float(max(omega2, 0.0))


def eta2(grupos: list[np.ndarray]) -> float:
    return eta_omega(grupos)[0]


def rango_biserial(a: np.ndarray, b: np.ndarray) -> float:
    """r biserial de rangos (Kerby): P(a > b) − P(a < b)."""
    from scipy import stats

    u = stats.mannwhitneyu(a, b, alternative="two-sided").statistic
    return float(2 * u / (len(a) * len(b)) - 1)


def epsilon2(grupos: list[np.ndarray]) -> float:
    from scipy import stats

    n = sum(len(g) for g in grupos)
    h = stats.kruskal(*grupos).statistic
    return float(h * (n + 1) / (n**2 - 1))


def rango_signo(dif: np.ndarray) -> float:
    """r de rangos con signo (biserial de pares): (R+ − R−) / (R+ + R−), sin diferencias cero."""
    from scipy import stats

    d = dif[dif != 0]
    if len(d) == 0:
        return math.nan
    r = stats.rankdata(np.abs(d))
    mas, menos = r[d > 0].sum(), r[d < 0].sum()
    return float((mas - menos) / (mas + menos))


def cramer_v(tabla: np.ndarray) -> float:
    from scipy import stats

    tabla = np.asarray(tabla, dtype=float)
    n = tabla.sum()
    k = min(tabla.shape) - 1
    if n == 0 or k == 0:
        return math.nan
    chi2 = stats.chi2_contingency(tabla, correction=False).statistic
    return float(math.sqrt(chi2 / (n * k)))


def h_cohen(p1: float, p2: float) -> float:
    return 2 * math.asin(math.sqrt(p1)) - 2 * math.asin(math.sqrt(p2))


def ic_rango_biserial(rb: float, n1: int, n2: int) -> tuple[float, float, str]:
    """IC analítico de la r biserial de rangos vía el AUC (Hanley y McNeil, 1982): r = 2·AUC − 1."""
    auc = (rb + 1) / 2
    q1, q2 = auc / (2 - auc), 2 * auc**2 / (1 + auc)
    se = math.sqrt(max(auc * (1 - auc) + (n1 - 1) * (q1 - auc**2) + (n2 - 1) * (q2 - auc**2), 0) / (n1 * n2))
    lo, hi = max(auc - 1.96 * se, 0), min(auc + 1.96 * se, 1)
    return 2 * lo - 1, 2 * hi - 1, "analítico (Hanley y McNeil)"


def rango_biserial_vec(x: np.ndarray, y: np.ndarray, axis: int = -1) -> np.ndarray:
    """r biserial de rangos vectorizada (para el bootstrap): 2·U/(n1·n2) − 1, con U por suma de rangos."""
    from scipy import stats

    x, y = np.moveaxis(np.asarray(x), axis, -1), np.moveaxis(np.asarray(y), axis, -1)
    n1, n2 = x.shape[-1], y.shape[-1]
    r = stats.rankdata(np.concatenate([x, y], axis=-1), axis=-1)
    u = r[..., :n1].sum(axis=-1) - n1 * (n1 + 1) / 2
    return 2 * u / (n1 * n2) - 1


def spearman_vec(x: np.ndarray, y: np.ndarray, axis: int = -1) -> np.ndarray:
    """ρ de Spearman vectorizada: Pearson de los rangos a lo largo de `axis`."""
    from scipy import stats

    rx, ry = stats.rankdata(x, axis=axis), stats.rankdata(y, axis=axis)
    rx = rx - rx.mean(axis=axis, keepdims=True)
    ry = ry - ry.mean(axis=axis, keepdims=True)
    return (rx * ry).sum(axis=axis) / np.sqrt((rx**2).sum(axis=axis) * (ry**2).sum(axis=axis))


def rango_signo_vec(d: np.ndarray, axis: int = -1) -> np.ndarray:
    from scipy import stats

    d = np.moveaxis(np.asarray(d, dtype=float), axis, -1)
    r = stats.rankdata(np.abs(d), axis=-1)
    r = np.where(d == 0, 0, r)  # los ceros no cuentan (aproximación: no se re-rankea sin ellos)
    mas = np.where(d > 0, r, 0).sum(axis=-1)
    menos = np.where(d < 0, r, 0).sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (mas - menos) / (mas + menos)
