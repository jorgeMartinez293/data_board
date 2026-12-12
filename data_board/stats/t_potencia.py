"""Potencia, tamaño muestral y efecto mínimo detectable.

No calcula la «potencia observada» (con el efecto estimado de los mismos datos): es una transformación del
p-valor y no aporta información. Sí calcula, con los n actuales, qué efecto se habría detectado con la
potencia pedida.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
from scipy import stats

from . import efectos as E
from . import formato as F
from .comun import Peticion, nuevo
from .datos import Contexto, grupos, numerica
from .errores import NoAplica
from .resultado import ResultadoTest

REFERENCIAS = {
    # id: (nombre, nombre del efecto, efectos pequeño/mediano/grande, n es por grupo)
    "t": ("t de dos grupos independientes", "d", (0.2, 0.5, 0.8), True),
    "t_pareada": ("t pareada o de una muestra", "d_z", (0.2, 0.5, 0.8), False),
    "anova": ("ANOVA de un factor", "f", (0.1, 0.25, 0.4), True),
    "proporciones": ("dos proporciones", "h", (0.2, 0.5, 0.8), True),
    "correlacion": ("correlación", "r", (0.1, 0.3, 0.5), False),
}


def _za(pet: Peticion) -> float:
    return float(stats.norm.ppf(1 - pet.alfa / (2 if pet.alternativa == "bilateral" else 1)))


def _pot_t(nc: float, gl: float, pet: Peticion) -> float:
    """Potencia de un test t con no centralidad `nc` (t no central; aproximación normal si scipy no converge)."""
    bil = pet.alternativa == "bilateral"
    tc = stats.t.ppf(1 - pet.alfa / (2 if bil else 1), gl)
    signo = -1 if pet.alternativa == "menor" else 1
    nc = signo * nc
    p = stats.nct.sf(tc, gl, nc) + (stats.nct.cdf(-tc, gl, nc) if bil else 0)
    if not math.isfinite(p):
        za = _za(pet)
        p = stats.norm.sf(za - nc) + (stats.norm.cdf(-za - nc) if bil else 0)
    return float(min(max(p, 0.0), 1.0))


def _potencia(ref: str, efecto: float, n: float, pet: Peticion, k: int) -> float:
    a = pet.alfa
    if ref == "t":  # n por grupo, d de Cohen
        return _pot_t(efecto * math.sqrt(n / 2), 2 * n - 2, pet)
    if ref == "t_pareada":  # n pares, d_z
        return _pot_t(efecto * math.sqrt(n), n - 1, pet)
    if ref == "anova":  # n por grupo, f de Cohen
        gl1, gl2 = k - 1, k * n - k
        if gl2 <= 0:
            return 0.0
        fc = stats.f.ppf(1 - a, gl1, gl2)
        p = stats.ncf.sf(fc, gl1, gl2, efecto**2 * n * k)
        return float(p) if math.isfinite(p) else 1.0
    za = _za(pet)
    if ref == "proporciones":  # n por grupo, h de Cohen
        z = efecto * math.sqrt(n / 2)
    else:  # correlación: n total, r
        z = math.atanh(min(efecto, 0.9999)) * math.sqrt(max(n - 3, 1e-9))
    z = -z if pet.alternativa == "menor" else z
    bil = pet.alternativa == "bilateral"
    return float(stats.norm.sf(za - z) + (stats.norm.cdf(-za - z) if bil else 0))


def _n_necesario(ref: str, efecto: float, pet: Peticion, k: int) -> float | None:
    lo, hi = 2.0, 1e7
    if _potencia(ref, efecto, hi, pet, k) < pet.potencia:
        return None
    for _ in range(80):  # bisección: las funciones son monótonas en n
        mid = math.sqrt(lo * hi)
        if _potencia(ref, efecto, mid, pet, k) >= pet.potencia:
            hi = mid
        else:
            lo = mid
    return math.ceil(hi)


def _mde(ref: str, n: float, pet: Peticion, k: int) -> float | None:
    lo, hi = 1e-4, 0.999 if ref == "correlacion" else 5.0
    if _potencia(ref, hi, n, pet, k) < pet.potencia:
        return None
    for _ in range(80):
        mid = (lo + hi) / 2
        if _potencia(ref, mid, n, pet, k) >= pet.potencia:
            hi = mid
        else:
            lo = mid
    return hi


def potencia(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    ref = pet.referencia or "t"
    if ref not in REFERENCIAS:
        raise NoAplica(f"Referencia desconocida «{ref}». Disponibles: {', '.join(REFERENCIAS)}.")
    if not 0.5 <= pet.potencia < 1:
        raise NoAplica("La potencia objetivo debe estar entre 0,5 y 1 (habitual: 0,8 o 0,9).")
    nombre, ef_nom, (peq, med, gra), por_grupo = REFERENCIAS[ref]
    k = 2
    n_actual = None
    columnas = {}
    if pet.col and pet.grupo and ref in ("t", "anova", "proporciones"):
        g = grupos(df, pet.col, pet.grupo) if ref != "proporciones" else None
        if g is not None:
            k = len(g.valores)
            n_actual = min(len(v) for v in g.valores)
        else:
            n_actual = int(df.select(pl.col(pet.grupo).drop_nulls().value_counts()).unnest(pet.grupo)["count"].min())
        columnas = {"valor": pet.col, "grupo": pet.grupo}
    elif pet.col and ref in ("t_pareada", "correlacion"):
        a, _ = numerica(df, pet.col)
        n_actual = len(a)
        columnas = {"valor": pet.col}
    if ref == "anova":
        k = pet.grupos_k or (k if n_actual else 3)
    r = nuevo(pet, ctx, columnas=columnas)
    r.parametros.update({"referencia": ref, "potencia": pet.potencia, "efecto": pet.efecto, "grupos": k})
    tabla = []
    for etiqueta, ef in (("pequeño", peq), ("mediano", med), ("grande", gra)):
        tabla.append({"efecto": etiqueta, ef_nom: ef, "n": _n_necesario(ref, ef, pet, k)})
    r.extra = {"referencia": nombre, "efecto_nombre": ef_nom, "n_por_efecto": tabla, "n_es_por_grupo": por_grupo}
    unidad = "por grupo" if por_grupo else "en total"
    r.texto["n_por_efecto"] = "; ".join(f"efecto {t['efecto']} ({ef_nom} = {F.num(t[ef_nom])}): "
                                        f"{F.num(t['n']) if t['n'] else 'más de 10 millones'} {unidad}" for t in tabla)
    frases = [f"Para {nombre} con α = {F.num(pet.alfa)} y potencia {F.num(100 * pet.potencia)} %, hacen falta: "
              f"{r.texto['n_por_efecto']}."]
    if pet.efecto:
        nn = _n_necesario(ref, abs(pet.efecto), pet, k)
        r.extra["n_necesario"] = nn
        r.texto["n_necesario"] = f"{F.num(nn)} {unidad}" if nn else "más de 10 millones"
        frases.append(f"Para el efecto indicado ({ef_nom} = {F.num(pet.efecto)}): {r.texto['n_necesario']}.")
    if n_actual:
        mde = _mde(ref, n_actual, pet, k)
        r.extra.update({"n_actual": n_actual, "efecto_minimo_detectable": mde})
        if mde:
            r.texto["mde"] = (f"con n = {F.num(n_actual)} {unidad}, el menor efecto detectable con potencia "
                              f"{F.num(100 * pet.potencia)} % es {ef_nom} = {F.num(mde, 2)}")
            frases.append(r.texto["mde"][0].upper() + r.texto["mde"][1:] + ".")
    r.conclusion = {"rechaza_h0": None, "plantilla": "potencia", "frase": " ".join(frases)}
    ef_curva = abs(pet.efecto) if pet.efecto else med
    techo = (r.extra.get("n_necesario") or tabla[1]["n"] or 1000) * 2
    ns = np.unique(np.geomspace(4 if ref == "correlacion" else 2, max(techo, 10), 60).astype(int))
    r.tablas = {"curva": {"n": ns.tolist(), "potencia": [_potencia(ref, ef_curva, float(x), pet, k) for x in ns],
                          "efecto": ef_curva, "n_actual": n_actual},
                "mde": {"n": ns.tolist(), "efecto": [_mde(ref, float(x), pet, k) for x in ns]}}
    return r
