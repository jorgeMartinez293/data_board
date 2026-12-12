"""Datos pareados y medidas repetidas, y contrastes de una muestra contra un valor dado."""

from __future__ import annotations

import math
import warnings
from itertools import combinations

import numpy as np
import polars as pl
from scipy import stats
from statsmodels.stats.multitest import multipletests

from . import efectos as E
from . import formato as F
from . import remuestreo as R
from .comun import Peticion, SIMBOLO_H0, SIMBOLO_H1, concluir, estadistico, hipotesis, muestra_info, normalidad, nuevo
from .datos import PUNTOS_GRAFICO, Contexto, medidas_repetidas, muestra, numerica, semilla
from .errores import NoAplica
from .t_descriptivo import tablas_variable
from .resultado import AMARILLO, NO_REQUERIDO, ROJO, Efecto, Intervalo, ResultadoTest, Supuesto


def _matriz(df: pl.DataFrame, pet: Peticion, k: int | None) -> tuple[np.ndarray, list[str], int, dict]:
    if pet.cols:
        m, nombres, excl = medidas_repetidas(df, cols=pet.cols)
        columnas = {"mediciones": pet.cols}
    elif pet.col and pet.col2:
        m, nombres, excl = medidas_repetidas(df, cols=[pet.col, pet.col2])
        columnas = {"antes": pet.col, "despues": pet.col2}
    else:
        m, nombres, excl = medidas_repetidas(df, valor=pet.col, grupo=pet.grupo, sujeto=pet.sujeto)
        columnas = {"valor": pet.col, "medicion": pet.grupo, "sujeto": pet.sujeto}
    if k is not None and m.shape[1] != k:
        raise NoAplica(f"Hay {m.shape[1]} mediciones; este test compara exactamente {k}.",
                       alternativa="friedman" if m.shape[1] > 2 else None)
    return m, nombres, excl, columnas


def _comun_pares(df, pet, ctx, nombre: str, minimo: int):
    m, nombres, excl, columnas = _matriz(df, pet, 2)
    if len(m) < minimo:
        raise NoAplica(f"Hacen falta al menos {minimo} pares completos; hay {len(m)}.")
    r = nuevo(pet, ctx, columnas=columnas)
    if pet.cols or (pet.col and pet.col2):
        r.datos["n_total"] = len(m) + excl
    else:
        r.datos["n_total"] = len(m) + excl  # en formato largo, el total se cuenta en sujetos
    muestra_info(r, len(m), None, None, excl)
    if excl:
        r.texto["nulos"] = f"{F.num(excl)} sujetos excluidos por no tener las dos mediciones"
    a, b = m[:, 0], m[:, 1]
    seed = semilla(ctx.fichero_hash, nombre, *nombres)
    r.extra["mediciones"] = nombres
    r.tablas["lineas_sujeto"] = _lineas(m, nombres, seed)
    dif = b - a
    r.tablas["diferencias"] = {"valores": muestra(dif, PUNTOS_GRAFICO, seed)[0].tolist()}
    media = (a + b) / 2
    idx = muestra(np.arange(len(m)), PUNTOS_GRAFICO, seed + 1)[0].astype(int)
    sd = dif.std(ddof=1) if len(dif) > 1 else 0
    r.tablas["bland_altman"] = {"media": media[idx].tolist(), "diferencia": dif[idx].tolist(),
                                "sesgo": float(dif.mean()),
                                "limites": [float(dif.mean() - 1.96 * sd), float(dif.mean() + 1.96 * sd)]}
    return r, a, b, nombres, seed


def _lineas(m: np.ndarray, nombres: list[str], seed: int) -> dict:
    idx = muestra(np.arange(len(m)), 200, seed + 2)[0].astype(int)
    return {"mediciones": nombres, "sujetos": m[idx].tolist(), "muestra": len(m) > 200}


def _h_pareada(r: ResultadoTest, pet: Peticion, x: str, y: str, que: str = "μ") -> None:
    h0 = "=" if pet.alternativa == "bilateral" else SIMBOLO_H0[pet.alternativa]
    hipotesis(r, f"{que}({y} − {x}) {h0} 0", f"{que}({y} − {x}) {SIMBOLO_H1[pet.alternativa]} 0")


def t_pareada(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    r, a, b, (x, y), seed = _comun_pares(df, pet, ctx, "t_pareada", 3)
    dif = b - a
    res = stats.ttest_rel(b, a, alternative=pet.alt)
    estadistico(r, "t", res.statistic, gl=len(dif) - 1, p=res.pvalue)
    _h_pareada(r, pet, x, y)
    ci = res.confidence_interval(0.95)
    r.ic = Intervalo(f"diferencia media ({y} − {x})", float(dif.mean()), [float(ci.low), float(ci.high)],
                     metodo="t de Student")
    dz, lo, hi = E.d_z(dif)
    r.efecto = Efecto("d_z", dz, [lo, hi], E.magnitud("d", dz), "analítico")
    sup = normalidad([dif], ["las diferencias"], seed, n_tcl=30)
    sup.nombre = "normalidad de las diferencias"
    r.supuestos.append(sup)
    if sup.estado == ROJO:
        r.alternativa = "wilcoxon_pareado"
        bt = R.ic(np.mean, (dif,), seed + 3, vectorizado=True)
        if bt:
            r.intervalos.append(Intervalo(r.ic.que, r.ic.valor, [bt[0], bt[1]], metodo=bt[2]))
    r.texto.update({"diferencia": F.num(dif.mean()), "ic": F.ic(*r.ic.ic),
                    "efecto": F.con_ic("d_z", dz, lo, hi, 2) + f" ({r.efecto.magnitud})"})
    concluir(r, "t_pareada", f"«{y}» difiere de «{x}» en los mismos sujetos ({{p}}; diferencia media {{diferencia}} "
             "{ic}; {efecto}).", f"No hay evidencia de cambio entre «{x}» y «{y}» ({{p}}; diferencia media "
             "{diferencia} {ic}).")
    return r


def wilcoxon_pareado(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    r, a, b, (x, y), seed = _comun_pares(df, pet, ctx, "wilcoxon_pareado", 6)
    dif = b - a
    ceros = int((dif == 0).sum())
    if len(dif) - ceros < 6:
        raise NoAplica("Hacen falta al menos 6 pares con diferencia distinta de cero.")
    res = stats.wilcoxon(b, a, alternative=pet.alt, zero_method="wilcox", correction=True)
    estadistico(r, "W", res.statistic, p=res.pvalue)
    _h_pareada(r, pet, x, y, que="mediana")
    rs = E.rango_signo(dif)
    nz = dif[dif != 0]
    bt = R.ic(E.rango_signo_vec, (nz,), seed + 4, vectorizado=True) if len(nz) <= 5000 else None
    r.efecto = Efecto("r de rangos con signo", rs, [bt[0], bt[1]] if bt else None, E.magnitud("r", rs),
                      bt[2] if bt else None)
    med = R.ic_mediana(dif, seed + 5)
    if med:
        r.ic = Intervalo(f"mediana de las diferencias ({y} − {x})", float(np.median(dif)), [med[0], med[1]],
                         metodo=med[2])
        r.texto["ic"] = F.ic(med[0], med[1])
    if ceros:
        r.avisos.append(f"{ceros} pares sin cambio (diferencia cero) no cuentan en el test.")
    r.supuestos.append(Supuesto("normalidad de las diferencias", NO_REQUERIDO, "Wilcoxon no la necesita."))
    r.texto.update({"mediana": F.num(np.median(dif)),
                    "efecto": F.con_ic("r", rs, *(r.efecto.ic or [None, None]), cifras=2) + f" ({r.efecto.magnitud})"})
    concluir(r, "wilcoxon_pareado", f"«{y}» tiende a ser distinta de «{x}» en los mismos sujetos ({{p}}; {{efecto}}).",
             f"No hay evidencia de cambio entre «{x}» y «{y}» ({{p}}).")
    return r


def friedman(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    m, nombres, excl, columnas = _matriz(df, pet, None)
    if m.shape[1] < 3:
        raise NoAplica("Friedman compara 3 o más mediciones; con 2 se usa Wilcoxon de rangos con signo.",
                       alternativa="wilcoxon_pareado")
    if len(m) < 5:
        raise NoAplica(f"Hacen falta al menos 5 sujetos con todas las mediciones; hay {len(m)}.")
    r = nuevo(pet, ctx, columnas=columnas)
    r.datos["n_total"] = len(m) + excl
    muestra_info(r, len(m), None, None, excl)
    if excl:
        r.avisos.append(f"Se excluyen {excl} sujetos a los que les falta alguna medición.")
    seed = semilla(ctx.fichero_hash, "friedman", *nombres)
    res = stats.friedmanchisquare(*[m[:, j] for j in range(m.shape[1])])
    k, n = m.shape[1], m.shape[0]
    estadistico(r, "χ²", res.statistic, gl=k - 1, p=res.pvalue)
    hipotesis(r, "todas las mediciones se distribuyen igual", "al menos una medición tiende a valores distintos")
    w = float(res.statistic / (n * (k - 1)))

    def _w(*cols_):
        mm = np.column_stack(cols_)
        return stats.friedmanchisquare(*cols_).statistic / (len(mm) * (mm.shape[1] - 1))
    bt = R.ic(_w, tuple(m[:, j] for j in range(k)), seed + 1, emparejado=True, b=1000) if n <= 2000 else None
    r.efecto = Efecto("W de Kendall", w, [bt[0], bt[1]] if bt else None, E.magnitud("w_kendall", w),
                      bt[2] if bt else None)
    r.supuestos.append(Supuesto("normalidad", NO_REQUERIDO, "Friedman no la necesita."))
    r.texto["efecto"] = F.con_ic("W", w, *(r.efecto.ic or [None, None]), cifras=2) + f" ({r.efecto.magnitud})"
    r.extra["mediciones"] = nombres
    concluir(r, "friedman", "Las mediciones no se distribuyen igual en los mismos sujetos ({p}; {efecto}).",
             "No hay evidencia de diferencias entre mediciones ({p}).")
    if res.pvalue < pet.alfa:
        pares, ps = [], []
        for i, j in combinations(range(k), 2):
            d = m[:, j] - m[:, i]
            if (d != 0).sum() < 6:
                continue
            pv = stats.wilcoxon(m[:, j], m[:, i]).pvalue
            pares.append({"a": nombres[i], "b": nombres[j], "mediana_dif": float(np.median(d)), "p": float(pv)})
            ps.append(pv)
        if ps:
            for p_, adj in zip(pares, multipletests(ps, method="holm")[1]):
                p_["p_ajustado"] = float(adj)
            r.extra["post_hoc"] = {"metodo": "Wilcoxon por pares con ajuste de Holm", "pares": pares}
            r.tablas["post_hoc"] = pares
            dif = [p_ for p_ in pares if p_["p_ajustado"] < pet.alfa]
            r.texto["post_hoc"] = "Wilcoxon (Holm): " + (", ".join(f"{p_['a']} – {p_['b']}" for p_ in dif[:6])
                                                        if dif else "ningún par difiere tras el ajuste")
    r.tablas["lineas_sujeto"] = _lineas(m, nombres, seed)
    r.tablas["medianas_ic"] = []
    for j, nom in enumerate(nombres):
        ci = R.ic_mediana(m[:, j], seed + 10 + j)
        r.tablas["medianas_ic"].append({"nombre": nom, "mediana": float(np.median(m[:, j])),
                                        "ic": [ci[0], ci[1]] if ci else None})
    return r


# ── una muestra ──────────────────────────────────────────────────────────────────────────────────────────

def _una(df, pet, ctx, nombre: str, minimo: int):
    if not pet.col:
        raise NoAplica("Falta la columna (`col`).")
    a, nulos = numerica(df, pet.col)
    if len(a) < minimo:
        raise NoAplica(f"Hacen falta al menos {minimo} valores; hay {len(a)}.")
    r = nuevo(pet, ctx, columnas={"valor": pet.col})
    muestra_info(r, len(a), None, None, nulos)
    seed = semilla(ctx.fichero_hash, nombre, pet.col)
    r.tablas = tablas_variable(a, seed)
    r.tablas["h0"] = pet.valor_h0 if pet.valor_h0 is not None else 0.0
    return r, a, seed


def _h_valor(r, pet, que: str, v0: float):
    h0 = "=" if pet.alternativa == "bilateral" else SIMBOLO_H0[pet.alternativa]
    hipotesis(r, f"{que} {h0} {F.num(v0)}", f"{que} {SIMBOLO_H1[pet.alternativa]} {F.num(v0)}")


def t_una(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    r, a, seed = _una(df, pet, ctx, "t_una", 3)
    v0 = pet.valor_h0 if pet.valor_h0 is not None else 0.0
    res = stats.ttest_1samp(a, v0, alternative=pet.alt)
    estadistico(r, "t", res.statistic, gl=len(a) - 1, p=res.pvalue)
    _h_valor(r, pet, f"μ(«{pet.col}»)", v0)
    ci = res.confidence_interval(0.95)
    r.ic = Intervalo("media", float(a.mean()), [float(ci.low), float(ci.high)], metodo="t de Student")
    d = (a.mean() - v0) / a.std(ddof=1) if a.std(ddof=1) > 0 else math.nan
    se = math.sqrt(1 / len(a) + d**2 / (2 * len(a))) if math.isfinite(d) else math.nan
    r.efecto = Efecto("d de Cohen", float(d), [d - 1.96 * se, d + 1.96 * se], E.magnitud("d", d), "analítico")
    sup = normalidad([a], [f"«{pet.col}»"], seed)
    r.supuestos.append(sup)
    if sup.estado == ROJO:
        r.alternativa = "wilcoxon_una"
    r.texto.update({"media": F.num(a.mean()), "ic": F.ic(*r.ic.ic), "valor_h0": F.num(v0),
                    "efecto": F.con_ic("d", d, d - 1.96 * se, d + 1.96 * se, 2) + f" ({r.efecto.magnitud})"})
    concluir(r, "t_una", f"La media de «{pet.col}» ({{media}} {{ic}}) difiere de {{valor_h0}} ({{p}}; {{efecto}}).",
             f"No hay evidencia de que la media de «{pet.col}» ({{media}} {{ic}}) difiera de {{valor_h0}} ({{p}}).")
    return r


def wilcoxon_una(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    r, a, seed = _una(df, pet, ctx, "wilcoxon_una", 6)
    v0 = pet.valor_h0 if pet.valor_h0 is not None else 0.0
    d = a - v0
    if (d != 0).sum() < 6:
        raise NoAplica("Hacen falta al menos 6 valores distintos del valor de H0.")
    res = stats.wilcoxon(d, alternative=pet.alt, correction=True)
    estadistico(r, "W", res.statistic, p=res.pvalue)
    _h_valor(r, pet, f"mediana(«{pet.col}»)", v0)
    rs = E.rango_signo(d)
    r.efecto = Efecto("r de rangos con signo", rs, None, E.magnitud("r", rs))
    med = R.ic_mediana(a, seed)
    if med:
        r.ic = Intervalo("mediana", float(np.median(a)), [med[0], med[1]], metodo=med[2])
        r.texto["ic"] = F.ic(med[0], med[1])
    r.supuestos.append(Supuesto("normalidad", NO_REQUERIDO, "Wilcoxon no la necesita; supone simetría."))
    r.texto.update({"mediana": F.num(np.median(a)), "valor_h0": F.num(v0), "efecto": f"r = {F.num(rs, 2)} "
                    f"({r.efecto.magnitud})"})
    concluir(r, "wilcoxon_una", f"«{pet.col}» se sitúa en torno a un valor distinto de {{valor_h0}} ({{p}}; mediana "
             "{mediana}).", f"No hay evidencia de que «{pet.col}» se sitúe en torno a un valor distinto de {{valor_h0}} "
             "({p}).")
    return r


def varianza_una(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    r, a, seed = _una(df, pet, ctx, "varianza_una", 3)
    if pet.valor_h0 is None or pet.valor_h0 <= 0:
        raise NoAplica("Falta el valor de la varianza en H0 (`valor_h0` > 0).")
    v0 = pet.valor_h0
    n = len(a)
    s2 = float(a.var(ddof=1))
    chi = (n - 1) * s2 / v0
    if pet.alternativa == "mayor":
        pv = stats.chi2.sf(chi, n - 1)
    elif pet.alternativa == "menor":
        pv = stats.chi2.cdf(chi, n - 1)
    else:
        pv = 2 * min(stats.chi2.sf(chi, n - 1), stats.chi2.cdf(chi, n - 1))
    estadistico(r, "χ²", chi, gl=n - 1, p=min(pv, 1.0))
    _h_valor(r, pet, f"σ²(«{pet.col}»)", v0)
    lo = (n - 1) * s2 / stats.chi2.ppf(0.975, n - 1)
    hi = (n - 1) * s2 / stats.chi2.ppf(0.025, n - 1)
    r.ic = Intervalo("varianza", s2, [lo, hi], metodo="χ²")
    sup = normalidad([a], [f"«{pet.col}»"], seed, n_tcl=10**9)
    sup.detalle += " Este contraste es muy sensible a la falta de normalidad, incluso con n grande."
    if sup.estado == AMARILLO:
        sup.estado = ROJO
    r.supuestos.append(sup)
    r.texto.update({"varianza": F.num(s2), "ic": F.ic(lo, hi), "valor_h0": F.num(v0)})
    concluir(r, "varianza_una", f"La varianza de «{pet.col}» ({{varianza}} {{ic}}) difiere de {{valor_h0}} ({{p}}).",
             f"No hay evidencia de que la varianza de «{pet.col}» ({{varianza}} {{ic}}) difiera de {{valor_h0}} ({{p}}).")
    return r
