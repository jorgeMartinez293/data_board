"""Comparación de grupos independientes: varianzas, medias, rangos y permutación."""

from __future__ import annotations

import math
import warnings
from itertools import combinations

import numpy as np
import polars as pl
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway

from . import efectos as E
from . import formato as F
from . import remuestreo as R
from .comun import (Peticion, aviso_n_grande, concluir, estadistico, hip_alt, hipotesis, muestra_info, normalidad,
                    nuevo)
from .datos import MUESTRA_GRUPO, PUNTOS_GRAFICO, Contexto, Grupos, grupos, muestra, muestra_grupos, nulos_sesgados, semilla
from .errores import NoAplica
from .resultado import AMARILLO, NO_REQUERIDO, ROJO, VERDE, Efecto, Intervalo, ResultadoTest, Supuesto


def _preparar(df: pl.DataFrame, pet: Peticion, ctx: Contexto, nombre: str, *, niveles: int | None = None,
              min_n: int = 3) -> tuple[ResultadoTest, Grupos, int]:
    if not pet.col or not pet.grupo:
        raise NoAplica("Faltan columnas: `col` (numérica) y `grupo` (categórica).")
    g = grupos(df, pet.col, pet.grupo, min_n=min_n, niveles=niveles)
    seed = semilla(ctx.fichero_hash, nombre, pet.col, pet.grupo)
    gm, hubo = muestra_grupos(g, MUESTRA_GRUPO, seed)
    r = nuevo(pet, ctx, columnas={"valor": pet.col, "grupo": pet.grupo})
    muestra_info(r, gm.n, "muestra estratificada" if hubo else None, seed if hubo else None, g.nulos)
    if g.agrupados:
        r.avisos.append(f"{len(g.agrupados)} niveles con menos de {min_n} datos se agrupan en «Otros» o se "
                        "descartan: " + ", ".join(g.agrupados[:5]) + ("…" if len(g.agrupados) > 5 else ""))
    sesgo = nulos_sesgados(g)
    if sesgo:
        r.supuestos.append(Supuesto("casos completos representativos", AMARILLO, sesgo))
    r.grupos = [_resumen(nom, v) for nom, v in zip(gm.nombres, gm.valores)]
    r.tablas["cajas"] = [_caja(nom, v) for nom, v in zip(gm.nombres, gm.valores)]
    r.tablas["puntos"] = {nom: muestra(v, max(50, PUNTOS_GRAFICO // len(gm.nombres)), seed + i)[0].tolist()
                          for i, (nom, v) in enumerate(zip(gm.nombres, gm.valores))}
    return r, gm, seed


def _resumen(nombre: str, v: np.ndarray) -> dict:
    n = len(v)
    media, de = float(v.mean()), float(v.std(ddof=1)) if n > 1 else 0.0
    t = stats.t.ppf(0.975, n - 1) if n > 1 else math.nan
    se = de / math.sqrt(n) if n else math.nan
    return {"nombre": nombre, "n": n, "media": media, "de": de, "mediana": float(np.median(v)),
            "ic_media": [media - t * se, media + t * se]}


def _caja(nombre: str, v: np.ndarray) -> dict:
    q = np.quantile(v, [0, 0.25, 0.5, 0.75, 1])
    iqr = q[3] - q[1]
    return {"nombre": nombre, "min": float(q[0]), "q1": float(q[1]), "mediana": float(q[2]), "q3": float(q[3]),
            "max": float(q[4]), "bigote_lo": float(v[v >= q[1] - 1.5 * iqr].min()),
            "bigote_hi": float(v[v <= q[3] + 1.5 * iqr].max()),
            "atipicos": v[(v < q[1] - 1.5 * iqr) | (v > q[3] + 1.5 * iqr)][:200].tolist()}


def _levene_supuesto(vals: list[np.ndarray]) -> Supuesto:
    pv = stats.levene(*vals, center="median").pvalue
    if pv >= 0.05:
        return Supuesto("varianzas iguales", VERDE, f"Levene (mediana) no las rechaza ({F.p(pv)}).")
    return Supuesto("varianzas iguales", ROJO, f"Levene (mediana) las rechaza ({F.p(pv)}).")


def _empates(vals: list[np.ndarray]) -> float:
    todos = np.concatenate(vals)
    return 1 - len(np.unique(todos)) / len(todos)


# ── varianzas ────────────────────────────────────────────────────────────────────────────────────────────

def _varianzas(df, pet, ctx, cual: str) -> ResultadoTest:
    r, g, seed = _preparar(df, pet, ctx, cual)
    if cual == "levene":
        res = stats.levene(*g.valores, center="median")
        estadistico(r, "W", res.statistic, gl=[len(g.valores) - 1, g.n - len(g.valores)],
                    p=res.pvalue)
        empates = _empates(g.valores)
        asim = max(abs(stats.skew(v)) for v in g.valores)
        if empates > 0.3 or asim > 2:
            r.avisos.append("Hay muchos empates o asimetría fuerte; Fligner-Killeen es más robusto aquí.")
            r.alternativa = "fligner"
    else:
        res = stats.fligner(*g.valores)
        estadistico(r, "χ²", res.statistic, gl=len(g.valores) - 1, p=res.pvalue)
    hipotesis(r, f"todas las varianzas de «{pet.col}» por «{pet.grupo}» son iguales",
              "al menos una varianza es distinta")
    des = [x["de"] for x in r.grupos]
    if min(des) > 0:
        r.extra["razon_de"] = max(des) / min(des)
        r.texto["razon_de"] = f"la mayor desviación típica es {F.num(r.extra['razon_de'], 3)} veces la menor"
    nombre = "Levene" if cual == "levene" else "Fligner-Killeen"
    concluir(r, "varianzas", nombre + " rechaza que las varianzas sean iguales ({p}).",
             nombre + " no rechaza que las varianzas sean iguales ({p}).")
    r.tablas["de_grupos"] = [_de_ic(x["nombre"], v, seed + i) for i, (x, v) in enumerate(zip(r.grupos, g.valores))]
    return r


def _de_ic(nombre: str, v: np.ndarray, seed: int) -> dict:
    de = float(v.std(ddof=1))
    n = len(v)
    lo = math.sqrt((n - 1) * de**2 / stats.chi2.ppf(0.975, n - 1))
    hi = math.sqrt((n - 1) * de**2 / stats.chi2.ppf(0.025, n - 1))
    return {"nombre": nombre, "de": de, "ic": [lo, hi]}


def levene(df, pet, ctx):
    return _varianzas(df, pet, ctx, "levene")


def fligner(df, pet, ctx):
    return _varianzas(df, pet, ctx, "fligner")


# ── medias de dos grupos ─────────────────────────────────────────────────────────────────────────────────

def t_welch(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    r, g, seed = _preparar(df, pet, ctx, "t", niveles=2, min_n=2)
    a, b = g.valores
    na, nb = g.nombres
    res = stats.ttest_ind(a, b, equal_var=pet.varianzas_iguales, alternative=pet.alt)
    nombre = "t de Student" if pet.varianzas_iguales else "t de Welch"
    estadistico(r, "t", res.statistic, gl=float(res.df), p=res.pvalue)
    hip_alt(r, pet, f"μ({na})", f"μ({nb})")
    ci = res.confidence_interval(0.95)
    dif = float(a.mean() - b.mean())
    r.ic = Intervalo(f"diferencia de medias ({na} − {nb})", dif, [float(ci.low), float(ci.high)],
                     metodo=nombre)
    gval, glo, ghi = E.hedges_g(a, b)
    r.efecto = Efecto("g de Hedges", gval, [glo, ghi], E.magnitud("d", gval), "analítico (Hedges y Olkin)")
    sup = normalidad([a, b], [na, nb], seed, n_tcl=15)
    r.supuestos.append(sup)
    if pet.varianzas_iguales:
        r.supuestos.append(_levene_supuesto([a, b]))
    else:
        r.supuestos.append(Supuesto("varianzas iguales", NO_REQUERIDO, "Welch no lo necesita."))
    if sup.estado == ROJO:
        r.alternativa = "mann_whitney"
        bt = R.ic(R.dif_medias, (a, b), seed + 3, vectorizado=True)
        if bt:
            r.intervalos.append(Intervalo(f"diferencia de medias ({na} − {nb})", dif, [bt[0], bt[1]], metodo=bt[2]))
            r.texto["ic_bootstrap"] = F.ic(bt[0], bt[1])
    r.texto.update({"ic": F.ic(*r.ic.ic), "diferencia": F.num(dif),
                    "efecto": F.con_ic("g", gval, glo, ghi, 2) + f" ({r.efecto.magnitud})"})
    aviso_n_grande(r, r.datos["n_total"] - r.datos["nulos_excluidos"])
    concluir(r, "t_dos_grupos", f"La media de «{pet.col}» difiere entre {na} y {nb} ({{p}}; diferencia {{diferencia}} "
             f"{{ic}}; {{efecto}}).", f"No hay evidencia de que la media de «{pet.col}» difiera entre {na} y {nb} "
             f"({{p}}; diferencia {{diferencia}} {{ic}}).")
    r.tablas["medias_ic"] = [{"nombre": x["nombre"], "media": x["media"], "ic": x["ic_media"]} for x in r.grupos]
    r.tablas["diferencia"] = {"valor": dif, "ic": r.ic.ic}
    r.tablas["densidades"] = _densidades(g)
    return r


def _densidades(g: Grupos) -> list[dict]:
    todos = np.concatenate(g.valores)
    xs = np.linspace(todos.min(), todos.max(), 120)
    out = []
    for nom, v in zip(g.nombres, g.valores):
        if len(v) > 2 and np.ptp(v) > 0:
            out.append({"nombre": nom, "x": xs.tolist(), "y": stats.gaussian_kde(v)(xs).tolist()})
    return out


# ── ANOVA ────────────────────────────────────────────────────────────────────────────────────────────────

def anova(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    r, g, seed = _preparar(df, pet, ctx, "anova")
    if len(g.valores) == 2:
        raise NoAplica("Solo hay 2 grupos; para dos grupos se usa la t de Welch.", alternativa="t_welch")
    k, n = len(g.valores), g.n
    lev = _levene_supuesto(g.valores)
    welch = lev.estado == ROJO
    if welch:
        res = anova_oneway(g.valores, use_var="unequal")
        estadistico(r, "F de Welch", res.statistic, gl=[float(res.df_num), float(res.df_denom)], p=res.pvalue)
        lev = Supuesto("varianzas iguales", NO_REQUERIDO, lev.detalle + " Se usa el ANOVA de Welch, que no lo necesita.")
    else:
        res = stats.f_oneway(*g.valores)
        estadistico(r, "F", res.statistic, gl=[k - 1, n - k], p=res.pvalue)
    r.extra["anova_welch"] = welch
    hipotesis(r, f"todas las medias de «{pet.col}» por «{pet.grupo}» son iguales", "al menos una media es distinta")
    eta, omega = E.eta_omega(g.valores)
    bt = R.ic_estratificado(E.eta2, g.valores, seed + 5, b=1000)
    r.efecto = Efecto("η²", eta, [bt[0], bt[1]] if bt else None, E.magnitud("eta2", eta), bt[2] if bt else None)
    r.extra["omega2"] = omega
    sup = normalidad(g.valores, g.nombres, seed)
    r.supuestos += [sup, lev]
    if sup.estado == ROJO:
        r.alternativa = "kruskal"
    r.texto["efecto"] = F.con_ic("η²", eta, *(r.efecto.ic or [None, None]), cifras=2) + f" ({r.efecto.magnitud}); " \
        f"ω² = {F.num(omega, 2)}"
    aviso_n_grande(r, n)
    concluir(r, "anova", f"La media de «{pet.col}» no es igual en todos los grupos de «{pet.grupo}» ({{p}}; {{efecto}}).",
             f"No hay evidencia de que la media de «{pet.col}» cambie entre grupos de «{pet.grupo}» ({{p}}).")
    if res.pvalue < pet.alfa:
        r.extra["post_hoc"] = _games_howell(g) if welch else _tukey(g)
        dif = [p for p in r.extra["post_hoc"]["pares"] if p["p_ajustado"] < pet.alfa]
        r.texto["post_hoc"] = (f"{r.extra['post_hoc']['metodo']}: " + (", ".join(f"{p['a']} – {p['b']}" for p in dif[:6])
                               if dif else "ningún par difiere tras el ajuste"))
        r.tablas["post_hoc"] = r.extra["post_hoc"]["pares"]
    r.tablas["medias_ic"] = [{"nombre": x["nombre"], "media": x["media"], "ic": x["ic_media"]} for x in r.grupos]
    medias = {nom: v.mean() for nom, v in zip(g.nombres, g.valores)}
    resid = np.concatenate([v - v.mean() for v in g.valores])
    ajust = np.concatenate([np.full(len(v), medias[nom]) for nom, v in zip(g.nombres, g.valores)])
    idx, _ = muestra(np.arange(len(resid)), PUNTOS_GRAFICO, seed + 9)
    r.tablas["residuos"] = {"ajustado": ajust[idx.astype(int)].tolist(), "residuo": resid[idx.astype(int)].tolist()}
    return r


def _tukey(g: Grupos) -> dict:
    res = stats.tukey_hsd(*g.valores)
    ci = res.confidence_interval(0.95)
    pares = []
    for i, j in combinations(range(len(g.valores)), 2):
        pares.append({"a": g.nombres[i], "b": g.nombres[j], "dif": float(res.statistic[i, j]),
                      "p_ajustado": float(res.pvalue[i, j]), "ic": [float(ci.low[i, j]), float(ci.high[i, j])]})
    return {"metodo": "Tukey HSD", "pares": pares}


def _games_howell(g: Grupos) -> dict:
    k = len(g.valores)
    pares = []
    for i, j in combinations(range(k), 2):
        a, b = g.valores[i], g.valores[j]
        va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        se = math.sqrt(va + vb)
        dif = float(a.mean() - b.mean())
        gl = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
        q = abs(dif) / se * math.sqrt(2)
        pv = float(stats.studentized_range.sf(q, k, gl))
        crit = stats.studentized_range.ppf(0.95, k, gl) / math.sqrt(2)
        pares.append({"a": g.nombres[i], "b": g.nombres[j], "dif": dif, "p_ajustado": min(pv, 1.0),
                      "ic": [dif - crit * se, dif + crit * se]})
    return {"metodo": "Games-Howell", "pares": pares}


# ── no paramétricos ──────────────────────────────────────────────────────────────────────────────────────

def mann_whitney(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    r, g, seed = _preparar(df, pet, ctx, "mw", niveles=2)
    a, b = g.valores
    na, nb = g.nombres
    # como R: exacto con n < 50 por grupo y sin empates; si no, normal con corrección de continuidad
    exacto = len(a) < 50 and len(b) < 50 and len(np.unique(np.r_[a, b])) == len(a) + len(b)
    res = stats.mannwhitneyu(a, b, alternative=pet.alt, method="exact" if exacto else "asymptotic")
    estadistico(r, "U", res.statistic, p=res.pvalue)
    hip_alt(r, pet, f"distribución de «{pet.col}» en {na}", f"en {nb}")
    if pet.alternativa == "bilateral":
        hipotesis(r, f"P({na} > {nb}) = P({na} < {nb})", f"P({na} > {nb}) ≠ P({na} < {nb})")
    rb = E.rango_biserial(a, b)
    if len(a) + len(b) <= 2000:
        bt = R.ic(E.rango_biserial_vec, (a, b), seed + 2, vectorizado=True)
    else:
        bt = E.ic_rango_biserial(rb, len(a), len(b))
    r.efecto = Efecto("r biserial de rangos", rb, [bt[0], bt[1]] if bt else None, E.magnitud("r", rb),
                      bt[2] if bt else None)
    r.supuestos.append(Supuesto("normalidad", NO_REQUERIDO, "Mann-Whitney no la necesita."))
    _medianas_ic(r, g, seed)
    r.texto["efecto"] = F.con_ic("r", rb, *(r.efecto.ic or [None, None]), cifras=2) + f" ({r.efecto.magnitud})"
    aviso_n_grande(r, r.datos["n_total"] - r.datos["nulos_excluidos"])
    concluir(r, "mann_whitney", f"«{pet.col}» tiende a tomar valores distintos en {na} y {nb} ({{p}}; {{efecto}}).",
             f"No hay evidencia de que «{pet.col}» tienda a ser distinta entre {na} y {nb} ({{p}}).")
    r.tablas["ecdf"] = _ecdf(g)
    return r


def _medianas_ic(r: ResultadoTest, g: Grupos, seed: int) -> None:
    filas = []
    for i, (nom, v) in enumerate(zip(g.nombres, g.valores)):
        bt = R.ic_mediana(v, seed + 20 + i)
        filas.append({"nombre": nom, "mediana": float(np.median(v)), "ic": [bt[0], bt[1]] if bt else None})
    r.tablas["medianas_ic"] = filas


def _ecdf(g: Grupos) -> list[dict]:
    out = []
    for nom, v in zip(g.nombres, g.valores):
        x = np.sort(v)
        if len(x) > 500:
            idx = np.linspace(0, len(x) - 1, 500).astype(int)
            x_, y_ = x[idx], (idx + 1) / len(x)
        else:
            x_, y_ = x, np.arange(1, len(x) + 1) / len(x)
        out.append({"nombre": nom, "x": x_.tolist(), "y": y_.tolist()})
    return out


def kruskal(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    r, g, seed = _preparar(df, pet, ctx, "kruskal")
    if len(g.valores) == 2:
        raise NoAplica("Solo hay 2 grupos; para dos grupos se usa Mann-Whitney.", alternativa="mann_whitney")
    res = stats.kruskal(*g.valores)
    estadistico(r, "H", res.statistic, gl=len(g.valores) - 1, p=res.pvalue)
    hipotesis(r, f"«{pet.col}» se distribuye igual en todos los grupos de «{pet.grupo}»",
              "al menos un grupo tiende a valores distintos")
    eps = E.epsilon2(g.valores)
    bt = R.ic_epsilon2(g.valores, seed + 4, b=1000 if g.n <= 20000 else 300)
    r.efecto = Efecto("ε²", eps, [bt[0], bt[1]] if bt else None, E.magnitud("eta2", eps), bt[2] if bt else None)
    r.supuestos.append(Supuesto("normalidad", NO_REQUERIDO, "Kruskal-Wallis no la necesita."))
    _medianas_ic(r, g, seed)
    r.texto["efecto"] = F.con_ic("ε²", eps, *(r.efecto.ic or [None, None]), cifras=2) + f" ({r.efecto.magnitud})"
    aviso_n_grande(r, r.datos["n_total"] - r.datos["nulos_excluidos"])
    concluir(r, "kruskal", f"«{pet.col}» no se distribuye igual en todos los grupos de «{pet.grupo}» ({{p}}; {{efecto}}).",
             f"No hay evidencia de diferencias de «{pet.col}» entre grupos de «{pet.grupo}» ({{p}}).")
    if res.pvalue < pet.alfa:
        r.extra["post_hoc"] = _dunn(g)
        dif = [p for p in r.extra["post_hoc"]["pares"] if p["p_ajustado"] < pet.alfa]
        r.texto["post_hoc"] = "Dunn (Holm): " + (", ".join(f"{p['a']} – {p['b']}" for p in dif[:6])
                                                 if dif else "ningún par difiere tras el ajuste")
        r.tablas["post_hoc"] = r.extra["post_hoc"]["pares"]
    r.tablas["ecdf"] = _ecdf(g)
    return r


def _dunn(g: Grupos) -> dict:
    todos = np.concatenate(g.valores)
    rangos = stats.rankdata(todos)
    n = len(todos)
    _, cuentas = np.unique(todos, return_counts=True)
    empates = float(((cuentas**3) - cuentas).sum())
    s2 = n * (n + 1) / 12 - empates / (12 * (n - 1))
    medias, ini = [], 0
    for v in g.valores:
        medias.append(rangos[ini:ini + len(v)].mean())
        ini += len(v)
    pares, ps = [], []
    for i, j in combinations(range(len(g.valores)), 2):
        se = math.sqrt(s2 * (1 / len(g.valores[i]) + 1 / len(g.valores[j])))
        z = (medias[i] - medias[j]) / se
        ps.append(2 * stats.norm.sf(abs(z)))
        pares.append({"a": g.nombres[i], "b": g.nombres[j], "z": float(z), "p": float(ps[-1])})
    adj = multipletests(ps, method="holm")[1]
    for p, a in zip(pares, adj):
        p["p_ajustado"] = float(a)
    return {"metodo": "Dunn con ajuste de Holm", "pares": pares}


# ── permutación ──────────────────────────────────────────────────────────────────────────────────────────

def permutacion(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    """Test de permutación de la diferencia de medias entre dos grupos: exacto en el sentido de no suponer
    ninguna distribución. Útil con muestras pequeñas."""
    r, g, seed = _preparar(df, pet, ctx, "perm", niveles=2, min_n=2)
    a, b = g.valores
    na, nb = g.nombres
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        obs, pv = R.permutacion(R.dif_medias, (a, b), seed, alternativa=pet.alt, vectorizado=True)
    estadistico(r, "diferencia de medias", obs, p=pv)
    hip_alt(r, pet, f"μ({na})", f"μ({nb})")
    r.extra["permutaciones"] = 9999
    bt = R.ic(R.dif_medias, (a, b), seed + 1, vectorizado=True)
    if bt:
        r.ic = Intervalo(f"diferencia de medias ({na} − {nb})", obs, [bt[0], bt[1]], metodo=bt[2])
        r.texto["ic"] = F.ic(bt[0], bt[1])
    gval, glo, ghi = E.hedges_g(a, b)
    r.efecto = Efecto("g de Hedges", gval, [glo, ghi], E.magnitud("d", gval), "analítico (Hedges y Olkin)")
    r.supuestos.append(Supuesto("normalidad", NO_REQUERIDO, "La permutación no la necesita."))
    r.texto["diferencia"] = F.num(obs)
    r.texto["efecto"] = F.con_ic("g", gval, glo, ghi, 2) + f" ({r.efecto.magnitud})"
    concluir(r, "permutacion", f"La media de «{pet.col}» difiere entre {na} y {nb} según el test de permutación "
             f"({{p}}; diferencia {{diferencia}}).",
             f"El test de permutación no encuentra diferencia de medias entre {na} y {nb} ({{p}}).")
    r.tablas["medias_ic"] = [{"nombre": x["nombre"], "media": x["media"], "ic": x["ic_media"]} for x in r.grupos]
    return r
