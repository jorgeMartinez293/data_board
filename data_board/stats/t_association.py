"""Kendall, partial correlation, Mantel-Haenszel and two-sample Kolmogorov-Smirnov.

Same contract as the other engine modules: (df, petition, context) -> ResultadoTest. Texts shown on the cards stay in
the interface language (Spanish); the model reads the language-neutral digest built in `data_board/protocol/digest.py`.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
from scipy import stats
from statsmodels.stats.contingency_tables import StratifiedTable

from . import efectos as E
from . import formato as F
from .comun import Peticion, concluir, estadistico, hip_alt, hipotesis, muestra_info, nuevo
from .datos import PUNTOS_GRAFICO, Contexto, es_numerica, muestra, semilla
from .errores import NoAplica
from .resultado import AMARILLO, NO_REQUERIDO, VERDE, Efecto, ResultadoTest, Supuesto
from .t_grupos import _ecdf, _preparar
from .t_relaciones import _corr_base

MAX_STRATA = 30


def kendall(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    r, x, y, seed = _corr_base(df, pet, ctx, "kendall")
    res = stats.kendalltau(x, y, alternative=pet.alt)  # tau-b: corrects for ties
    tau, n = float(res.statistic), len(x)
    estadistico(r, "τ-b", tau, p=res.pvalue)
    hip_alt(r, pet, "τ", "0")
    # Fieller, Hartley and Pearson (1957): Fisher z with variance 0.437 / (n - 4)
    z, se = math.atanh(min(max(tau, -0.9999), 0.9999)), math.sqrt(0.437 / (n - 4))
    r.efecto = Efecto("τ-b de Kendall", tau, [math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se)],
                      E.magnitud("r", math.sin(math.pi * tau / 2)), "z de Fisher (Fieller)")
    r.texto["efecto"] = F.con_ic("τ", tau, *r.efecto.ic, cifras=2) + f" ({r.efecto.magnitud})"
    concluir(r, "kendall", f"«{pet.col}» y «{pet.col2}» tienen una relación monótona ({{efecto}}; {{p}}).",
             f"No hay evidencia de relación monótona entre «{pet.col}» y «{pet.col2}» ({{efecto}}; {{p}}).")
    idx = muestra(np.arange(n), PUNTOS_GRAFICO, seed)[0].astype(int)
    r.tablas["rangos"] = {"x": stats.rankdata(x)[idx].tolist(), "y": stats.rankdata(y)[idx].tolist()}
    return r


def partial(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    """Correlation of `col` and `col2` with the linear effect of the control columns (`cols`) removed from both."""
    used = [pet.col, pet.col2, *pet.cols]
    if None in used or len(set(used)) < len(used) or len(used) < 3:
        raise NoAplica("Faltan columnas: `col`, `col2` y al menos una de control (`cols`), todas distintas.")
    for c in used:
        if c not in df.columns or not es_numerica(df, c):
            raise NoAplica(f"«{c}» no existe o no es numérica.")
    m = df.select([pl.col(c).cast(pl.Float64) for c in used]).to_numpy()
    ok = np.isfinite(m).all(axis=1)
    m, k = m[ok], len(pet.cols)
    n = len(m)
    if n < k + 10:
        raise NoAplica(f"Hacen falta al menos {k + 10} filas completas; hay {n}.")
    z = np.column_stack([np.ones(n), m[:, 2:]])
    rx, ry = (v - z @ np.linalg.lstsq(z, v, rcond=None)[0] for v in (m[:, 0], m[:, 1]))
    if rx.std() < 1e-12 * max(m[:, 0].std(), 1e-300) or ry.std() < 1e-12 * max(m[:, 1].std(), 1e-300):
        raise NoAplica("Las columnas de control determinan por completo una de las dos variables.")
    rp = float(np.corrcoef(rx, ry)[0, 1])
    gl = n - 2 - k
    t = rp * math.sqrt(gl / max(1 - rp**2, 1e-300))
    p = {"two-sided": 2 * stats.t.sf(abs(t), gl), "greater": stats.t.sf(t, gl), "less": stats.t.cdf(t, gl)}[pet.alt]
    r = nuevo(pet, ctx, columnas={"x": pet.col, "y": pet.col2, "control": ", ".join(pet.cols)})
    muestra_info(r, n, None, None, int((~ok).sum()))
    estadistico(r, "r parcial", rp, gl=gl, p=float(p))
    control = ", ".join(f"«{c}»" for c in pet.cols)
    hip_alt(r, pet, f"ρ parcial (controlando {control})", "0")
    zf, se = math.atanh(min(max(rp, -0.999999), 0.999999)), 1 / math.sqrt(n - k - 3)
    r.efecto = Efecto("r parcial", rp, [math.tanh(zf - 1.96 * se), math.tanh(zf + 1.96 * se)], E.magnitud("r", rp),
                      "z de Fisher")
    simple = float(np.corrcoef(m[:, 0], m[:, 1])[0, 1])
    r.extra["r_simple"] = simple
    r.texto.update({"efecto": F.con_ic("r parcial", rp, *r.efecto.ic, cifras=2) + f" ({r.efecto.magnitud})",
                    "r_simple": f"sin controlar, r = {F.num(simple, 2)}"})
    concluir(r, "parcial", f"Controlando {control}, «{pet.col}» y «{pet.col2}» siguen correlacionadas ({{efecto}}; {{p}}).",
             f"Controlando {control}, no hay evidencia de correlación entre «{pet.col}» y «{pet.col2}» ({{efecto}}; {{p}}).")
    idx = muestra(np.arange(n), PUNTOS_GRAFICO, semilla(ctx.fichero_hash, "parcial", *used))[0].astype(int)
    r.tablas["dispersion"] = {"x": rx[idx].tolist(), "y": ry[idx].tolist(), "muestra": n > PUNTOS_GRAFICO}
    return r


def mantel_haenszel(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    """Association between two 2-level columns across the strata of `grupo` (common OR, CMH and Breslow-Day)."""
    used = [pet.col, pet.col2, pet.grupo]
    if None in used or len(set(used)) < 3:
        raise NoAplica("Faltan columnas: `col`, `col2` (de dos valores) y `grupo` (los estratos), todas distintas.")
    for c in used:
        if c not in df.columns:
            raise NoAplica(f"No existe la columna «{c}».")
    sub = df.select([pl.col(c).cast(pl.String).alias(a) for c, a in zip(used, "abg")]).drop_nulls()
    la, lb = (sub[c].unique().sort().to_list() for c in "ab")
    if len(la) != 2 or len(lb) != 2:
        raise NoAplica("Mantel-Haenszel necesita dos variables de dos valores.", alternativa="chi2")
    strata = sub["g"].unique().sort().to_list()
    if len(strata) > MAX_STRATA:
        raise NoAplica(f"«{pet.grupo}» tiene {len(strata)} niveles; como mucho {MAX_STRATA}.")
    tables, rows, skipped = [], [], []
    for g in strata:
        s = sub.filter(pl.col("g") == g)
        tab = np.array([[s.filter((pl.col("a") == a) & (pl.col("b") == b)).height for b in lb] for a in la], float)
        if (tab.sum(axis=0) == 0).any() or (tab.sum(axis=1) == 0).any():
            skipped.append(g)  # a stratum with an empty margin carries no information
            continue
        tables.append(tab)
        h = tab + (0.5 if (tab == 0).any() else 0)
        orr, se = h[0, 0] * h[1, 1] / (h[0, 1] * h[1, 0]), math.sqrt((1 / h).sum())
        rows.append({"nombre": f"{pet.grupo} = {g}", "valor": orr, "n": int(tab.sum()),
                     "ic": [orr * math.exp(-1.96 * se), orr * math.exp(1.96 * se)]})
    if not tables:
        raise NoAplica("Ningún estrato tiene casos en las cuatro combinaciones necesarias.", alternativa="chi2")
    st = StratifiedTable(tables)
    test = st.test_null_odds(correction=False)
    r = nuevo(pet, ctx, columnas={"filas": pet.col, "columnas": pet.col2, "estrato": pet.grupo})
    muestra_info(r, sub.height, None, None, df.height - sub.height)
    if skipped:
        r.avisos.append("Estratos sin información (un margen vacío), no se usan: " + ", ".join(skipped[:5]) + ".")
    estadistico(r, "χ² CMH", test.statistic, gl=1, p=test.pvalue)
    hipotesis(r, f"dentro de cada nivel de «{pet.grupo}», «{pet.col}» y «{pet.col2}» son independientes (OR común = 1)",
              "OR común ≠ 1")
    orr, (lo, hi) = float(st.oddsratio_pooled), st.oddsratio_pooled_confint()
    r.efecto = Efecto("odds ratio común (Mantel-Haenszel)", orr, [float(lo), float(hi)], E.magnitud("or", orr),
                      "Robins-Breslow-Greenland")
    r.texto["efecto"] = F.con_ic("OR común", orr, lo, hi) + f" ({r.efecto.magnitud})"
    r.texto["estratos"] = "; ".join(f"{x['nombre']}: OR = {F.num(x['valor'])} (n = {x['n']})" for x in rows[:6])
    if len(tables) > 1:
        bd = st.test_equal_odds()
        r.extra["homogeneidad_p"] = float(bd.pvalue)
        igual = bd.pvalue >= pet.alfa
        r.texto["homogeneidad"] = f"Breslow-Day {F.p(bd.pvalue)}"
        r.supuestos.append(Supuesto("OR homogéneo entre estratos", VERDE if igual else AMARILLO,
                                    f"Breslow-Day {F.p(bd.pvalue)}: " + (
                                        "la asociación no cambia de forma apreciable entre estratos." if igual else
                                        "la asociación cambia entre estratos; mira cada uno por separado.")))
    r.extra.update({"estratos": rows, "niveles": [la, lb]})
    concluir(r, "mantel_haenszel",
             f"Teniendo en cuenta «{pet.grupo}», «{pet.col}» y «{pet.col2}» están asociadas ({{efecto}}; {{p}}).",
             f"Teniendo en cuenta «{pet.grupo}», no hay evidencia de asociación entre «{pet.col}» y «{pet.col2}» ({{p}}).")
    r.tablas["or_rr"] = [{"nombre": "OR común", "valor": orr, "ic": [float(lo), float(hi)]}, *rows]
    return r


def ks_two_samples(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    r, g, _ = _preparar(df, pet, ctx, "ks", niveles=2)
    a, b = g.valores
    na, nb = g.nombres
    res = stats.ks_2samp(a, b, method="auto")  # exact up to 10,000 per group
    estadistico(r, "D", res.statistic, p=res.pvalue)
    hipotesis(r, f"{na} y {nb} tienen la misma distribución", "las distribuciones son distintas")
    d = float(res.statistic)
    r.efecto = Efecto("D (distancia máxima entre distribuciones acumuladas)", d, None, None)
    r.extra["punto"] = float(res.statistic_location)
    r.supuestos.append(Supuesto("normalidad", NO_REQUERIDO, "Kolmogorov-Smirnov no la necesita."))
    if len(np.unique(np.r_[a, b])) < 0.5 * (len(a) + len(b)):
        r.avisos.append("Hay muchos valores repetidos: el p-valor es conservador (real, menor o igual).")
    r.texto["efecto"] = f"D = {F.num(d)}, la mayor diferencia está en {F.num(float(res.statistic_location))}"
    concluir(r, "ks2", f"Las distribuciones de {na} y {nb} son distintas ({{efecto}}; {{p}}).",
             f"No hay evidencia de que las distribuciones de {na} y {nb} sean distintas ({{p}}).")
    r.tablas["ecdf"] = _ecdf(g)
    return r
