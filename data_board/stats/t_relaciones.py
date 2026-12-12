"""Proporciones, chi² + V de Cramér y correlaciones."""

from __future__ import annotations

import math

import numpy as np
import polars as pl
from scipy import stats
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

from . import efectos as E
from . import formato as F
from . import remuestreo as R
from .comun import Peticion, concluir, estadistico, hip_alt, hipotesis, muestra_info, nuevo
from .datos import PUNTOS_GRAFICO, Contexto, es_numerica, etiqueta, muestra, pares, semilla
from .errores import NoAplica
from .resultado import AMARILLO, VERDE, Efecto, Intervalo, ResultadoTest, Supuesto

_SI = {"sí", "si", "s", "yes", "y", "true", "verdadero", "1", "1.0", "positivo", "x", "ok"}
MAX_NIVELES = 30


def _binaria(df: pl.DataFrame, col: str, exito: str | None) -> tuple[pl.Series, str, list[str]]:
    """Columna binaria como booleana (éxito = True). Devuelve (serie con nulos, nivel de éxito, avisos)."""
    s = df[col]
    avisos: list[str] = []
    if s.dtype == pl.Boolean:
        return s, "true", avisos
    texto = s.cast(pl.String)
    niveles = [v for v in texto.drop_nulls().unique().sort().to_list()]
    if len(niveles) != 2:
        raise NoAplica(f"«{col}» tiene {len(niveles)} valores distintos; una proporción necesita exactamente 2.",
                       alternativa="chi2" if len(niveles) > 2 else None)
    if exito is None:
        cand = [v for v in niveles if v.strip().lower() in _SI]
        if cand:
            exito = cand[0]
        else:
            cuenta = texto.value_counts()
            exito = min(niveles, key=lambda v: cuenta.filter(pl.col(col) == v)["count"][0])
            avisos.append(f"Se cuenta como «éxito» el valor «{exito}» de «{col}» (el menos frecuente).")
    if str(exito) not in niveles:
        raise NoAplica(f"«{exito}» no es un valor de «{col}» ({', '.join(niveles)}).")
    return (texto == str(exito)), str(exito), avisos


def _wilson(x: int, n: int) -> tuple[float, float]:
    ci = stats.binomtest(x, n).proportion_ci(0.95, method="wilson")
    return float(ci.low), float(ci.high)


def proporciones(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    if not pet.col or not pet.grupo:
        raise NoAplica("Faltan columnas: `col` (resultado de dos valores) y `grupo` (dos grupos).")
    exito_s, exito, avisos = _binaria(df, pet.col, pet.exito)
    sub = pl.DataFrame({"y": exito_s, "g": df[pet.grupo].cast(pl.String)}).drop_nulls()
    nulos = df.height - sub.height
    tabla = sub.group_by("g").agg(pl.col("y").sum().alias("x"), pl.len().alias("n")).sort("g")
    if tabla.height != 2:
        raise NoAplica(f"«{pet.grupo}» tiene {tabla.height} grupos; este test compara 2.", alternativa="chi2")
    (g1, x1, n1), (g2, x2, n2) = [(r["g"], int(r["x"]), int(r["n"])) for r in tabla.iter_rows(named=True)]
    r = nuevo(pet, ctx, columnas={"valor": pet.col, "grupo": pet.grupo, "exito": exito})
    r.avisos += avisos
    muestra_info(r, n1 + n2, None, None, nulos)
    p1, p2 = x1 / n1, x2 / n2
    tab = np.array([[x1, n1 - x1], [x2, n2 - x2]])
    esperados = stats.contingency.expected_freq(tab)
    if (esperados < 5).any():
        res = stats.fisher_exact(tab, alternative=pet.alt)
        estadistico(r, "Fisher exacto (OR)", res.statistic, p=res.pvalue)
        r.extra["metodo"] = "Fisher exacto"
    else:
        z, pv = proportions_ztest([x1, x2], [n1, n2], alternative={"two-sided": "two-sided", "greater": "larger",
                                                                     "less": "smaller"}[pet.alt])
        estadistico(r, "z", z, p=pv)
        r.extra["metodo"] = "z de dos proporciones"
    hip_alt(r, pet, f"p({g1})", f"p({g2})")
    lo, hi = confint_proportions_2indep(x1, n1, x2, n2, method="newcomb", compare="diff")
    r.ic = Intervalo(f"diferencia de proporciones ({g1} − {g2})", p1 - p2, [float(lo), float(hi)],
                     metodo="Newcombe (Wilson)")
    # odds ratio (Woolf) y riesgo relativo (Katz), con corrección de Haldane si hay ceros
    a, b, c, d = (v + (0.5 if 0 in tab else 0) for v in (x1, n1 - x1, x2, n2 - x2))
    orr = (a * d) / (b * c)
    se_or = math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    rr = (a / (a + b)) / (c / (c + d))
    se_rr = math.sqrt(1 / a - 1 / (a + b) + 1 / c - 1 / (c + d))
    or_ic = [orr * math.exp(-1.96 * se_or), orr * math.exp(1.96 * se_or)]
    rr_ic = [rr * math.exp(-1.96 * se_rr), rr * math.exp(1.96 * se_rr)]
    r.efecto = Efecto("odds ratio", orr, or_ic, E.magnitud("or", orr), "Woolf (logarítmico)")
    r.intervalos.append(Intervalo("riesgo relativo", rr, rr_ic, metodo="Katz (logarítmico)"))
    h = E.h_cohen(p1, p2)
    r.extra.update({"h_cohen": h, "magnitud_h": E.magnitud("h", h), "riesgo_relativo": rr})
    r.grupos = [{"nombre": g, "exitos": x, "n": n, "proporcion": x / n, "ic": list(_wilson(x, n))}
                for g, x, n in ((g1, x1, n1), (g2, x2, n2))]
    ok = (esperados >= 5).all()
    r.supuestos.append(Supuesto("frecuencias esperadas ≥ 5", VERDE if ok else AMARILLO,
                                "Se cumplen." if ok else "Hay frecuencias esperadas < 5: se usa Fisher exacto."))
    r.texto.update({
        "proporciones": f"{F.num(100 * p1, 3)} % en {g1} frente a {F.num(100 * p2, 3)} % en {g2}",
        "ic": F.ic(100 * lo, 100 * hi, unidad="puntos"), "diferencia": F.num(100 * (p1 - p2), 3) + " puntos",
        "efecto": F.con_ic("OR", orr, *or_ic, cifras=3) + f" ({r.efecto.magnitud}); " + F.con_ic("RR", rr, *rr_ic, 3),
    })
    concluir(r, "proporciones", "La proporción de «" + exito + "» difiere entre grupos ({proporciones}; {p}; "
             "diferencia {diferencia} {ic}; {efecto}).",
             "No hay evidencia de que la proporción de «" + exito + "» difiera entre grupos ({proporciones}; {p}).")
    r.tablas["proporciones_ic"] = r.grupos
    r.tablas["or_rr"] = [{"nombre": "OR", "valor": orr, "ic": or_ic}, {"nombre": "RR", "valor": rr, "ic": rr_ic}]
    return r


def proporcion_una(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    if not pet.col:
        raise NoAplica("Falta la columna (`col`).")
    if pet.valor_h0 is None or not 0 < pet.valor_h0 < 1:
        raise NoAplica("Falta la proporción de H0 (`valor_h0`, entre 0 y 1).")
    exito_s, exito, avisos = _binaria(df, pet.col, pet.exito)
    s = exito_s.drop_nulls()
    x, n, p0 = int(s.sum()), s.len(), pet.valor_h0
    r = nuevo(pet, ctx, columnas={"valor": pet.col, "exito": exito})
    r.avisos += avisos
    muestra_info(r, n, None, None, df.height - n)
    if n * p0 < 10 or n * (1 - p0) < 10:
        res = stats.binomtest(x, n, p0, alternative=pet.alt)
        estadistico(r, "binomial exacta (éxitos)", x, p=res.pvalue)
        r.extra["metodo"] = "binomial exacta"
    else:
        z, pv = proportions_ztest(x, n, p0, alternative={"two-sided": "two-sided", "greater": "larger",
                                                         "less": "smaller"}[pet.alt], prop_var=p0)
        estadistico(r, "z", z, p=pv)
        r.extra["metodo"] = "z de una proporción"
    hip_alt(r, pet, f"p(«{exito}»)", F.num(p0))
    lo, hi = _wilson(x, n)
    r.ic = Intervalo("proporción", x / n, [lo, hi], metodo="Wilson")
    h = E.h_cohen(x / n, p0)
    r.efecto = Efecto("h de Cohen", h, None, E.magnitud("h", h))
    r.texto.update({"proporcion": F.num(100 * x / n, 3) + " %", "ic": F.ic(100 * lo, 100 * hi, unidad="%"),
                    "valor_h0": F.num(100 * p0, 3) + " %"})
    concluir(r, "proporcion_una", "La proporción de «" + exito + "» ({proporcion} {ic}) difiere de {valor_h0} ({p}).",
             "No hay evidencia de que la proporción de «" + exito + "» ({proporcion} {ic}) difiera de {valor_h0} ({p}).")
    r.tablas["proporcion_ic"] = {"valor": x / n, "ic": [lo, hi], "h0": p0}
    return r


# ── chi² ────────────────────────────────────────────────────────────────────────────────────────────────

def _codigos(s: pl.Series) -> tuple[np.ndarray, list[str]]:
    cat = s.cast(pl.String)
    niveles = cat.unique().sort().to_list()
    pos = {v: i for i, v in enumerate(niveles)}
    return np.array([pos[v] for v in cat.to_list()]), niveles


def _agrupar_raros(s: pl.Series, minimo: int = 5) -> tuple[pl.Series, list[str]]:
    cuenta = s.value_counts()
    raros = cuenta.filter(pl.col("count") < minimo)[s.name].to_list()
    if len(raros) >= 2:
        s = pl.Series(s.name, [("Otros" if v in raros else v) for v in s.to_list()])
        return s, [str(x) for x in raros]
    return s, []


def chi2(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    if not pet.col or not pet.col2:
        raise NoAplica("Faltan columnas: `col` y `col2` (categóricas).")
    for c in (pet.col, pet.col2):
        if c not in df.columns:
            raise NoAplica(f"No existe la columna «{c}».")
    sub = df.select(pl.col(pet.col).cast(pl.String).alias("a"), pl.col(pet.col2).cast(pl.String).alias("b")).drop_nulls()
    nulos = df.height - sub.height
    a, b = sub["a"], sub["b"]
    avisos = []
    for nom, s in (("a", a), ("b", b)):
        if s.n_unique() > MAX_NIVELES * 3:
            raise NoAplica(f"«{pet.col if nom == 'a' else pet.col2}» tiene {s.n_unique()} niveles; como mucho 30.")
    ca, na_ = _codigos(a)
    cb, nb_ = _codigos(b)
    tab = np.zeros((len(na_), len(nb_)))
    np.add.at(tab, (ca, cb), 1)
    esperados = stats.contingency.expected_freq(tab)
    if ((esperados < 5).mean() > 0.2 or (esperados < 1).any()) and tab.shape != (2, 2):
        a2, ra = _agrupar_raros(a.rename(pet.col))
        b2, rb = _agrupar_raros(b.rename(pet.col2))
        if ra or rb:
            avisos.append("Se agrupan en «Otros» los niveles con menos de 5 casos: " + ", ".join((ra + rb)[:6]) + ".")
            ca, na_ = _codigos(a2)
            cb, nb_ = _codigos(b2)
            tab = np.zeros((len(na_), len(nb_)))
            np.add.at(tab, (ca, cb), 1)
            esperados = stats.contingency.expected_freq(tab)
    if len(na_) > MAX_NIVELES or len(nb_) > MAX_NIVELES:
        raise NoAplica(f"La tabla es de {len(na_)} × {len(nb_)}; como mucho 30 × 30.")
    if min(tab.shape) < 2:
        raise NoAplica("Una de las dos variables tiene un solo valor.")
    r = nuevo(pet, ctx, columnas={"filas": pet.col, "columnas": pet.col2})
    r.avisos += avisos
    n = int(tab.sum())
    muestra_info(r, n, None, None, nulos)
    seed = semilla(ctx.fichero_hash, "chi2", pet.col, pet.col2)
    malos = (esperados < 5).mean()
    if tab.shape == (2, 2) and (esperados < 5).any():
        res = stats.fisher_exact(tab)
        estadistico(r, "Fisher exacto (OR)", res.statistic, p=res.pvalue)
        r.extra["metodo"] = "Fisher exacto"
        r.supuestos.append(Supuesto("frecuencias esperadas ≥ 5", AMARILLO, "Hay esperados < 5: se usa Fisher exacto."))
    else:
        res = stats.chi2_contingency(tab, correction=False)
        estadistico(r, "χ²", res.statistic, gl=int(res.dof), p=res.pvalue)
        r.extra["metodo"] = "χ² de Pearson"
        ok = malos <= 0.2 and not (esperados < 1).any()
        r.supuestos.append(Supuesto("frecuencias esperadas ≥ 5", VERDE if ok else AMARILLO,
                                    "Se cumplen en al menos el 80 % de las celdas." if ok else
                                    f"El {F.num(100 * malos, 2)} % de las celdas tiene esperado < 5; el p-valor es "
                                    "aproximado."))
    hipotesis(r, f"«{pet.col}» y «{pet.col2}» son independientes", f"«{pet.col}» y «{pet.col2}» están asociadas")
    v = E.cramer_v(tab)
    k = min(tab.shape) - 1

    def _v(idx):
        t = np.zeros_like(tab)
        np.add.at(t, (ca[idx], cb[idx]), 1)
        t = t[t.sum(axis=1) > 0][:, t.sum(axis=0) > 0]
        return E.cramer_v(t) if min(t.shape) > 1 else np.nan
    bt = R.ic_filas(_v, n, seed, b=1000)
    r.efecto = Efecto("V de Cramér", v, [bt[0], bt[1]] if bt else None, E.magnitud("cramer", v, gl_cramer=k),
                      bt[2] if bt else None)
    r.texto["efecto"] = F.con_ic("V", v, *(r.efecto.ic or [None, None]), cifras=2) + f" ({r.efecto.magnitud})"
    concluir(r, "chi2", f"«{pet.col}» y «{pet.col2}» están asociadas ({{p}}; {{efecto}}).",
             f"No hay evidencia de asociación entre «{pet.col}» y «{pet.col2}» ({{p}}).")
    fil, col = tab.sum(axis=1, keepdims=True), tab.sum(axis=0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        resid = (tab - esperados) / np.sqrt(esperados * (1 - fil / n) * (1 - col / n))
    r.tablas = {"filas": na_, "columnas": nb_, "observados": tab.astype(int).tolist(), "esperados": esperados.tolist(),
                "residuos_ajustados": np.nan_to_num(resid).tolist(),
                "proporcion_fila": (tab / np.maximum(fil, 1)).tolist()}
    fuertes = [(na_[i], nb_[j], resid[i, j]) for i in range(tab.shape[0]) for j in range(tab.shape[1])
               if abs(resid[i, j]) > 1.96]
    fuertes.sort(key=lambda t: -abs(t[2]))
    if fuertes:
        r.texto["celdas"] = "; ".join(f"{a_} × {b_} {'más' if z > 0 else 'menos'} de lo esperado"
                                      for a_, b_, z in fuertes[:4])
    return r


# ── correlaciones ───────────────────────────────────────────────────────────────────────────────────────

def _corr_base(df, pet, ctx, nombre):
    if not pet.col or not pet.col2:
        raise NoAplica("Faltan columnas: `col` y `col2` (numéricas).")
    x, y, excl = pares(df, pet.col, pet.col2)
    if len(x) < 10:
        raise NoAplica(f"Hacen falta al menos 10 pares completos; hay {len(x)}.")
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        raise NoAplica("Una de las dos columnas es constante.")
    r = nuevo(pet, ctx, columnas={"x": pet.col, "y": pet.col2})
    muestra_info(r, len(x), None, None, excl)
    seed = semilla(ctx.fichero_hash, nombre, pet.col, pet.col2)
    empates = 1 - min(len(np.unique(x)), len(np.unique(y))) / len(x)
    if empates > 0.5:
        r.avisos.append("Muchos valores repetidos en una de las columnas: la correlación se apoya en pocos niveles.")
    idx = muestra(np.arange(len(x)), PUNTOS_GRAFICO, seed)[0].astype(int)
    r.tablas["dispersion"] = {"x": x[idx].tolist(), "y": y[idx].tolist(), "muestra": len(x) > PUNTOS_GRAFICO}
    return r, x, y, seed


def pearson(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    r, x, y, seed = _corr_base(df, pet, ctx, "pearson")
    res = stats.pearsonr(x, y, alternative=pet.alt)
    estadistico(r, "r", res.statistic, gl=len(x) - 2, p=res.pvalue)
    hip_alt(r, pet, "ρ", "0")
    ci = res.confidence_interval(0.95)
    r.efecto = Efecto("r de Pearson", float(res.statistic), [float(ci.low), float(ci.high)],
                      E.magnitud("r", res.statistic), "z de Fisher")
    lin = stats.linregress(x, y)
    xs = np.linspace(x.min(), x.max(), 60)
    n = len(x)
    s = math.sqrt(((y - (lin.intercept + lin.slope * x)) ** 2).sum() / (n - 2))
    se = s * np.sqrt(1 / n + (xs - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum())
    t = stats.t.ppf(0.975, n - 2)
    yh = lin.intercept + lin.slope * xs
    r.tablas["recta"] = {"x": xs.tolist(), "y": yh.tolist(), "lo": (yh - t * se).tolist(), "hi": (yh + t * se).tolist(),
                         "pendiente": lin.slope, "corte": lin.intercept, "r2": lin.rvalue**2}
    r.extra.update({"pendiente": lin.slope, "corte": lin.intercept, "r2": lin.rvalue**2})
    r.texto.update({"efecto": F.con_ic("r", res.statistic, ci.low, ci.high, 2) + f" ({r.efecto.magnitud})",
                    "r2": f"R² = {F.num(lin.rvalue**2, 2)}"})
    concluir(r, "pearson", f"«{pet.col}» y «{pet.col2}» están correlacionadas linealmente ({{efecto}}; {{p}}).",
             f"No hay evidencia de correlación lineal entre «{pet.col}» y «{pet.col2}» ({{efecto}}; {{p}}).")
    return r


def spearman(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    r, x, y, seed = _corr_base(df, pet, ctx, "spearman")
    res = stats.spearmanr(x, y, alternative=pet.alt)
    rho = float(res.statistic)
    estadistico(r, "ρ", rho, p=res.pvalue)
    hip_alt(r, pet, "ρ_s", "0")
    if len(x) <= 2000:
        bt = R.ic(E.spearman_vec, (x, y), seed + 1, emparejado=True, vectorizado=True)
    else:
        se = math.sqrt((1 + rho**2 / 2) / (len(x) - 3))  # Bonett y Wright (2000)
        z = math.atanh(min(max(rho, -0.9999), 0.9999))
        bt = (math.tanh(z - 1.96 * se), math.tanh(z + 1.96 * se), "z de Fisher (Bonett y Wright)")
    r.efecto = Efecto("ρ de Spearman", rho, [bt[0], bt[1]] if bt else None, E.magnitud("r", rho), bt[2] if bt else None)
    r.texto["efecto"] = F.con_ic("ρ", rho, *(r.efecto.ic or [None, None]), cifras=2) + f" ({r.efecto.magnitud})"
    concluir(r, "spearman", f"«{pet.col}» y «{pet.col2}» tienen una relación monótona ({{efecto}}; {{p}}).",
             f"No hay evidencia de relación monótona entre «{pet.col}» y «{pet.col2}» ({{efecto}}; {{p}}).")
    idx = muestra(np.arange(len(x)), PUNTOS_GRAFICO, seed)[0].astype(int)
    r.tablas["rangos"] = {"x": stats.rankdata(x)[idx].tolist(), "y": stats.rankdata(y)[idx].tolist()}
    return r


def matriz_correlacion(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    cols = [c for c in pet.cols if c in df.columns and es_numerica(df, c)]
    if len(cols) < 3:
        raise NoAplica("Hacen falta al menos 3 columnas numéricas (`cols`).", alternativa="pearson")
    if len(cols) > 20:
        raise NoAplica("Como mucho 20 columnas.")
    m = df.select([pl.col(c).cast(pl.Float64) for c in cols]).to_numpy()
    ok = np.isfinite(m).all(axis=1)
    m = m[ok]
    if len(m) < 10:
        raise NoAplica("Menos de 10 filas completas.")
    metodo = "spearman" if (pet.test == "matriz_correlacion" and pet.distribucion == "spearman") else "pearson"
    r = nuevo(pet, ctx, columnas={"cols": cols})
    muestra_info(r, len(m), None, None, int((~ok).sum()))
    k = len(cols)
    cor, pv = np.eye(k), np.zeros((k, k))
    for i in range(k):
        for j in range(i + 1, k):
            res = (stats.spearmanr if metodo == "spearman" else stats.pearsonr)(m[:, i], m[:, j])
            cor[i, j] = cor[j, i] = res.statistic
            pv[i, j] = pv[j, i] = res.pvalue
    from statsmodels.stats.multitest import multipletests
    iu = np.triu_indices(k, 1)
    adj = np.zeros((k, k))
    adj[iu] = multipletests(pv[iu], method="fdr_bh")[1]
    adj = adj + adj.T
    r.extra = {"metodo": metodo}
    r.tablas["matriz"] = {"columnas": cols, "r": cor.tolist(), "p_ajustado": adj.tolist()}
    fuertes = sorted(((cols[i], cols[j], cor[i, j]) for i, j in zip(*iu) if adj[i, j] < pet.alfa),
                     key=lambda t: -abs(t[2]))
    r.texto["fuertes"] = "; ".join(f"{a} ~ {b} ({F.num(v, 2)})" for a, b, v in fuertes[:5]) or "ninguna significativa"
    r.conclusion = {"rechaza_h0": None, "plantilla": "matriz_correlacion",
                    "frase": "Correlaciones significativas tras Benjamini-Hochberg: " + r.texto["fuertes"] + "."}
    return r
