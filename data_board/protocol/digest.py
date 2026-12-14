"""Engine results -> the text the model reads to write the answer: English, labelled, every figure already computed.

The engines keep their own texts for the cards (interface language). Here the raw fields are used, so a figure never
reaches the model without a name. Order matters for a small model: verdict first, then the figures, then cautions.
"""

from __future__ import annotations

import re
from typing import Any

import polars as pl

from . import vocabulary as V
from .numbers import ci, num, pvalue

# verdict per test: (null hypothesis rejected, not rejected). {a} {b} are the columns, {p} the p-value.
_VERDICTS = {
    "shapiro": ("{a} is NOT normally distributed ({p})", "{a} is compatible with a normal distribution ({p})"),
    "bondad_ajuste": ("{a} does NOT follow a {dist} distribution ({p})", "{a} is compatible with a {dist} distribution ({p})"),
    "levene": ("the variances are different ({p})", "no evidence that the variances differ; they can be treated as equal ({p})"),
    "t_welch": ("the mean of {a} differs between groups of {b} ({p})", "no evidence that the mean of {a} differs between groups of {b} ({p})"),
    "anova": ("at least one group of {b} has a different mean of {a} ({p})", "no evidence that the mean of {a} changes between groups of {b} ({p})"),
    "mann_whitney": ("{a} tends to take different values in the two groups of {b} ({p})", "no evidence that {a} differs between the two groups of {b} ({p})"),
    "kruskal": ("at least one group of {b} tends to different values of {a} ({p})", "no evidence that {a} differs between groups of {b} ({p})"),
    "ks2": ("the two distributions are different ({p})", "no evidence that the two distributions differ ({p})"),
    "t_pareada": ("{a} and {b} differ on the same rows ({p})", "no evidence that {a} and {b} differ on the same rows ({p})"),
    "friedman": ("at least one column tends to different values ({p})", "no evidence that the columns differ ({p})"),
    "t_una": ("the mean of {a} differs from {h0} ({p})", "no evidence that the mean of {a} differs from {h0} ({p})"),
    "wilcoxon_una": ("the median of {a} differs from {h0} ({p})", "no evidence that the median of {a} differs from {h0} ({p})"),
    "varianza_una": ("the variance of {a} differs from {h0} ({p})", "no evidence that the variance of {a} differs from {h0} ({p})"),
    "proporcion_una": ("the proportion differs from {h0} ({p})", "no evidence that the proportion differs from {h0} ({p})"),
    "proporciones": ("the proportion differs between groups of {b} ({p})", "no evidence that the proportion differs between groups of {b} ({p})"),
    "chi2": ("{a} and {b} are associated ({p})", "no evidence of association between {a} and {b} ({p})"),
    "pearson": ("{a} and {b} are linearly correlated, {sign} ({p})", "no evidence of linear correlation between {a} and {b} ({p})"),
    "spearman": ("{a} and {b} are correlated, {sign} ({p})", "no evidence of correlation between {a} and {b} ({p})"),
    "parcial": ("{a} and {b} remain correlated after controlling for {control}, {sign} ({p})",
                "no evidence of correlation between {a} and {b} after controlling for {control} ({p})"),
    "mantel_haenszel": ("{a} and {b} are associated after taking {control} into account ({p})",
                        "no evidence of association between {a} and {b} after taking {control} into account ({p})"),
}
for _same, _as in (("anderson", "shapiro"), ("fligner", "levene"), ("permutacion", "t_welch"), ("kendall", "spearman"),
                   ("wilcoxon_pareado", "t_pareada")):
    _VERDICTS[_same] = _VERDICTS[_as]

_EFFECTS = {"g de Hedges": "Hedges' g", "η²": "eta squared", "ε²": "epsilon squared", "r biserial de rangos":
            "rank-biserial r", "d de Cohen": "Cohen's d", "d_z": "Cohen's d_z", "V de Cramér": "Cramér's V",
            "odds ratio": "odds ratio", "h de Cohen": "Cohen's h", "r de Pearson": "Pearson r", "ρ de Spearman":
            "Spearman rho", "τ-b de Kendall": "Kendall tau-b", "r parcial": "partial r", "W de Kendall": "Kendall's W",
            "odds ratio común (Mantel-Haenszel)": "common odds ratio", "r de rangos con signo": "signed-rank r",
            "D (distancia máxima entre distribuciones acumuladas)": "D (largest gap between cumulative distributions)"}
_PHRASES = [  # engine notices the model should pass on; anything not listed is passed as it is
    (r"n muy grande: con tantos datos casi cualquier diferencia es significativa; el efecto es (\w+)\.",
     lambda m: f"very large n: almost any difference is significant; the effect is {V.MAGNITUDES.get(m[1], m[1])}."),
    (r"Con muchos datos, los tests de normalidad detectan.*",
     "with many rows, normality tests detect deviations of no practical importance; look at skewness and the QQ plot."),
    (r"Con menos de 20 datos, Anderson-Darling tiene poca potencia\.", "fewer than 20 rows: low power."),
    (r"Muchos valores repetidos en una de las columnas.*", "many repeated values in one column: the correlation rests on few levels."),
    (r"Hay muchos empates o asimetría fuerte.*", "many ties or strong skew; Fligner-Killeen would be more robust."),
    (r"Hay muchos valores repetidos: el p-valor es conservador.*", "many repeated values: the p-value is conservative."),
    (r"La columna «(.+?)» parece un peso muestral.*", r"column \1 looks like a sampling weight; it was not used as such."),
    (r"Se cuenta como «éxito» el valor «(.+?)» de «(.+?)» \(el menos frecuente\)\.", r"the event counted is \2 = \1."),
    (r"Ninguna distribución candidata ajusta bien.*", "no candidate distribution fits well; the first one is only the least bad."),
    (r"Se agrupan en «Otros» los niveles con menos de 5 casos: (.*)", r"levels with fewer than 5 rows were merged into Others: \1"),
    (r"(\d+) niveles con menos de (\d+) datos se agrupan.*?: (.*)", r"\1 levels with fewer than \2 rows were merged or dropped: \3"),
    (r"Estratos sin información \(un margen vacío\), no se usan: (.*)", r"strata without information, not used: \1"),
    (r"(\d+) pares sin cambio.*", r"\1 pairs with no change do not count."),
    (r"Se interpolan (\d+) periodos sin dato\.", r"\1 missing periods were interpolated."),
    (r"La serie se agrega a un valor (?:medio )?por (\w+).*",
     lambda m: f"the series was averaged to one value per {_PERIODS.get(m[1], m[1])} (it had repeated or irregular dates)."),
    (r"Modelo lineal sobre una respuesta sí/no.*", "linear model on a yes/no target; logistic is the natural choice."),
    (r"Solo las filas con (.+) \((\d+) de (\d+)\)\.", r"computed only on the rows with \1 (\2 of \3)."),
    (r"No se usa (.+): determina por completo «(.+?)»\.", r"\1 was left out: it determines \2 completely (one is computed from the other)."),
    (r"Separación \(casi\) perfecta.*", "(almost) perfect separation: a predictor classifies without error, odds ratios are unreliable."),
    (r"El ajuste no convergió del todo.*", "the fit did not fully converge; figures may be unstable."),
    (r"Hacen falta al menos (\d+) (?:valores|pares completos|puntos|filas completas)[;,].*?(\d+)\.?", r"at least \1 values are needed; there are \2."),
    (r"«(.+?)» no es numérica\.", r"\1 is not numeric."),
    (r"«(.+?)» es constante\.", r"\1 is constant."),
    (r"Una de las dos columnas es constante\.", "one of the two columns is constant."),
    (r"Una de las dos variables tiene un solo valor\.", "one of the two columns has a single value."),
    (r"«(.+?)» tiene (\d+) (?:niveles|grupos).*", r"\1 has \2 groups, not valid for this test."),
    (r"La (.+?) solo admite valores positivos y «(.+?)» tiene ceros.*", r"that distribution only takes positive values and \2 has zeros or negatives."),
    (r"Faltan (?:columnas|parámetros): (.*)", r"missing columns or parameters: \1"),
    (r"No existe la columna «(.+?)»\.", r"column \1 does not exist."),
    (r"Falta decir cuándo: el modelo usa (.+) de «(.+?)»\.", r"this model needs the moment of the prediction: it uses \1, taken from \2, and no date was given."),
    (r"Falta la hora: .*«(.+?)» solo dice el día\.", r"this model uses the hour of the day and \1 only says the day: the hour is needed."),
    (r"No se entiende la fecha «(.+?)».*", r"the date \1 of the prediction was not understood."),
    (r"La columna «(.+?)» no tiene horas, días.*", r"a model cannot use a single date of \1: its rows are too far apart to have hours or weekdays."),
    (r"una predicción de la serie a lo largo del tiempo", "a forecast of the series over time"),
]
_CHECKS = {"normalidad": "normality", "normalidad de las diferencias": "normality of the differences",
           "varianzas iguales": "equal variances", "frecuencias esperadas ≥ 5": "expected counts of at least 5",
           "casos completos representativos": "complete rows are representative (rows with nulls were dropped)",
           "OR homogéneo entre estratos": "same association in every stratum", "Normalidad de residuos": "normal residuals",
           "Varianza constante": "constant variance", "Sin multicolinealidad": "absence of multicollinearity",
           "Puntos influyentes": "absence of influential points", "Residuos sin autocorrelación": "residuals without autocorrelation",
           "Residuos normales": "normal residuals", "Sin sobreajuste": "no overfitting",
           "Eventos por variable": "enough events per variable", "Sobredispersión": "no overdispersion", "serie regular": "evenly spaced dates"}
_METRICS = {"rmse": "RMSE", "mae": "MAE", "r2": "R²", "auc": "AUC", "brier": "Brier", "exactitud": "accuracy",
            "sensibilidad": "sensitivity", "especificidad": "specificity", "log_loss": "log-loss", "mase": "MASE",
            "mape": "MAPE %", "aic": "AIC"}


def english(text: Any) -> str:
    """An engine notice in English; unknown ones go through unchanged (the model understands them)."""
    t = str(text or "").strip()
    for rx, rep in _PHRASES:
        m = re.fullmatch(rx, t, re.S)
        if m:
            return rep(m) if callable(rep) else m.expand(rep)
    return t.replace("«", '"').replace("»", '"')


def _dict(r: Any) -> dict:
    return r.to_dict() if hasattr(r, "to_dict") else (r or {})


def _size(m: str | None) -> str:
    return f", {V.MAGNITUDES.get(m, m)}" if m else ""


def _cautions(d: dict) -> list[str]:
    out = [english(a) for a in (d.get("avisos") or [])[:3]]
    for s in d.get("supuestos") or []:
        if s.get("estado") in ("amarillo", "rojo") and len(out) < 4:
            out.append(("not met: " if s["estado"] == "rojo" else "doubtful: ") + _CHECKS.get(s["nombre"], s["nombre"]))
    return [f"caution: {a}" for a in out]


def _not_applicable(head: str, d: dict) -> str:
    alt = d.get("alternativa")
    tail = f" Alternative: {V.TEST_NAMES.get(alt) or V.MODEL_NAMES.get(alt) or english(alt)}." if alt else ""
    return f"{head}\nNOT APPLICABLE: {english(d.get('motivo')) or 'it could not be computed'}{tail}"


# ------------------------------------------------------------------------------------------------ tests
def test_digest(r: Any, why: str = "") -> str:
    d = _dict(r)
    test, cols = d.get("test") or "", d.get("columnas") or {}
    names = [str(x) for v in cols.values() if v for x in (v if isinstance(v, list) else [v])]
    student = test == "t_welch" and (d.get("ic") or {}).get("metodo") == "t de Student"
    head = f"## TEST {'Student t-test (equal variances)' if student else V.TEST_NAMES.get(test, test)}" + (f" [{', '.join(names)}]" if names else "")
    if d.get("estado") != "ok":
        return _not_applicable(head, d)
    lines = []
    adj = d.get("p_ajustado") or {}
    corrected = (adj.get("familia") or 1) > 1 and adj.get("valor") is not None
    p = adj["valor"] if corrected else d.get("p")
    ex, eff = d.get("extra") or {}, d.get("efecto") or {}
    reject = (d.get("conclusion") or {}).get("rechaza_h0")
    if test in _VERDICTS and p is not None and reject is not None:
        wide = cols.get("grupo") == "variable" and cols.get("valor") == "valor"
        ab = [g["nombre"] for g in d.get("grupos") or []][:2] if wide else names[:2]
        if cols.get("sujeto") and len(ex.get("mediciones") or []) == 2:      # paired, one row per measurement
            ab = [f"{cols.get('valor') or cols.get('col') or names[0]} with {cols.get('grupo') or names[1]} = {m}" for m in ex["mediciones"]]
        values = {"a": ab[0] if ab else "", "b": ab[1] if len(ab) > 1 else "", "p": pvalue(p),
                  "sign": "positive" if (eff.get("valor") or 0) > 0 else "negative",
                  "control": cols.get("control") or cols.get("estrato") or "", "h0": num((d.get("parametros") or {}).get("valor_h0")),
                  "dist": _dist(d)}
        lines.append("verdict: " + _VERDICTS[test][0 if p < d.get("alfa", 0.05) else 1].format(**values))
    if why:
        lines.append(f"why this test: {why}")
    st = d.get("estadistico") or {}
    if st.get("valor") is not None and p is not None:
        gl = st.get("gl")
        gl = "" if gl is None else "(" + ", ".join(num(g, 4) for g in (gl if isinstance(gl, list) else [gl])) + ")"
        lines.append(f"statistic: {_stat_name(st['nombre'])}{gl} = {num(st['valor'])}, {pvalue(d['p'])}"
                     + (f"; corrected for {adj['familia']} tests in this chat: {pvalue(p)}" if corrected else ""))
    if eff.get("valor") is not None:
        lines.append(f"effect size: {_EFFECTS.get(eff['nombre'], eff['nombre'])} = {ci(eff['valor'], eff.get('ic'))}"
                     + _size(eff.get("magnitud")))
    lines += _intervals(d) + _groups(d) + _specific(test, d, ex)
    n = (d.get("datos") or {}).get("n_usado")
    nulls = (d.get("datos") or {}).get("nulos_excluidos")
    if n:
        lines.append(f"n = {num(n)}" + (f" ({num(nulls)} rows with nulls excluded)" if nulls else ""))
    return "\n".join([head, *lines, *_cautions(d)])


_STATS = {"H": "H", "χ² CMH": "CMH chi2", "Fisher exacto (OR)": "Fisher exact test, odds ratio"}


def _stat_name(s: str) -> str:
    return _STATS.get(s, s)


def _dist(d: dict) -> str:
    h0 = (d.get("hipotesis") or {}).get("h0", "")
    back = {"log-normal": "lognormal", "exponencial": "exponential", "t de Student": "Student t", "uniforme": "uniform"}
    name = h0.rsplit("sigue una ", 1)[-1].strip() if "sigue una " in h0 else ""
    return back.get(name, name) or "given"


def _intervals(d: dict) -> list[str]:
    names = {"media": "mean", "mediana": "median", "proporción": "proportion", "riesgo relativo": "relative risk",
             "desviación típica": "standard deviation", "varianza": "variance"}
    out = []
    for i in [d.get("ic"), *(d.get("intervalos") or [])]:
        if not i or i.get("valor") is None:
            continue
        que = i["que"]
        for es, en in (("diferencia de medias", "difference of means"), ("diferencia de proporciones", "difference of proportions"),
                       ("diferencia media", "mean difference"), ("diferencia de medianas", "difference of medians"),
                       ("mediana de las diferencias", "median of the differences")):
            que = que.replace(es, en)
        out.append(f"{names.get(que, que)}: {ci(i['valor'], i.get('ic'))}")
    return out[:4]


def _groups(d: dict) -> list[str]:
    g = d.get("grupos") or []
    if not g:
        return []
    if "proporcion" in g[0]:
        return ["groups: " + "; ".join(f"{x['nombre']}: {num(100 * x['proporcion'])}% ({num(x['exitos'])} of {num(x['n'])})" for x in g[:8])]
    if "media" not in g[0]:
        return []
    return ["groups: " + "; ".join(f"{x['nombre']}: mean {num(x['media'])}, median {num(x['mediana'])}, SD {num(x['de'])}, n {num(x['n'])}"
                                   for x in g[:8]) + (f"; and {len(g) - 8} more" if len(g) > 8 else "")]


def _specific(test: str, d: dict, ex: dict) -> list[str]:
    t = d.get("texto") or {}
    if test == "describir":
        keys = [("media", "mean"), ("mediana", "median"), ("de", "standard deviation"), ("min", "min"), ("max", "max"),
                ("q1", "Q1"), ("q3", "Q3"), ("iqr", "interquartile range"), ("asimetria", "skewness"),
                ("curtosis_exceso", "excess kurtosis")]
        return ["; ".join(f"{en} {num(ex[k])}" for k, en in keys if ex.get(k) is not None)]
    if test in ("shapiro", "anderson"):
        return [f"shape: skewness {num(ex.get('asimetria'))}, excess kurtosis {num(ex.get('curtosis_exceso'))}, QQ R² {num(ex.get('r2_qq'))}"]
    if test == "qq":
        return [f"QQ R² {num(ex.get('r2_qq'))}; {num(100 * (ex.get('fuera_banda') or 0))}% of points outside the 95% band"]
    if test in ("levene", "fligner") and ex.get("razon_de"):
        return [f"the largest SD is {num(ex['razon_de'])} times the smallest"]
    if test == "ajuste":
        c = ex.get("candidatas") or []
        back = {v: k for k, v in V.DISTRIBUTIONS.items()}
        rank = "; ".join(f"{back.get(x['distribucion'], x['distribucion'])} (delta AIC {num(x['delta_aic'])})" for x in c[:4])
        ok = d.get("p") is not None and d["p"] >= d.get("alfa", 0.05)
        return [f"best candidate: {back.get(c[0]['distribucion'], c[0]['distribucion'])}, "
                + ("and its fit is not rejected" if ok else "but its fit is rejected"), f"ranking: {rank}"] if c else []
    if test == "ks2" and ex.get("punto") is not None:
        return [f"largest gap between the cumulative distributions: at {num(ex['punto'])}"]
    if test == "parcial":
        return [f"without controlling, r = {num(ex.get('r_simple'))}"]
    if test == "mantel_haenszel":
        out = ["by stratum: " + "; ".join(f"{x['nombre']}: odds ratio {ci(x['valor'], x['ic'])}, n {num(x['n'])}" for x in ex.get("estratos", [])[:6])]
        if ex.get("homogeneidad_p") is not None:
            same = ex["homogeneidad_p"] >= d.get("alfa", 0.05)
            out.append(f"does the association change across strata? {'no evidence that it does' if same else 'YES'} "
                       f"(Breslow-Day {pvalue(ex['homogeneidad_p'])})")
        return out
    if test == "chi2" and t.get("celdas"):
        cells = t["celdas"].replace(" más de lo esperado", " more than expected").replace(" menos de lo esperado", " fewer than expected")
        return [f"cells that stand out: {cells}"]
    if test == "matriz_correlacion":
        s = t.get("fuertes", "")
        return [f"significant correlations (corrected for multiple tests), strongest first: {_dots(s) if '~' in s else 'none'}"]
    if test in ("anova", "kruskal", "friedman"):
        pairs = (ex.get("post_hoc") or {}).get("pares") or []
        sig = [f"{x['a']} vs {x['b']}" for x in pairs if (x.get("p_ajustado") if x.get("p_ajustado") is not None else 1) < 0.05]
        if not pairs:
            return []
        return [f"pairs that differ (adjusted): {', '.join(sig[:10]) or 'none'}", *_extremes(test, d, pairs)]
    if test == "stl" and ex.get("periodo"):
        return [f"result: trend strength {_strength(ex['fuerza_tendencia'])}, seasonal strength {_strength(ex['fuerza_estacionalidad'])} "
                f"(0 = none, 1 = total); period {num(ex['periodo'])}, one point per {_PERIODS.get(ex.get('frecuencia'), ex.get('frecuencia'))}"]
    if test == "estacionariedad" and ex.get("adf"):
        return [f"result: the series is {_STATIONARY.get(ex.get('veredicto'), ex.get('veredicto'))} "
                f"(ADF {pvalue(ex['adf']['p'])}, KPSS {pvalue(ex['kpss']['p'])})"]
    if test == "autocorrelacion" and ex.get("retardos_lb"):
        some = d.get("p") is not None and d["p"] < d.get("alfa", 0.05)
        lags = ", ".join(str(x) for x in (ex.get("retardos_pacf") or [])[:6]) or "none"
        return [f"result: {'there is autocorrelation' if some else 'no evidence of autocorrelation'} (Ljung-Box up to lag "
                f"{num(ex['retardos_lb'])}); significant PACF lags: {lags}"]
    if test == "potencia" and ex.get("n_por_efecto"):
        unit, name = " per group" if ex.get("n_es_por_grupo") else "", ex["efecto_nombre"]
        par = d.get("parametros") or {}
        need = "; ".join(f"{V.MAGNITUDES.get(x['efecto'], x['efecto'])} effect ({name} = {num(x[name])}): {num(x['n'])}{unit}" for x in ex["n_por_efecto"])
        out = [f"result: rows needed for {num(100 * par.get('potencia', 0.8))}% power, alpha {num(d.get('alfa', 0.05))}: {need}"]
        if ex.get("n_necesario"):
            out.append(f"for the effect asked ({name} = {num(par.get('efecto'))}): {num(ex['n_necesario'])}{unit}")
        if ex.get("n_actual"):
            out.append(f"with the current {num(ex['n_actual'])}{unit}, the smallest detectable effect is {name} = {num(ex['efecto_minimo_detectable'])}")
        return out
    if test in ("potencia", "stl", "estacionariedad", "autocorrelacion"):
        frase = (d.get("conclusion") or {}).get("frase")
        return [f"result: {_dots(frase)}"] if frase else []
    return []


def _extremes(test: str, d: dict, pairs: list[dict]) -> list[str]:
    """"Which one is best?" has no single winner when others cannot be told apart from it."""
    key = "media" if test == "anova" else "mediana"
    groups = [g for g in d.get("grupos") or [] if g.get(key) is not None]
    if len(groups) < 3:
        return []
    ranked = [g["nombre"] for g in sorted(groups, key=lambda g: g[key])]
    out = []
    for word, name in (("highest", ranked[-1]), ("lowest", ranked[0])):
        tied = [x["b"] if x["a"] == name else x["a"] for x in pairs
                if name in (x["a"], x["b"]) and not (x.get("p_ajustado") is not None and x["p_ajustado"] < 0.05)]
        out.append(f"{word}: {name}" + (f", but NOT significantly different from {', '.join(tied[:6])}" if tied else ", different from all the others"))
    return out


_PERIODS = {"hora": "hour", "día": "day", "semana": "week", "mes": "month", "trimestre": "quarter", "año": "year"}
_STATIONARY = {"estacionaria": "stationary", "no_estacionaria": "NOT stationary",
               "contradictorio": "undecided: the two tests contradict each other (probably a trend)",
               "indeterminado": "undecided: too few data"}


def _strength(v: float) -> str:
    return f"{num(v)} ({'weak' if v < 0.3 else 'moderate' if v < 0.64 else 'strong'})"


def _dots(s: str) -> str:
    """Decimal commas of an engine text -> points."""
    return re.sub(r"(?<=\d),(?=\d)", ".", s).replace("−", "-").replace("«", '"').replace("»", '"')


# ------------------------------------------------------------------------------------------------ models
def model_digest(r: Any) -> str:
    d = _dict(r)
    if d.get("test") == "comparar_modelos":
        return _comparison(d)
    name = V.MODEL_NAMES.get(d.get("modelo", ""), d.get("nombre_modelo", ""))
    head = f"## MODEL {d.get('id', '')} {name}: {d.get('formula', '')}".rstrip(" :")
    if d.get("estado") != "ok":
        return _not_applicable(head, d)
    n, lost = (d.get("datos") or {}).get("n"), (d.get("datos") or {}).get("descartadas")
    lines = [f"chosen: {'automatically' if d.get('modo') == 'auto' else 'by the user'}" + (f", starting from {d['base']}" if d.get("base") else "")
             + (f"; n = {num(n)}" if n else "")
             + (f" ({num(lost)} of {num(n + lost)} rows left out because of empty cells)" if n and lost else "")]
    target = (d.get("columnas") or {}).get("respuesta", "the target")
    lines += _prediction(d, target) + _effects(d, target) + _quality(d)
    if d.get("p") is not None:
        lines.append(f"whole model: {pvalue(d['p'])}")
    return "\n".join([head, *lines, *_cautions(d)])


def _effects(d: dict, target: str) -> list[str]:
    if (d.get("columnas") or {}).get("fecha"):
        return []
    kind, yes, no = d.get("modelo"), [], []
    event, refs = (d.get("datos") or {}).get("exito"), (d.get("datos") or {}).get("referencias") or {}
    for c in d.get("coeficientes") or []:
        term = str(c.get("termino", ""))
        if term.startswith("("):
            continue
        p = c.get("p")
        if p is not None and p >= 0.05:
            no.append(f"{term} (coefficient {num(c['estimacion'])}, {pvalue(p)})")
            continue
        who = f"{term.replace('[', ' = ').rstrip(']')} (vs {refs.get(term.split('[')[0], 'the reference level')})" if "[" in term else f"one more unit of {term}"
        if kind in ("lineal", "lineal_robusta"):
            v = c["estimacion"]
            yes.append(f"- {who}: {target} {'rises' if v > 0 else 'falls'} by {num(abs(v))}, coefficient {ci(v, c.get('ic'))}, {pvalue(p)}")
        else:
            v = c.get("efecto")
            what = f"odds of {target} = {event}" if kind == "logistica" else f"mean of {target}"
            yes.append(f"- {who}: multiplies the {what} by {ci(v, c.get('efecto_ic'))} ({'raises' if (v or 0) > 1 else 'lowers'}), {pvalue(p)}")
    out = ["what influences it (others held constant):", *yes[:10]] if yes else ["no predictor has a clear effect"]
    dropped = [str(p["quitado"]) for p in d.get("seleccion") or [] if isinstance(p, dict) and p.get("quitado")]
    return out + ([f"no clear effect: {', '.join(no[:8])}"] if no else []) \
        + ([f"tried and left out because they did not improve the model: {', '.join(dropped[:12])}"] if dropped else [])


def _quality(d: dict) -> list[str]:
    v, fit = d.get("validacion") or {}, d.get("ajuste") or {}
    out = []
    if v.get("mase") is not None:
        better = "better" if v["mase"] < 1 else "worse"
        out.append(f"on unseen periods ({num(v.get('origenes'))} trials, {num(v.get('h'))} steps): MASE {num(v['mase'])} "
                   f"({better} than repeating the last season), RMSE {num(v.get('rmse'))}, MAE {num(v.get('mae'))}, MAPE {num(v.get('mape'))}%")
    elif v.get("fuera"):
        outside, inside = v["fuera"], v.get("dentro") or {}
        keys = [k for k in ("r2", "rmse", "mae", "auc", "exactitud", "sensibilidad", "especificidad", "brier") if outside.get(k) is not None]
        out.append("on unseen data: " + ", ".join(f"{_METRICS[k]} {num(outside[k])}" for k in keys[:5])
                   + (f" (R² on the data used to fit: {num(inside['r2'])})" if inside.get("r2") is not None else ""))
        if v.get("sobreajuste"):
            out.append("caution: possible overfitting")
    if fit.get("r2") is not None:
        out.append(f"fit: R² {num(fit['r2'])}, typical error {num(fit.get('sigma'))}")
    elif fit.get("pseudo_r2") is not None:
        out.append(f"fit: McFadden pseudo-R² {num(fit['pseudo_r2'])}")
    return out


def _prediction(d: dict, target: str) -> list[str]:
    pr = d.get("prediccion") or {}
    pts = pr.get("puntos") or []
    if not pts:
        return []
    if pr.get("modo") == "horizonte":
        keep = pts if len(pts) <= 12 else [pts[i] for i in sorted({round(k * (len(pts) - 1) / 11) for k in range(12)})]
        out = [f"forecast of {target} (95% interval): " + "; ".join(f"{p['fecha']}: {ci(p['media'], p.get('ip95'))}" for p in keep)]
        every = _PERIODS.get((d.get("datos") or {}).get("frecuencia"), "period")
        if (d.get("spec") or {}).get("agregacion") == "suma":
            out.insert(0, f"total of {target} over the {len(pts)} {every}s of the forecast: {num(sum(p['media'] for p in pts))}" if len(pts) > 1
                       else f"the forecast is for ONE {every}")
        return out
    unit = f"probability of {target} = {(d.get('datos') or {}).get('exito')}" if d.get("modelo") == "logistica" else f"expected {target}"
    asked = pr.get("modo") == "filas"
    keep = pts[:6] if asked or len(pts) <= 6 else [pts[0], pts[-1]]
    var = pr.get("variar")
    out = []
    for p in keep:
        at = ", ".join(f"{k} = {num(v) if isinstance(v, (int, float)) else v}" for k, v in (p.get("x") or {}).items() if asked or k == var)
        new = f"; a single new row would fall in [{num(p['ip'][0])}, {num(p['ip'][1])}]" if p.get("ip") and asked else ""
        out.append(f"{'prediction' if asked else 'example'} at {at or 'typical values'}: {unit} {ci(p['media'], p.get('ic'))}{new}"
                   + (f" (EXTRAPOLATION outside the data in {', '.join(p['extrapola'])})" if p.get("extrapola") else ""))
    return out


def _comparison(d: dict) -> str:
    head = f"## MODEL COMPARISON {d.get('id', '')}"
    if d.get("estado") != "ok":
        return _not_applicable(head, d)
    rows = []
    for t in d.get("tabla") or []:
        m = ", ".join(f"{_METRICS[k]} {num(t[k])}" for k in ("mase", "rmse", "auc", "r2", "aic") if t.get(k) is not None)
        rows.append(f"- {t.get('id')} {V.MODEL_NAMES.get(t.get('modelo'), t.get('nombre'))}: {t.get('formula', '')}: {m}")
    best = next((t for t in d.get("tabla") or [] if t.get("id") == d.get("mejor")), None)
    verdict = [f"predicts best on unseen data ({_METRICS.get(d.get('metrica'), d.get('metrica'))}): {d.get('mejor')} "
               f"{V.MODEL_NAMES.get(best.get('modelo'), '')}"] if best else []
    chosen = next((c for c in d.get("candidatos") or [] if c.get("id") == d.get("mejor")), None)
    return "\n".join([head, *verdict, "same rows and same folds for all:", *rows]) + (f"\n{model_digest(chosen)}" if chosen else "")


def result_digest(r: Any, why: str = "") -> str:
    d = _dict(r)
    return model_digest(d) if d.get("test") in ("modelo", "comparar_modelos") else test_digest(d, why)


def stand_outs(r: Any, df: pl.DataFrame) -> str:
    """"Which team does better than its budget?": the rows furthest above and below the model, when a text column names
    each row. `df`: the rows the model was fitted on, with its filters applied. "" when it does not apply."""
    d = _dict(r)
    pts, target = (d.get("tablas") or {}).get("puntos") or {}, (d.get("columnas") or {}).get("respuesta")
    if d.get("modelo") not in ("lineal", "lineal_robusta") or (d.get("tablas") or {}).get("muestreado") or target not in df.columns:
        return ""
    label = next((c for c, t in df.schema.items() if t == pl.String and not df[c].null_count() and df[c].n_unique() == df.height), None)
    rows = list(zip(pts.get("fila") or [], pts.get("observado") or [], pts.get("ajustado") or []))
    if label is None or len(rows) < 5 or any(i >= df.height or df[target][i] != seen for i, seen, _ in rows):
        return ""                                        # the second check: transformed target, or other row numbers
    rows.sort(key=lambda p: p[2] - p[1])
    line = lambda some: "; ".join(f"{df[label][i]} {num(seen)} (model: {num(fit)})" for i, seen, fit in some)  # noqa: E731
    return f"highest {target} for what the model expects, by {label}: {line(rows[:3])}\nlowest: {line(rows[:-4:-1])}"


def fitted_models(store: Any, df: pl.DataFrame | None = None, last: int = 6) -> list[str]:
    """One line per model already fitted in this chat, so the model can name its `base`."""
    from ..modelos.moments import from_dates

    out = []
    for id_, m in list(store.modelos.items())[-last:]:
        r = m["resultado"]
        out.append(f"{id_}: {V.MODEL_NAMES.get(r.get('modelo'), r.get('nombre_modelo', ''))} {r.get('formula', '')}"
                   f" ({'automatic' if r.get('modo') == 'auto' else 'by the user'})"
                   + "".join(f'; {" and ".join(parts)} come from {date}: to predict, give "{date}":"YYYY-MM-DD HH:MM" in "at"'
                             for date, parts in (from_dates(df, m["spec"]) if df is not None else {}).items()))
    return out


def brief(r: Any) -> str:
    """One line per result: verdict (or first figure) and size of the effect. It is the memory of a study."""
    lines = result_digest(r).splitlines()
    name = lines[0].removeprefix("## ").removeprefix("TEST ").removeprefix("MODEL ")
    keep = [ln.removeprefix("verdict: ") for ln in lines[1:]
            if ln.startswith(("verdict:", "effect size:", "NOT APPLICABLE", "result:", "best candidate:", "significant corr",
                              "on unseen", "prediction at", "forecast", "mean:"))]
    if not keep and len(lines) > 1:
        keep = [lines[1]]
    return f"{name}: " + "; ".join(keep[:3])[:320]
