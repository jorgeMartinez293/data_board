"""Genera las ETIQUETAS del banco: casos.jsonl, con la respuesta esperada de cada pregunta.

Regla: ninguna etiqueta sale de Qwen. Cada cifra esperada se calcula con scipy/statsmodels/polars directamente
sobre el dato real y se CONTRASTA con el motor de la app (stats/, modelos/); si no coinciden, el caso se descarta
y se anota en descartados.json. Así una etiqueta mal puesta no puede castigar al modelo.

    uv run python tests/banco_agente/generar.py

Tipos de caso (campo `tipo`):
  test       pregunta que pide un contraste (normalidad, 2 o k grupos, correlación, χ², una muestra)
  modelo     predecir / explicar con regresión (lineal, logística, recuentos)
  serie      predecir el futuro de una serie
  consulta   cifra suelta calculable con polars (media, mediana, mejor categoría, recuento, nulos): SIN test ni modelo
  grafico    «muéstrame…»: gráfico esperado (tipo y columnas)
  objetivo   ¿es un estudio completo?, tipo y variable (para que Qwen lo arranque solo)
  limpieza   CSV real estropeado a propósito; verdad = el original (ver limpieza.py)
La frase se elige entre varias redacciones de forma determinista (por posición), para repetir resultados.
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import polars as pl
from scipy import stats as ss

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1]))
sys.path.insert(0, str(AQUI))
warnings.filterwarnings("ignore")

from data_board.modelos import ejecutar_modelo  # noqa: E402
from data_board.profile import load_dataset  # noqa: E402
from data_board.stats import ejecutar  # noqa: E402

DATOS = AQUI / "datos"
NORMALIDAD = ["shapiro", "anderson", "qq", "ajuste", "bondad_ajuste"]
GRUPOS = ["anova", "kruskal", "t_welch", "mann_whitney", "levene", "fligner", "permutacion"]
CORR = ["pearson", "spearman", "matriz_correlacion"]
descartados: list[dict] = []
_cache: dict = {}


def cargar(nombre: str):
    if nombre not in _cache:
        _cache[nombre] = load_dataset(DATOS / f"{nombre}.csv")
    return _cache[nombre]


def numericas(ds, minimo_unicos=8, max_nulos=0.3):
    return [c.name for c in ds.columns if c.kind == "numeric" and c.name.strip() and not c.name.startswith("Unnamed") and c.n_unique >= minimo_unicos
            and ds.df[c.name].null_count() / ds.df.height <= max_nulos]


def factores(ds, lo=2, hi=6, min_grupo=8):
    out = []
    for c in ds.columns:
        if c.kind != "text" or not (lo <= c.n_unique <= hi):
            continue
        vc = ds.df[c.name].drop_nulls().value_counts()
        if vc["count"].min() >= min_grupo:
            out.append(c.name)
    return out


def pick(frases: list[str], i: int) -> str:
    return frases[i % len(frases)]


def cifra(nombre, valor, req=True, rel=None):
    return {"nombre": nombre, "valor": None if valor is None else float(valor), "req": req}


def cerca(a, b, rel=1e-3, ab=1e-6):
    return abs(a - b) <= max(ab, rel * max(abs(a), abs(b)))


def descartar(id_, motivo):
    descartados.append({"id": id_, "motivo": motivo})


# ------------------------------------------------------------------------------------------------ tests
def casos_test(nombre: str) -> list[dict]:
    ds = cargar(nombre)
    df = ds.df
    nums, facs = numericas(ds), factores(ds)
    out: list[dict] = []
    base = nombre.split("_", 1)[1]

    def anadir(id_, frases, i, esperado, cifras, pet, verif, extra=None):
        out.append({"id": id_, "tipo": "test", "csv": nombre, "peticion": pick(frases, i), "esperado": esperado,
                    "cifras": cifras, "peticion_canonica": pet, "verificacion": verif, **(extra or {})})

    # normalidad (1-2 columnas por dataset)
    for i, c in enumerate(nums[:2]):
        x = df[c].drop_nulls().to_numpy().astype(float)
        if not (3 <= len(x) <= 5000):
            continue
        id_ = f"test-normalidad-{base}-{c}"
        r = ejecutar(df, {"test": "shapiro", "col": c})
        w, p = ss.shapiro(x)
        if r.estado != "ok" or not cerca(r.p, p, 1e-3, 1e-9):
            descartar(id_, f"shapiro motor p={r.p} scipy p={p}")
            continue
        anadir(id_, [f"¿{c} sigue una distribución normal?", f"comprueba si {c} es normal",
                     f"¿se puede asumir normalidad en {c}?"], i,
               {"tests": NORMALIDAD, "modelo": False, "cols": [c], "rechaza_h0": bool(p < 0.05)},
               [cifra("W", w), cifra("p", max(p, 0.001) if p < 0.001 else p)],
               {"test": "shapiro", "col": c}, "scipy.shapiro = motor")
    # dos grupos y k grupos
    for i, g in enumerate(facs[:2]):
        if not nums:
            break
        c = nums[(i + 1) % len(nums)]
        d = df.select([g, c]).drop_nulls()
        niveles = d[g].unique().sort().to_list()
        muestras = [d.filter(pl.col(g) == n)[c].to_numpy().astype(float) for n in niveles]
        if len(niveles) == 2:
            id_ = f"test-2grupos-{base}-{c}-por-{g}"
            r = ejecutar(df, {"test": "t_welch", "col": c, "grupo": g})
            t, p = ss.ttest_ind(*muestras, equal_var=False)
            if r.estado != "ok" or not cerca(r.p, p, 1e-3, 1e-9):
                descartar(id_, f"welch motor p={r.p} scipy p={p}")
                continue
            anadir(id_, [f"¿{c} difiere entre los dos grupos de {g}?", f"compara la media de {c} según {g}",
                         f"¿hay diferencias significativas de {c} entre {niveles[0]} y {niveles[1]}?"], i,
                   {"tests": GRUPOS, "modelo": False, "cols": [c, g], "rechaza_h0": bool(p < 0.05)},
                   [cifra("p", max(p, 0.001) if p < 0.001 else p)],
                   {"test": "t_welch", "col": c, "grupo": g}, "scipy.ttest_ind(welch) = motor")
        elif len(niveles) >= 3:
            id_ = f"test-kgrupos-{base}-{c}-por-{g}"
            r = ejecutar(df, {"test": "kruskal", "col": c, "grupo": g})
            h, p = ss.kruskal(*muestras)
            f, pf = ss.f_oneway(*muestras)
            if r.estado != "ok" or not cerca(r.p, p, 1e-3, 1e-9):
                descartar(id_, f"kruskal motor p={r.p} scipy p={p}")
                continue
            # el test «correcto» puede ser ANOVA o Kruskal: se acepta cualquiera y la cifra es la del ANOVA o la de Kruskal
            anadir(id_, [f"¿hay diferencias de {c} entre los grupos de {g}?", f"¿difiere {c} según {g}?",
                         f"compara {c} entre las categorías de {g}"], i,
                   {"tests": GRUPOS, "modelo": False, "cols": [c, g], "rechaza_h0": bool(pf < 0.05)},
                   [{"nombre": "p (ANOVA o Kruskal)", "alternativas": [max(pf, 0.001) if pf < .001 else pf,
                                                                          max(p, 0.001) if p < .001 else p],
                     "valor": None, "req": True}],
                   {"test": "anova", "col": c, "grupo": g}, "scipy.f_oneway y kruskal = motor")
    # correlación (2 parejas)
    for i, (a, b) in enumerate(zip(nums[0::2], nums[1::2])):
        if i >= 2:
            break
        d = df.select([a, b]).drop_nulls()
        r = ejecutar(df, {"test": "pearson", "col": a, "col2": b})
        rr, p = ss.pearsonr(d[a].to_numpy().astype(float), d[b].to_numpy().astype(float))
        id_ = f"test-correlacion-{base}-{a}-{b}"
        if r.estado != "ok" or not cerca(r.estadistico["valor"], rr, 1e-6) or not cerca(r.p, p, 1e-3, 1e-9):
            descartar(id_, f"pearson motor r={r.estadistico and r.estadistico['valor']} scipy r={rr}")
            continue
        anadir(id_, [f"¿están correlacionadas {a} y {b}?", f"¿qué correlación hay entre {a} y {b}?",
                     f"¿existe relación lineal entre {a} y {b}?"], i,
               {"tests": CORR, "modelo": None, "cols": [a, b], "rechaza_h0": bool(p < 0.05)},
               [cifra("r", rr), cifra("p", max(p, 0.001) if p < 0.001 else p)],
               {"test": "pearson", "col": a, "col2": b}, "scipy.pearsonr = motor")
    # χ² entre dos factores
    if len(facs) >= 2:
        a, b = facs[0], facs[1]
        d = df.select([a, b]).drop_nulls()
        tab = d.group_by([a, b]).len().pivot(on=b, index=a, values="len").fill_null(0)
        m = tab.drop(a).to_numpy()
        id_ = f"test-chi2-{base}-{a}-{b}"
        if m.shape[0] >= 2 and m.shape[1] >= 2 and (m.sum(axis=0) > 0).all():
            chi, p, gl, _ = ss.chi2_contingency(m, correction=False)
            r = ejecutar(df, {"test": "chi2", "col": a, "col2": b})
            if r.estado == "ok" and cerca(r.p, p, 1e-3, 1e-9):
                anadir(id_, [f"¿están asociadas {a} y {b}?", f"¿depende {a} de {b}?"], 0,
                       {"tests": ["chi2"], "modelo": False, "cols": [a, b], "rechaza_h0": bool(p < 0.05)},
                       [cifra("p", max(p, 0.001) if p < 0.001 else p)],
                       {"test": "chi2", "col": a, "col2": b}, "scipy.chi2_contingency = motor")
            else:
                descartar(id_, f"chi2 motor p={getattr(r, 'p', None)} scipy p={p}")
    # una muestra: media contra un valor redondo cercano
    for i, c in enumerate(nums[2:3]):
        x = df[c].drop_nulls().to_numpy().astype(float)
        m0 = float(np.round(x.mean(), -int(np.floor(np.log10(abs(x.mean()) + 1e-9))) + 0))
        if m0 == 0:
            continue
        t, p = ss.ttest_1samp(x, m0)
        id_ = f"test-unamuestra-{base}-{c}-{m0:g}"
        r = ejecutar(df, {"test": "t_una", "col": c, "valor_h0": m0})
        if r.estado == "ok" and cerca(r.p, p, 1e-3, 1e-9):
            anadir(id_, [f"¿la media de {c} es {m0:g}?", f"contrasta si {c} tiene media {m0:g}"], i,
                   {"tests": ["t_una", "wilcoxon_una"], "modelo": False, "cols": [c], "rechaza_h0": bool(p < 0.05)},
                   [cifra("p", max(p, 0.001) if p < 0.001 else p)],
                   {"test": "t_una", "col": c, "valor_h0": m0}, "scipy.ttest_1samp = motor")
        else:
            descartar(id_, "t_una no cuadra")
    return out


# ------------------------------------------------------------------------------------------------ modelos
LINEALES = [("datasets_mtcars", "mpg", ["wt", "hp"]), ("MASS_Boston", "medv", ["rm", "lstat"]),
            ("carData_Prestige", "prestige", ["education", "income"]), ("seaborn_tips", "tip", ["total_bill", "size"]),
            ("wooldridge_wage1", "wage", ["educ", "exper"]), ("MASS_birthwt", "bwt", ["age", "lwt"]),
            ("datasets_trees", "Volume", ["Girth", "Height"]), ("Stat2Data_FirstYearGPA", "GPA", ["HSGPA", "SATV"]),
            ("wooldridge_hprice1", "price", ["sqrft", "bdrms"]), ("AER_CASchools", "math", ["income", "students"]),
            ("seaborn_penguins", "body_mass_g", ["flipper_length_mm", "bill_length_mm"]),
            ("ggplot2_mpg", "hwy", ["displ", "cty"]), ("MASS_UScrime", "y", ["Ed", "Po1"]),
            ("openintro_ncbirths", "weight", ["weeks", "mage"])]
LOGISTICAS = [("MASS_birthwt", "low", 1, ["age", "lwt"]), ("MASS_Pima_tr", "type", "Yes", ["glu", "bmi"]),
              ("seaborn_titanic", "survived", 1, ["age", "fare"]), ("openintro_email", "spam", 1, ["num_char", "line_breaks"])]
RECUENTOS = [("AER_NMES1988", "visits", ["chronic", "age"]), ("datasets_warpbreaks", "breaks", ["wool", "tension"]),
             ("datasets_InsectSprays", "count", ["spray"]), ("AER_Affairs", "affairs", ["age", "yearsmarried"])]
SERIES = [("datasets_AirPassengers", "valor", "fecha", "los pasajeros"), ("datasets_Nile", "valor", "fecha", "el caudal"),
          ("datasets_UKgas", "valor", "fecha", "el consumo de gas"), ("datasets_USAccDeaths", "valor", "fecha", "las muertes accidentales"),
          ("datasets_nottem", "valor", "fecha", "la temperatura"), ("ggplot2_economics", "unemploy", "date", "el paro")]


def casos_modelo() -> list[dict]:
    import statsmodels.api as sm
    out = []
    for i, (nombre, y, xs) in enumerate(LINEALES):
        ds = cargar(nombre)
        id_ = f"modelo-lineal-{nombre.split('_', 1)[1]}-{y}"
        if not all(c in ds.df.columns for c in [y, *xs]):
            descartar(id_, "faltan columnas")
            continue
        d = ds.df.select([y, *xs]).drop_nulls()
        X = sm.add_constant(d.select(xs).to_pandas().astype(float))
        fit = sm.OLS(d[y].to_pandas().astype(float), X).fit()
        r = ejecutar_modelo(ds.df, {"accion": "ajustar", "respuesta": y, "predictores": xs, "modo": "manual",
                                    "modelo": "lineal"})
        r2 = (r.ajuste or {}).get("r2")
        if r.estado != "ok" or r2 is None or not cerca(r2, fit.rsquared, 1e-4):
            descartar(id_, f"R² motor={r2} statsmodels={fit.rsquared}")
            continue
        frases = [f"predice {y} a partir de {' y '.join(xs)}", f"¿cómo influyen {' y '.join(xs)} en {y}?",
                  f"ajusta un modelo de {y} con {' y '.join(xs)}"]
        out.append({"id": id_, "tipo": "modelo", "csv": nombre, "peticion": pick(frases, i),
                    "esperado": {"tests": None, "modelo": True, "respuesta": y, "predictores": xs,
                                 "familia": ["lineal", "lineal_robusta"]},
                    "cifras": [cifra("R²", fit.rsquared), cifra(f"coef {xs[0]}", fit.params[xs[0]]),
                               cifra(f"coef {xs[1] if len(xs) > 1 else xs[0]}", fit.params[xs[-1]], req=False)],
                    "peticion_canonica": {"accion": "ajustar", "respuesta": y, "predictores": xs},
                    "verificacion": "statsmodels.OLS = motor (R²)"})
    for i, (nombre, y, exito, xs) in enumerate(LOGISTICAS):
        ds = cargar(nombre)
        id_ = f"modelo-logistica-{nombre.split('_', 1)[1]}-{y}"
        if not all(c in ds.df.columns for c in [y, *xs]):
            descartar(id_, "faltan columnas")
            continue
        d = ds.df.select([y, *xs]).drop_nulls()
        yy = (d[y] == exito).cast(pl.Int8).to_numpy()
        X = sm.add_constant(d.select(xs).to_pandas().astype(float))
        try:
            fit = sm.Logit(yy, X).fit(disp=0)
        except Exception as e:  # noqa: BLE001
            descartar(id_, f"statsmodels: {e}")
            continue
        r = ejecutar_modelo(ds.df, {"accion": "ajustar", "respuesta": y, "predictores": xs, "modo": "manual",
                                    "modelo": "logistica", "exito": exito})
        c0 = next((c for c in (r.coeficientes or []) if str(c.get("termino", "")).startswith(xs[0])), None)
        val = c0 and c0.get("estimacion")
        if r.estado != "ok" or val is None or not cerca(val, fit.params[xs[0]], 1e-3, 1e-5):
            descartar(id_, f"coef motor={val} statsmodels={fit.params[xs[0]]}")
            continue
        frases = [f"¿qué influye en {y}? usa {' y '.join(xs)}", f"predice la probabilidad de {y} según {' y '.join(xs)}"]
        out.append({"id": id_, "tipo": "modelo", "csv": nombre, "peticion": pick(frases, i),
                    "esperado": {"tests": None, "modelo": True, "respuesta": y, "predictores": xs,
                                 "familia": ["logistica"]},
                    "cifras": [cifra(f"coef {xs[0]} (log-odds)", fit.params[xs[0]], req=False),
                               cifra(f"odds ratio {xs[0]}", float(np.exp(fit.params[xs[0]])), req=False)],
                    "peticion_canonica": {"accion": "ajustar", "respuesta": y, "predictores": xs, "exito": exito},
                    "verificacion": "statsmodels.Logit = motor (coeficiente)"})
    for i, (nombre, y, xs) in enumerate(RECUENTOS):
        ds = cargar(nombre)
        id_ = f"modelo-recuento-{nombre.split('_', 1)[1]}-{y}"
        if not all(c in ds.df.columns for c in [y, *xs]):
            descartar(id_, "faltan columnas")
            continue
        r = ejecutar_modelo(ds.df, {"accion": "ajustar", "respuesta": y, "predictores": xs})
        if r.estado != "ok":
            descartar(id_, f"motor: {r.motivo}")
            continue
        frases = [f"¿cómo influyen {' y '.join(xs)} en {y}?", f"modela {y} en función de {' y '.join(xs)}"]
        out.append({"id": id_, "tipo": "modelo", "csv": nombre, "peticion": pick(frases, i),
                    "esperado": {"tests": None, "modelo": True, "respuesta": y, "predictores": xs,
                                 "familia": ["poisson", "binomial_negativa", "lineal", "gamma"]},
                    "cifras": [], "peticion_canonica": {"accion": "ajustar", "respuesta": y, "predictores": xs},
                    "verificacion": "motor (validado contra R en tests/test_modelos_contra_r.py); sin cifras exigidas"})
    for i, (nombre, y, f, que) in enumerate(SERIES):
        ds = cargar(nombre)
        id_ = f"serie-{nombre.split('_', 1)[1]}-{y}"
        h = 12 if "Nile" not in nombre else 5
        r = ejecutar_modelo(ds.df, {"accion": "ajustar", "respuesta": y, "fecha": f, "prediccion": {"horizonte": h}})
        if r.estado != "ok":
            descartar(id_, f"motor series: {r.motivo}")
            continue
        out.append({"id": id_, "tipo": "serie", "csv": nombre,
                    "peticion": pick([f"predice {que} de los próximos {h} periodos",
                                      f"¿cómo evolucionará {y} en los próximos {h} periodos?"], i),
                    "esperado": {"tests": None, "modelo": True, "respuesta": y, "serie": True},
                    "cifras": [], "peticion_canonica": {"accion": "ajustar", "respuesta": y, "fecha": f,
                                                        "prediccion": {"horizonte": h}},
                    "verificacion": "motor (series validadas contra R en tests/referencia_r/series)"})
    return out


# ------------------------------------------------------------------------------------------------ consultas y gráficos
def casos_consulta(nombre: str) -> list[dict]:
    ds = cargar(nombre)
    df = ds.df
    nums, facs = numericas(ds), factores(ds, 2, 8, 5)
    base = nombre.split("_", 1)[1]
    out = []

    def add(id_, pet, cifras, extra=None):
        out.append({"id": id_, "tipo": "consulta", "csv": nombre, "peticion": pet,
                    "esperado": {"tests": [], "modelo": False, **(extra or {})}, "cifras": cifras,
                    "verificacion": "polars (cálculo directo)"})

    if nums:
        c = nums[0]
        s = df[c].drop_nulls()
        add(f"consulta-media-{base}-{c}", f"¿cuál es la media de {c}?", [cifra("media", s.mean())])
    if len(nums) > 1:
        c = nums[1]
        add(f"consulta-mediana-{base}-{c}", f"dime la mediana de {c}", [cifra("mediana", df[c].drop_nulls().median())])
    if facs and nums:
        g, c = facs[0], nums[-1]
        t = df.select([g, c]).drop_nulls().group_by(g).agg(pl.col(c).mean().alias("m")).sort("m", descending=True)
        if t.height >= 2 and abs(t["m"][0] - t["m"][1]) > 1e-9:
            add(f"consulta-mejor-{base}-{g}-{c}", f"¿qué {g} tiene la media de {c} más alta?",
                [cifra(f"media de {c} del mejor", t["m"][0])], {"texto": [str(t[g][0])]})
    if facs:
        g = facs[-1]
        vc = df[g].drop_nulls().value_counts().sort("count", descending=True)
        lv = vc[g][0]
        add(f"consulta-recuento-{base}-{g}", f"¿cuántas filas hay con {g} = {lv}?", [cifra("filas", vc["count"][0])])
    cn = [c.name for c in ds.columns if df[c.name].null_count() >= 5]
    if cn:
        c = cn[0]
        add(f"consulta-nulos-{base}-{c}", f"¿cuántos valores faltan en {c}?", [cifra("nulos", df[c].null_count())])
    return out


def casos_grafico(nombre: str) -> list[dict]:
    ds = cargar(nombre)
    nums, facs = numericas(ds), factores(ds, 2, 10, 3)
    base = nombre.split("_", 1)[1]
    out = []
    if facs and nums:
        g, c = facs[0], nums[0]
        out.append({"id": f"grafico-barras-{base}-{c}-{g}", "tipo": "grafico", "csv": nombre,
                    "peticion": f"muéstrame la media de {c} por {g}",
                    "esperado": {"tests": [], "modelo": False,
                                 "grafico": {"type": ["bar"], "x": g, "y": c, "agg": ["mean"]}},
                    "cifras": [], "verificacion": "por construcción (plantilla de la petición)"})
    if nums:
        out.append({"id": f"grafico-histograma-{base}-{nums[0]}", "tipo": "grafico", "csv": nombre,
                    "peticion": f"haz un histograma de {nums[0]}",
                    "esperado": {"tests": [], "modelo": False, "grafico": {"type": ["histogram"], "x": nums[0]}},
                    "cifras": [], "verificacion": "por construcción (plantilla de la petición)"})
    if len(nums) >= 2:
        out.append({"id": f"grafico-dispersion-{base}-{nums[0]}-{nums[1]}", "tipo": "grafico", "csv": nombre,
                    "peticion": f"dibuja {nums[1]} frente a {nums[0]} en un gráfico de dispersión",
                    "esperado": {"tests": [], "modelo": False,
                                 "grafico": {"type": ["scatter"], "x": nums[0], "y": nums[1], "xy_intercambiable": True}},
                    "cifras": [], "verificacion": "por construcción (plantilla de la petición)"})
    return out


def casos_objetivo(nombre: str) -> list[dict]:
    ds = cargar(nombre)
    nums, facs = numericas(ds), factores(ds)
    base = nombre.split("_", 1)[1]
    out = []

    def add(id_, pet, estudio, tipo=None, resp=None):
        e = {"estudio": estudio}
        if tipo:
            e["tipo"] = [tipo]
        if resp:
            e["respuesta"] = [resp]
        out.append({"id": id_, "tipo": "objetivo", "csv": nombre, "peticion": pet, "esperado": e, "cifras": [],
                    "verificacion": "por construcción (plantilla de la petición)"})

    if len(nums) >= 2:
        y = nums[0]
        add(f"objetivo-explicar-{base}-{y}", f"estudia a fondo qué factores influyen en {y}", True, "explicar", y)
        add(f"objetivo-relacionar-{base}", f"haz un estudio completo de la relación entre {nums[1]} y {y}", True,
            "relacionar")
        add(f"objetivo-suelto-media-{base}", f"¿cuál es la media de {y}?", False)
        add(f"objetivo-suelto-normal-{base}", f"¿es normal {nums[1]}?", False)
    if nums and facs:
        add(f"objetivo-comparar-{base}-{nums[-1]}", f"compara en profundidad {nums[-1]} entre los grupos de {facs[0]}",
            True, "comparar", nums[-1])
        add(f"objetivo-suelto-grafico-{base}", f"haz un gráfico de {nums[-1]} por {facs[0]}", False)
    return out


CUOTAS = {"test": 90, "consulta": 50, "grafico": 36, "objetivo": 54}   # modelo y serie entran enteros


def muestrear(casos: list[dict]) -> list[dict]:
    """Cuota por tipo, repartida a partes iguales entre subtipos (normalidad, 2 grupos…) y rotando de dataset, para
    que ni un dataset ni un tipo de pregunta dominen. Determinista (orden alfabético)."""
    sel: list[dict] = []
    for tipo, cuota in CUOTAS.items():
        subs: dict[str, list[dict]] = {}
        for c in sorted((c for c in casos if c["tipo"] == tipo), key=lambda c: c["id"]):
            subs.setdefault("-".join(c["id"].split("-")[:2]), []).append(c)
        # dentro de cada subtipo, saltos regulares para recorrer datasets distintos
        colas = {k: v[:] for k, v in subs.items()}
        for k, v in colas.items():
            paso = max(1, len(v) // max(1, cuota // len(colas)))
            colas[k] = v[::paso]
        n = 0
        while n < cuota and any(colas.values()):
            for k in sorted(colas):
                if colas[k] and n < cuota:
                    sel.append(colas[k].pop(0))
                    n += 1
    sel += [c for c in casos if c["tipo"] in ("modelo", "serie", "limpieza")]
    return sel


def main() -> int:
    casos: list[dict] = []
    ficheros = sorted(p.stem for p in DATOS.glob("*.csv"))
    for nombre in ficheros:
        try:
            ds = cargar(nombre)
        except Exception as e:  # noqa: BLE001
            descartar(nombre, f"no carga: {e}")
            continue
        if ds.df.width > 40 or ds.df.height < 20:
            continue
        for fn in (casos_test, casos_consulta, casos_grafico, casos_objetivo):
            try:
                casos += fn(nombre)
            except Exception as e:  # noqa: BLE001
                descartar(f"{fn.__name__}-{nombre}", f"{type(e).__name__}: {e}")
    casos += casos_modelo()
    from limpieza import casos as casos_limpieza  # noqa: E402
    casos += casos_limpieza()
    casos = muestrear(casos)
    # lote «rápido»: unos 40 casos repartidos por tipo y dataset, para comprobar una configuración en ~40 min
    vistos: dict[str, int] = {}
    for c in casos:
        k = c["tipo"]
        vistos[k] = vistos.get(k, 0) + 1
        c["rapido"] = vistos[k] % 5 == 1
    (AQUI / "casos").mkdir(exist_ok=True)
    with open(AQUI / "casos" / "casos.jsonl", "w", encoding="utf-8") as f:
        for c in casos:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    (AQUI / "casos" / "descartados.json").write_text(json.dumps(descartados, ensure_ascii=False, indent=1),
                                                     encoding="utf-8")
    por: dict[str, int] = {}
    for c in casos:
        por[c["tipo"]] = por.get(c["tipo"], 0) + 1
    print(f"{len(casos)} casos {por}; rápidos: {sum(c['rapido'] for c in casos)}; descartados: {len(descartados)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
