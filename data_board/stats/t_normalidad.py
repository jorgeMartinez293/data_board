"""Normalidad, QQ, ajuste de distribuciones (AIC) y bondad de ajuste absoluta."""

from __future__ import annotations

import math
import warnings

import numpy as np
import polars as pl
from scipy import stats

from . import formato as F
from .comun import Peticion, concluir, estadistico, hipotesis, muestra_info, nuevo
from .datos import MUESTRA_NORMALIDAD, PUNTOS_GRAFICO, Contexto, muestra, numerica, semilla
from .errores import NoAplica
from .resultado import ResultadoTest
from .t_descriptivo import ecdf_contra

MUESTRA_AJUSTE = 1000  # datos para la bondad de ajuste con bootstrap paramétrico
MC_AJUSTE = 199  # remuestreos del bootstrap paramétrico

DISTRIBUCIONES = {
    # id: (objeto scipy, nombre, solo positivos, parámetros fijos en el ajuste)
    "normal": (stats.norm, "normal", False, {}),
    "lognormal": (stats.lognorm, "log-normal", True, {"floc": 0}),
    "gamma": (stats.gamma, "gamma", True, {"floc": 0}),
    "weibull": (stats.weibull_min, "Weibull", True, {"floc": 0}),
    "exponencial": (stats.expon, "exponencial", True, {"floc": 0}),
    "t": (stats.t, "t de Student", False, {}),
    "uniforme": (stats.uniform, "uniforme", False, {}),
}


def _valores(df: pl.DataFrame, pet: Peticion, minimo: int) -> tuple[np.ndarray, int]:
    if not pet.col:
        raise NoAplica("Falta la columna (`col`).")
    a, nulos = numerica(df, pet.col)
    if len(a) < minimo:
        raise NoAplica(f"Hacen falta al menos {minimo} valores; «{pet.col}» tiene {len(a)}.")
    if np.ptp(a) == 0:
        raise NoAplica(f"«{pet.col}» es constante.")
    return a, nulos


def _forma(a: np.ndarray) -> dict:
    (osm, osr), (pendiente, corte, rr) = stats.probplot(a, dist="norm")
    return {"asimetria": float(stats.skew(a)), "curtosis_exceso": float(stats.kurtosis(a)), "r2_qq": float(rr**2)}


def _aviso_n_grande(r: ResultadoTest, n: int) -> None:
    if n > 5000:
        r.avisos.append("Con muchos datos, los tests de normalidad detectan desviaciones sin importancia práctica; "
                        "mira la asimetría, la curtosis y el QQ antes de descartar métodos basados en la normal.")


def shapiro(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    a, nulos = _valores(df, pet, 3)
    seed = semilla(ctx.fichero_hash, "shapiro", pet.col)
    m, hubo = muestra(a, MUESTRA_NORMALIDAD, seed)
    r = nuevo(pet, ctx, columnas={"valor": pet.col})
    muestra_info(r, len(m), "muestra" if hubo else None, seed if hubo else None, nulos)
    res = stats.shapiro(m)
    estadistico(r, "W", res.statistic, p=res.pvalue)
    hipotesis(r, f"«{pet.col}» sigue una distribución normal", f"«{pet.col}» no sigue una distribución normal")
    r.extra = _forma(a)
    r.texto["forma"] = (f"asimetría {F.num(r.extra['asimetria'], 2)}, curtosis {F.num(r.extra['curtosis_exceso'], 2)}, "
                        f"R² del QQ {F.num(r.extra['r2_qq'], 3)}")
    _aviso_n_grande(r, len(a))
    concluir(r, "normalidad", "Shapiro-Wilk rechaza la normalidad de «" + pet.col + "» ({p}).",
             "Shapiro-Wilk no rechaza la normalidad de «" + pet.col + "» ({p}).")
    r.tablas = _tablas_normal(a, seed)
    return r


def anderson(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    a, nulos = _valores(df, pet, 8)
    r = nuevo(pet, ctx, columnas={"valor": pet.col})
    muestra_info(r, len(a), None, None, nulos)
    a2, pv = _anderson_normal(a)
    estadistico(r, "A²", a2, p=pv)
    hipotesis(r, f"«{pet.col}» sigue una distribución normal", f"«{pet.col}» no sigue una distribución normal")
    r.extra = _forma(a)
    r.texto["forma"] = (f"asimetría {F.num(r.extra['asimetria'], 2)}, curtosis {F.num(r.extra['curtosis_exceso'], 2)}, "
                        f"R² del QQ {F.num(r.extra['r2_qq'], 3)}")
    if len(a) < 20:
        r.avisos.append("Con menos de 20 datos, Anderson-Darling tiene poca potencia.")
    _aviso_n_grande(r, len(a))
    concluir(r, "normalidad", "Anderson-Darling rechaza la normalidad de «" + pet.col + "» ({p}).",
             "Anderson-Darling no rechaza la normalidad de «" + pet.col + "» ({p}).")
    r.tablas = _tablas_normal(a, semilla(ctx.fichero_hash, "anderson", pet.col))
    return r


def _anderson_normal(a: np.ndarray) -> tuple[float, float]:
    """A² de Anderson-Darling contra la normal con parámetros estimados (scipy, estable con colas largas) y
    p-valor de D'Agostino y Stephens (1986) con la corrección de n pequeño."""
    n = len(a)
    a2 = float(stats.anderson(a, dist="norm").statistic)
    z = a2 * (1 + 0.75 / n + 2.25 / n**2)
    if z >= 0.6:
        pv = math.exp(1.2937 - 5.709 * z + 0.0186 * z**2)
    elif z >= 0.34:
        pv = math.exp(0.9177 - 4.279 * z - 1.38 * z**2)
    elif z >= 0.2:
        pv = 1 - math.exp(-8.318 + 42.796 * z - 59.938 * z**2)
    else:
        pv = 1 - math.exp(-13.436 + 101.14 * z - 223.73 * z**2)
    return a2, min(max(pv, 0.0), 1.0)


def qq(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    a, nulos = _valores(df, pet, 8)
    r = nuevo(pet, ctx, columnas={"valor": pet.col})
    muestra_info(r, len(a), None, None, nulos)
    r.extra = _forma(a)
    dist = pet.distribucion or "normal"
    r.tablas = {"qq": _qq(a, semilla(ctx.fichero_hash, "qq", pet.col), dist)}
    fuera = r.tablas["qq"]["fuera_banda"]
    r.extra["fuera_banda"] = fuera
    r.texto["forma"] = (f"R² del QQ {F.num(r.extra['r2_qq'], 3)}, {F.num(100 * fuera, 2)} % de puntos fuera de la "
                        "banda del 95 %")
    r.conclusion = {"rechaza_h0": None, "plantilla": "qq", "frase": f"QQ frente a la {DISTRIBUCIONES[dist][1]}: "
                    + r.texto["forma"] + "."}
    return r


def _qq(a: np.ndarray, seed: int, dist: str = "normal") -> dict:
    """Puntos del QQ (como mucho 2000) con banda puntual del 95 % por estadísticos de orden."""
    m, _ = muestra(a, PUNTOS_GRAFICO, seed)
    x = np.sort(m)
    n = len(x)
    obj, _, _, fijos = DISTRIBUCIONES.get(dist, DISTRIBUCIONES["normal"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        params = obj.fit(x, **fijos)
    i = np.arange(1, n + 1)
    teor = obj.ppf((i - 0.375) / (n + 0.25), *params)
    lo = obj.ppf(stats.beta.ppf(0.025, i, n - i + 1), *params)
    hi = obj.ppf(stats.beta.ppf(0.975, i, n - i + 1), *params)
    fuera = float(((x < lo) | (x > hi)).mean())
    return {"teorico": teor.tolist(), "observado": x.tolist(), "banda_lo": lo.tolist(), "banda_hi": hi.tolist(),
            "fuera_banda": fuera, "distribucion": dist}


def _tablas_normal(a: np.ndarray, seed: int) -> dict:
    cuentas, bordes = np.histogram(a, bins=min(max(10, int(np.sqrt(len(a)))), 60))
    mu, sd = float(a.mean()), float(a.std(ddof=1))
    xs = np.linspace(bordes[0], bordes[-1], 120)
    ancho = bordes[1] - bordes[0]
    return {"histograma": {"bordes": bordes.tolist(), "cuentas": cuentas.tolist()},
            "curva_normal": {"x": xs.tolist(), "y": (stats.norm.pdf(xs, mu, sd) * len(a) * ancho).tolist()},
            "qq": _qq(a, seed),
            "ecdf_normal": ecdf_contra(a, seed, lambda x: stats.norm.cdf(x, mu, sd))}


def _ajustar(a: np.ndarray) -> list[dict]:
    filas = []
    positivos = a.min() > 0
    for clave, (obj, nombre, solo_pos, fijos) in DISTRIBUCIONES.items():
        if solo_pos and not positivos:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                params = obj.fit(a, **fijos)
                ll = float(np.sum(obj.logpdf(a, *params)))
            except Exception:
                continue
        if not math.isfinite(ll):
            continue
        k = len(params) - len(fijos)
        filas.append({"distribucion": clave, "nombre": nombre, "parametros": [float(x) for x in params], "k": k,
                      "loglik": ll, "aic": 2 * k - 2 * ll, "bic": k * math.log(len(a)) - 2 * ll})
    filas.sort(key=lambda f: f["aic"])
    for f in filas:
        f["delta_aic"] = f["aic"] - filas[0]["aic"]
    return filas


def _bondad(a: np.ndarray, dist: str, seed: int) -> dict:
    """Cramér-von Mises y Anderson-Darling con p-valor por bootstrap paramétrico (reajustando en cada
    remuestreo): los parámetros salen de los datos, así que un KS directo daría p demasiado optimistas."""
    obj, _, _, fijos = DISTRIBUCIONES[dist]
    m, hubo = muestra(a, MUESTRA_AJUSTE, seed)
    out = {"n_usado": len(m), "muestra": hubo, "remuestreos": MC_AJUSTE}
    known = {"loc": 0.0} if "floc" in fijos else {}
    for clave, nombre in (("cvm", "Cramér-von Mises"), ("ad", "Anderson-Darling")):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                res = stats.goodness_of_fit(obj, m, known_params=known, statistic=clave,
                                            n_mc_samples=MC_AJUSTE, rng=np.random.default_rng(seed + len(clave)))
                out[clave] = {"nombre": nombre, "estadistico": float(res.statistic), "p": float(res.pvalue)}
            except Exception as e:  # noqa: BLE001
                out[clave] = {"nombre": nombre, "error": str(e)[:120]}
    return out


def ajuste(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    a, nulos = _valores(df, pet, 30)
    seed = semilla(ctx.fichero_hash, "ajuste", pet.col)
    r = nuevo(pet, ctx, columnas={"valor": pet.col})
    muestra_info(r, len(a), None, None, nulos)
    filas = _ajustar(a)
    if not filas:
        raise NoAplica("No se pudo ajustar ninguna distribución candidata.")
    mejor = filas[0]
    b = _bondad(a, mejor["distribucion"], seed)
    ps = [v["p"] for v in (b.get("cvm"), b.get("ad")) if v and "p" in v]
    r.extra = {"candidatas": filas, "mejor": mejor["distribucion"], "bondad": b}
    hipotesis(r, f"«{pet.col}» sigue una {mejor['nombre']}", f"«{pet.col}» no sigue una {mejor['nombre']}")
    if ps:
        r.p = min(ps)
        r.estadistico = {"nombre": "Cramér-von Mises", "valor": b["cvm"].get("estadistico")}
    r.texto["mejor"] = f"{mejor['nombre']} (AIC {F.num(mejor['aic'], 5)})"
    r.texto["ranking"] = "; ".join(f"{f['nombre']} ΔAIC {F.num(f['delta_aic'], 3)}" for f in filas[:3])
    r.texto["bondad"] = ", ".join(f"{v['nombre']} {F.p(v['p'])}" for v in (b.get("cvm"), b.get("ad"))
                                  if v and "p" in v)
    if b["muestra"]:
        r.avisos.append(f"La bondad de ajuste usa una muestra reproducible de {F.num(b['n_usado'])} valores.")
    ajusta = all(p >= r.alfa for p in ps) if ps else None
    r.conclusion = {
        "rechaza_h0": None if ajusta is None else not ajusta, "plantilla": "ajuste_ok" if ajusta else "ajuste_ninguna",
        "frase": (f"La {mejor['nombre']} es la candidata con menor AIC y el ajuste absoluto no la rechaza "
                  f"({r.texto['bondad']})." if ajusta else
                  f"La {mejor['nombre']} es la candidata con menor AIC, pero el ajuste absoluto la rechaza "
                  f"({r.texto['bondad']}): ninguna candidata describe bien los datos."),
    }
    if ajusta is False:
        r.avisos.append("Ninguna distribución candidata ajusta bien; la de menor AIC solo es la menos mala.")
    cuentas, bordes = np.histogram(a, bins=min(max(10, int(np.sqrt(len(a)))), 60))
    xs = np.linspace(bordes[0], bordes[-1], 120)
    ancho = bordes[1] - bordes[0]
    curvas = []
    for f in filas[:3]:
        obj = DISTRIBUCIONES[f["distribucion"]][0]
        curvas.append({"distribucion": f["distribucion"], "x": xs.tolist(),
                       "y": (obj.pdf(xs, *f["parametros"]) * len(a) * ancho).tolist()})
    r.tablas = {"histograma": {"bordes": bordes.tolist(), "cuentas": cuentas.tolist()}, "curvas": curvas,
                "tabla_aic": [{k: f[k] for k in ("nombre", "aic", "delta_aic", "k")} for f in filas],
                "qq": _qq(a, seed, mejor["distribucion"]),
                "ecdf_ajuste": ecdf_contra(a, seed, lambda x: DISTRIBUCIONES[mejor["distribucion"]][0].cdf(
                    x, *mejor["parametros"]), mejor["distribucion"])}
    return r


def bondad_ajuste(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    dist = pet.distribucion or "normal"
    if dist not in DISTRIBUCIONES:
        raise NoAplica(f"Distribución desconocida «{dist}». Disponibles: {', '.join(DISTRIBUCIONES)}.")
    a, nulos = _valores(df, pet, 30)
    if DISTRIBUCIONES[dist][2] and a.min() <= 0:
        raise NoAplica(f"La {DISTRIBUCIONES[dist][1]} solo admite valores positivos y «{pet.col}» tiene ceros o "
                       "negativos.", alternativa="ajuste")
    seed = semilla(ctx.fichero_hash, "bondad", pet.col, dist)
    r = nuevo(pet, ctx, columnas={"valor": pet.col})
    muestra_info(r, len(a), None, None, nulos)
    b = _bondad(a, dist, seed)
    nombre = DISTRIBUCIONES[dist][1]
    hipotesis(r, f"«{pet.col}» sigue una {nombre}", f"«{pet.col}» no sigue una {nombre}")
    if "p" in b.get("cvm", {}):
        estadistico(r, "W² (Cramér-von Mises)", b["cvm"]["estadistico"], p=b["cvm"]["p"])
    r.extra = {"bondad": b}
    r.texto["bondad"] = ", ".join(f"{v['nombre']} {F.p(v['p'])}" for v in (b.get("cvm"), b.get("ad"))
                                  if v and "p" in v)
    concluir(r, "bondad", f"Se rechaza que «{pet.col}» siga una {nombre} ({{bondad}}).",
             f"No se rechaza que «{pet.col}» siga una {nombre} ({{bondad}}).")
    obj, _, _, fijos = DISTRIBUCIONES[dist]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        params = obj.fit(a, **fijos)
    cuentas, bordes = np.histogram(a, bins=min(max(10, int(np.sqrt(len(a)))), 60))
    xs = np.linspace(bordes[0], bordes[-1], 120)
    r.tablas = {"qq": _qq(a, seed, dist),
                "histograma": {"bordes": bordes.tolist(), "cuentas": cuentas.tolist()},
                "curvas": [{"distribucion": dist, "x": xs.tolist(),
                            "y": (obj.pdf(xs, *params) * len(a) * (bordes[1] - bordes[0])).tolist()}],
                "ecdf_ajuste": ecdf_contra(a, seed, lambda x: obj.cdf(x, *params), dist)}
    return r
