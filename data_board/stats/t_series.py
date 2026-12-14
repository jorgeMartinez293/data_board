"""Series temporales: descomposición STL, estacionariedad (ADF + KPSS) y autocorrelación (ACF/PACF + Ljung-Box).

Las series no se muestrean (rompería la autocorrelación): si son irregulares o muy largas se agregan a una
frecuencia regular.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import polars as pl
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf
from statsmodels.stats.diagnostic import acorr_ljungbox

from . import formato as F
from .comun import Peticion, estadistico, hipotesis, muestra_info, nuevo
from .datos import Contexto, es_fecha, es_numerica
from .errores import NoAplica
from .resultado import AMARILLO, VERDE, ResultadoTest, Supuesto

MAX_PUNTOS = 10_000
# (segundos aproximados, regla de polars, nombre, periodo estacional por defecto)
FRECUENCIAS = [
    (60, "1m", "minuto", 60),
    (3600, "1h", "hora", 24),
    (86400, "1d", "día", 7),
    (7 * 86400, "1w", "semana", 52),
    (30.44 * 86400, "1mo", "mes", 12),
    (91.3 * 86400, "1q", "trimestre", 4),
    (365.25 * 86400, "1y", "año", None),
]


@dataclass
class Serie:
    fechas: list
    valores: np.ndarray
    frecuencia: str  # nombre
    regla: str
    periodo_defecto: int | None
    agregada: bool
    interpolados: int
    nulos: int


def _frecuencia(seg: float) -> int:
    return int(np.argmin([abs(np.log(seg / f[0])) for f in FRECUENCIAS]))


def serie(df: pl.DataFrame, fecha: str | None, valor: str | None, agregacion: str = "media") -> Serie:
    """`agregacion`: cómo se juntan varias filas del mismo periodo («media» o «suma»; los modelos de series
    usan «suma» para totales como ventas por día)."""
    if not fecha or not valor:
        raise NoAplica("Faltan columnas: `fecha` (fecha) y `col` (numérica).")
    for c in (fecha, valor):
        if c not in df.columns:
            raise NoAplica(f"No existe la columna «{c}».")
    if not es_fecha(df, fecha):
        raise NoAplica(f"«{fecha}» no es una columna de fecha.")
    if not es_numerica(df, valor):
        raise NoAplica(f"«{valor}» no es numérica.")
    sub = (df.select(pl.col(fecha).alias("t"), pl.col(valor).cast(pl.Float64).alias("v"))
           .filter(pl.col("t").is_not_null() & pl.col("v").is_not_null() & pl.col("v").is_not_nan()).sort("t"))
    nulos = df.height - sub.height
    if sub.height < 4:
        raise NoAplica("La serie tiene menos de 4 puntos.")
    if sub["t"].dtype == pl.Date:
        sub = sub.with_columns(pl.col("t").cast(pl.Datetime("us")))
    t = sub["t"].to_numpy().astype("datetime64[s]").astype(np.int64)
    dif = np.diff(t)
    dif = dif[dif > 0]
    if not len(dif):
        raise NoAplica("Todas las fechas son iguales.")
    i = _frecuencia(float(np.median(dif)))
    repetidas = sub["t"].is_duplicated().any()
    regular = (np.abs(np.diff(t)[np.diff(t) > 0] / FRECUENCIAS[i][0] - 1) < 0.15).mean() >= 0.9 and not repetidas
    # demasiados puntos: subir de frecuencia hasta que la rejilla tenga como mucho MAX_PUNTOS
    while (t[-1] - t[0]) / FRECUENCIAS[i][0] > MAX_PUNTOS and i < len(FRECUENCIAS) - 1:
        i += 1
        regular = False
    base = sub
    interpolados = 0
    while True:
        seg, regla, nombre, periodo = FRECUENCIAS[i]
        # siempre se alinea a la rejilla (un dato regular a fin de mes cae en su mes); si ya era regular, no cambia
        agg = pl.col("v").sum() if agregacion == "suma" else pl.col("v").mean()
        sub = base.with_columns(pl.col("t").dt.truncate(regla)).group_by("t").agg(agg).sort("t")
        rejilla = pl.datetime_range(sub["t"].min(), sub["t"].max(), interval=regla, eager=True).alias("t")
        completo = pl.DataFrame({"t": rejilla}).join(sub, on="t", how="left")
        interpolados = int(completo["v"].null_count())
        if interpolados / completo.height <= 0.2 or i == len(FRECUENCIAS) - 1:
            break
        i += 1  # demasiados huecos a esta frecuencia: se agrega a la siguiente
        regular = False
    if interpolados / completo.height > 0.2:
        raise NoAplica(f"A la serie le faltan {interpolados} de {completo.height} periodos ({nombre}); "
                       "demasiados huecos para analizarla.")
    agregada = not regular
    sub = completo.with_columns(pl.col("v").interpolate())
    return Serie(sub["t"].to_list(), sub["v"].to_numpy(), nombre, regla, periodo, agregada, interpolados, nulos)


def _base(df, pet, ctx, minimo: int) -> tuple[ResultadoTest, Serie]:
    s = serie(df, pet.fecha, pet.col)
    if len(s.valores) < minimo:
        raise NoAplica(f"Hacen falta al menos {minimo} puntos; la serie tiene {len(s.valores)}.")
    r = nuevo(pet, ctx, columnas={"fecha": pet.fecha, "valor": pet.col})
    muestra_info(r, len(s.valores), None, None, s.nulos)
    r.extra.update({"frecuencia": s.frecuencia, "puntos": len(s.valores)})
    r.texto["frecuencia"] = f"{F.num(len(s.valores))} puntos, uno por {s.frecuencia}"
    if s.agregada:
        r.avisos.append(f"La serie se agrega a un valor medio por {s.frecuencia} (era irregular, tenía fechas "
                        "repetidas o era demasiado larga).")
    if s.interpolados:
        r.avisos.append(f"Se interpolan {s.interpolados} periodos sin dato.")
        r.supuestos.append(Supuesto("serie completa", AMARILLO, f"{s.interpolados} periodos interpolados."))
    return r, s


def _fechas_txt(fechas: list) -> list[str]:
    return [f.isoformat()[:19] if hasattr(f, "isoformat") else str(f) for f in fechas]


def detectar_periodo(v: np.ndarray) -> int | None:
    """Periodo por el mayor pico de la ACF (de la serie sin tendencia) por encima de la banda del 95 %."""
    n = len(v)
    if n < 12:
        return None
    i = np.arange(n)
    x = v - np.polyval(np.polyfit(i, v, 1), i)  # sin tendencia lineal
    a = acf(x, nlags=min(n // 2, 400), fft=True)
    banda = 1.96 / np.sqrt(n)
    mejor, val = None, banda
    for k in range(2, len(a) - 1):
        if a[k] > a[k - 1] and a[k] >= a[k + 1] and a[k] > val:
            mejor, val = k, a[k]
    return mejor


def stl(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    r, s = _base(df, pet, ctx, 8)
    periodo = pet.periodo or s.periodo_defecto or detectar_periodo(s.valores)
    origen = "pedido" if pet.periodo else ("por frecuencia" if s.periodo_defecto else "detectado por la ACF")
    if not periodo or periodo < 2:
        raise NoAplica("No hay periodo estacional: indica uno (`periodo`) o usa ADF + KPSS para la tendencia.",
                       alternativa="estacionariedad")
    if len(s.valores) < 2 * periodo:
        raise NoAplica(f"Con periodo {periodo} hacen falta al menos {2 * periodo} puntos (2 ciclos); hay "
                       f"{len(s.valores)}.", alternativa="estacionariedad")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = STL(s.valores, period=int(periodo), robust=True).fit()
    tend, est, resto = res.trend, res.seasonal, res.resid
    ft = max(0.0, 1 - np.var(resto) / np.var(tend + resto)) if np.var(tend + resto) > 0 else 0.0
    fs = max(0.0, 1 - np.var(resto) / np.var(est + resto)) if np.var(est + resto) > 0 else 0.0
    r.extra.update({"periodo": int(periodo), "origen_periodo": origen, "fuerza_tendencia": ft,
                    "fuerza_estacionalidad": fs})
    r.texto.update({"periodo": f"periodo {periodo} ({origen})",
                    "fuerza": f"fuerza de la tendencia {F.num(ft, 2)}, de la estacionalidad {F.num(fs, 2)}"})
    perfil = [float(np.mean(est[i::periodo])) for i in range(periodo)]
    r.tablas = {"fechas": _fechas_txt(s.fechas), "serie": s.valores.tolist(), "tendencia": tend.tolist(),
                "estacional": est.tolist(), "resto": resto.tolist(), "perfil_estacional": perfil}
    desc = lambda f: "fuerte" if f >= 0.64 else ("moderada" if f >= 0.3 else "débil")  # noqa: E731
    r.conclusion = {"rechaza_h0": None, "plantilla": "stl",
                    "frase": f"Descomposición STL con {r.texto['periodo']}: tendencia {desc(ft)} "
                             f"({F.num(ft, 2)}) y estacionalidad {desc(fs)} ({F.num(fs, 2)})."}
    return r


def estacionariedad(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    r, s = _base(df, pet, ctx, 20)
    v = s.valores
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adf = adfuller(v, autolag="AIC")
        kp = kpss(v, regression="c", nlags="auto")
    adf_p, kpss_p = float(adf[1]), float(kp[1])
    estadistico(r, "ADF", adf[0], gl=None, p=adf_p)
    r.extra.update({"adf": {"estadistico": float(adf[0]), "p": adf_p, "retardos": int(adf[2])},
                    "kpss": {"estadistico": float(kp[0]), "p": kpss_p, "acotado": kpss_p in (0.01, 0.1)}})
    hipotesis(r, "ADF: la serie tiene raíz unitaria (no es estacionaria) · KPSS: la serie es estacionaria",
              "ADF: es estacionaria · KPSS: no es estacionaria")
    kp_txt = ("p < 0,01" if kpss_p <= 0.01 else "p > 0,1" if kpss_p >= 0.1 else F.p(kpss_p))
    r.texto.update({"adf": f"ADF {F.p(adf_p)}", "kpss": f"KPSS {kp_txt}"})
    adf_rech, kpss_rech = adf_p < pet.alfa, kpss_p < pet.alfa
    if adf_rech and not kpss_rech:
        veredicto, frase = "estacionaria", "La serie es estacionaria: ADF rechaza la raíz unitaria y KPSS no rechaza la estacionariedad"
    elif not adf_rech and kpss_rech:
        veredicto, frase = "no_estacionaria", "La serie no es estacionaria: ADF no rechaza la raíz unitaria y KPSS rechaza la estacionariedad"
    elif adf_rech and kpss_rech:
        veredicto, frase = "contradictorio", ("ADF y KPSS se contradicen (ambos rechazan): puede ser estacionaria "
                                              "alrededor de una tendencia o tener un cambio estructural")
    else:
        veredicto, frase = "indeterminado", "Ni ADF ni KPSS rechazan: no hay datos suficientes para decidir"
    r.extra["veredicto"] = veredicto
    r.conclusion = {"rechaza_h0": None, "plantilla": "estacionariedad_" + veredicto,
                    "frase": f"{frase} ({r.texto['adf']}, {r.texto['kpss']})."}
    if veredicto != "estacionaria":
        d = np.diff(v)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            adf_d = float(adfuller(d, autolag="AIC")[1])
            kpss_d = float(kpss(d, regression="c", nlags="auto")[1])
        r.extra["diferenciada"] = {"adf_p": adf_d, "kpss_p": kpss_d,
                                   "estacionaria": adf_d < pet.alfa and kpss_d >= pet.alfa}
        if r.extra["diferenciada"]["estacionaria"]:
            r.texto["diferenciada"] = "la serie diferenciada una vez sí es estacionaria"
    w = max(3, min(len(v) // 10, s.periodo_defecto or 12))
    media = pl.Series(v).rolling_mean(w).to_list()
    de = pl.Series(v).rolling_std(w).to_list()
    r.tablas = {"fechas": _fechas_txt(s.fechas), "serie": v.tolist(), "media_movil": media, "de_movil": de,
                "ventana": w, "diferenciada": np.diff(v).tolist()}
    return r


def autocorrelacion(df: pl.DataFrame, pet: Peticion, ctx: Contexto) -> ResultadoTest:
    r, s = _base(df, pet, ctx, 20)
    v = s.valores
    n = len(v)
    nl = pet.retardos or min(40, n // 4)
    nl = max(1, min(nl, n // 2 - 1))
    lb_l = max(1, min(10, n // 5))
    a = acf(v, nlags=nl, fft=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pa = pacf(v, nlags=nl, method="ywm")
    lb = acorr_ljungbox(v, lags=list(range(1, lb_l + 1)))
    q, pv = float(lb["lb_stat"].iloc[-1]), float(lb["lb_pvalue"].iloc[-1])
    estadistico(r, "Q (Ljung-Box)", q, gl=lb_l, p=pv)
    hipotesis(r, f"no hay autocorrelación hasta el retardo {lb_l}", f"hay autocorrelación en algún retardo ≤ {lb_l}")
    banda = 1.96 / np.sqrt(n)
    sig_acf = [k for k in range(1, nl + 1) if abs(a[k]) > banda]
    sig_pacf = [k for k in range(1, nl + 1) if abs(pa[k]) > banda]
    r.extra.update({"banda": banda, "retardos_acf": sig_acf, "retardos_pacf": sig_pacf, "retardos_lb": lb_l})
    corte = None
    if sig_pacf and sig_pacf[0] == 1:
        corte = 1
        while corte + 1 in sig_pacf:
            corte += 1
    r.extra["pacf_corta_en"] = corte
    r.texto.update({"acf": "ACF significativa en " + (", ".join(map(str, sig_acf[:8])) or "ningún retardo"),
                    "pacf": "PACF significativa en " + (", ".join(map(str, sig_pacf[:8])) or "ningún retardo")})
    rech = pv < pet.alfa
    r.conclusion = {"rechaza_h0": rech, "plantilla": "autocorrelacion_" + ("si" if rech else "no"),
                    "frase": (f"Hay autocorrelación (Ljung-Box hasta el retardo {lb_l}, {F.p(pv)}); {r.texto['pacf']}."
                              if rech else f"No hay evidencia de autocorrelación (Ljung-Box hasta el retardo {lb_l}, "
                              f"{F.p(pv)}).")}
    r.supuestos.append(Supuesto("serie regular", VERDE if not s.agregada else AMARILLO,
                                "Una observación por periodo." if not s.agregada else "Serie agregada a frecuencia regular."))
    r.tablas = {"acf": a.tolist(), "pacf": pa.tolist(), "banda": banda,
                "ljung_box": [{"retardo": int(k), "q": float(qq), "p": float(pp)}
                              for k, qq, pp in zip(range(1, lb_l + 1), lb["lb_stat"], lb["lb_pvalue"])]}
    return r
