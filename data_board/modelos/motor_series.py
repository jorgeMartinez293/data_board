"""Modelos de series temporales dentro del motor de modelos (fase S1).

Petición (el mismo bloque [MODELO], con `fecha`):

    {"accion": "ajustar", "respuesta": "ventas", "fecha": "dia"}                      # automático: auto.arima
    {"accion": "ajustar", "modo": "manual", "base": "m3", "estacional": [0, 0, 0]}    # cambio pedido
    {"accion": "ajustar", "modo": "manual", "modelo": "ets", "ets": "MAM", ...}

Campos propios de series: `orden` [p,d,q], `estacional` [P,D,Q], `constante`, `ets` (código de 3 letras, Z =
automático), `amortiguada`, `lambda` (Box-Cox: número o "auto"; 0 = log), `periodo` (m), `agregacion`
(media|suma, cómo se juntan varias filas del mismo periodo), `prediccion.horizonte`, `validacion.origenes`.
`predictores` son regresores (solo `regresion_dinamica`, que se elige sola si hay predictores en modo auto).

Lo que se guarda como spec resuelta es lo que de verdad se ajustó: un auto.arima queda como `arima` con los
órdenes elegidos, y un ETS automático con su código. Así un cambio manual («quita la estacionalidad») parte de
ese modelo concreto.
"""

from __future__ import annotations

import copy
import time
from typing import Any

import numpy as np
import polars as pl
from scipy import stats

from ..avance import informar
from ..stats import formato as F
from ..stats.errores import NoAplica
from ..stats.resultado import AMARILLO, ROJO, VERDE, Supuesto
from ..stats.t_series import serie as preparar_serie
from . import catalogo as C
from . import series as S
from .resultado import ResultadoComparacion, ResultadoModelo
from .spec import SpecInvalida

CAMPOS_SERIE = ("orden", "estacional", "constante", "ets", "amortiguada", "lambda", "periodo", "agregacion")
MIN_PUNTOS = 8
PRESUPUESTO_S = 60.0  # tiempo orientativo para la validación rolling (se recortan orígenes si no da)
PRESUPUESTO_VECINOS_S = 15.0  # tope para ajustar los órdenes vecinos del gráfico «candidatos_aic»
MAX_ETS_PERIODO = 24  # ETS estacional no admite periodos más largos (como forecast::ets)


def es_serie(d: dict[str, Any], base: dict[str, Any] | None = None) -> bool:
    mod = d.get("modelo") or (base or {}).get("modelo")
    cands = [c for c in d.get("candidatos") or [] if isinstance(c, dict)]
    return bool(d.get("fecha") or (base or {}).get("fecha") or any(c.get("fecha") for c in cands)
                or (mod in C.MODELOS and C.MODELOS[mod].fase == "S")
                or any(c.get("modelo") in C.MODELOS and C.MODELOS[c["modelo"]].fase == "S" for c in cands))


# ======================================================================= datos
def _datos(df: pl.DataFrame, d: dict) -> tuple[Any, int, np.ndarray | None, list[str], list[str]]:
    """Serie regular, periodo m, regresores alineados (o None), sus nombres y avisos."""
    resp, fecha = d.get("respuesta") or d.get("valor"), d.get("fecha")
    if not fecha:
        raise SpecInvalida("Un modelo de series necesita `fecha`: la columna de fechas.")
    if not resp:
        raise SpecInvalida("Falta `respuesta`: la columna que se quiere predecir.")
    agregacion = d.get("agregacion") or "media"
    if agregacion not in ("media", "suma"):
        raise SpecInvalida("`agregacion` debe ser «media» o «suma».")
    s = preparar_serie(df, fecha, resp, agregacion)   # NoAplica con motivo claro si no hay serie
    avisos = []
    if s.agregada:
        avisos.append(f"La serie se agrega a un valor por {s.frecuencia} ({'suma' if agregacion == 'suma' else 'media'} "
                      "de las filas de cada periodo).")
    if s.interpolados:
        avisos.append(f"Se interpolan {s.interpolados} periodos sin dato.")
    m = int(d.get("periodo") or s.periodo_defecto or 1)
    if m < 1 or m > len(s.valores) // 2 and d.get("periodo"):
        raise SpecInvalida(f"Periodo {m} no válido para una serie de {len(s.valores)} puntos.")
    if len(s.valores) < MIN_PUNTOS:
        raise NoAplica(f"La serie tiene {len(s.valores)} puntos; hacen falta al menos {MIN_PUNTOS}.")
    preds = [p["col"] if isinstance(p, dict) else p for p in (d.get("predictores") or [])]
    xreg, nombres = None, []
    if preds:
        xreg, nombres = _regresores(df, fecha, preds, s)
    return s, m, xreg, nombres, avisos


def _regresores(df, fecha, cols, s) -> tuple[np.ndarray, list[str]]:
    from .diseno import es_numerica

    for c in cols:
        if c not in df.columns:
            raise SpecInvalida(f"No existe la columna «{c}».")
        if not es_numerica(df, c):
            raise SpecInvalida(f"El regresor «{c}» debe ser numérico.")
    sub = df.select(pl.col(fecha).alias("t"), *[pl.col(c).cast(pl.Float64) for c in cols]).filter(pl.col("t").is_not_null())
    if sub["t"].dtype == pl.Date:
        sub = sub.with_columns(pl.col("t").cast(pl.Datetime("us")))
    sub = sub.with_columns(pl.col("t").dt.truncate(s.regla)).group_by("t").agg([pl.col(c).mean() for c in cols]).sort("t")
    rej = pl.DataFrame({"t": pl.Series(s.fechas).cast(sub["t"].dtype)})
    alin = rej.join(sub, on="t", how="left").with_columns([pl.col(c).interpolate().forward_fill().backward_fill()
                                                         for c in cols])
    X = alin.select(cols).to_numpy()
    if np.isnan(X).any():
        raise NoAplica("Algún regresor no tiene datos en el periodo de la serie.")
    # futuro: filas con fecha posterior a la serie (la respuesta aún vacía) se guardan para predecir
    s.extra_futuro = sub.filter(pl.col("t") > rej["t"].max())   # type: ignore[attr-defined]
    return X, list(cols)


def _fechas_futuras(s, h: int) -> list:
    unidad = s.regla[1:]
    ultimo = pl.Series([s.fechas[-1]])
    if ultimo.dtype == pl.Date:
        ultimo = ultimo.cast(pl.Datetime("us"))
    return [ultimo.dt.offset_by(f"{k}{unidad}")[0] for k in range(1, h + 1)]


def _txt_fecha(f) -> str:
    if hasattr(f, "hour") and (f.hour or f.minute):
        return f.isoformat(sep=" ")[:16]
    return f.isoformat()[:10] if hasattr(f, "isoformat") else str(f)


# ======================================================================= spec resuelta
def _resolver(d: dict, m: int, n: int, xreg, motor: str = "python") -> tuple[dict, dict, list[str]]:
    """Spec del motor de series + motivo de la elección + avisos."""
    modo = d.get("modo") or "auto"
    mod = d.get("modelo")
    avisos: list[str] = []
    eleccion: dict[str, str] = {}
    if mod in (None, "", "sugerir") or (modo == "auto" and mod not in C.MODELOS):
        mod = "regresion_dinamica" if xreg is not None else "auto_arima"
        eleccion["modelo"] = ("Regresión con errores ARIMA elegidos automáticamente (auto.arima con regresores)."
                              if xreg is not None else
                              "ARIMA elegido automáticamente (algoritmo de auto.arima: diferencias por tests KPSS y "
                              "estacional, órdenes por AICc).")
    if mod not in C.MODELOS or C.MODELOS[mod].fase != "S":
        raise SpecInvalida(f"«{mod}» no es un modelo de series; usa uno de: {', '.join(S.MODELOS_SERIE)}.")
    if mod == "regresion_dinamica" and xreg is None:
        raise SpecInvalida("La regresión dinámica necesita `predictores` (regresores numéricos).")
    if mod != "regresion_dinamica" and xreg is not None and mod != "arima":
        avisos.append(f"«{C.MODELOS[mod].nombre}» no usa regresores; se ignoran.")
        xreg = None
    spec: dict[str, Any] = {"modelo": mod}
    if d.get("lambda") is not None:
        lam = d["lambda"]
        spec["lambda"] = "auto" if lam == "auto" else float(lam)
    if mod == "arima":
        orden = d.get("orden")
        if not (isinstance(orden, (list, tuple)) and len(orden) == 3):
            raise SpecInvalida("Un ARIMA fijo necesita `orden`: [p, d, q].")
        est = d.get("estacional") or [0, 0, 0]
        if not (isinstance(est, (list, tuple)) and len(est) == 3):
            raise SpecInvalida("`estacional` debe ser [P, D, Q].")
        orden, est = [int(v) for v in orden], [int(v) for v in est]
        if any(v < 0 for v in orden + est) or orden[1] > 2 or est[1] > 1 or max(orden[0], orden[2]) > 5 \
                or max(est[0], est[2]) > 2:
            raise SpecInvalida("Órdenes fuera de rango: p, q ≤ 5; d ≤ 2; P, Q ≤ 2; D ≤ 1.")
        if m <= 1 and any(est):
            avisos.append("La serie no tiene periodo estacional; se quita la parte estacional.")
            est = [0, 0, 0]
        spec.update({"orden": orden, "estacional": est, "constante": bool(d.get("constante", True))})
    elif mod == "ets":
        codigo = str(d.get("ets") or "ZZZ").upper()
        if len(codigo) != 3 or codigo[0] not in "AMZ" or codigo[1] not in "ANMZ" or codigo[2] not in "ANMZ":
            raise SpecInvalida("`ets` es un código de 3 letras (error A/M, tendencia N/A/M, estación N/A/M; Z = automático).")
        if motor == "r" and m > MAX_ETS_PERIODO and codigo[2] != "N":   # forecast::ets no lo admite; statsforecast sí
            avisos.append(f"ETS en R no admite estacionalidad con periodo {m} (> {MAX_ETS_PERIODO}); se ajusta sin estación.")
            codigo = codigo[:2] + "N"
        spec["ets"] = codigo
        if d.get("amortiguada") is not None:
            spec["amortiguada"] = bool(d["amortiguada"])
        if "Z" in codigo:
            eleccion.setdefault("modelo", "Suavizado exponencial elegido automáticamente por AICc (como ets()).")
    return spec, eleccion, avisos


def _spec_resuelta(spec: dict, a: S.AjusteSerie) -> dict:
    """Lo que de verdad se ajustó: auto.arima -> arima con sus órdenes; ETS automático -> su código."""
    out = dict(spec)
    if spec["modelo"] in ("auto_arima", "regresion_dinamica") and a.orden:
        out.update({"orden": list(a.orden), "estacional": list(a.estacional or (0, 0, 0)),
                    "constante": any(k in a.coef for k in ("drift", "intercept"))})
        if spec["modelo"] == "auto_arima":
            out["modelo"] = "arima"
        out["elegido_por"] = spec["modelo"]
    if spec["modelo"] == "ets" and "Z" in spec.get("ets", ""):
        partes = a.descripcion.strip("ETS()").split(",")
        if len(partes) == 3:
            out["amortiguada"] = partes[1].endswith("d")
            out["ets"] = partes[0] + partes[1][:1] + partes[2]
            out["elegido_por"] = "ets"
    return out


# ======================================================================= ajuste
def ajustar_serie(df: pl.DataFrame, d: dict, fh: str, ids, base_id: str | None = None,
                  origenes_fijos: list[int] | None = None) -> ResultadoModelo:
    s, m, xreg, nombres_x, avisos = _datos(df, d)
    y = np.asarray(s.valores, float)
    n = len(y)
    motor = d.get("motor") or C.MODELOS.get(d.get("modelo") or "auto_arima", C.MODELOS["auto_arima"]).motor
    if motor == "r" and not S.r_disponible():
        motor = "python"
        avisos.append("R (con el paquete forecast) no está instalado: se usa el motor de Python.")
    spec, eleccion, av2 = _resolver(d, m, n, xreg, motor)
    avisos += av2
    if spec["modelo"] not in ("regresion_dinamica", "arima"):
        xreg, nombres_x = None, []
    mod = C.MODELOS[spec["modelo"]]
    pr = d.get("prediccion") or {}
    h = int(pr.get("horizonte") or S.horizonte_defecto(n, m))
    if not 1 <= h <= max(1, 2 * n):
        raise SpecInvalida(f"Horizonte {h} fuera de rango (1 a {2 * n}).")
    nivel = d.get("nivel")
    niveles = [80, 95] if nivel in (None, 0.95, 95) else sorted({80, int(round(100 * float(nivel) if float(nivel) < 1
                                                                             else float(nivel)))})
    xfut = None
    if xreg is not None:
        xfut, av3 = _futuro_regresores(s, nombres_x, xreg, h, pr.get("fijar") or {})
        avisos += av3
    t0 = time.perf_counter()
    informar(_que_ajusta(spec["modelo"], mod.nombre, nombres_x, n))
    try:
        a = S.ajustar(y, m, spec, h, niveles, xreg, xfut, motor=motor)
    except S.ErrorSerie as e:
        raise NoAplica(f"No se pudo ajustar {mod.nombre}: {e}",
                       "auto_arima" if spec["modelo"] != "auto_arima" else "ets") from e

    if nombres_x:
        _nombrar_regresores(a, nombres_x)
    r = ResultadoModelo(modelo=spec["modelo"], nombre_modelo=mod.nombre, modo=d.get("modo") or "auto",
                        accion=d.get("accion") or "ajustar", base=base_id, pregunta=str(d.get("pregunta") or ""),
                        alfa=0.05)
    r.motor = a.motor
    r.avisos = avisos
    r.eleccion = eleccion
    resp, fecha = d.get("respuesta") or d.get("valor"), d["fecha"]
    r.columnas = {"respuesta": resp, "fecha": fecha, "predictores": nombres_x}
    sr = _spec_resuelta(spec, a)
    r.spec = {**{k: v for k, v in d.items() if k in ("modo", "periodo", "agregacion", "predictores", "nivel",
                                                     "validacion")}, **sr, "respuesta": resp, "fecha": fecha}
    r.formula = a.descripcion + (f" con regresores {', '.join(nombres_x)}" if nombres_x else "")
    r.datos = {"fichero_hash": fh, "n_total": df.height, "n": n, "frecuencia": s.frecuencia, "periodo": m,
               "agregada": bool(s.agregada), "interpolados": int(s.interpolados), "nulos": int(s.nulos)}
    r.coeficientes = _coeficientes(a)
    r.ajuste = {k: v for k, v in {"aic": a.aic, "aicc": a.aicc, "bic": a.bic, "sigma2": a.sigma2, "n": n}.items()
                if v is not None}
    # validación rolling origin (se reajusta TODO en cada origen: también la selección automática)
    r.validacion = _validar(y, m, spec, h, xreg, motor, d, origenes_fijos, time.perf_counter() - t0, sr)
    fechas_txt = [_txt_fecha(f) for f in s.fechas]
    es_tslm = a.descripcion == "tslm"
    chk = checkresiduals(a.residuos, m, 0 if es_tslm else _df_arma(a),
                         S.diseno_tslm(np.arange(n), m) if es_tslm else None, fechas_txt)
    r.supuestos = _supuestos(a, y, m, r.validacion, chk)
    r.prediccion = _prediccion(s, a, h, niveles)
    r.tablas = _tablas(s, y, m, a, r)
    if chk:
        r.tablas["checkresiduals"] = {**chk, "modelo": a.descripcion}
    if xreg is not None and spec["modelo"] in ("regresion_dinamica", "arima"):
        # la regresión SIN errores ARIMA (lm de y sobre los regresores): su checkresiduals enseña si hace falta
        # el ARIMA (residuos autocorrelacionados) o no
        Xl = np.column_stack([np.ones(n), np.asarray(xreg, float)[:n]])
        beta, *_ = np.linalg.lstsq(Xl, y, rcond=None)
        chk_r = checkresiduals(y - Xl @ beta, m, 0, Xl, fechas_txt)
        if chk_r:
            r.tablas["checkresiduals_regresion"] = {**chk_r, "modelo": "Regresión lineal sin ARIMA"}
    if spec["modelo"] == "auto_arima" and a.orden and motor == "python":
        r.tablas["candidatos_aic"] = _candidatos(y, m, a, xreg)
    r.id = f"m{next(ids)}"
    r.graficos = [f"{r.id}.{g}" for g in mod.graficos]
    _textos(r, a, m, h)
    return r


def _nombrar_regresores(a: S.AjusteSerie, nombres: list[str]) -> None:
    """ex_1 (statsforecast) / xreg, xreg1 (R) -> nombre de la columna; descripción en español."""
    def nuevo(k: str) -> str:
        if k.startswith("ex_") and k[3:].isdigit() and int(k[3:]) <= len(nombres):
            return nombres[int(k[3:]) - 1]
        if k == "xreg" and len(nombres) == 1:
            return nombres[0]
        if k.startswith("xreg") and k[4:].isdigit() and int(k[4:]) <= len(nombres):
            return nombres[int(k[4:]) - 1]
        return k
    a.coef = {nuevo(k): v for k, v in a.coef.items()}
    a.se = {nuevo(k): v for k, v in a.se.items()}
    if a.orden:
        p, d, q = a.orden
        P, D, Q = a.estacional or (0, 0, 0)
        a.descripcion = f"Regresión con errores ARIMA({p},{d},{q})" + (f"({P},{D},{Q})" if (P or D or Q) else "")


def _claves(fechas, frecuencia: str) -> dict[str, list]:
    """Claves de calendario de cada fecha, según la frecuencia de la serie."""
    f = pl.Series(list(fechas))
    if f.dtype == pl.Date:
        f = f.cast(pl.Datetime("us"))
    k = {"dia_semana": f.dt.weekday().to_list(), "mes": f.dt.month().to_list()}
    if frecuencia in ("hora", "minuto", "segundo"):
        k["hora"] = f.dt.hour().to_list()
        k["dia_semana_hora"] = list(zip(k["dia_semana"], k["hora"]))
    return k


def calendario(x: np.ndarray, fechas, frecuencia: str) -> tuple[str, dict] | None:
    """¿La columna es una función del calendario (p. ej. dummies de día de la semana)? Devuelve la clave y el
    mapa clave -> valor, con lo que se conoce su valor en cualquier fecha futura."""
    if np.nanstd(x) == 0:
        return None
    claves = _claves(fechas, frecuencia)
    for nombre in ("dia_semana", "hora", "mes", "dia_semana_hora"):
        ks = claves.get(nombre)
        if ks is None:
            continue
        mapa: dict = {}
        for kk, v in zip(ks, x):
            if mapa.setdefault(kk, v) != v:
                break
        else:
            if len(mapa) < len(ks):   # la clave se repite: de verdad la determina
                return nombre, mapa
    return None


def es_festivo(x: np.ndarray, fechas, frecuencia: str) -> bool:
    """Indicador 0/1 de días sueltos (festivos): igual en todo el día y en pocos días (≤ 10 %)."""
    v = set(np.unique(x[np.isfinite(x)]).tolist())
    if not v <= {0.0, 1.0} or v != {0.0, 1.0}:
        return False
    f = pl.Series(list(fechas))
    if f.dtype == pl.Date:
        f = f.cast(pl.Datetime("us"))
    dias = pl.DataFrame({"d": f.dt.date(), "x": x}).group_by("d").agg(pl.col("x").n_unique().alias("u"),
                                                                       pl.col("x").max().alias("m"))
    return bool(dias["u"].max() == 1 and dias["m"].mean() <= 0.10)


def conocibles(df: pl.DataFrame, d: dict, s) -> list[str]:
    """Columnas numéricas cuyo valor futuro se sabe de antemano: filas futuras en el CSV, funciones del calendario
    (días de la semana, horas, meses) o indicadores de festivo (se suponen 0 en el futuro, con aviso)."""
    from .diseno import es_numerica

    resp, fecha = d.get("respuesta") or d.get("valor"), d.get("fecha")
    out = []
    for c in df.columns:
        if c in (resp, fecha) or not es_numerica(df, c):
            continue
        try:
            x, _ = _regresores(df, fecha, [c], s)
        except (SpecInvalida, NoAplica):
            continue
        x = x[:, 0]
        if np.nanstd(x) == 0:
            continue
        fut = getattr(s, "extra_futuro", None)
        if fut is not None and fut.height and fut[c].null_count() == 0:
            out.append(c)
        elif calendario(x, s.fechas, s.frecuencia) or es_festivo(x, s.fechas, s.frecuencia):
            out.append(c)
    return out


def _futuro_regresores(s, nombres, xreg, h, fijar) -> tuple[np.ndarray, list[str]]:
    avisos = []
    fut = getattr(s, "extra_futuro", None)
    filas = fut.select(nombres).to_numpy() if fut is not None and fut.height else np.empty((0, len(nombres)))
    if len(filas) >= h:
        return filas[:h], avisos
    faltan = h - len(filas)
    fechas_f = _fechas_futuras(s, h)[len(filas):]
    claves_f = _claves(fechas_f, s.frecuencia)
    relleno, ultimo, festivos = [], [], []
    for j, c in enumerate(nombres):
        cal = None if c in fijar else calendario(xreg[:, j], s.fechas, s.frecuencia)
        if c in fijar:
            relleno.append(np.full(faltan, float(fijar[c])))
        elif cal and all(k in cal[1] for k in claves_f[cal[0]]):
            relleno.append(np.array([cal[1][k] for k in claves_f[cal[0]]], float))   # se deduce de la fecha
        elif es_festivo(xreg[:, j], s.fechas, s.frecuencia):
            relleno.append(np.zeros(faltan))
            festivos.append(c)
        else:
            relleno.append(np.full(faltan, xreg[-1, j]))
            ultimo.append(c)
    if festivos:
        avisos.append(f"Se supone que en los periodos predichos no hay festivos ({', '.join(festivos)} = 0); "
                      "si alguno lo es, dilo y se repite la predicción.")
    if ultimo:
        avisos.append("Para predecir hacen falta los valores futuros de " + ", ".join(ultimo)
                      + f"; se repite el último valor observado en {faltan} periodos.")
    return np.vstack([filas, np.column_stack(relleno)]) if len(filas) else np.column_stack(relleno), avisos


def _que_ajusta(modelo: str, nombre: str, predictores: list[str], n: int) -> str:
    """Frase para la ventana mientras se ajusta (la búsqueda automática es lo que más tarda)."""
    if modelo == "auto_arima":
        return f"Buscando el mejor ARIMA ({n} puntos)"
    if modelo == "regresion_dinamica":
        return "Buscando la regresión dinámica" + (f" con {', '.join(predictores[:3])}" if predictores else "")
    return f"Ajustando {nombre}"


def ajustar_auto(df: pl.DataFrame, d: dict, fh: str, ids) -> ResultadoModelo:
    """Modo automático sin predictores nombrados: auto.arima y, si hay columnas conocibles a futuro, también la
    regresión dinámica con ellas; se queda la que mejor predice con datos no vistos (MASE en los mismos orígenes)."""
    import itertools

    s, _, _, _, _ = _datos(df, d)
    cols = conocibles(df, d, s)
    prueba = itertools.count(1)
    r_a = ajustar_serie(df, d, fh, prueba)
    if not cols:
        return _con_id(r_a, ids)
    d_din = {**d, "predictores": cols}
    try:
        r_d = ajustar_serie(df, d_din, fh, prueba, origenes_fijos=(r_a.validacion or {}).get("orígenes"))
    except (SpecInvalida, NoAplica):
        return _con_id(r_a, ids)
    ma, md = (r_a.validacion or {}).get("mase"), (r_d.validacion or {}).get("mase")
    gana_d = md is not None and (ma is None or md < ma)
    r, otro = (r_d, r_a) if gana_d else (r_a, r_d)
    txt = (f"Con datos no vistos se compararon auto.arima (MASE = {F.num(ma, 3) if ma is not None else '—'}) y la "
           f"regresión dinámica con las columnas que se conocen de antemano ({', '.join(cols)}; MASE = "
           f"{F.num(md, 3) if md is not None else '—'}): se queda {'la regresión dinámica' if gana_d else 'auto.arima'}.")
    r.eleccion = {**r.eleccion, "comparacion_auto": txt}
    r.texto["eleccion"] = " ".join(r.eleccion.values())
    r.extra["alternativa_auto"] = {"modelo": otro.modelo, "formula": otro.formula, "mase": ma if gana_d else md}
    r.extra["peticion_auto"] = d_din if gana_d else d
    return _con_id(r, ids)


def _con_id(r: ResultadoModelo, ids) -> ResultadoModelo:
    r.id = f"m{next(ids)}"
    r.graficos = [f"{r.id}.{g.split('.', 1)[1]}" for g in r.graficos]
    return r


def _validar(y, m, spec, h, xreg, motor, d, origenes_fijos, t_ajuste: float = 0.0, resuelta: dict | None = None) -> dict:
    v = d.get("validacion") or {}
    v = {"tipo": v} if isinstance(v, str) else v
    if v.get("tipo") == "ninguna":
        return {"tipo": "ninguna"}
    k = int(v.get("origenes") or S.ORIGENES)
    recorte = fijos = None
    k_ef = len(origenes_fijos) if origenes_fijos is not None else k
    if (not v.get("origenes") and t_ajuste * k_ef > PRESUPUESTO_S and resuelta
            and spec["modelo"] in ("auto_arima", "regresion_dinamica") and resuelta.get("orden")):
        # la selección automática es lo lento (series largas con periodo alto: más de un minuto con m = 24):
        # en cada origen se reajusta el modelo elegido, sin repetir la búsqueda, con un tope de tiempo
        fijos = t_ajuste
        spec = {"modelo": "arima", **{c: resuelta[c] for c in ("orden", "estacional", "constante") if c in resuelta},
                **({"lambda": spec["lambda"]} if spec.get("lambda") is not None else {})}
    elif origenes_fijos is None and not v.get("origenes") and t_ajuste * k > PRESUPUESTO_S:
        # cada origen reajusta el modelo: con series largas o periodos altos se usan menos orígenes
        k2 = max(3, int(PRESUPUESTO_S / max(t_ajuste, 1e-3)))
        if k2 < k:
            recorte, k = k, k2
    minimo = max(2 * m + 2 if m > 1 else 6, 6)
    os_ = origenes_fijos if origenes_fijos is not None else S.origenes(len(y), h, k, minimo)
    if len(os_) < 3:
        return {"tipo": "rolling", "aviso": f"Serie demasiado corta para validar con rolling origin a {h} pasos "
                                            f"(hacen falta al menos {minimo + h + 2} puntos)."}
    roll = S.rolling(y, m, spec, h, xreg=xreg, motor=motor, lista=os_,
                     limite_s=PRESUPUESTO_S if fijos and origenes_fijos is None else None)
    met = roll.metricas(y)
    if fijos:
        met["aviso_origenes"] = (f"La búsqueda automática tardó {fijos:.0f} s: en cada origen se reajustó el modelo "
                                 f"elegido sin repetirla ({len(roll.origenes)} orígenes).")
    elif recorte:
        met["aviso_origenes"] = (f"Se validó con {k} orígenes en vez de {recorte}: cada ajuste tarda "
                                 f"{t_ajuste:.1f} s.")
    met.update({"tipo": "rolling", "orígenes": roll.origenes, "base_mase": "naive estacional" if m > 1 else "naive"})
    met["por_origen"] = [{"origen": o, "prediccion": None if p is None else [float(x) for x in p],
                          "modelo": dsc} for o, p, dsc in zip(roll.origenes, roll.predicciones, roll.descripciones)]
    if roll.fallos:
        met["errores_ajuste"] = roll.fallos[:5]
    return met


def _coeficientes(a: S.AjusteSerie) -> list[dict]:
    out = []
    z = stats.norm.ppf(0.975)
    for k, v in a.coef.items():
        c: dict[str, Any] = {"termino": k, "estimacion": float(v)}
        se = a.se.get(k)
        if se is not None and se > 0 and np.isfinite(se):
            est = v / se
            c.update({"ee": float(se), "estadistico": float(est), "p": float(2 * stats.norm.sf(abs(est))),
                      "ic": [float(v - z * se), float(v + z * se)], "nivel": 0.95})
        out.append(c)
    return out


def _retardos_check(n: int, m: int, df_modelo: int) -> int:
    """La regla de forecast::checkresiduals: 2m (10 sin estación), como mucho n/5, y al menos df + 3."""
    lag = 2 * m if m > 1 else 10
    lag = min(lag, max(1, round(n / 5)))
    return max(df_modelo + 3, lag)


def checkresiduals(res, m: int, df_modelo: int = 0, X=None, fechas=None) -> dict | None:
    """Lo que enseña checkresiduals() de R: los residuos en el tiempo, su ACF, el histograma y el test.
    Con un modelo de regresión (X, como tslm o lm) el test es Breusch-Godfrey (lmtest::bgtest, huecos a 0);
    con ARIMA/ETS, Ljung-Box con df = retardos − parámetros ARMA del modelo."""
    from statsmodels.stats.diagnostic import acorr_ljungbox

    res = np.asarray(res, float)
    ok = np.isfinite(res)
    if ok.sum() <= 10:
        return None
    r = res[ok]
    n = len(r)
    lag = _retardos_check(n, m, df_modelo)
    if X is not None:
        Xo = np.asarray(X, float)[ok]
        L = np.column_stack([np.concatenate([np.zeros(k), r[:-k]]) for k in range(1, lag + 1)])
        Z = np.column_stack([Xo, L])
        beta, *_ = np.linalg.lstsq(Z, r, rcond=None)
        e = r - Z @ beta
        r2 = 1 - (e @ e) / (((r - r.mean()) ** 2).sum() or 1.0)
        estad, df = float(n * r2), lag
        test = "Breusch-Godfrey"
        p = float(stats.chi2.sf(estad, df))
    else:
        lb = acorr_ljungbox(r, lags=[lag], model_df=df_modelo)
        estad, df = float(lb["lb_stat"].iloc[0]), lag - df_modelo
        test = "Ljung-Box"
        p = float(lb["lb_pvalue"].iloc[0])
    out = {"test": test, "estadistico": estad, "df": int(df), "p": p, "df_modelo": int(df_modelo), "retardos": int(lag),
           "acf": _acf(res, max(lag, 3 * m if m > 1 else 20))}
    if fechas is not None:
        out["fecha"] = list(fechas)
        out["residuo"] = [None if not np.isfinite(v) else float(v) for v in res]
    return out


def _texto_check(c: dict) -> str:
    nombre = "LM" if c["test"] == "Breusch-Godfrey" else "Q*"
    return (f"{c['test']}: {nombre} = {F.num(c['estadistico'], 4)}, df = {c['df']}, {F.p(c['p'])}"
            + (f" (df del modelo = {c['df_modelo']}, {c['retardos']} retardos)" if c["test"] == "Ljung-Box"
               else f" ({c['retardos']} retardos)"))


def _df_arma(a: S.AjusteSerie) -> int:
    """Grados de libertad que descuenta checkresiduals: los coeficientes ARMA, no media, deriva ni regresores."""
    return sum(1 for c in a.coef if c[:2] in ("ar", "ma") or c[:3] in ("sar", "sma"))


def _supuestos(a: S.AjusteSerie, y, m, val, chk: dict | None = None) -> list[Supuesto]:
    out = []
    res = np.asarray(a.residuos, float)
    res = res[np.isfinite(res)]
    if len(res) > 10:
        if chk:
            p = chk["p"]
            out.append(Supuesto("Residuos sin autocorrelación", VERDE if p >= 0.05 else AMARILLO,
                                _texto_check(chk) + ("" if p >= 0.05 else "; queda estructura sin explicar")))
        if len(res) >= 8:
            pn = float(stats.shapiro(res[-5000:]).pvalue)
            out.append(Supuesto("Residuos normales", VERDE if pn >= 0.05 else AMARILLO,
                                f"Shapiro-Wilk: {F.p(pn)}" + ("" if pn >= 0.05 else "; las bandas pueden ser poco exactas")))
    if m > 1 and len(y) < 2 * m:
        out.append(Supuesto("Ciclos suficientes", AMARILLO, f"menos de 2 ciclos completos ({len(y)} puntos, periodo {m})"))
    if val.get("fallos"):
        tot = val.get("origenes") or 1
        out.append(Supuesto("Ajuste estable", ROJO if val["fallos"] / tot > 0.25 else AMARILLO,
                            f"falló en {val['fallos']} de {tot} orígenes de la validación"))
    return out


def _prediccion(s, a: S.AjusteSerie, h, niveles) -> dict:
    fechas = _fechas_futuras(s, h)
    puntos = []
    for i in range(h):
        pt = {"fecha": _txt_fecha(fechas[i]), "media": float(a.media[i])}
        for nv in niveles:
            lo, hi = a.bandas[nv]
            pt[f"ip{nv}"] = [float(lo[i]), float(hi[i])]
        puntos.append(pt)
    return {"modo": "horizonte", "horizonte": h, "niveles": niveles, "puntos": puntos}


def _acf(x, nlags):
    from statsmodels.tsa.stattools import acf, pacf

    import warnings

    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 4 or np.ptp(x) == 0:
        return None
    nlags = int(max(1, min(nlags, len(x) // 2 - 1)))
    with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
        warnings.simplefilter("ignore")
        a = acf(x, nlags=nlags, fft=True)
        try:
            p = pacf(x, nlags=nlags)
        except Exception:  # noqa: BLE001
            p = np.full(nlags + 1, np.nan)
    return {"retardos": list(range(1, nlags + 1)), "acf": [float(v) for v in a[1:]],
            "pacf": [None if not np.isfinite(v) else float(v) for v in p[1:]], "banda": float(1.96 / np.sqrt(len(x)))}


def _tablas(s, y, m, a: S.AjusteSerie, r: ResultadoModelo) -> dict:
    fechas = [_txt_fecha(f) for f in s.fechas]
    lag = 3 * m if m > 1 else 20
    # serie con las diferencias del modelo (las que elige auto.arima o las fijadas): de ahí se leen p, q, P, Q
    d_, D_ = (a.orden[1], (a.estacional or (0, 0, 0))[1]) if a.orden else (1, 1 if m > 1 else 0)
    d1 = np.asarray(y, float)
    for _ in range(D_ if m > 1 else 0):
        d1 = d1[m:] - d1[:-m] if len(d1) > m + 2 else d1
    for _ in range(d_):
        d1 = np.diff(d1)
    t = {
        "serie": {"fecha": fechas, "y": [float(v) for v in y],
                  "ajustado": [None if not np.isfinite(v) else float(v) for v in a.ajustados]},
        "residuos": {"fecha": fechas, "residuo": [None if not np.isfinite(v) else float(v) for v in a.residuos]},
        "acf_residuos": _acf(a.residuos, lag) if len(y) > 10 else None,
        "acf_diferenciada": ({**_acf(d1, lag), "d": int(d_), "D": int(D_)} if len(d1) > 10 and _acf(d1, lag) else None),
        "prediccion": r.prediccion["puntos"],
        "coeficientes": r.coeficientes,
    }
    if r.validacion.get("mase_h"):
        t["error_horizonte"] = {"h": list(range(1, len(r.validacion["mase_h"]) + 1)), "mase": r.validacion["mase_h"],
                                "rmse": r.validacion["rmse_h"], "mae": r.validacion["mae_h"]}
    if a.componentes:
        t["componentes"] = {"fecha": fechas, **{k: [float(x) for x in v[:len(fechas)]] for k, v in a.componentes.items()}}
    return {k: v for k, v in t.items() if v is not None}


def _candidatos(y, m, a: S.AjusteSerie, xreg) -> list[dict]:
    """El orden elegido y sus vecinos (±1 en p, q, P, Q con las mismas diferencias), con su AICc: para ver si la
    elección estuvo reñida."""
    p, d, q = a.orden
    P, D, Q = a.estacional or (0, 0, 0)
    vistos = {(p, q, P, Q)}
    cand = [{"orden": [p, d, q], "estacional": [P, D, Q], "aicc": a.aicc, "elegido": True, "descripcion": a.descripcion}]
    pasos = [(1, 0, 0, 0), (-1, 0, 0, 0), (0, 1, 0, 0), (0, -1, 0, 0)]
    if m > 1:
        pasos += [(0, 0, 1, 0), (0, 0, -1, 0), (0, 0, 0, 1), (0, 0, 0, -1)]
    cte = any(k in a.coef for k in ("drift", "intercept"))
    t0 = time.perf_counter()
    for dp, dq, dP, dQ in pasos:
        if time.perf_counter() - t0 > PRESUPUESTO_VECINOS_S:   # periodos altos: cada vecino tarda segundos
            break
        o = (p + dp, q + dq, P + dP, Q + dQ)
        if min(o) < 0 or o[0] > 5 or o[1] > 5 or o[2] > 2 or o[3] > 2 or o in vistos:
            continue
        vistos.add(o)
        try:
            b = S.ajustar(y, m, {"modelo": "arima", "orden": [o[0], d, o[1]], "estacional": [o[2], D, o[3]],
                                 "constante": cte}, 1, (80,), xreg, None if xreg is None else xreg[-1:])
        except S.ErrorSerie:
            continue
        if b.aicc is not None:
            cand.append({"orden": [o[0], d, o[1]], "estacional": [o[2], D, o[3]], "aicc": b.aicc, "elegido": False,
                         "descripcion": b.descripcion})
    for c in cand:
        c["delta"] = None if c["aicc"] is None or a.aicc is None else c["aicc"] - a.aicc
    cand.sort(key=lambda c: (c["aicc"] is None, c["aicc"]))
    return cand


# ======================================================================= textos
def _textos(r: ResultadoModelo, a: S.AjusteSerie, m: int, h: int) -> None:
    t = r.texto
    t["modelo"] = f"{r.nombre_modelo} · {r.formula}"
    if r.eleccion:
        t["eleccion"] = " ".join(r.eleccion.values())
    dd = r.datos
    t["n"] = (f"{F.num(dd['n'])} periodos, uno por {dd['frecuencia']}"
              + (f", periodo estacional {m}" if m > 1 else ", sin periodo estacional"))
    coefs = []
    for c in r.coeficientes:
        if "ic" in c:
            coefs.append(f"{c['termino']}: {F.con_ic('coef', c['estimacion'], *c['ic'])}, {F.p(c['p'])}")
        else:
            coefs.append(f"{c['termino']} = {F.num(c['estimacion'], 3)}")
    if coefs:
        t["coeficientes"] = "Coeficientes (IC 95 %): " + "; ".join(coefs)
    aj = r.ajuste
    etiqueta = {"aic": "AIC", "aicc": "AICc", "bic": "BIC", "sigma2": "σ²"}
    partes = [f"{etiqueta[k]} = {F.num(aj[k], 4)}" for k in ("aic", "aicc", "bic", "sigma2") if k in aj]
    if partes:
        t["ajuste"] = ", ".join(partes)
    v = r.validacion
    if v.get("mase") is not None and v.get("mase_h") and None not in v["mase_h"]:
        base = "el naive estacional" if m > 1 else "el naive (repetir el último valor)"
        juicio = ("mejor que " if v["mase"] < 1 else "peor que " if v["mase"] > 1 else "igual que ") + base
        t["validacion"] = (f"Con datos no vistos (rolling origin, {v['origenes'] - v.get('fallos', 0)} orígenes, "
                           f"{v['h']} pasos): MASE = {F.num(v['mase'], 3)} ({juicio}), RMSE = {F.num(v['rmse'], 4)}, "
                           f"MAE = {F.num(v['mae'], 4)}" + (f", MAPE = {F.num(v['mape'], 3)} %" if "mape" in v else "")
                           + f"; MASE a 1 paso = {F.num(v['mase_h'][0], 3)} y a {v['h']} pasos = {F.num(v['mase_h'][-1], 3)}."
                           + (f" {v['aviso_origenes']}" if v.get("aviso_origenes") else ""))
    elif v.get("aviso"):
        t["validacion"] = v["aviso"]
    elif v.get("rmse") is not None:
        t["validacion"] = (f"Con datos no vistos (rolling origin, {v['h']} pasos): RMSE = {F.num(v['rmse'], 4)}, "
                           f"MAE = {F.num(v['mae'], 4)} (MASE no definido: la serie es constante).")
    p = r.prediccion["puntos"]
    nv = max(r.prediccion["niveles"])
    if p:
        t["prediccion"] = (f"Predicción para {p[0]['fecha']}: {F.num(p[0]['media'], 4)} (IP {nv} % "
                           f"{F.ic(*p[0][f'ip{nv}'], cifras=4)})"
                           + (f"; para {p[-1]['fecha']} ({h} periodos): {F.num(p[-1]['media'], 4)} (IP {nv} % "
                              f"{F.ic(*p[-1][f'ip{nv}'], cifras=4)})" if len(p) > 1 else "") + ".")
    if r.supuestos:
        t["supuestos"] = "; ".join(f"{x.nombre}: {x.detalle}" for x in r.supuestos)
    malos = [x for x in r.supuestos if x.estado == ROJO]
    frase = t["modelo"] + ". " + (t.get("validacion") or "") + " " + (t.get("prediccion") or "")
    if malos:
        frase += " Atención: " + "; ".join(f"{x.nombre.lower()} ({x.detalle})" for x in malos) + "."
    r.conclusion = {"frase": frase.strip(), "rechaza_h0": None}


# ======================================================================= comparar
def comparar_series(df: pl.DataFrame, d: dict, fh: str, ids, base: dict | None, metricas_nombres: dict) -> ResultadoComparacion:
    """Candidatos ajustados sobre la misma serie, con el mismo horizonte y los mismos orígenes."""
    comunes = {k: v for k, v in d.items() if k not in ("accion", "candidatos", "modelo", "base", *CAMPOS_SERIE[:6])}
    base = base or {}
    specs = []
    for c in d.get("candidatos") or []:
        sc = {**{k: v for k, v in base.items() if k in ("respuesta", "fecha", "periodo", "agregacion", "predictores")},
              **comunes, **c, "accion": "ajustar"}
        sc.setdefault("modo", "manual" if sc.get("modelo") else "auto")
        specs.append(sc)
    s, m, _x, _n, _a = _datos(df, specs[0])
    n = len(s.valores)
    pr = d.get("prediccion") or {}
    h = int(pr.get("horizonte") or S.horizonte_defecto(n, m))
    minimo = max(2 * m + 2 if m > 1 else 6, 6)
    os_ = S.origenes(n, h, S.ORIGENES, minimo)
    res = ResultadoComparacion(pregunta=str(d.get("pregunta") or ""))
    for sc in specs:
        sc.setdefault("prediccion", {})
        sc["prediccion"] = {**sc["prediccion"], "horizonte": h}
        if (sc.get("respuesta") or sc.get("valor")) != (specs[0].get("respuesta") or specs[0].get("valor")):
            raise SpecInvalida("Para comparar, todos los candidatos deben predecir la misma columna.")
        r = ajustar_serie(df, sc, fh, ids, base_id=d.get("base"), origenes_fijos=os_ if len(os_) >= 3 else None)
        r.accion = "comparar"
        res.candidatos.append(r)
    res.metrica = "mase"
    res.aic_comparable = False   # AIC de ARIMA (diferenciado), ETS y tslm no se comparan entre sí
    for c in res.candidatos:
        fila = {"id": c.id, "modelo": c.modelo, "nombre": c.nombre_modelo, "formula": c.formula, "n": c.datos["n"],
                **{k: c.validacion[k] for k in ("mase", "rmse", "mae", "mape") if k in c.validacion}}
        res.tabla.append(fila)
    con = [f for f in res.tabla if f.get("mase") is not None]
    if con:
        res.mejor = min(con, key=lambda f: f["mase"])["id"]
    res.id = f"c{next(ids)}"
    res.datos = {"fichero_hash": fh, "n": n, "origenes": os_, "h": h}
    partes = [f"{f['formula']} ({f['id']}): MASE = {F.num(f.get('mase'), 3)}" for f in res.tabla]
    res.texto["comparacion"] = (f"Comparación con los mismos {len(os_)} orígenes y {h} pasos, sobre datos no vistos: "
                                + "; ".join(partes) + ".")
    if res.mejor:
        nm = next(f["formula"] for f in res.tabla if f["id"] == res.mejor)
        res.texto["mejor"] = f"Predice mejor fuera de muestra: {nm} ({res.mejor})."
    res.texto["aic"] = "Los AIC de modelos de series de distinto tipo no son comparables; se compara el MASE fuera de muestra."
    res.conclusion = {"frase": res.texto["comparacion"] + " " + res.texto.get("mejor", "")}
    res.tablas = {"comparacion": res.tabla}
    return res
