"""Gráficos de la vista de modelo: `ResultadoModelo` (o su dict guardado) → payload de ECharts.

    from data_board.modelos.graficos import construir, construir_todos, vista_modelo, vista_comparacion
    payload = construir(resultado, "prediccion")      # None si ese gráfico no aplica a este resultado

Mismo formato que los gráficos de los tests (stats/graficos.py): {"option" | "tabla", "theme", "anim",
"tarjeta", "titulo", "grafico", "resultado"}. Se construye desde el dict para que el histórico pueda redibujar
un modelo guardado sin volver a ajustarlo.

`construir_todos` devuelve el juego completo de la familia del modelo (la vista de modelo los enseña todos,
sin descarte por ancho); los efectos parciales salen uno por predictor («efecto:temperatura»).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
from scipy import stats

from ..stats import formato as F
from ..stats.graficos import _Ctx, _tabla
from .catalogo import MODELOS
from .tarjeta import tarjeta_comparacion, tarjeta_modelo

NOMBRES = {
    "prediccion": "Predicción", "coeficientes": "Coeficientes con IC", "validacion": "Predicho frente a real",
    "error_folds": "Error por fold", "residuos_ajustados": "Residuos frente a ajustados", "qq_residuos": "QQ de residuos",
    "escala_localizacion": "Escala-localización", "residuos_leverage": "Residuos frente a leverage",
    "efectos_parciales": "Efecto parcial", "efecto": "Efecto parcial", "roc": "Curva ROC", "calibracion": "Calibración",
    "probabilidad_predictor": "Probabilidad predicha", "matriz_confusion": "Matriz de confusión",
    "residuos_agrupados": "Residuos agrupados", "observado_predicho": "Observado frente a ajustado",
    "residuos_devianza": "Residuos de devianza", "rootograma": "Rootograma",
    "tabla_comparacion": "Comparación de modelos", "predicciones_superpuestas": "Predicciones superpuestas",
}

_CONSTRUCTORES: dict[str, Callable[..., dict | None]] = {}


def _grafico(*ids: str):
    def reg(fn):
        for i in ids:
            _CONSTRUCTORES[i] = fn
        return fn
    return reg


class _CtxM(_Ctx):
    def __init__(self, d: dict, g: str, tema: str, arg: str | None = None):
        super().__init__(d, g, tema)
        self.arg = arg

    @property
    def resp(self) -> str:
        return str((self.d.get("columnas") or {}).get("respuesta") or "")

    @property
    def binaria(self) -> bool:
        return "exito" in (self.d.get("datos") or {})

    def titulo(self) -> str:
        base = NOMBRES.get(self.g, self.g)
        if self.g in ("efecto", "probabilidad_predictor") and self.arg:
            return f"{base} · {self.arg}"
        if self.g == "acf_pacf_diferenciada":
            a = (self.d.get("tablas") or {}).get("acf_diferenciada") or {}
            return f"{base} (d = {a.get('d', '?')}, D = {a.get('D', '?')})"
        if self.g == "checkresiduals":
            k = (self.d.get("tablas") or {}).get("checkresiduals") or {}
            return f"Residuos de {k.get('modelo') or self.d.get('formula', '')}"
        if self.g == "train_test":
            po = [p for p in (self.d.get("validacion") or {}).get("por_origen") or [] if p.get("prediccion")]
            if po:
                return f"Train/test · {self.resp}"
        if self.g == "prediccion" and (self.d.get("prediccion") or {}).get("variar"):
            return f"{base} · {self.resp} según {self.d['prediccion']['variar']}"
        return f"{base} · {self.resp}" if self.resp else base

    def dispersion(self, x, y, nombre="datos", color=None, tam=5, opacidad=0.6) -> dict:
        return {"type": "scatter", "name": nombre, "symbolSize": tam, "large": len(x) > 1500,
                "itemStyle": {"color": color or self.azul, "opacity": opacidad},
                "data": [[a, b] for a, b in zip(x, y) if a is not None and b is not None]}

    def linea(self, x, y, nombre, color=None, ancho=2.5, tipo="solid", destacado=True) -> dict:
        return {"type": "line", "name": nombre, "symbol": "none", "smooth": False, "destacado": destacado,
                "lineStyle": {"width": ancho, "color": color or self.naranja, "type": tipo},
                "itemStyle": {"color": color or self.naranja},
                "data": [[a, b] for a, b in zip(x, y) if a is not None and b is not None]}

    def cero(self, valor=0.0, texto="") -> dict:
        return self.lineas([self.marca("yAxis", valor, texto, self.theme["muted"], "dashed")])


def _suavizado(x: list, y: list, puntos: int = 40) -> tuple[list, list]:
    """Tendencia lowess (frac 2/3, como `lowess` de R) para ver si los residuos tienen forma."""
    from statsmodels.nonparametric.smoothers_lowess import lowess

    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 10 or np.ptp(x) == 0:
        return [], []
    xs = np.linspace(x.min(), x.max(), puntos)
    ys = lowess(y, x, frac=2 / 3, it=3, xvals=xs)
    ok = np.isfinite(ys)
    return xs[ok].tolist(), ys[ok].tolist()


# ─────────────────────────────────────────────────────────────────────────────── API
def _dict(r: Any) -> dict:
    return r.to_dict() if hasattr(r, "to_dict") else r


def ids_graficos(resultado: Any) -> list[str]:
    """Ids del juego completo, en orden de importancia, con los efectos parciales expandidos por predictor."""
    d = _dict(resultado)
    m = MODELOS.get(d.get("modelo", ""))
    if not m or d.get("estado") != "ok":
        return []
    out = []
    for g in m.graficos:
        if g == "efectos_parciales":
            out += [f"efecto:{e['col']}" for e in (d.get("tablas") or {}).get("efectos", [])]
        elif g == "probabilidad_predictor":
            v = (d.get("prediccion") or {}).get("variar")
            if v:
                out.append(f"probabilidad_predictor:{v}")
        elif g == "validacion" and "exito" in (d.get("datos") or {}):
            continue  # en respuestas sí/no la calibración hace este papel
        else:
            out.append(g)
    return out


def construir(resultado: Any, grafico: str, tema: str = "dark") -> dict | None:
    d = _dict(resultado)
    if not d or d.get("estado") != "ok":
        return None
    g = grafico.split(".", 1)[1] if "." in grafico and not grafico.startswith(("efecto:", "probabilidad")) else grafico
    g, _, arg = g.partition(":")
    fn = _CONSTRUCTORES.get(g)
    if fn is None:
        return None
    ctx = _CtxM(d, g, tema, arg or None)
    try:
        cuerpo = fn(ctx, d.get("tablas") or {})
    except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError):
        return None
    if cuerpo is None:
        return None
    gid = g + (f":{arg}" if arg else "")
    payload = {"theme": ctx.theme, "grafico": gid, "resultado": d.get("id"), "titulo": ctx.titulo(),
               "tarjeta": tarjeta_modelo(d, g)}
    if "tabla" in cuerpo:
        payload["tabla"] = cuerpo["tabla"]
        payload["anim"] = {"enabled": False, "type": "tabla"}
        return payload
    payload["option"] = ctx.option(cuerpo)
    payload["anim"] = ctx.anim(cuerpo.pop("_anim", "stats"))
    return payload


def construir_todos(resultado: Any, tema: str = "dark") -> list[dict]:
    d = _dict(resultado)
    return [p for p in (construir(d, g, tema) for g in ids_graficos(d)) if p is not None]


def vista_modelo(resultado: Any, tema: str = "dark") -> dict:
    """La vista de modelo: todos sus gráficos (sin descarte), la conclusión y la spec que se ajustó."""
    d = _dict(resultado)
    if d.get("estado") != "ok":
        return {"tipo": "modelo", "estado": d.get("estado"), "motivo": d.get("motivo"), "graficos": []}
    return {"tipo": "modelo", "id": d["id"], "estado": "ok", "titulo": f"{d.get('nombre_modelo')} · {d.get('formula')}",
            "modo": d.get("modo"), "base": d.get("base"), "frase": (d.get("conclusion") or {}).get("frase", ""),
            "spec": d.get("spec"), "graficos": construir_todos(d, tema)}


def vista_comparacion(comparacion: Any, tema: str = "dark") -> dict:
    """Candidatos en columnas y el mismo gráfico en cada fila; arriba la tabla de métricas y, si hay una variable
    de predicción común, las predicciones superpuestas."""
    c = _dict(comparacion)
    if c.get("estado") != "ok":
        return {"tipo": "comparacion", "estado": c.get("estado"), "motivo": c.get("motivo"), "filas": []}
    cands = c.get("candidatos") or []
    filas: list[dict] = []
    vistos: list[str] = []
    for cand in cands:
        for g in ids_graficos(cand):
            if g not in vistos:
                vistos.append(g)
    for g in vistos:
        filas.append({"grafico": g, "nombre": NOMBRES.get(g.split(":")[0], g),
                      "celdas": [construir(cand, g, tema) for cand in cands]})
    cabecera = [p for p in (_tabla_comparacion(c, tema), _superpuestas(c, tema) or _superpuestas_serie(c, tema)) if p]
    return {"tipo": "comparacion", "id": c.get("id"), "estado": "ok", "mejor": c.get("mejor"),
            "columnas": [{"id": k["id"], "nombre": k.get("nombre_modelo"), "formula": k.get("formula")} for k in cands],
            "frase": (c.get("conclusion") or {}).get("frase", ""), "cabecera": cabecera, "filas": filas}


# ──────────────────────────────────────────────────────────────── comunes
@_grafico("prediccion")
def _prediccion(c: _CtxM, t: dict) -> dict | None:
    pr = c.d.get("prediccion") or {}
    pts = pr.get("puntos") or []
    if not pts:
        return None
    nivel = F.num(100 * pr.get("nivel", 0.95))
    variar = pr.get("variar")
    numerica = pr.get("modo") == "rango"
    if numerica:
        x = [p["x"][variar] for p in pts]
        series = []
        if all(p.get("ip") for p in pts):
            series += c.banda(x, [p["ip"][0] for p in pts], [p["ip"][1] for p in pts],
                              f"IP {nivel} %", c.azul)
            series[-1]["itemStyle"]["opacity"] = 0.10
        series += c.banda(x, [p["ic"][0] for p in pts], [p["ic"][1] for p in pts], f"IC {nivel} %", c.naranja)
        series[-1]["itemStyle"]["opacity"] = 0.22
        obs = t.get("puntos", {})
        if obs.get("x_variar"):
            yobs = obs["observado"]
            series.append(c.dispersion(obs["x_variar"], yobs, "observado", c.theme["muted"], 4, 0.45))
        series.append(c.linea(x, [p["media"] for p in pts], "predicción"))
        extrap = [p["x"][variar] for p in pts if variar in (p.get("extrapola") or [])]
        if extrap:
            lo_obs = min(p["x"][variar] for p in pts if variar not in (p.get("extrapola") or [])) if len(extrap) < len(pts) else None
            hi_obs = max(p["x"][variar] for p in pts if variar not in (p.get("extrapola") or [])) if len(extrap) < len(pts) else None
            zonas = []
            if lo_obs is not None and min(extrap) < lo_obs:
                zonas.append([{"xAxis": min(extrap)}, {"xAxis": lo_obs}])
            if hi_obs is not None and max(extrap) > hi_obs:
                zonas.append([{"xAxis": hi_obs}, {"xAxis": max(extrap)}])
            if zonas:
                series[-1]["markArea"] = {"silent": True, "itemStyle": {"color": c.theme["text"], "opacity": 0.06},
                                          "label": {"show": True, "formatter": "extrapolación", "color": c.theme["muted"],
                                                    "fontSize": 11, "position": "insideTop"}, "data": zonas}
        yax = c.yaxis("value", ("P(" + c.resp + ")") if c.binaria else c.resp)
        if c.binaria:
            yax.update(min=0, max=1, scale=False)
        return {"xAxis": c.axis("value", variar), "yAxis": yax, "series": series, "_anim": "line",
                "tooltip": {"trigger": "axis", "confine": True},
                "_leyenda": [s["name"] for s in series if s["name"] != "observado"]}
    # categorías: niveles de una categórica o filas concretas
    if pr.get("modo") == "niveles":
        cats = [str(p["x"][variar]) for p in pts]
    else:
        cats = [", ".join(f"{k}={F.num(v, 3) if isinstance(v, float) else v}" for k, v in p["x"].items())[:40] for p in pts]
    series = []
    if all(p.get("ip") for p in pts):
        series.append(c.intervalos(cats, [p["ip"][0] for p in pts], [p["ip"][1] for p in pts], color=c.azul,
                                   nombre=f"IP {nivel} %"))
    series.append(c.intervalos(cats, [p["ic"][0] for p in pts], [p["ic"][1] for p in pts], color=c.naranja,
                               nombre=f"IC {nivel} %"))
    series.append({"type": "scatter", "name": "predicción", "symbolSize": 10, "destacado": True,
                   "itemStyle": {"color": c.naranja}, "data": [[k, p["media"]] for k, p in zip(cats, pts)]})
    return {"xAxis": c.axis("category", variar or "", data=cats, splitLine={"show": False}),
            "yAxis": c.yaxis("value", ("P(" + c.resp + ")") if c.binaria else c.resp), "series": series,
            "_leyenda": [s["name"] for s in series]}


@_grafico("coeficientes")
def _coeficientes(c: _CtxM, t: dict) -> dict | None:
    coefs = [k for k in (c.d.get("coeficientes") or []) if k["termino"] != "(Intercepto)"]
    if not coefs:
        return None
    ratio = "efecto" in coefs[0]
    cats = [k["termino"] for k in coefs][::-1]
    est = [k["efecto"] if ratio else k["estimacion"] for k in coefs][::-1]
    lo = [(k["efecto_ic"] if ratio else k["ic"])[0] for k in coefs][::-1]
    hi = [(k["efecto_ic"] if ratio else k["ic"])[1] for k in coefs][::-1]
    sig = [k["p"] < 0.05 for k in coefs][::-1]
    efecto = MODELOS[c.d["modelo"]].efecto
    nombre_x = {"odds_ratio": "odds ratio", "razon_tasas": "razón de tasas (IRR)", "multiplicativo": "efecto multiplicativo",
                "coef": "coeficiente"}[efecto]
    puntos = {"type": "scatter", "name": "estimación", "symbolSize": 10, "destacado": True, "z": 4,
              "data": [{"value": [e, k], "itemStyle": {"color": c.naranja if s else c.theme["muted"]}}
                       for e, k, s in zip(est, cats, sig)]}
    ref = 1.0 if ratio else 0.0
    puntos["markLine"] = c.lineas([c.marca("xAxis", ref, "sin efecto", c.theme["muted"], "dashed")])
    xax = c.axis("log" if ratio and min(lo) > 0 else "value", nombre_x)
    nivel = F.num(100 * coefs[0].get("nivel", 0.95))
    return {"xAxis": xax, "yAxis": c.axis("category", "", data=cats, splitLine={"show": False}, nameGap=12),
            "series": [c.intervalos(cats, lo, hi, horizontal=True, nombre=f"IC {nivel} %"), puntos],
            "grid": {"left": 56, "right": 32, "top": 80, "bottom": 48, "containLabel": True}}


@_grafico("validacion")
def _validacion(c: _CtxM, t: dict) -> dict | None:
    v = t.get("validacion")
    if not v or c.binaria:
        return None
    real, pred = v["real"], v["predicho"]
    lo, hi = min(min(real), min(pred)), max(max(real), max(pred))
    return {"xAxis": c.axis("value", "predicho (fuera de muestra)"), "yAxis": c.yaxis("value", f"{c.resp} real"),
            "series": [c.dispersion(pred, real, "datos no vistos"), c.linea([lo, hi], [lo, hi], "predicción perfecta",
                                                                             c.theme["muted"], 1.5, "dashed")],
            "_leyenda": ["datos no vistos", "predicción perfecta"]}


@_grafico("error_folds")
def _error_folds(c: _CtxM, t: dict) -> dict | None:
    v = c.d.get("validacion") or {}
    folds = v.get("por_fold") or []
    clave = v.get("principal")
    if len(folds) < 2 or not clave:
        return None
    from .validacion import NOMBRES as NM

    cats = [f"fold {f['fold']}" for f in folds]
    vals = [f.get(clave) for f in folds]
    serie = {"type": "bar", "name": NM.get(clave, clave), "barMaxWidth": 46, "itemStyle": {"color": c.azul},
             "data": vals}
    marcas = [c.marca("yAxis", v["fuera"][clave], f"fuera de muestra {F.num(v['fuera'][clave], 3)}", c.naranja, "solid")]
    if v.get("dentro", {}).get(clave) is not None:
        m = c.marca("yAxis", v["dentro"][clave], f"dentro de muestra {F.num(v['dentro'][clave], 3)}", c.verde)
        m["label"]["position"] = "insideStartBottom"
        marcas.append(m)
    serie["markLine"] = c.lineas(marcas)
    return {"xAxis": c.axis("category", "", data=cats, splitLine={"show": False}),
            "yAxis": c.yaxis("value", NM.get(clave, clave), scale=False), "series": [serie], "_anim": "bar"}


# ──────────────────────────────────────────────────────────── diagnóstico lineal
@_grafico("residuos_ajustados")
def _residuos_ajustados(c: _CtxM, t: dict) -> dict:
    p = t["puntos"]
    xs, ys = _suavizado(p["ajustado"], p["residuo"])
    s = c.dispersion(p["ajustado"], p["residuo"], "residuos")
    s["markLine"] = c.cero()
    series = [s] + ([c.linea(xs, ys, "tendencia", ancho=2)] if xs else [])
    return {"xAxis": c.axis("value", "ajustado"), "yAxis": c.yaxis("value", "residuo"), "series": series,
            "_leyenda": [x["name"] for x in series]}


@_grafico("qq_residuos")
def _qq_residuos(c: _CtxM, t: dict) -> dict | None:
    r = np.asarray([v for v in t["puntos"]["residuo_std"] if v is not None], float)
    r = np.sort(r[np.isfinite(r)])
    if len(r) < 3:
        return None
    n = len(r)
    teo = stats.norm.ppf((np.arange(1, n + 1) - 0.375) / (n + 0.25))  # como qqnorm de R
    lo, hi = float(min(teo[0], r[0])), float(max(teo[-1], r[-1]))
    return {"xAxis": c.axis("value", "cuantil teórico N(0, 1)"), "yAxis": c.yaxis("value", "residuo estandarizado"),
            "series": [c.dispersion(teo.tolist(), r.tolist(), "residuos"),
                       c.linea([lo, hi], [lo, hi], "normal", ancho=1.5)], "_leyenda": ["residuos", "normal"]}


@_grafico("escala_localizacion")
def _escala_localizacion(c: _CtxM, t: dict) -> dict:
    p = t["puntos"]
    y = [None if v is None else float(np.sqrt(abs(v))) for v in p["residuo_std"]]
    xs, ys = _suavizado(p["ajustado"], [np.nan if v is None else v for v in y])
    series = [c.dispersion(p["ajustado"], y, "residuos")] + ([c.linea(xs, ys, "tendencia", ancho=2)] if xs else [])
    return {"xAxis": c.axis("value", "ajustado"), "yAxis": c.yaxis("value", "√|residuo estandarizado|"),
            "series": series, "_leyenda": [x["name"] for x in series]}


@_grafico("residuos_leverage")
def _residuos_leverage(c: _CtxM, t: dict) -> dict | None:
    p = t["puntos"]
    h, r, cook = p["leverage"], p["residuo_std"], p["cook"]
    if not h or all(v is None for v in h):
        return None
    k = t.get("n_coeficientes") or 2
    hmax = max(v for v in h if v is not None) * 1.05
    hs = np.linspace(max(1e-3, min(v for v in h if v is not None)), min(hmax, 0.999), 50)
    series = [c.dispersion(h, r, "observaciones")]
    for nivel, tipo in ((0.5, "dashed"), (1.0, "solid")):
        contorno = np.sqrt(nivel * k * (1 - hs) / hs)
        series.append(c.linea(hs.tolist(), contorno.tolist(), f"Cook = {F.num(nivel)}", c.rojo, 1.2, tipo, False))
        series.append(c.linea(hs.tolist(), (-contorno).tolist(), f"Cook = {F.num(nivel)}", c.rojo, 1.2, tipo, False))
    graves = [[a, b] for a, b, ck in zip(h, r, cook) if ck is not None and ck > 4 / max(1, t["puntos"] and len(h))]
    if graves:
        series.append({"type": "scatter", "name": "influyentes (Cook > 4/n)", "symbolSize": 8, "destacado": True,
                       "itemStyle": {"color": c.rojo}, "data": graves})
    rr = [abs(v) for v in r if v is not None]
    lim = max(3.0, max(rr) * 1.1) if rr else 3.0
    return {"xAxis": c.axis("value", "leverage"), "yAxis": c.yaxis("value", "residuo estandarizado",
                                                                                   min=-lim, max=lim),
            "series": series, "_leyenda": [s["name"] for s in series if s["name"] in ("observaciones", "influyentes (Cook > 4/n)")]}


@_grafico("efecto", "probabilidad_predictor")
def _efecto(c: _CtxM, t: dict) -> dict | None:
    efs = t.get("efectos") or []
    e = next((x for x in efs if x["col"] == c.arg), None) if c.arg else (efs[0] if efs else None)
    if not e:
        return None
    ylab = ("P(" + c.resp + ")") if c.binaria else c.resp
    if e["tipo"] == "categorica":
        cats = [str(x) for x in e["x"]]
        return {"xAxis": c.axis("category", e["col"], data=cats, splitLine={"show": False}),
                "yAxis": c.yaxis("value", ylab),
                "series": [c.intervalos(cats, e["ic_inf"], e["ic_sup"], color=c.naranja),
                           {"type": "scatter", "name": "media predicha", "symbolSize": 10, "destacado": True,
                            "itemStyle": {"color": c.naranja}, "data": [[k, m] for k, m in zip(cats, e["media"])]}]}
    series = c.banda(e["x"], e["ic_inf"], e["ic_sup"], "IC de la media", c.naranja)
    series[-1]["itemStyle"]["opacity"] = 0.22
    series.append(c.linea(e["x"], e["media"], "media predicha"))
    yax = c.yaxis("value", ylab)
    if c.binaria:
        yax.update(min=0, max=1, scale=False)
    return {"xAxis": c.axis("value", e["col"]), "yAxis": yax, "series": series, "_anim": "line",
            "tooltip": {"trigger": "axis", "confine": True}}


# ──────────────────────────────────────────────────────────────── logística
@_grafico("roc")
def _roc(c: _CtxM, t: dict) -> dict | None:
    r = t.get("roc")
    if not r:
        return None
    s = {"type": "line", "name": "ROC", "symbol": "none", "step": False, "destacado": True,
         "lineStyle": {"width": 2.5, "color": c.naranja}, "itemStyle": {"color": c.naranja},
         "areaStyle": {"color": c.naranja, "opacity": 0.08}, "data": [[a, b] for a, b in zip(r["fpr"], r["tpr"])]}
    y = r["youden"]
    return {"xAxis": c.axis("value", "1 − especificidad", min=0, max=1, scale=False),
            "yAxis": c.yaxis("value", "sensibilidad", min=0, max=1, scale=False),
            "series": [c.linea([0, 1], [0, 1], "azar", c.theme["muted"], 1.2, "dashed", False), s,
                       {"type": "scatter", "name": f"umbral de Youden {F.num(y['umbral'], 2)}", "symbolSize": 10,
                        "destacado": True, "itemStyle": {"color": c.verde}, "data": [[y["fpr"], y["tpr"]]]}],
            "_leyenda": ["ROC", f"umbral de Youden {F.num(y['umbral'], 2)}"], "_anim": "line"}


@_grafico("calibracion")
def _calibracion(c: _CtxM, t: dict) -> dict | None:
    k = t.get("calibracion")
    if not k:
        return None
    x = [g["predicho"] for g in k]
    return {"xAxis": c.axis("value", "probabilidad predicha", min=0, max=1, scale=False),
            "yAxis": c.yaxis("value", "proporción observada", min=0, max=1, scale=False),
            "series": [c.linea([0, 1], [0, 1], "calibración perfecta", c.theme["muted"], 1.2, "dashed", False),
                       {"type": "custom", "name": "IC 95 %", "renderItem": "intervalo", "destacado": True, "z": 3,
                        "itemStyle": {"color": c.theme["text"]}, "encode": {"x": 0, "y": [1, 2]},
                        "data": [[g["predicho"], g["ic"][0], g["ic"][1]] for g in k], "tooltip": {"show": False}},
                       {"type": "scatter", "name": "deciles", "symbolSize": 9, "destacado": True,
                        "itemStyle": {"color": c.naranja}, "data": [[a, g["observado"]] for a, g in zip(x, k)]}],
            "_leyenda": ["deciles", "calibración perfecta"]}


@_grafico("matriz_confusion")
def _matriz_confusion(c: _CtxM, t: dict) -> dict | None:
    m = t.get("confusion")
    if not m:
        return None
    dt = c.d.get("datos") or {}
    si, no = dt.get("exito", "1"), dt.get("no_exito", "0")
    sens = m["vp"] / (m["vp"] + m["fn"]) if m["vp"] + m["fn"] else None
    esp = m["vn"] / (m["vn"] + m["fp"]) if m["vn"] + m["fp"] else None
    nota = (f"Umbral {F.num(m['umbral'])} sobre predicciones " +
            ("fuera de muestra" if (t.get("roc") or {}).get("fuera_de_muestra") else "en la muestra") +
            f". Sensibilidad {F.num(sens, 3)}, especificidad {F.num(esp, 3)}.")
    return _tabla(["", f"predicho {si}", f"predicho {no}"],
                  [[f"real {si}", F.num(m["vp"]), F.num(m["fn"])], [f"real {no}", F.num(m["fp"]), F.num(m["vn"])]],
                  nota=nota)


@_grafico("residuos_agrupados")
def _residuos_agrupados(c: _CtxM, t: dict) -> dict | None:
    b = t.get("residuos_agrupados")
    if not b:
        return None
    x = [g["ajustado"] for g in b]
    series = c.banda(x, [-g["lim"] for g in b], [g["lim"] for g in b], "± 2 errores típicos", c.azul)
    pts = c.dispersion(x, [g["residuo"] for g in b], "residuo medio por tramo", c.naranja, 8, 0.95)
    pts["markLine"] = c.cero()
    series.append(pts)
    return {"xAxis": c.axis("value", "probabilidad ajustada"), "yAxis": c.yaxis("value", "residuo medio"),
            "series": series, "_leyenda": [s["name"] for s in series]}


# ─────────────────────────────────────────────────────────── recuentos y Gamma
@_grafico("observado_predicho")
def _observado_predicho(c: _CtxM, t: dict) -> dict:
    p = t["puntos"]
    lo, hi = min(min(p["ajustado"]), min(p["observado"])), max(max(p["ajustado"]), max(p["observado"]))
    return {"xAxis": c.axis("value", "ajustado"), "yAxis": c.yaxis("value", f"{c.resp} observado"),
            "series": [c.dispersion(p["ajustado"], p["observado"], "observaciones"),
                       c.linea([lo, hi], [lo, hi], "y = x", c.theme["muted"], 1.5, "dashed")],
            "_leyenda": ["observaciones", "y = x"]}


@_grafico("residuos_devianza")
def _residuos_devianza(c: _CtxM, t: dict) -> dict:
    p = t["puntos"]
    xs, ys = _suavizado(p["eta"], p["residuo_devianza"])
    s = c.dispersion(p["eta"], p["residuo_devianza"], "residuos")
    s["markLine"] = c.lineas([c.marca("yAxis", v, "", c.theme["muted"], "dashed") for v in (-2, 0, 2)])
    series = [s] + ([c.linea(xs, ys, "tendencia", ancho=2)] if xs else [])
    return {"xAxis": c.axis("value", "predictor lineal (escala log)"), "yAxis": c.yaxis("value", "residuo de devianza"),
            "series": series, "_leyenda": [x["name"] for x in series]}


@_grafico("rootograma")
def _rootograma(c: _CtxM, t: dict) -> dict | None:
    r = t.get("rootograma")
    if not r:
        return None
    se = np.sqrt(np.asarray(r["esperado"], float))
    so = np.sqrt(np.asarray(r["observado"], float))
    barras = {"type": "custom", "name": "observado (cuelga)", "renderItem": "flotante", "z": 2,
              "itemStyle": {"color": c.azul, "opacity": 0.75}, "encode": {"x": [0, 1], "y": [2, 3]},
              "data": [[k - 0.45, k + 0.45, float(a - b), float(a)] for k, a, b in zip(r["k"], se, so)]}
    curva = c.linea(r["k"], se.tolist(), "esperado por el modelo")
    curva["symbol"], curva["symbolSize"] = "circle", 5
    curva["markLine"] = c.cero()
    return {"xAxis": c.axis("value", c.resp, min=-0.6, max=r["tope"] + 0.6), "yAxis": c.yaxis("value", "√frecuencia"),
            "series": [barras, curva], "_leyenda": ["observado (cuelga)", "esperado por el modelo"], "_anim": "bar"}


# ──────────────────────────────────────────────────────────────── comparación
def _tabla_comparacion(c: dict, tema: str) -> dict | None:
    from .validacion import MAYOR_MEJOR, NOMBRES as NM

    tabla = c.get("tabla") or []
    if not tabla:
        return None
    claves = [k for k in NM if any(f.get(k) is not None for f in tabla)]
    if c.get("aic_comparable"):
        claves += ["aic", "bic"]
    cols = ["modelo"] + [NM.get(k, k.upper()) for k in claves]
    filas, destacar = [], []
    for i, f in enumerate(tabla):
        filas.append([f"{f['nombre']} ({f['id']})"] + [F.num(f.get(k), 4 if k in ("aic", "bic") else 3) for k in claves])
        if f["id"] == c.get("mejor"):
            destacar.append(i)
    metrica = NM.get(c.get("metrica", ""), c.get("metrica", ""))
    serie = c.get("metrica") == "mase"
    nota = (("Mismos orígenes de rolling origin y mismo horizonte" if serie else "Mismas filas y mismos folds")
            + f"; métricas sobre datos no vistos. Decide la {metrica} "
            f"({'mayor' if c.get('metrica') in MAYOR_MEJOR else 'menor'} es mejor).")
    if not c.get("aic_comparable"):
        nota += " Los AIC no son comparables entre estas familias."
    cuerpo = _tabla(cols, filas, destacar=destacar, nota=nota)
    return {"theme": _CtxM(c, "tabla_comparacion", tema).theme, "grafico": "tabla_comparacion", "resultado": c.get("id"), "titulo": NOMBRES["tabla_comparacion"],
            "tarjeta": tarjeta_comparacion(c), "tabla": cuerpo["tabla"], "anim": {"enabled": False, "type": "tabla"}}


def _superpuestas(c: dict, tema: str) -> dict | None:
    cands = c.get("candidatos") or []
    variar = {(k.get("prediccion") or {}).get("variar") for k in cands}
    modos = {(k.get("prediccion") or {}).get("modo") for k in cands}
    if len(variar) != 1 or None in variar or modos != {"rango"}:
        return None
    v = variar.pop()
    ctx = _CtxM(cands[0], "predicciones_superpuestas", tema)
    series = []
    for i, k in enumerate(cands):
        pts = k["prediccion"]["puntos"]
        color = ctx.pal[i % len(ctx.pal)]
        series.append(ctx.linea([p["x"][v] for p in pts], [p["media"] for p in pts], f"{k['nombre_modelo']} ({k['id']})",
                                color, 3 if k["id"] == c.get("mejor") else 2, "solid" if k["id"] == c.get("mejor") else "dashed"))
    cuerpo = {"xAxis": ctx.axis("value", v), "yAxis": ctx.yaxis("value", ctx.resp), "series": series, "_anim": "line",
              "tooltip": {"trigger": "axis", "confine": True}, "_leyenda": [s["name"] for s in series]}
    return {"theme": ctx.theme, "grafico": "predicciones_superpuestas", "resultado": c.get("id"),
            "titulo": f"{NOMBRES['predicciones_superpuestas']} · {ctx.resp} según {v}", "tarjeta": tarjeta_comparacion(c),
            "option": ctx.option(cuerpo), "anim": ctx.anim("line")}


# ──────────────────────────────────────────────────────────────────── series (fase S2)
NOMBRES.update({
    "prediccion_serie": "Predicción", "acf_pacf_diferenciada": "ACF y PACF de la serie diferenciada",
    "residuos_tiempo": "Residuos en el tiempo", "acf_residuos": "ACF de los residuos",
    "histograma_residuos": "Histograma de residuos", "error_horizonte": "Error por horizonte",
    "componentes": "Componentes del ETS", "candidatos_aic": "Órdenes cercanos por AICc",
    "checkresiduals": "Residuos (checkresiduals)", "checkresiduals_regresion": "Residuos de la regresión sin ARIMA",
    "train_test": "Validación train/test",
})


def _pares(x: list, y: list) -> list:
    return [[a, b] for a, b in zip(x, y) if b is not None]


@_grafico("prediccion_serie")
def _prediccion_serie(c: _CtxM, t: dict) -> dict | None:
    s, pts = t.get("serie"), (c.d.get("prediccion") or {}).get("puntos") or []
    if not s or not pts:
        return None
    f, y = s["fecha"], s["y"]
    ff = [p["fecha"] for p in pts]
    niveles = sorted((c.d.get("prediccion") or {}).get("niveles") or [80, 95], reverse=True)
    # el último dato real une la línea observada con la predicción
    xb = [f[-1]] + ff
    series = []
    for nv, op in zip(niveles, (0.14, 0.26)):
        lo = [y[-1]] + [p[f"ip{nv}"][0] for p in pts]
        hi = [y[-1]] + [p[f"ip{nv}"][1] for p in pts]
        b = c.banda(xb, lo, hi, f"IP {nv} %", c.naranja)
        b[-1]["itemStyle"]["opacity"] = op
        series += b
    series.append({"type": "line", "name": c.resp or "serie", "symbol": "none", "z": 3,
                   "lineStyle": {"width": 1.6, "color": c.azul}, "itemStyle": {"color": c.azul}, "data": _pares(f, y)})
    if s.get("ajustado"):
        series.append({"type": "line", "name": "ajustado", "symbol": "none", "z": 2,
                       "lineStyle": {"width": 1, "color": c.theme["muted"], "type": "dashed"},
                       "itemStyle": {"color": c.theme["muted"]}, "data": _pares(f, s["ajustado"])})
    pred = c.linea(xb, [y[-1]] + [p["media"] for p in pts], "predicción")
    pred["markArea"] = {"silent": True, "itemStyle": {"color": c.theme["text"], "opacity": 0.05},
                        "label": {"show": True, "formatter": "predicción", "color": c.theme["muted"], "fontSize": 11,
                                  "position": "insideTop"}, "data": [[{"xAxis": f[-1]}, {"xAxis": ff[-1]}]]}
    series.append(pred)
    return {"xAxis": c.axis("time", ""), "yAxis": c.yaxis("value", c.resp), "series": series, "_anim": "line",
            "tooltip": {"trigger": "axis", "confine": True},
            "dataZoom": [{"type": "inside", "startValue": f[max(0, len(f) - 6 * len(pts))]}] if len(f) > 8 * len(pts) else [],
            "_leyenda": [x["name"] for x in series]}


def _correlo(c: _CtxM, vals: list, banda: float, nombre: str, grid: int | None = None) -> dict:
    datos = [{"value": v, "itemStyle": {"color": c.naranja if v is not None and abs(v) > banda else c.azul}} for v in vals]
    s = {"type": "bar", "name": nombre, "data": datos, "barMaxWidth": 10,
         "markArea": {"silent": True, "itemStyle": {"color": c.theme["text"], "opacity": 0.07},
                      "data": [[{"yAxis": -banda}, {"yAxis": banda}]]}}
    if grid is not None:
        s.update(xAxisIndex=grid, yAxisIndex=grid)
    return s


@_grafico("acf_residuos")
def _acf_residuos(c: _CtxM, t: dict) -> dict | None:
    a = t.get("acf_residuos")
    if not a:
        return None
    return {"xAxis": c.axis("category", "retardo", data=[str(k) for k in a["retardos"]], splitLine={"show": False}),
            "yAxis": c.yaxis("value", "ACF", min=-1, max=1, scale=False),
            "series": [_correlo(c, a["acf"], a["banda"], "ACF")], "_anim": "bar",
            "tooltip": {"trigger": "axis", "confine": True, "axisPointer": {"type": "shadow"}}}


@_grafico("acf_pacf_diferenciada")
def _acf_pacf(c: _CtxM, t: dict) -> dict | None:
    a = t.get("acf_diferenciada")
    if not a:
        return None
    cats = [str(k) for k in a["retardos"]]
    grids = [{"left": 56, "right": 32, "top": 84, "height": "32%", "containLabel": False},
             {"left": 56, "right": 32, "top": "62%", "height": "28%", "containLabel": False}]
    xs = [{**c.axis("category", "", data=cats, splitLine={"show": False}), "gridIndex": i,
           "axisLabel": {"show": i == 1, "color": c.theme["muted"], "hideOverlap": True}} for i in range(2)]
    ys = [{**c.yaxis("value", n, min=-1, max=1, scale=False), "gridIndex": i, "splitNumber": 2}
          for i, n in enumerate(("ACF", "PACF"))]
    for y in ys:   # el −1 de arriba y el 1 de abajo se pisaban
        y["axisLabel"] = {**(y.get("axisLabel") or {}), "showMinLabel": y is not ys[0], "showMaxLabel": y is ys[0]}
    return {"grid": grids, "xAxis": xs, "yAxis": ys, "_anim": "bar",
            "series": [_correlo(c, a["acf"], a["banda"], "ACF", 0), _correlo(c, a["pacf"], a["banda"], "PACF", 1)],
            "tooltip": {"trigger": "axis", "confine": True, "axisPointer": {"type": "shadow"}}}


@_grafico("residuos_tiempo")
def _residuos_tiempo(c: _CtxM, t: dict) -> dict | None:
    r = t.get("residuos")
    if not r:
        return None
    s = {"type": "line", "name": "residuo", "symbol": "none", "lineStyle": {"width": 1.2, "color": c.azul},
         "itemStyle": {"color": c.azul}, "data": _pares(r["fecha"], r["residuo"]), "markLine": c.cero()}
    return {"xAxis": c.axis("time", ""), "yAxis": c.yaxis("value", "residuo"), "series": [s], "_anim": "line",
            "tooltip": {"trigger": "axis", "confine": True}}


@_grafico("histograma_residuos")
def _histograma_residuos(c: _CtxM, t: dict) -> dict | None:
    r = np.asarray([v for v in (t.get("residuos") or {}).get("residuo", []) if v is not None], float)
    r = r[np.isfinite(r)]
    if len(r) < 8:
        return None
    k = int(np.clip(np.ceil(np.log2(len(r)) + 1), 6, 40))
    cuentas, bordes = np.histogram(r, bins=k)
    mu, sd = float(r.mean()), float(r.std(ddof=1))
    xs = np.linspace(bordes[0], bordes[-1], 80)
    dens = stats.norm.pdf(xs, mu, sd) * len(r) * (bordes[1] - bordes[0]) if sd > 0 else np.zeros_like(xs)
    return {"xAxis": c.axis("value", "residuo"), "yAxis": c.yaxis("value", "frecuencia", scale=False),
            "series": [c.bins(bordes.tolist(), cuentas.tolist(), "residuos"),
                       c.linea(xs.tolist(), dens.tolist(), "normal", ancho=2)],
            "_anim": "bar", "_leyenda": ["residuos", "normal"]}


@_grafico("error_horizonte")
def _error_horizonte(c: _CtxM, t: dict) -> dict | None:
    e = t.get("error_horizonte")
    if not e:
        return None
    cats = [str(h) for h in e["h"]]
    datos = [{"value": v, "itemStyle": {"color": c.naranja if v is not None and v > 1 else c.azul}} for v in e["mase"]]
    s = {"type": "bar", "name": "MASE", "data": datos, "barMaxWidth": 36}
    s["markLine"] = c.lineas([c.marca("yAxis", 1.0, "naive", c.theme["muted"], "dashed")])
    return {"xAxis": c.axis("category", "pasos por delante", data=cats, splitLine={"show": False}),
            "yAxis": c.yaxis("value", "MASE fuera de muestra", scale=False,   # la referencia 1 siempre a la vista
                             max=round(max([1.1] + [1.08 * v for v in e["mase"] if v is not None]), 2)),
            "series": [s], "_anim": "bar",
            "tooltip": {"trigger": "axis", "confine": True, "axisPointer": {"type": "shadow"}}}


@_grafico("componentes")
def _componentes(c: _CtxM, t: dict) -> dict | None:
    comp = t.get("componentes")
    if not comp:
        return None
    partes = [(k, n, col) for k, n, col in (("nivel", "nivel", c.azul), ("pendiente", "pendiente", c.naranja),
                                           ("estacion", "estación", c.verde)) if k in comp]
    f = comp["fecha"]
    alto = 100 / len(partes)
    grids, xs, ys, series = [], [], [], []
    for i, (k, nombre, color) in enumerate(partes):
        grids.append({"left": 56, "right": 24, "top": f"{12 + i * alto * 0.85:.1f}%", "height": f"{alto * 0.62:.1f}%",
                      "containLabel": False})
        xs.append({**c.axis("time", ""), "gridIndex": i,
                   "axisLabel": {"show": i == len(partes) - 1, "color": c.theme["muted"], "hideOverlap": True}})
        ys.append({**c.yaxis("value", nombre), "gridIndex": i, "splitNumber": 2})
        series.append({"type": "line", "name": nombre, "xAxisIndex": i, "yAxisIndex": i, "symbol": "none",
                       "lineStyle": {"width": 1.5, "color": color}, "itemStyle": {"color": color},
                       "data": _pares(f, comp[k])})
    return {"grid": grids, "xAxis": xs, "yAxis": ys, "series": series, "_anim": "line",
            "tooltip": {"trigger": "axis", "confine": True}, "axisPointer": {"link": [{"xAxisIndex": "all"}]}}


@_grafico("candidatos_aic")
def _candidatos_aic(c: _CtxM, t: dict) -> dict | None:
    cand = [k for k in t.get("candidatos_aic") or [] if k.get("aicc") is not None]
    if len(cand) < 2:
        return None
    mejor = min(k["aicc"] for k in cand)
    cand = cand[:10][::-1]
    cats = [k["descripcion"].replace(" con media no nula", "").replace(" con deriva", " + deriva") for k in cand]
    datos = [{"value": k["aicc"] - mejor, "itemStyle": {"color": c.naranja if k["elegido"] else c.azul}} for k in cand]
    for k, x in zip(cand, datos):
        x["label"] = {"show": True, "position": "right", "color": c.theme["muted"], "fontSize": 11,
                      "formatter": "elegido" if k["elegido"] else f"+{k['aicc'] - mejor:.1f}".replace(".", ",")}
    s = {"type": "bar", "name": "ΔAICc", "data": datos, "barMaxWidth": 22, "barMinHeight": 3}
    s["markLine"] = c.lineas([c.marca("xAxis", 2.0, "ΔAICc = 2", c.theme["muted"], "dashed")])
    return {"xAxis": c.axis("value", "ΔAICc frente al mejor (menos es mejor)", scale=False),
            "yAxis": c.axis("category", "", data=cats, splitLine={"show": False}),
            "series": [s], "_anim": "bar", "grid": {"left": 56, "right": 32, "top": 80, "bottom": 48, "containLabel": True},
            "tooltip": {"trigger": "axis", "confine": True, "axisPointer": {"type": "shadow"}}}


def _superpuestas_serie(c: dict, tema: str) -> dict | None:
    cands = c.get("candidatos") or []
    if not cands or any((k.get("prediccion") or {}).get("modo") != "horizonte" for k in cands):
        return None
    ctx = _CtxM(cands[0], "predicciones_superpuestas", tema)
    s = (cands[0].get("tablas") or {}).get("serie") or {}
    h = len(cands[0]["prediccion"]["puntos"])
    f, y = s.get("fecha", [])[-4 * h:], s.get("y", [])[-4 * h:]
    series = [{"type": "line", "name": ctx.resp or "serie", "symbol": "none", "lineStyle": {"width": 1.6, "color": ctx.azul},
               "itemStyle": {"color": ctx.azul}, "data": _pares(f, y)}]
    for i, k in enumerate(cands):
        pts = k["prediccion"]["puntos"]
        color = ctx.pal[(i + 1) % len(ctx.pal)]
        mejor = k["id"] == c.get("mejor")
        series.append(ctx.linea(([f[-1]] if f else []) + [p["fecha"] for p in pts], ([y[-1]] if y else []) + [p["media"] for p in pts],
                                f"{k.get('formula') or k['nombre_modelo']} ({k['id']})", color, 3 if mejor else 2,
                                "solid" if mejor else "dashed"))
    cuerpo = {"xAxis": ctx.axis("time", ""), "yAxis": ctx.yaxis("value", ctx.resp), "series": series, "_anim": "line",
              "tooltip": {"trigger": "axis", "confine": True}, "_leyenda": [x["name"] for x in series]}
    return {"theme": ctx.theme, "grafico": "predicciones_superpuestas", "resultado": c.get("id"),
            "titulo": f"{NOMBRES['predicciones_superpuestas']} · {ctx.resp}", "tarjeta": tarjeta_comparacion(c),
            "option": ctx.option(cuerpo), "anim": ctx.anim("line")}


# ──────────────────────────────────────────────────── checkresiduals y train/test
def _checkres(c: _CtxM, k: dict | None) -> dict | None:
    """Los tres paneles de checkresiduals() de R: residuos en el tiempo arriba; ACF y histograma con la normal abajo."""
    if not k or not k.get("residuo"):
        return None
    r = np.asarray([v for v in k["residuo"] if v is not None], float)
    r = r[np.isfinite(r)]
    if len(r) < 8:
        return None
    grids = [{"left": 56, "right": 24, "top": 64, "height": "27%", "containLabel": False},
             {"left": 56, "right": "54%", "top": "60%", "bottom": 40, "containLabel": False},
             {"left": "54%", "right": 24, "top": "60%", "bottom": 40, "containLabel": False}]
    a = k.get("acf") or {}
    cats = [str(x) for x in a.get("retardos", [])]
    xs = [{**c.axis("time", ""), "gridIndex": 0},
          {**c.axis("category", "retardo", data=cats, splitLine={"show": False}), "gridIndex": 1,
           "axisLabel": {"color": c.theme["muted"], "hideOverlap": True}},
          {**c.axis("value", "residuo"), "gridIndex": 2}]
    ys = [{**c.yaxis("value", ""), "gridIndex": 0, "splitNumber": 3},      # como en R: sin nombres arriba
          {**c.yaxis("value", "", scale=False), "gridIndex": 1, "splitNumber": 2},
          {**c.yaxis("value", "", scale=False), "gridIndex": 2, "splitNumber": 2}]
    xs[1]["name"], xs[2]["name"] = "ACF por retardo", "histograma de residuos"
    linea = {"type": "line", "name": "residuo", "symbol": "none", "lineStyle": {"width": 1, "color": c.azul},
             "itemStyle": {"color": c.azul}, "data": _pares(k["fecha"], k["residuo"]), "markLine": c.cero(),
             "xAxisIndex": 0, "yAxisIndex": 0}
    series = [linea]
    if a.get("acf"):
        series.append(_correlo(c, a["acf"], a["banda"], "ACF", 1))
    nb = int(np.clip(np.ceil(np.log2(len(r)) + 1), 6, 40))
    cuentas, bordes = np.histogram(r, bins=nb)
    mu, sd = float(r.mean()), float(r.std(ddof=1))
    xs_ = np.linspace(bordes[0], bordes[-1], 80)
    dens = stats.norm.pdf(xs_, mu, sd) * len(r) * (bordes[1] - bordes[0]) if sd > 0 else np.zeros_like(xs_)
    hb = c.bins(bordes.tolist(), cuentas.tolist(), "residuos")
    hb.update(xAxisIndex=2, yAxisIndex=2)
    hn = c.linea(xs_.tolist(), dens.tolist(), "normal", ancho=2)
    hn.update(xAxisIndex=2, yAxisIndex=2)
    series += [hb, hn]
    return {"grid": grids, "xAxis": xs, "yAxis": ys, "series": series, "_anim": "line",
            "tooltip": {"trigger": "axis", "confine": True}}


@_grafico("checkresiduals")
def _checkresiduals(c: _CtxM, t: dict) -> dict | None:
    return _checkres(c, t.get("checkresiduals"))


@_grafico("checkresiduals_regresion")
def _checkresiduals_regresion(c: _CtxM, t: dict) -> dict | None:
    return _checkres(c, t.get("checkresiduals_regresion"))


@_grafico("train_test")
def _train_test(c: _CtxM, t: dict) -> dict | None:
    """La última partición de la validación: se entrena hasta el origen y se predicen los h periodos siguientes,
    que el modelo no vio; se ven junto a lo que pasó de verdad."""
    s, v = t.get("serie"), c.d.get("validacion") or {}
    po = [p for p in v.get("por_origen") or [] if p.get("prediccion")]
    if not s or not po:
        return None
    ult = po[-1]
    o, pr = ult["origen"], ult["prediccion"]
    f, y = s["fecha"], s["y"]
    h = len(pr)
    if o + h > len(y):
        return None
    ini = max(0, o - 6 * h)
    series = [{"type": "line", "name": "entrenamiento", "symbol": "none", "lineStyle": {"width": 1.4, "color": c.azul},
               "itemStyle": {"color": c.azul}, "data": _pares(f[ini:o], y[ini:o])},
              {"type": "line", "name": "test (real)", "symbol": "none", "z": 3,
               "lineStyle": {"width": 2, "color": c.theme["text"]}, "itemStyle": {"color": c.theme["text"]},
               "data": _pares(f[o - 1:o + h], y[o - 1:o + h])}]
    pl = c.linea(f[o - 1:o + h], [y[o - 1]] + list(pr), "predicción del modelo")
    pl["markArea"] = {"silent": True, "itemStyle": {"color": c.theme["text"], "opacity": 0.05},
                      "label": {"show": True, "formatter": "test", "color": c.theme["muted"], "fontSize": 11,
                                "position": "insideTop"}, "data": [[{"xAxis": f[o - 1]}, {"xAxis": f[o + h - 1]}]]}
    series.append(pl)
    return {"xAxis": c.axis("time", ""), "yAxis": c.yaxis("value", c.resp), "series": series, "_anim": "line",
            "tooltip": {"trigger": "axis", "confine": True}, "_leyenda": [x["name"] for x in series]}
