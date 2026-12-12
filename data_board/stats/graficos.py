"""Gráficos de los análisis: `ResultadoTest` (o su dict guardado) → payload de ECharts.

    from data_board.stats.graficos import construir, construir_todos
    payload = construir(resultado, "qq")          # None si ese gráfico no tiene datos en este resultado

El payload tiene la misma forma que el del builder de siempre ({"option", "theme", "anim"}), así que el
tablero y la página de un gráfico lo pintan igual, más:
    "tarjeta": la tarjeta de cifras (ver tarjeta.py), común a todos los gráficos del resultado;
    "tabla":   en lugar de "option", para los gráficos que son tablas (atípicos, AIC, contingencia).

Todo es JSON puro. Lo que en ECharts necesita una función (el dibujo de un intervalo o de un bin) va como un
nombre en `renderItem` ("intervalo", "intervalo_h", "bin") y chart.js pone la función.

Las series marcadas con `"destacado": True` (media, recta, IC...) y las markLine/markArea no se pueden tapar
con la tarjeta: chart.js las respeta al elegir esquina.

Se construye desde el dict (no desde el objeto) para que el histórico pueda reconstruir los gráficos de un
resultado guardado sin volver a calcular el test.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from ..builder import PALETTE, THEME
from . import formato as F
from .catalogo import GRAFICOS, TESTS
from .tarjeta import tarjeta_resultado

ANCHO_MINIMO = 320  # px por gráfico en una fila del histórico (regla de descarte)
MAXIMO_POR_FILA = 4

_CONSTRUCTORES: dict[str, Callable[..., dict | None]] = {}


def _grafico(*ids: str):
    def reg(fn):
        for i in ids:
            _CONSTRUCTORES[i] = fn
        return fn
    return reg


# ─────────────────────────────────────────────────────────────────────────────── API
def construir(resultado: Any, grafico: str, tema: str = "dark") -> dict | None:
    """Payload de un gráfico del catálogo del test, o None si el resultado no trae sus datos (p. ej. el post hoc
    de un ANOVA no significativo). `grafico` admite el id corto («qq») o el del resultado («a3.qq»)."""
    d = resultado.to_dict() if hasattr(resultado, "to_dict") else resultado
    if not d or d.get("estado") != "ok":
        return None
    g = grafico.split(".", 1)[1] if "." in grafico else grafico
    fn = _CONSTRUCTORES.get(g)
    if fn is None:
        return None
    ctx = _Ctx(d, g, tema)
    try:
        cuerpo = fn(ctx, d.get("tablas") or {})
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    if cuerpo is None:
        return None
    payload = {"theme": ctx.theme, "grafico": g, "resultado": d.get("id"), "titulo": ctx.titulo(),
               "tarjeta": tarjeta_resultado(d, g)}
    if "tabla" in cuerpo:
        payload["tabla"] = cuerpo["tabla"]
        payload["anim"] = {"enabled": False, "type": "tabla"}
        return payload
    payload["option"] = ctx.option(cuerpo)
    payload["anim"] = ctx.anim(cuerpo.pop("_anim", "stats"))
    return payload


def disponibles(resultado: Any) -> list[str]:
    """Gráficos del catálogo del test que este resultado puede dibujar, en orden de importancia."""
    d = resultado.to_dict() if hasattr(resultado, "to_dict") else resultado
    test = TESTS.get(d.get("test", ""))
    if not test or d.get("estado") != "ok":
        return []
    return [g for g in test.graficos if construir(d, g) is not None]


def construir_todos(resultado: Any, tema: str = "dark") -> list[dict]:
    d = resultado.to_dict() if hasattr(resultado, "to_dict") else resultado
    test = TESTS.get(d.get("test", ""))
    out = []
    for g in (test.graficos if test else ()):
        p = construir(d, g, tema)
        if p is not None:
            out.append(p)
    return out


def descartar(graficos: list[str], ancho_px: float) -> tuple[list[str], list[str]]:
    """Regla de descarte: caben floor(ancho / 320) gráficos (como mucho 4); se quitan desde el final de la lista
    y el principal queda siempre. Devuelve (los que se muestran, los descartados)."""
    cabe = max(1, min(MAXIMO_POR_FILA, int(ancho_px // ANCHO_MINIMO)))
    return list(graficos[:cabe]), list(graficos[cabe:])


# ─────────────────────────────────────────────────────────────────────────── utilidades
class _Ctx:
    def __init__(self, d: dict, g: str, tema: str):
        self.d, self.g = d, g
        self.theme = THEME.get(tema, THEME["dark"])
        self.pal = PALETTE.get(tema, PALETTE["dark"])
        self.tema = tema

    # colores con nombre (siempre de la paleta validada)
    @property
    def azul(self): return self.pal[0]
    @property
    def naranja(self): return self.pal[1]
    @property
    def verde(self): return self.pal[2]
    @property
    def rojo(self): return self.pal[7]

    def col(self, clave: str = "valor") -> str:
        return str((self.d.get("columnas") or {}).get(clave) or "")

    def titulo(self) -> str:
        base = GRAFICOS.get(self.g, self.g)
        if self.col("x"):
            c = f"{self.col('x')} y {self.col('y')}"
        elif self.col("filas"):
            c = f"{self.col('filas')} × {self.col('columnas')}"
        else:
            c = self.col()
        return f"{base} · {c}" if c else base

    def axis(self, kind: str, name: str = "", **kw) -> dict:
        t = self.theme
        a = {"type": kind, "name": name, "nameLocation": "middle", "nameGap": 30,
             "nameTextStyle": {"color": t["muted"]}, "axisLine": {"lineStyle": {"color": t["axis"]}},
             "axisLabel": {"color": t["muted"], "hideOverlap": True},
             "splitLine": {"lineStyle": {"color": t["grid"]}}}
        if kind == "value":
            a["scale"] = True
        a.update(kw)
        return a

    def yaxis(self, kind: str = "value", name: str = "", **kw) -> dict:
        a = self.axis(kind, name, **kw)
        a.update(nameLocation="end", nameGap=12, nameTextStyle={"color": self.theme["muted"], "align": "left"})
        a.update(kw)
        return a

    def option(self, cuerpo: dict) -> dict:
        t = self.theme
        o = {
            "backgroundColor": t["bg"], "color": self.pal,
            "textStyle": {"color": t["text"], "fontFamily": "-apple-system, 'Segoe UI', Inter, sans-serif"},
            "title": {"text": self.titulo(), "left": 24, "top": 16,
                      "textStyle": {"color": t["text"], "fontSize": 18, "fontWeight": 600}},
            "tooltip": {"trigger": "item", "confine": True},
            "grid": {"left": 56, "right": 32, "top": 80, "bottom": 48, "containLabel": True},
        }
        o.update({k: v for k, v in cuerpo.items() if not k.startswith("_")})
        if cuerpo.get("_leyenda"):
            o["legend"] = {"top": 20, "right": 24, "textStyle": {"color": t["text"]}, "icon": "roundRect",
                           "data": cuerpo["_leyenda"]}
        return o

    def anim(self, tipo: str) -> dict:
        return {"enabled": True, "duration": 650, "easing": "cubicOut", "stagger": 12, "seriesOffset": 0,
                "type": tipo, "stacked": False, "pieEffect": "sweep"}

    # piezas reutilizables ─────────────────────────────────────────
    def marca(self, eje: str, valor: float, texto: str, color: str | None = None, tipo: str = "dashed") -> dict:
        """Línea de referencia. Las verticales llevan el texto en el tooltip (rotado sobre la línea se pisaba con
        las vecinas); las horizontales, encima a la derecha."""
        color = color or self.theme["text"]
        etiqueta = {"show": bool(texto) and eje == "yAxis", "formatter": texto, "color": color,
                    "position": "insideEndTop", "fontSize": 11}
        return {eje: valor, "name": texto, "lineStyle": {"color": color, "type": tipo, "width": 1.5}, "label": etiqueta}

    def lineas(self, marcas: list[dict]) -> dict:
        return {"symbol": "none", "data": marcas, "animation": False,
                "tooltip": {"show": True, "formatter": "{b}"}, "emphasis": {"disabled": True}}

    def banda(self, x: list, lo: list, hi: list, nombre: str = "banda 95 %", color: str | None = None) -> list[dict]:
        """Banda sombreada entre lo y hi (polígono, renderItem «banda» en chart.js)."""
        return [{"type": "custom", "name": nombre, "renderItem": "banda", "silent": True, "z": 1,
                 "itemStyle": {"color": color or self.azul, "opacity": 0.16}, "tooltip": {"show": False},
                 "encode": {"x": 0, "y": [1, 2]},
                 "data": [[a, b, h] for a, b, h in zip(x, lo, hi) if b is not None and h is not None]}]

    def intervalos(self, cats: list, lo: list, hi: list, horizontal: bool = False, color: str | None = None,
                   nombre: str = "IC 95 %") -> dict:
        return {"type": "custom", "name": nombre, "renderItem": "intervalo_h" if horizontal else "intervalo",
                "itemStyle": {"color": color or self.theme["text"]}, "destacado": True, "z": 3,
                "encode": {"x": [1, 2] if horizontal else 0, "y": 0 if horizontal else [1, 2]},
                "data": [[c, a, b] for c, a, b in zip(cats, lo, hi)],
                "tooltip": {"show": False}}

    def bins(self, bordes: list, cuentas: list, nombre: str = "frecuencia", color: str | None = None) -> dict:
        return {"type": "custom", "name": nombre, "renderItem": "bin",
                "itemStyle": {"color": color or self.azul, "opacity": 0.85},
                "encode": {"x": [0, 1], "y": 2},
                "data": [[a, b, c] for a, b, c in zip(bordes[:-1], bordes[1:], cuentas)]}


def _tabla(columnas: list[str], filas: list[list], destacar: list[int] | None = None,
           alinear: list[str] | None = None, nota: str = "") -> dict:
    return {"tabla": {"columnas": columnas, "filas": filas, "destacar": destacar or [],
                      "alinear": alinear or ["left"] + ["right"] * (len(columnas) - 1), "nota": nota}}


def _ols(x: np.ndarray, y: np.ndarray) -> dict:
    """Recta de mínimos cuadrados con banda del 95 % de la media (para la dispersión de Spearman)."""
    from scipy import stats

    n = len(x)
    b, a = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 60)
    yh = a + b * xs
    res = y - (a + b * x)
    s = np.sqrt(np.sum(res**2) / max(n - 2, 1))
    sxx = np.sum((x - x.mean()) ** 2) or 1.0
    se = s * np.sqrt(1 / n + (xs - x.mean()) ** 2 / sxx)
    t = stats.t.ppf(0.975, max(n - 2, 1))
    return {"x": xs.tolist(), "y": yh.tolist(), "lo": (yh - t * se).tolist(), "hi": (yh + t * se).tolist()}


# ─────────────────────────────────────────────────────────────────── una variable
def _histo_base(c: _Ctx, t: dict, extra: list[dict] | None = None, marcas: list[dict] | None = None,
                area: list | None = None) -> dict:
    h = t["histograma"]
    serie = c.bins(h["bordes"], h["cuentas"])
    if marcas:
        serie["markLine"] = c.lineas(marcas)
    if area:
        serie["markArea"] = {"silent": True, "itemStyle": {"color": c.theme["text"], "opacity": 0.08},
                             "data": [area]}
    return {"xAxis": c.axis("value", c.col(), min=h["bordes"][0], max=h["bordes"][-1]),
            "yAxis": c.yaxis("value", "frecuencia", scale=False),
            "series": [serie] + (extra or []), "_anim": "stats",
            "_leyenda": [s["name"] for s in extra] if extra else None}


@_grafico("histograma")
def _histograma(c: _Ctx, t: dict) -> dict:
    d = c.d
    if "histograma" not in t:
        return None
    marcas, area = [], None
    media = (d.get("ic") or {}).get("valor") if (d.get("ic") or {}).get("que") == "media" else None
    if media is None and d.get("extra", {}).get("media") is not None:
        media = d["extra"]["media"]
    if media is not None:
        marcas.append(c.marca("xAxis", media, "media " + F.num(media), c.naranja, "solid"))
    med = t.get("caja", {}).get("mediana")
    if med is not None:
        marcas.append(c.marca("xAxis", med, "mediana " + F.num(med), c.verde))
    ic = d.get("ic") or {}
    if ic.get("que") in ("media", "mediana") and ic.get("ic"):
        area = [{"xAxis": ic["ic"][0]}, {"xAxis": ic["ic"][1]}]
    if "h0" in t:
        marcas.append(c.marca("xAxis", t["h0"], "H0: " + F.num(t["h0"]), c.theme["muted"], "dotted"))
    return _histo_base(c, t, marcas=marcas, area=area)


@_grafico("histograma_normal")
def _histograma_normal(c: _Ctx, t: dict) -> dict:
    cn = t["curva_normal"]
    curva = {"type": "line", "name": "normal ajustada", "symbol": "none", "smooth": True, "destacado": True,
             "lineStyle": {"width": 2.5, "color": c.naranja}, "itemStyle": {"color": c.naranja},
             "data": [[x, y] for x, y in zip(cn["x"], cn["y"])]}
    return _histo_base(c, t, extra=[curva])


@_grafico("histograma_curvas")
def _histograma_curvas(c: _Ctx, t: dict) -> dict:
    nombres = {"normal": "normal", "lognormal": "log-normal", "gamma": "gamma", "weibull": "Weibull",
               "exponencial": "exponencial", "t": "t de Student"}
    colores = [c.naranja, c.verde, c.pal[3]]
    curvas = []
    for i, cv in enumerate(t["curvas"][:3]):
        curvas.append({"type": "line", "name": nombres.get(cv["distribucion"], cv["distribucion"]), "symbol": "none",
                       "smooth": True, "destacado": i == 0,
                       "lineStyle": {"width": 2.5 if i == 0 else 1.5, "color": colores[i],
                                     "type": "solid" if i == 0 else "dashed"},
                       "itemStyle": {"color": colores[i]},
                       "data": [[x, y] for x, y in zip(cv["x"], cv["y"])]})
    return _histo_base(c, t, extra=curvas)


@_grafico("caja")
def _caja(c: _Ctx, t: dict) -> dict:
    k = t["caja"]
    lo, hi = k.get("bigote_lo", k["min"]), k.get("bigote_hi", k["max"])
    nombre = c.col() or "valor"
    series = [{"type": "boxplot", "name": nombre, "data": [[lo, k["q1"], k["mediana"], k["q3"], hi]],
               "itemStyle": {"color": c.azul + "33", "borderColor": c.azul, "borderWidth": 1.5}, "boxWidth": [24, 70]}]
    fuera = k.get("atipicos") or []
    if fuera:
        series.append({"type": "scatter", "name": "atípicos", "symbolSize": 7,
                       "itemStyle": {"color": c.rojo, "opacity": 0.85}, "data": [[nombre, v] for v in fuera]})
    if "h0" in t:
        series[0]["markLine"] = c.lineas([c.marca("yAxis", t["h0"], "H0: " + F.num(t["h0"]), c.theme["muted"],
                                                  "dotted")])
    return {"xAxis": c.axis("category", "", data=[nombre], splitLine={"show": False}),
            "yAxis": c.yaxis("value", nombre), "series": series, "tooltip": {"trigger": "item", "confine": True}}


@_grafico("tabla_atipicos")
def _tabla_atipicos(c: _Ctx, t: dict) -> dict:
    filas = [[F.num(a["valor"]), F.num(a["z_robusta"], 2), "sí" if a["tukey"] else "no", "sí" if a["mad"] else "no"]
             for a in t.get("atipicos", [])[:20]]
    at = (c.d.get("extra") or {}).get("atipicos") or {}
    nota = (f"{at.get('tukey', 0)} atípicos por Tukey (1,5 × IQR) y {at.get('mad', 0)} por z robusta (|z| > 3,5); "
            "se muestran los 20 más extremos.") if at else ""
    if not filas:
        return _tabla(["valor", "z robusta", "Tukey", "MAD"], [], nota="No hay atípicos por ninguna de las dos reglas.")
    return _tabla(["valor", "z robusta", "Tukey", "MAD"], filas, nota=nota, alinear=["right", "right", "center", "center"])


@_grafico("qq")
def _qq(c: _Ctx, t: dict) -> dict:
    q = t["qq"]
    x, y = q["teorico"], q["observado"]
    lo_, hi_ = min(x[0], y[0]), max(x[-1], y[-1])
    series = c.banda(x, q["banda_lo"], q["banda_hi"]) + [
        {"type": "line", "name": "referencia", "symbol": "none", "silent": True, "destacado": True,
         "lineStyle": {"color": c.naranja, "width": 1.5}, "data": [[lo_, lo_], [hi_, hi_]]},
        {"type": "scatter", "name": "datos", "symbolSize": 5, "itemStyle": {"color": c.azul, "opacity": 0.8},
         "data": [[a, b] for a, b in zip(x, y)]},
    ]
    return {"xAxis": c.axis("value", f"cuantiles teóricos ({q.get('distribucion', 'normal')})"),
            "yAxis": c.yaxis("value", "cuantiles observados"), "series": series, "_anim": "scatter"}


@_grafico("residuos_qq")
def _residuos_qq(c: _Ctx, t: dict) -> dict:
    q = t["qq"]
    x = q["teorico"]
    res = [o - e for o, e in zip(q["observado"], x)]
    lo = [b - e for b, e in zip(q["banda_lo"], x)]
    hi = [b - e for b, e in zip(q["banda_hi"], x)]
    puntos = {"type": "scatter", "name": "observado − teórico", "symbolSize": 5,
              "itemStyle": {"color": c.azul, "opacity": 0.8}, "data": [[a, b] for a, b in zip(x, res)],
              "markLine": c.lineas([c.marca("yAxis", 0, "0", c.naranja, "solid")])}
    return {"xAxis": c.axis("value", "cuantil teórico"), "yAxis": c.yaxis("value", "observado − teórico"),
            "series": c.banda(x, lo, hi) + [puntos], "_anim": "scatter"}


def _ecdf_contra(c: _Ctx, e: dict, nombre_teo: str) -> dict:
    series = [
        {"type": "line", "name": "empírica", "step": "end", "symbol": "none",
         "lineStyle": {"width": 2, "color": c.azul}, "itemStyle": {"color": c.azul},
         "data": [[a, b] for a, b in zip(e["x"], e["ecdf"])]},
        {"type": "line", "name": nombre_teo, "symbol": "none", "smooth": True, "destacado": True,
         "lineStyle": {"width": 2, "color": c.naranja, "type": "dashed"}, "itemStyle": {"color": c.naranja},
         "data": [[a, b] for a, b in zip(e["x"], e["teorica"])]},
    ]
    return {"xAxis": c.axis("value", c.col()), "yAxis": c.yaxis("value", "proporción acumulada", min=0, max=1,
                                                                 scale=False),
            "series": series, "tooltip": {"trigger": "axis", "confine": True}, "_anim": "line",
            "_leyenda": ["empírica", nombre_teo]}


@_grafico("ecdf_normal")
def _ecdf_normal(c: _Ctx, t: dict) -> dict:
    return _ecdf_contra(c, t["ecdf_normal"], "normal")


@_grafico("ecdf_ajuste")
def _ecdf_ajuste(c: _Ctx, t: dict) -> dict:
    e = t["ecdf_ajuste"]
    return _ecdf_contra(c, e, e.get("distribucion", "ajustada"))


@_grafico("tabla_aic")
def _tabla_aic(c: _Ctx, t: dict) -> dict:
    filas = [[f["nombre"], F.num(f["aic"], 5), F.num(f["delta_aic"], 3), str(f["k"])] for f in t["tabla_aic"]]
    b = (c.d.get("extra") or {}).get("bondad") or {}
    partes = [f"{v['nombre']} {F.p(v['p'])}" for v in (b.get("cvm"), b.get("ad")) if v and "p" in v]
    nota = ("Ajuste absoluto de la primera: " + ", ".join(partes) + ".") if partes else ""
    return _tabla(["distribución", "AIC", "ΔAIC", "parámetros"], filas, destacar=[0], nota=nota)


# ──────────────────────────────────────────────────────────────────────── grupos
def _nombres(filas: list[dict]) -> list[str]:
    return [str(f["nombre"]) for f in filas]


@_grafico("cajas")
def _cajas(c: _Ctx, t: dict) -> dict:
    cajas = t["cajas"]
    cats = _nombres(cajas)
    series = [{"type": "boxplot", "name": c.col(), "boxWidth": [12, 60],
               "itemStyle": {"color": c.azul + "33", "borderColor": c.azul, "borderWidth": 1.5},
               "data": [[k["bigote_lo"], k["q1"], k["mediana"], k["q3"], k["bigote_hi"]] for k in cajas]}]
    fuera = [[k["nombre"], v] for k in cajas for v in (k.get("atipicos") or [])[:100]]
    if fuera:
        series.append({"type": "scatter", "name": "atípicos", "symbolSize": 6,
                       "itemStyle": {"color": c.rojo, "opacity": 0.8}, "data": fuera})
    return {"xAxis": c.axis("category", c.col("grupo"), data=cats, splitLine={"show": False}),
            "yAxis": c.yaxis("value", c.col()), "series": series}


def _puntos_ic(c: _Ctx, filas: list[dict], clave: str, nombre: str, eje: str = "") -> dict:
    cats = _nombres(filas)
    vals = [f[clave] for f in filas]
    los = [f["ic"][0] if f.get("ic") else f[clave] for f in filas]
    his = [f["ic"][1] if f.get("ic") else f[clave] for f in filas]
    series = [c.intervalos(cats, los, his),
              {"type": "scatter", "name": nombre, "symbolSize": 11, "z": 4,
               "itemStyle": {"color": c.azul, "borderColor": c.theme["bg"], "borderWidth": 1.5},
               "data": [[a, v] for a, v in zip(cats, vals)],
               "label": {"show": True, "position": "right", "color": c.theme["muted"], "fontSize": 11}}]
    return {"xAxis": c.axis("category", eje or c.col("grupo"), data=cats, splitLine={"show": False}),
            "yAxis": c.yaxis("value", nombre), "series": series, "_anim": "scatter",
            "tooltip": {"trigger": "item", "confine": True}}


@_grafico("medias_ic")
def _medias_ic(c: _Ctx, t: dict) -> dict:
    return _puntos_ic(c, t["medias_ic"], "media", "media de " + c.col())


@_grafico("medianas_ic")
def _medianas_ic(c: _Ctx, t: dict) -> dict:
    eje = c.col("grupo") or "medición"
    return _puntos_ic(c, t["medianas_ic"], "mediana", "mediana de " + (c.col() or "valor"), eje)


@_grafico("de_grupos")
def _de_grupos(c: _Ctx, t: dict) -> dict:
    return _puntos_ic(c, t["de_grupos"], "de", "desviación típica de " + c.col())


@_grafico("proporciones_ic")
def _proporciones_ic(c: _Ctx, t: dict) -> dict:
    out = _puntos_ic(c, t["proporciones_ic"], "proporcion", "proporción de «" + str(
        c.col("exito") or "éxito") + "»")
    out["yAxis"].update(min=0, max=1, scale=False)
    return out


@_grafico("densidades")
def _densidades(c: _Ctx, t: dict) -> dict:
    series = [{"type": "line", "name": str(dn["nombre"]), "symbol": "none", "smooth": True,
               "areaStyle": {"opacity": 0.12}, "lineStyle": {"width": 2},
               "data": [[x, y] for x, y in zip(dn["x"], dn["y"])]} for dn in t["densidades"]]
    medias = {str(m["nombre"]): m["media"] for m in t.get("medias_ic", [])}
    for i, s in enumerate(series):
        if s["name"] in medias:
            col = c.pal[i % len(c.pal)]
            s["markLine"] = c.lineas([c.marca("xAxis", medias[s["name"]], "", col)])
    return {"xAxis": c.axis("value", c.col()), "yAxis": c.yaxis("value", "densidad", scale=False),
            "series": series, "_anim": "line", "_leyenda": [s["name"] for s in series]}


@_grafico("diferencia")
def _diferencia(c: _Ctx, t: dict) -> dict:
    dif = t["diferencia"]
    que = (c.d.get("ic") or {}).get("que") or "diferencia"
    cat = [que]
    span = max(abs(dif["ic"][0]), abs(dif["ic"][1]), abs(dif["valor"])) * 1.3 or 1
    series = [c.intervalos(cat, [dif["ic"][0]], [dif["ic"][1]], horizontal=True),
              {"type": "scatter", "name": "diferencia", "symbolSize": 13, "z": 4,
               "itemStyle": {"color": c.azul}, "data": [[dif["valor"], que]],
               "label": {"show": True, "position": "top", "color": c.theme["text"],
                         "formatter": F.num(dif["valor"]) + " " + F.ic(*dif["ic"])},
               "markLine": c.lineas([c.marca("xAxis", 0, "0 (H0)", c.theme["muted"], "dotted")])}]
    return {"xAxis": c.axis("value", que, min=-span, max=span, scale=False),
            "yAxis": c.yaxis("category", "", data=cat, axisLabel={"show": False}, splitLine={"show": False}),
            "series": series, "grid": {"left": 32, "right": 32, "top": 80, "bottom": 56, "containLabel": True}}


@_grafico("post_hoc")
def _post_hoc(c: _Ctx, t: dict) -> dict | None:
    pares = t.get("post_hoc")
    if not pares:
        return None
    nombres = list(dict.fromkeys([str(p["a"]) for p in pares] + [str(p["b"]) for p in pares]))
    idx = {n: i for i, n in enumerate(nombres)}
    datos = []
    for p in pares:
        pv = p.get("p_ajustado", p.get("p"))
        i, j = idx[str(p["a"])], idx[str(p["b"])]
        etiqueta = "<0,001" if pv < 0.001 else F.num(pv, 2)
        datos += [{"value": [i, j, pv], "label": {"formatter": etiqueta}},
                  {"value": [j, i, pv], "label": {"formatter": etiqueta}}]
    alfa = c.d.get("alfa", 0.05)
    return {"xAxis": c.axis("category", "", data=nombres, splitArea={"show": False}, splitLine={"show": False}),
            "yAxis": c.yaxis("category", "", data=nombres, inverse=True, splitLine={"show": False}),
            "visualMap": {"show": False, "type": "piecewise", "dimension": 2,
                          "pieces": [{"lt": alfa, "color": c.azul}, {"gte": alfa, "color": c.theme["grid"]}]},
            "series": [{"type": "heatmap", "name": "p ajustado", "data": datos,
                        "label": {"show": True, "color": c.theme["text"], "fontSize": 11},
                        "itemStyle": {"borderColor": c.theme["bg"], "borderWidth": 2}}],
            "grid": {"left": 24, "right": 24, "top": 80, "bottom": 24, "containLabel": True}}


@_grafico("residuos")
def _residuos(c: _Ctx, t: dict) -> dict:
    r = t["residuos"]
    puntos = {"type": "scatter", "name": "residuos", "symbolSize": 5, "itemStyle": {"color": c.azul, "opacity": 0.6},
              "data": [[a, b] for a, b in zip(r["ajustado"], r["residuo"])],
              "markLine": c.lineas([c.marca("yAxis", 0, "0", c.naranja, "solid")])}
    return {"xAxis": c.axis("value", "media del grupo (ajustado)"), "yAxis": c.yaxis("value", "residuo"),
            "series": [puntos], "_anim": "scatter"}


@_grafico("ecdf")
def _ecdf(c: _Ctx, t: dict) -> dict:
    series = [{"type": "line", "name": str(e["nombre"]), "step": "end", "symbol": "none", "lineStyle": {"width": 2},
               "data": [[x, y] for x, y in zip(e["x"], e["y"])]} for e in t["ecdf"]]
    return {"xAxis": c.axis("value", c.col()), "yAxis": c.yaxis("value", "proporción acumulada", min=0, max=1,
                                                                 scale=False),
            "series": series, "_anim": "line", "_leyenda": [s["name"] for s in series],
            "tooltip": {"trigger": "axis", "confine": True}}


# ─────────────────────────────────────────────────────────────────────── pareados
@_grafico("lineas_sujeto")
def _lineas_sujeto(c: _Ctx, t: dict) -> dict:
    ls = t["lineas_sujeto"]
    med = [str(m) for m in ls["mediciones"]]
    sujetos = ls["sujetos"][:80]  # más de 80 líneas no se leen: se dibuja una muestra
    series = [{"type": "line", "name": "sujeto", "symbol": "circle", "symbolSize": 4, "silent": True,
               "lineStyle": {"width": 1, "color": c.azul, "opacity": 0.35}, "itemStyle": {"color": c.azul,
                                                                                          "opacity": 0.5},
               "data": fila, "tooltip": {"show": False}} for fila in sujetos]
    arr = np.array(ls["sujetos"], dtype=float)
    medianas = np.nanmedian(arr, axis=0).tolist() if arr.size else []
    series.append({"type": "line", "name": "mediana", "symbol": "circle", "symbolSize": 9, "destacado": True,
                   "lineStyle": {"width": 3, "color": c.naranja}, "itemStyle": {"color": c.naranja}, "z": 5,
                   "data": medianas})
    return {"xAxis": c.axis("category", c.col("grupo") or "medición", data=med, boundaryGap=False,
                            splitLine={"show": False}),
            "yAxis": c.yaxis("value", c.col() or "valor"), "series": series, "_anim": "line"}


@_grafico("diferencias")
def _diferencias(c: _Ctx, t: dict) -> dict:
    v = np.asarray(t["diferencias"]["valores"], dtype=float)
    if len(v) < 2:
        return None
    cuentas, bordes = np.histogram(v, bins="fd" if np.ptp(np.quantile(v, [.25, .75])) > 0 else 20)
    if len(cuentas) > 60:
        cuentas, bordes = np.histogram(v, bins=60)
    marcas = [c.marca("xAxis", 0, "0 (H0)", c.theme["muted"], "dotted"),
              c.marca("xAxis", float(v.mean()), "media " + F.num(float(v.mean())), c.naranja, "solid")]
    ic = c.d.get("ic") or {}
    area = [{"xAxis": ic["ic"][0]}, {"xAxis": ic["ic"][1]}] if ic.get("ic") else None
    return _histo_base(c, {"histograma": {"bordes": bordes.tolist(), "cuentas": cuentas.tolist()}},
                       marcas=marcas, area=area)


@_grafico("bland_altman")
def _bland_altman(c: _Ctx, t: dict) -> dict:
    b = t["bland_altman"]
    marcas = [c.marca("yAxis", b["sesgo"], "sesgo " + F.num(b["sesgo"]), c.naranja, "solid"),
              c.marca("yAxis", b["limites"][0], "−1,96 DE " + F.num(b["limites"][0]), c.theme["muted"]),
              c.marca("yAxis", b["limites"][1], "+1,96 DE " + F.num(b["limites"][1]), c.theme["muted"])]
    return {"xAxis": c.axis("value", "media de las dos mediciones"), "yAxis": c.yaxis("value", "diferencia"),
            "series": [{"type": "scatter", "name": "pares", "symbolSize": 5, "itemStyle": {"color": c.azul,
                                                                                          "opacity": 0.7},
                        "data": [[a, d] for a, d in zip(b["media"], b["diferencia"])],
                        "markLine": c.lineas(marcas)}], "_anim": "scatter"}


# ─────────────────────────────────────────────────────────── proporciones y asociación
@_grafico("proporcion_ic")
def _proporcion_ic(c: _Ctx, t: dict) -> dict:
    p = t["proporcion_ic"]
    cat = ["proporción"]
    return {"xAxis": c.axis("value", "proporción", min=0, max=1, scale=False),
            "yAxis": c.yaxis("category", "", data=cat, axisLabel={"show": False}, splitLine={"show": False}),
            "series": [c.intervalos(cat, [p["ic"][0]], [p["ic"][1]], horizontal=True),
                       {"type": "scatter", "name": "proporción", "symbolSize": 13, "z": 4,
                        "itemStyle": {"color": c.azul}, "data": [[p["valor"], "proporción"]],
                        "label": {"show": True, "position": "top", "color": c.theme["text"],
                                  "formatter": F.num(p["valor"]) + " " + F.ic(*p["ic"])},
                        "markLine": c.lineas([c.marca("xAxis", p["h0"], "H0: " + F.num(p["h0"]), c.theme["muted"],
                                                      "dotted")])}],
            "grid": {"left": 32, "right": 32, "top": 80, "bottom": 56, "containLabel": True}}


@_grafico("or_rr")
def _or_rr(c: _Ctx, t: dict) -> dict:
    filas = [f for f in t["or_rr"] if f.get("valor") and f.get("ic") and f["ic"][0] and f["ic"][0] > 0]
    if not filas:
        return None
    cats = [{"OR": "odds ratio", "RR": "riesgo relativo"}.get(f["nombre"], f["nombre"]) for f in filas]
    lo = min(f["ic"][0] for f in filas)
    hi = max(f["ic"][1] for f in filas)
    return {"xAxis": c.axis("log", "escala logarítmica", min=min(lo, 1) / 1.5, max=max(hi, 1) * 1.5, scale=False),
            "yAxis": c.yaxis("category", "", data=cats, inverse=True, splitLine={"show": False}),
            "series": [c.intervalos(cats, [f["ic"][0] for f in filas], [f["ic"][1] for f in filas], horizontal=True),
                       {"type": "scatter", "name": "estimación", "symbolSize": 12, "z": 4,
                        "itemStyle": {"color": c.azul},
                        "data": [{"value": [f["valor"], k], "label": {"formatter": F.num(f["valor"]) + " " + F.ic(*f["ic"])}}
                                 for f, k in zip(filas, cats)],
                        "label": {"show": True, "position": "top", "color": c.theme["text"], "fontSize": 11},
                        "markLine": c.lineas([c.marca("xAxis", 1, "1 (sin efecto)", c.theme["muted"], "dotted")])}],
            "grid": {"left": 24, "right": 32, "top": 80, "bottom": 56, "containLabel": True}}


@_grafico("barras_100")
def _barras_100(c: _Ctx, t: dict) -> dict | None:
    if "proporcion_fila" in t:  # χ²: filas = categorías de col, columnas = de col2
        cats = [str(x) for x in t["filas"]]
        partes = [str(x) for x in t["columnas"]]
        matriz = t["proporcion_fila"]
        valores = [[fila[j] for fila in matriz] for j in range(len(partes))]
        eje = c.col("filas")
    elif "proporciones_ic" in t:
        filas = t["proporciones_ic"]
        cats = _nombres(filas)
        exito = c.col("exito") or "éxito"
        partes = [exito, "resto"]
        valores = [[f["proporcion"] for f in filas], [1 - f["proporcion"] for f in filas]]
        eje = c.col("grupo")
    else:
        return None
    series = [{"type": "bar", "name": p, "stack": "100", "barMaxWidth": 56,
               "data": [round(100 * v, 2) if v is not None else None for v in vals],
               "label": {"show": True, "formatter": "{c} %", "color": c.theme["text"], "fontSize": 10}}
              for p, vals in zip(partes, valores)]
    return {"xAxis": c.axis("category", eje, data=cats, splitLine={"show": False}),
            "yAxis": c.yaxis("value", "%", min=0, max=100, scale=False), "series": series, "_anim": "bar",
            "_leyenda": partes, "tooltip": {"trigger": "axis", "confine": True, "axisPointer": {"type": "shadow"}}}


def _calor(c: _Ctx, filas: list[str], cols: list[str], matriz: list[list], etiquetas: list[list[str]],
           minimo: float, maximo: float, nombre: str) -> dict:
    datos = []
    for i, fila in enumerate(matriz):
        for j, v in enumerate(fila):
            datos.append({"value": [j, i, v], "label": {"formatter": etiquetas[i][j]}})
    return {"xAxis": c.axis("category", "", data=cols, splitLine={"show": False}, axisLabel={
                "color": c.theme["muted"], "interval": 0, "rotate": 30 if len(cols) > 6 else 0}),
            "yAxis": c.yaxis("category", "", data=filas, inverse=True, splitLine={"show": False}),
            "visualMap": {"show": False, "min": minimo, "max": maximo, "dimension": 2,
                          "inRange": {"color": [c.pal[0], c.theme["grid"], c.pal[7]]}},
            "series": [{"type": "heatmap", "name": nombre, "data": datos,
                        "label": {"show": True, "color": c.theme["text"], "fontSize": 11},
                        "itemStyle": {"borderColor": c.theme["bg"], "borderWidth": 2}}],
            "grid": {"left": 24, "right": 24, "top": 80, "bottom": 24, "containLabel": True}}


@_grafico("residuos_calor")
def _residuos_calor(c: _Ctx, t: dict) -> dict:
    m = t["residuos_ajustados"]
    et = [[F.num(v, 2) for v in fila] for fila in m]
    lim = max(3.0, max(abs(v) for fila in m for v in fila if v is not None))
    return _calor(c, [str(x) for x in t["filas"]], [str(x) for x in t["columnas"]], m, et, -lim, lim,
                  "residuo ajustado")


@_grafico("contingencia")
def _contingencia(c: _Ctx, t: dict) -> dict:
    cols = [str(x) for x in t["columnas"]]
    filas = [[str(n)] + [F.num(v) for v in fila] + [F.num(sum(fila))] for n, fila in zip(t["filas"], t["observados"])]
    tot = [sum(col) for col in zip(*t["observados"])]
    filas.append(["total"] + [F.num(v) for v in tot] + [F.num(sum(tot))])
    return _tabla([""] + cols + ["total"], filas, destacar=[len(filas) - 1])


@_grafico("dispersion_recta")
def _dispersion_recta(c: _Ctx, t: dict) -> dict:
    dp = t["dispersion"]
    recta = t.get("recta") or _ols(np.asarray(dp["x"], float), np.asarray(dp["y"], float))
    series = c.banda(recta["x"], recta["lo"], recta["hi"], "IC 95 % de la recta", c.naranja) + [
        {"type": "scatter", "name": "datos", "symbolSize": 5, "itemStyle": {"color": c.azul, "opacity": 0.7},
         "data": [[a, b] for a, b in zip(dp["x"], dp["y"])]},
        {"type": "line", "name": "recta", "symbol": "none", "destacado": True, "silent": True,
         "lineStyle": {"color": c.naranja, "width": 2.5}, "data": [[a, b] for a, b in zip(recta["x"], recta["y"])]},
    ]
    return {"xAxis": c.axis("value", c.col("x") or c.col()), "yAxis": c.yaxis("value", c.col("y") or c.col("col2")),
            "series": series, "_anim": "scatter"}


@_grafico("dispersion_rangos")
def _dispersion_rangos(c: _Ctx, t: dict) -> dict:
    rg = t["rangos"]
    return {"xAxis": c.axis("value", "rango de " + (c.col("x") or "x")),
            "yAxis": c.yaxis("value", "rango de " + (c.col("y") or "y")),
            "series": [{"type": "scatter", "name": "rangos", "symbolSize": 5,
                        "itemStyle": {"color": c.azul, "opacity": 0.7},
                        "data": [[a, b] for a, b in zip(rg["x"], rg["y"])]}], "_anim": "scatter"}


@_grafico("matriz_correlacion")
def _matriz_correlacion(c: _Ctx, t: dict) -> dict:
    m = t["matriz"]
    cols = [str(x) for x in m["columnas"]]
    alfa = c.d.get("alfa", 0.05)
    et = []
    for i, fila in enumerate(m["r"]):
        et.append([F.num(v, 2) + ("" if i == j or (m["p_ajustado"][i][j] is not None and m["p_ajustado"][i][j] < alfa)
                                   else " ·") for j, v in enumerate(fila)])
    return _calor(c, cols, cols, m["r"], et, -1, 1, "r")


# ──────────────────────────────────────────────────────────────────────── potencia
@_grafico("curva_potencia")
def _curva_potencia(c: _Ctx, t: dict) -> dict:
    cv = t["curva"]
    objetivo = (c.d.get("parametros") or {}).get("potencia") or 0.8
    marcas = [c.marca("yAxis", objetivo, "objetivo " + F.num(objetivo), c.theme["muted"])]
    if cv.get("n_actual"):
        marcas.append(c.marca("xAxis", cv["n_actual"], "n actual " + F.num(cv["n_actual"]), c.verde))
    n_nec = (c.d.get("extra") or {}).get("n_necesario")
    if n_nec:
        marcas.append(c.marca("xAxis", n_nec, "n necesario " + F.num(n_nec), c.naranja, "solid"))
    eje_n = "n por grupo" if (c.d.get("extra") or {}).get("n_es_por_grupo") else "n"
    return {"xAxis": c.axis("value", eje_n), "yAxis": c.yaxis("value", "potencia", min=0, max=1, scale=False),
            "series": [{"type": "line", "name": "potencia", "symbol": "none", "smooth": True,
                        "lineStyle": {"width": 2.5, "color": c.azul}, "areaStyle": {"opacity": 0.1},
                        "data": [[n, p] for n, p in zip(cv["n"], cv["potencia"])],
                        "markLine": c.lineas(marcas)}], "_anim": "line",
            "tooltip": {"trigger": "axis", "confine": True}}


@_grafico("efecto_minimo")
def _efecto_minimo(c: _Ctx, t: dict) -> dict:
    m = t["mde"]
    marcas = []
    n_act = (t.get("curva") or {}).get("n_actual")
    if n_act:
        marcas.append(c.marca("xAxis", n_act, "n actual " + F.num(n_act), c.verde))
    serie = {"type": "line", "name": "efecto mínimo", "symbol": "none", "smooth": True,
             "lineStyle": {"width": 2.5, "color": c.azul}, "data": [[n, e] for n, e in zip(m["n"], m["efecto"])]}
    if marcas:
        serie["markLine"] = c.lineas(marcas)
    eje_n = "n por grupo" if (c.d.get("extra") or {}).get("n_es_por_grupo") else "n"
    return {"xAxis": c.axis("value", eje_n), "yAxis": c.yaxis("value", "efecto mínimo detectable"),
            "series": [serie], "_anim": "line", "tooltip": {"trigger": "axis", "confine": True}}


# ───────────────────────────────────────────────────────────────────────── series
def _zip(x: list, y: list) -> list:
    return [[a, b] for a, b in zip(x, y)]


@_grafico("paneles_stl")
def _paneles_stl(c: _Ctx, t: dict) -> dict:
    f = t["fechas"]
    partes = [("serie", t["serie"], c.azul), ("tendencia", t["tendencia"], c.naranja),
              ("estacional", t["estacional"], c.verde), ("resto", t["resto"], c.theme["muted"])]
    grids, xs, ys, series = [], [], [], []
    alto = 100 / 4
    for i, (nombre, vals, color) in enumerate(partes):
        grids.append({"left": 56, "right": 24, "top": f"{6 + i * alto * 0.92:.1f}%", "height": f"{alto * 0.72:.1f}%",
                      "containLabel": False})
        xs.append({**c.axis("time", ""), "gridIndex": i, "axisLabel": {"show": i == 3, "color": c.theme["muted"],
                                                                          "hideOverlap": True}})
        ys.append({**c.yaxis("value", nombre), "gridIndex": i, "splitNumber": 2})
        s = {"type": "line" if nombre != "resto" else "scatter", "name": nombre, "xAxisIndex": i, "yAxisIndex": i,
             "symbol": "none", "symbolSize": 2, "lineStyle": {"width": 1.5, "color": color},
             "itemStyle": {"color": color}, "data": _zip(f, vals)}
        series.append(s)
    return {"grid": grids, "xAxis": xs, "yAxis": ys, "series": series, "_anim": "line",
            "tooltip": {"trigger": "axis", "confine": True}, "axisPointer": {"link": [{"xAxisIndex": "all"}]}}


@_grafico("perfil_estacional")
def _perfil_estacional(c: _Ctx, t: dict) -> dict:
    p = t["perfil_estacional"]
    cats = [str(i + 1) for i in range(len(p))]
    return {"xAxis": c.axis("category", "posición en el periodo", data=cats, splitLine={"show": False}),
            "yAxis": c.yaxis("value", "efecto estacional medio", scale=False),
            "series": [{"type": "bar", "name": "efecto estacional", "data": p, "barMaxWidth": 40,
                        "itemStyle": {"color": c.verde, "borderRadius": [3, 3, 0, 0]}}], "_anim": "bar",
            "tooltip": {"trigger": "axis", "confine": True, "axisPointer": {"type": "shadow"}}}


@_grafico("serie_movil")
def _serie_movil(c: _Ctx, t: dict) -> dict:
    f, s, m, de = t["fechas"], t["serie"], t["media_movil"], t["de_movil"]
    lo = [None if a is None or b is None else a - b for a, b in zip(m, de)]
    hi = [None if a is None or b is None else a + b for a, b in zip(m, de)]
    series = c.banda(f, lo, hi, "±1 DE móvil", c.naranja) + [
              {"type": "line", "name": c.col() or "serie", "symbol": "none", "lineStyle": {"width": 1.2, "color": c.azul},
               "itemStyle": {"color": c.azul}, "data": _zip(f, s)},
              {"type": "line", "name": f"media móvil ({t.get('ventana', '')})", "symbol": "none", "destacado": True,
               "lineStyle": {"width": 2.5, "color": c.naranja}, "itemStyle": {"color": c.naranja}, "data": _zip(f, m)}]
    return {"xAxis": c.axis("time", ""), "yAxis": c.yaxis("value", c.col()), "series": series, "_anim": "line",
            "tooltip": {"trigger": "axis", "confine": True},
            "_leyenda": [series[1]["name"], series[2]["name"]]}


@_grafico("serie_diferenciada")
def _serie_diferenciada(c: _Ctx, t: dict) -> dict:
    f, dv = t["fechas"][1:], t["diferenciada"]
    return {"xAxis": c.axis("time", ""), "yAxis": c.yaxis("value", "diferencia con el periodo anterior"),
            "series": [{"type": "line", "name": "serie diferenciada", "symbol": "none",
                        "lineStyle": {"width": 1.3, "color": c.azul}, "data": _zip(f, dv),
                        "markLine": c.lineas([c.marca("yAxis", 0, "0", c.theme["muted"], "dotted")])}],
            "_anim": "line", "tooltip": {"trigger": "axis", "confine": True}}


def _correlograma(c: _Ctx, valores: list, banda: float, nombre: str, desde: int) -> dict:
    lags = list(range(desde, len(valores)))
    vals = valores[desde:]
    datos = [{"value": v, "itemStyle": {"color": c.naranja if v is not None and abs(v) > banda else c.azul}}
             for v in vals]
    return {"xAxis": c.axis("category", "retardo", data=[str(k) for k in lags], splitLine={"show": False}),
            "yAxis": c.yaxis("value", nombre, min=-1, max=1, scale=False),
            "series": [{"type": "bar", "name": nombre, "data": datos, "barMaxWidth": 10,
                        "markArea": {"silent": True, "itemStyle": {"color": c.theme["text"], "opacity": 0.07},
                                     "data": [[{"yAxis": -banda}, {"yAxis": banda}]]}}],
            "_anim": "bar", "tooltip": {"trigger": "axis", "confine": True, "axisPointer": {"type": "shadow"}}}


@_grafico("acf")
def _acf(c: _Ctx, t: dict) -> dict:
    return _correlograma(c, t["acf"], t["banda"], "ACF", 1)


@_grafico("pacf")
def _pacf(c: _Ctx, t: dict) -> dict:
    return _correlograma(c, t["pacf"], t["banda"], "PACF", 1)


@_grafico("ljung_box")
def _ljung_box(c: _Ctx, t: dict) -> dict:
    lb = t["ljung_box"]
    alfa = c.d.get("alfa", 0.05)
    datos = [{"value": f["p"], "itemStyle": {"color": c.naranja if f["p"] < alfa else c.azul}} for f in lb]
    return {"xAxis": c.axis("category", "retardo", data=[str(f["retardo"]) for f in lb], splitLine={"show": False}),
            "yAxis": c.yaxis("value", "p-valor", min=0, max=1, scale=False),
            "series": [{"type": "bar", "name": "p-valor", "data": datos, "barMaxWidth": 24,
                        "markLine": c.lineas([c.marca("yAxis", alfa, "α = " + F.num(alfa), c.theme["muted"])])}],
            "_anim": "bar", "tooltip": {"trigger": "axis", "confine": True, "axisPointer": {"type": "shadow"}}}
