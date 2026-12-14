"""Traduce (spec, tabla preparada) -> "payload" para el frontend ECharts.

El payload es JSON puro:
    {
      "option": {...},     # opción de ECharts (lo que se pasa a chart.setOption)
      "theme":  {...},     # colores de superficie/texto
      "anim":   {...}      # parámetros de cascada que JS convierte en funciones
    }

¿Por qué "anim" va aparte? En ECharts el retraso por elemento
(``animationDelay``) es una FUNCIÓN ``(idx) => ms``, y una función no viaja en
JSON. Python calcula los números (stagger efectivo, desfase entre series) y
``chart.js`` monta las funciones. Así el Python sigue siendo 100% testeable y
el JS es una capa fina.
"""

from __future__ import annotations

import datetime as dt
import math
from typing import Any

import polars as pl

from .data import y_columns
from .spec import ChartSpec

# Paleta categórica validada (CVD-safe en orden adyacente), pasos claro/oscuro.
PALETTE = {
    "light": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
    "dark": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
}
THEME = {
    "dark": {"bg": "#191919", "text": "#efefef", "muted": "#9c9c9c", "grid": "#2c2c2c", "axis": "#4a4a4a"},
    "light": {"bg": "#ffffff", "text": "#191919", "muted": "#666666", "grid": "#ececec", "axis": "#c8c8c8"},
}
DEFAULT_EASING = {
    "bar": "cubicOut", "histogram": "cubicOut", "line": "cubicInOut",
    "area": "cubicInOut", "scatter": "backOut", "pie": "cubicOut",
}


def _jsonable(v: Any) -> Any:
    if isinstance(v, dt.datetime):  # ojo: datetime es subclase de date, va primero
        return v.date().isoformat() if v.time() == dt.time() else v.isoformat(sep=" ", timespec="minutes")
    if isinstance(v, dt.date):
        return v.isoformat()
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def _col(df: pl.DataFrame, c: str) -> list:
    return [_jsonable(v) for v in df[c].to_list()]


def _series_list(spec: ChartSpec, df: pl.DataFrame) -> tuple[list, list[tuple[str, list]]]:
    """Pivota la tabla tidy -> (categorías x, [(nombre_serie, valores)])."""
    x, g = spec.encoding.x, spec.encoding.group
    ys = y_columns(spec)
    cats = list(dict.fromkeys(_col(df, x)))  # únicos en orden de aparición
    if not g:
        return cats, [(y, _col(df, y)) for y in ys]
    out = []
    for key in sorted(df[g].unique().to_list(), key=str):  # orden estable => color estable
        sub = df.filter(pl.col(g) == key)
        lookup = dict(zip(_col(sub, x), _col(sub, ys[0])))
        out.append((str(key), [lookup.get(c) for c in cats]))
    return cats, out


def build_payload(spec: ChartSpec, df: pl.DataFrame, raw: pl.DataFrame | None = None) -> dict:
    """``raw`` (opcional) es la tabla original sin preparar: con ella la tarjeta de cifras puede dar n, nulos,
    media... de la columna (histogramas, barras)."""
    if spec.analisis is not None:   # gráfico de un test: lo dibuja stats/ (import tardío: stats importa builder)
        from .stats.enlace import payload as payload_analisis
        return payload_analisis(spec, raw if raw is not None else df)
    if spec.modelo is not None:   # gráfico de un modelo: lo dibuja modelos/
        from .modelos.enlace import payload as payload_modelo
        return payload_modelo(spec, raw if raw is not None else df)
    st, an = spec.style, spec.animation
    theme = THEME[st.theme]
    palette = st.palette or PALETTE[st.theme]

    option: dict[str, Any] = {
        "backgroundColor": theme["bg"],
        "color": palette,
        "textStyle": {"color": theme["text"], "fontFamily": "-apple-system, 'Segoe UI', Inter, sans-serif"},
        "title": {
            "text": spec.title or "", "subtext": spec.subtitle or "", "left": 24, "top": 16,
            "textStyle": {"color": theme["text"], "fontSize": 18, "fontWeight": 600},
            "subtextStyle": {"color": theme["muted"]},
        },
        "tooltip": {"trigger": "axis" if spec.type in ("bar", "line", "area", "histogram") else "item",
                    "axisPointer": {"type": "shadow" if spec.type in ("bar", "histogram") else "line"}},
        "grid": {"left": 64, "right": 32, "top": 104 if spec.subtitle else 88, "bottom": 56, "containLabel": True},
    }

    builder = {
        "bar": _cartesian, "histogram": _cartesian, "line": _cartesian, "area": _cartesian,
        "scatter": _scatter, "pie": _pie,
    }[spec.type]
    n_elements = builder(spec, df, option, theme)

    n_series = len(option["series"])
    show_legend = st.show_legend if st.show_legend is not None else n_series > 1
    if show_legend:
        option["legend"] = {"top": 20, "right": 24, "textStyle": {"color": theme["text"]}, "icon": "roundRect"}

    # --- animación: el stagger se encoge si hay muchos elementos.
    stagger = an.stagger_ms
    if n_elements > 1 and an.max_total_ms:
        stagger = min(stagger, an.max_total_ms / n_elements)
    anim = {
        "enabled": an.enabled,
        "duration": an.duration_ms,
        "easing": DEFAULT_EASING[spec.type] if an.easing == "auto" else an.easing,
        "stagger": round(stagger, 2),
        # Barras agrupadas: la serie 2 arranca un pelín después que la 1.
        "seriesOffset": round(min(stagger * 2, 120), 2) if n_series > 1 else 0,
        "type": spec.type,
        "stacked": bool(st.stacked),
        "pieEffect": an.pie_effect,
    }
    option["animation"] = an.enabled
    option["animationDuration"] = an.duration_ms
    option["animationEasing"] = anim["easing"]
    payload = {"option": option, "theme": theme, "anim": anim}
    tarjeta = _tarjeta(spec, df, raw)
    if tarjeta:
        payload["tarjeta"] = tarjeta
    return payload


def _tarjeta(spec: ChartSpec, df: pl.DataFrame, raw: pl.DataFrame | None) -> dict | None:
    """Tarjeta de cifras del gráfico (stats/tarjeta.py). Si scipy no está, el gráfico sale sin ella."""
    if spec.view:   # propiedades del dataset (nulos/distintos por columna): sin cifras que resumir
        return None
    try:
        from .stats.tarjeta import tarjeta_grafico
    except Exception:  # noqa: BLE001
        return None
    if raw is not None and spec.transform.filters:
        from .data import _filter_expr
        for f in spec.transform.filters:
            raw = raw.filter(_filter_expr(f))
    return tarjeta_grafico(spec, df, raw)


# --------------------------------------------------------------- por tipo
def _axis(theme: dict, kind: str, name: str | None, **kw) -> dict:
    return {
        "type": kind, "name": name or "", "nameLocation": "middle", "nameGap": 36,
        "nameTextStyle": {"color": theme["muted"]},
        "axisLine": {"lineStyle": {"color": theme["axis"]}},
        # hideOverlap: lo que no cabe se omite en vez de pisarse; la primera/última etiqueta no se salen del área.
        "axisLabel": {"color": theme["muted"], "hideOverlap": True, "alignMinLabel": "left", "alignMaxLabel": "right"},
        "splitLine": {"lineStyle": {"color": theme["grid"]}},
        **kw,
    }


def _vertical_labels(axis: dict) -> None:
    """En un eje vertical, alignMinLabel/alignMaxLabel mueven la etiqueta en HORIZONTAL: «left» en la primera la
    mete dentro de la rejilla, detrás de la barra o la línea. Solo tienen sentido en el eje X."""
    for k in ("alignMinLabel", "alignMaxLabel"):
        axis["axisLabel"].pop(k, None)


def _cartesian(spec: ChartSpec, df: pl.DataFrame, option: dict, theme: dict) -> int:
    st = spec.style
    cats, series = _series_list(spec, df)
    is_bar = spec.type in ("bar", "histogram")
    horizontal = is_bar and st.orientation == "horizontal"

    cat_axis = _axis(theme, "category", st.x_label or spec.encoding.x, data=cats,
                     boundaryGap=is_bar, splitLine={"show": False},
                     axisTick={"alignWithLabel": True})
    val_axis = _axis(theme, "value", st.y_label or (series[0][0] if len(series) == 1 else None))
    if not horizontal:  # nombre del eje Y arriba, sin pisar las etiquetas
        val_axis.update(nameLocation="end", nameGap=14, nameTextStyle={"color": theme["muted"], "align": "left"})
    else:  # barras horizontales: el nombre del eje de valores, al final (derecha) y alineado a la derecha, dentro del área
        val_axis.update(nameLocation="end", nameGap=10, nameTextStyle={"color": theme["muted"], "align": "right", "verticalAlign": "top", "padding": [22, 0, 0, 0]})
        cat_axis["inverse"] = True  # el primero arriba, como se lee
        # El nombre del eje de categorías, encima de la columna de etiquetas (con inverse, «start» es arriba). En el
        # centro y girado, como en un eje vertical de valores, caería encima de las etiquetas, que aquí son largas.
        cat_axis.update(nameLocation="start", nameGap=10, nameRotate=0,
                        nameTextStyle={"color": theme["muted"], "align": "right", "verticalAlign": "bottom"})
    option["xAxis"], option["yAxis"] = (val_axis, cat_axis) if horizontal else (cat_axis, val_axis)
    _vertical_labels(option["yAxis"])

    radius = [0, 4, 4, 0] if horizontal else [4, 4, 0, 0]
    # En barras apiladas solo el tramo SUPERIOR de cada columna lleva esquinas
    # redondeadas (el último con valor > 0 en esa x). El resto, rectos.
    top_of = {}
    if is_bar and st.stacked:
        for i in range(len(cats)):
            filled = [k for k, (_, vals) in enumerate(series) if vals[i] not in (None, 0)]
            top_of[i] = filled[-1] if filled else None

    out = []
    for k, (name, values) in enumerate(series):
        s: dict[str, Any] = {"name": name, "data": values}
        if is_bar and st.stacked:
            s["data"] = [
                {"value": v, "itemStyle": {"borderRadius": radius if top_of[i] == k else 0}}
                for i, v in enumerate(values)
            ]
            s.update(type="bar", barMaxWidth=48)
        elif is_bar:
            s.update(type="bar", itemStyle={"borderRadius": radius}, barMaxWidth=48)
            if spec.type == "histogram":
                s["barCategoryGap"] = "4%"
        else:
            s.update(type="line", smooth=st.smooth, symbolSize=7, lineStyle={"width": 2.5},
                     showSymbol=len(cats) <= 60)
            if spec.type == "area":
                s["areaStyle"] = {"opacity": 0.25}
        if st.stacked:
            s["stack"] = "total"
        if st.show_labels:
            s["label"] = {"show": True, "position": "right" if horizontal else "top",
                          "color": theme["muted"]}
        out.append(s)
    option["series"] = out
    return len(cats)


def _scatter(spec: ChartSpec, df: pl.DataFrame, option: dict, theme: dict) -> int:
    e, st = spec.encoding, spec.style
    x_kind = "value" if df[e.x].dtype.is_numeric() else "category"
    option["xAxis"] = _axis(theme, x_kind, st.x_label or e.x, scale=True)
    option["yAxis"] = _axis(theme, "value", st.y_label or e.y[0], scale=True, nameLocation="end",
                            nameGap=14, nameTextStyle={"color": theme["muted"], "align": "left"})
    _vertical_labels(option["yAxis"])

    size_fn = None
    if e.size:
        lo, hi = df[e.size].min(), df[e.size].max()
        size_fn = lambda v: 6 + 30 * ((v - lo) / ((hi - lo) or 1))  # noqa: E731

    groups = [(None, df)] if not e.group else [
        (str(k), df.filter(pl.col(e.group) == k)) for k in sorted(df[e.group].unique().to_list(), key=str)
    ]
    out = []
    for name, sub in groups:
        pts = list(zip(_col(sub, e.x), _col(sub, e.y[0])))
        data = [{"value": [a, b], "symbolSize": size_fn(s)} for (a, b), s in zip(pts, sub[e.size].to_list())] \
            if size_fn else [list(p) for p in pts]
        out.append({
            "name": name or e.y[0], "type": "scatter", "data": data, "symbolSize": 9,
            "itemStyle": {"opacity": 0.85, "borderColor": theme["bg"], "borderWidth": 1},
            "large": len(data) > 3000,  # modo rápido de ECharts para muchos puntos
        })
    option["series"] = out
    return max(len(s["data"]) for s in out)


def _pie(spec: ChartSpec, df: pl.DataFrame, option: dict, theme: dict) -> int:
    x, y = spec.encoding.x, y_columns(spec)[0]
    data = [{"name": str(n), "value": v} for n, v in zip(_col(df, x), _col(df, y))]
    option["series"] = [{
        "name": y, "type": "pie",
        "radius": ["42%", "70%"] if spec.style.donut else [0, "70%"],
        "center": ["50%", "56%"],
        "data": data,
        "itemStyle": {"borderColor": theme["bg"], "borderWidth": 2, "borderRadius": 4},
        "label": {"color": theme["text"],
                  "formatter": "{b}: {d}%" if spec.style.show_labels else "{b}"},
        "labelLine": {"lineStyle": {"color": theme["axis"]}},
        "animationType": "scale" if spec.animation.pie_effect == "pop" else "expansion",
    }]
    option["tooltip"]["formatter"] = "{b}: {c} ({d}%)"
    return len(data)
