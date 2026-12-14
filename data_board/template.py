"""La PLANTILLA que rellena el modelo (capa "LLM-facing" sobre ChartSpec).

Problema de la primera versión: el modelo escribía la spec completa
(``encoding``/``transform``/``style`` anidados, ``"y": [..]``...). Son muchos
tokens de salida, y en tu Strata cada token cuesta. La plantilla es PLANA y
corta; esta capa la expande a la ChartSpec completa:

    {"type":"bar","title":"Importe por región","x":"region","y":"importe","agg":"sum","sort":"-y"}
                                   │
                                   ▼  to_draft()
    {"type":"bar","title":...,"encoding":{"x":"region","y":["importe"]},
     "transform":{"aggregate":"sum","sort":"-y"}, "style":{}}

Además el esquema JSON se construye POR DATASET: ``x``, ``y``, ``group``... son
``enum`` con los nombres de columna reales (y ``y``/``size`` solo admiten
columnas numéricas). Con salida estructurada el modelo no PUEDE escribir una
columna inexistente, así que casi no hacen falta reintentos.

Si hay pocos tokens que generar y ninguna columna que adivinar, el tiempo se
va en leer el prompt: por eso ``GUIDE`` (agent.py) también es corto.
"""

from __future__ import annotations

from datetime import datetime
from difflib import get_close_matches
from typing import Any

import polars as pl

from .board import ACTION_SIZES
from .profile import Dataset
from .repair import norm
from .queries import query_schema
from .stats.catalogo import esquema as stats_schema
from .stats.enlace import MAX_TESTS

TYPES = ["bar", "line", "area", "scatter", "pie", "histogram"]
AGGS = ["sum", "mean", "median", "count", "min", "max"]
BUCKETS = ["day", "week", "month", "quarter", "year"]
SORTS = ["x", "-x", "y", "-y"]
OPS = ["==", "!=", ">", ">=", "<", "<=", "contains"]
MAX_CHARTS = 4


ENUM_LIMIT = 150  # con cientos de columnas el enum sería enorme: se valida después (y el reintento corrige)


def _enum(names: list[str]) -> dict:
    return {"type": "string", "enum": names} if 0 < len(names) <= ENUM_LIMIT else {"type": "string"}


def chart_template_schema(ds: Dataset) -> dict:
    cols = [c.name for c in ds.columns]
    num = ds.by_kind("numeric")
    cat = [c.name for c in ds.columns if c.kind in ("text", "bool")]
    return {
        "type": "object",
        "properties": {
            "type": {"type": "string", "enum": TYPES},
            "title": {"type": "string", "maxLength": 40},
            "x": _enum(cols),
            "y": _enum(num),
            "group": _enum(cat),
            "size": _enum(num),
            "agg": {"type": "string", "enum": AGGS},
            "bucket": {"type": "string", "enum": BUCKETS},
            "sort": {"type": "string", "enum": SORTS},
            "limit": {"type": "integer", "minimum": 1, "maximum": 50},
            "bins": {"type": "integer", "minimum": 5, "maximum": 60},
            "stacked": {"type": "boolean"},
            "horizontal": {"type": "boolean"},
            "donut": {"type": "boolean"},
            "smooth": {"type": "boolean"},
            "panel": {"type": "string", "enum": ACTION_SIZES},
            "filters": {
                "type": "array", "maxItems": 2,
                "items": {"type": "object",
                          "properties": {"col": _enum(cols), "op": {"type": "string", "enum": OPS}, "value": {"type": "string"}},
                          "required": ["col", "op", "value"], "additionalProperties": False},
            },
        },
        "required": ["type", "title", "x"],
        "additionalProperties": False,
    }


ACTION_OPS = ["size", "move", "remove", "pin", "unpin", "focus", "unfocus", "layout", "reset", "clear"]


def actions_schema(board_ids: list[str] | None) -> dict:
    return {
        "type": "array", "maxItems": 6,
        "items": {"type": "object", "properties": {
            "op": {"type": "string", "enum": ACTION_OPS},
            "id": _enum(board_ids or []),   # solo ids que existen en el tablero
            "size": {"type": "string", "enum": ACTION_SIZES},
            "to": {"type": "integer", "minimum": 1, "maximum": 30},
            "layout": {"type": "string", "enum": ["grid", "tabs"]},
        }, "required": ["op"], "additionalProperties": False},
    }


def response_schema(ds: Dataset, board_ids: list[str] | None = None, model_ids: list[str] | None = None) -> dict:
    # Orden = orden de generación. Sin "message": cada token de salida cuesta ~60 ms en Strata, así que
    # el aviso "Listo: ..." lo compone el programa con los títulos (agent._local_message).
    # "actions" (gestionar el tablero) y "queries" (pedir resúmenes) son opcionales: casi siempre se omiten.
    return {
        "type": "object",
        "properties": {
            # Opcional: lo que la pregunta necesita y el dataset no tiene (una columna o magnitud que no está).
            "missing": {"type": "string", "maxLength": 160},
            "charts": {"type": "array", "maxItems": MAX_CHARTS, "items": chart_template_schema(ds)},
            "actions": actions_schema(board_ids),
            "queries": query_schema(ds),
            "tests": tests_schema(ds),
            "modelo": modelo_schema(ds, model_ids),
            "estudio": {"type": "boolean"},
            "analyze": {"type": "boolean"},
        },
        "required": ["charts", "analyze"],
        "additionalProperties": False,
    }


def tests_schema(ds: Dataset) -> dict:
    """Bloque [STATS]: tests del catálogo con columnas reales como enum (sin «pregunta»: la pone el programa)."""
    item = stats_schema([c.name for c in ds.columns])
    item["properties"].pop("pregunta", None)
    return {"type": "array", "maxItems": MAX_TESTS, "items": item}


def modelo_schema(ds: Dataset, model_ids: list[str] | None = None) -> dict:
    """Bloque [MODELO]: un modelo predictivo, columnas reales como enum. `base` solo puede ser un modelo ya ajustado
    en esta conversación (sin ninguno, no se ofrece)."""
    from .modelos.spec import esquema as modelo_esquema

    fechas = [c.name for c in ds.columns if c.kind == "date"]
    item = modelo_esquema([c.name for c in ds.columns], fases=("M", "S") if fechas else ("M",))
    props = item["properties"]
    if model_ids:
        props["base"] = {"type": "string", "enum": list(model_ids)}
    else:
        props.pop("base", None)
    if fechas:   # series: solo columnas de fecha
        props["fecha"] = {"type": "string", "enum": fechas}
    for k in ("valor", "pregunta") + (() if fechas else ("fecha",)):   # lo que pone el programa
        props.pop(k, None)
    return item


def suggestions_schema() -> dict:
    return {
        "type": "object",
        "properties": {"suggestions": {"type": "array", "minItems": 2, "maxItems": 2,
                                       "items": {"type": "string", "maxLength": 80}}},
        "required": ["suggestions"],
        "additionalProperties": False,
    }


# ------------------------------------------------------------ plantilla -> spec
_DATE_FORMATS = ("%Y-%m-%d", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%d/%m/%Y", "%Y-%m", "%Y")


def _to_date(value: Any, dtype: pl.DataType) -> str:
    """'2024-03-01', '01/03/2024', '2024-03' o '2024' -> '2024-03-01' (ISO; data.py lo convierte a fecha al filtrar,
    la spec guarda texto para seguir siendo JSON). Sin esto, Polars no compara una fecha con un texto y el filtro falla."""
    text = str(value).strip()
    for f in _DATE_FORMATS:
        try:
            d = datetime.strptime(text, f)
        except ValueError:
            continue
        return d.isoformat(sep=" ") if dtype == pl.Datetime else d.date().isoformat()
    raise ValueError(f"filtro sobre la fecha «{text}»: no se entiende; usa el formato AAAA-MM-DD")


def _anchor_text(ds: Dataset, col: str, op: str, value: Any) -> Any:
    """Filtros de texto: el valor tiene que EXISTIR en la columna. Si solo difiere en mayúsculas, acentos o espacios
    de un único valor real, se usa el real; si no existe, error (vuelve al modelo con los valores más parecidos).
    Sin esto, «!= norte» con la categoría «Norte» no filtra nada y nadie se entera."""
    if op not in ("==", "!=", "contains") or not isinstance(value, str):
        return value
    values = [v for v in ds.df[col].drop_nulls().cast(pl.Utf8).unique().to_list()]
    if op == "contains":
        if any(value in v for v in values):
            return value
        hits = [v for v in values if norm(value) and norm(value) in norm(v)]
        if len(hits) == 1:
            return hits[0]
    else:
        if value in values:
            return value
        hits = [v for v in values if norm(v) == norm(value)]
        if len(hits) == 1:
            return hits[0]
    close = get_close_matches(value, values[:5000], n=5, cutoff=0.4) or sorted(values)[:5]
    raise ValueError(f"filtro {col} {op} «{value}»: ese valor no existe en la columna; valores reales parecidos: "
                     + ", ".join(f"«{v}»" for v in close))


def _coerce(ds: Dataset, col: str, value: Any, op: str = "==") -> Any:
    """El esquema pide ``value`` como texto; lo convertimos al tipo de la columna (y lo anclamos a valores reales)."""
    info = next((c for c in ds.columns if c.name == col), None)
    if col in ds.df.columns and ds.df[col].dtype.is_temporal() and value is not None and op != "contains":
        return _to_date(value, ds.df[col].dtype)
    if info and info.kind == "text" and col in ds.df.columns and ds.df[col].dtype == pl.Utf8:
        return _anchor_text(ds, col, op, value)
    if info and info.kind == "numeric":
        try:
            f = float(str(value).replace(",", "."))
            return int(f) if f.is_integer() else f
        except ValueError:
            return value
    if info and info.kind == "bool":
        return str(value).lower() in ("true", "1", "sí", "si", "yes")
    return value


def to_draft(t: dict, ds: Dataset) -> dict:
    """Expande una plantilla plana a un dict compatible con ChartSpec (sin ``source``)."""
    if not isinstance(t, dict):
        raise ValueError("cada gráfico debe ser un objeto JSON")
    typ, x = t.get("type"), t.get("x")
    enc: dict[str, Any] = {"x": x}
    y = t.get("y")
    if y:
        enc["y"] = y if isinstance(y, list) else [y]
    for k in ("group", "size"):
        if t.get(k):
            enc[k] = t[k]

    tr: dict[str, Any] = {}
    agg = t.get("agg")
    # Red de seguridad: si hay varias filas por categoría y el modelo no agregó, agregamos nosotros.
    if not agg and typ in ("bar", "line", "area", "pie") and x in ds.df.columns:
        if ds.df[x].n_unique() < ds.n_rows or t.get("bucket"):
            agg = "sum" if y else "count"
    if agg:
        tr["aggregate"] = agg
    if t.get("bucket"):
        tr["time_bucket"] = t["bucket"]
    sort = t.get("sort") or ("-y" if typ == "pie" else None)
    if sort:
        tr["sort"] = sort
    if typ in ("bar", "pie") and not t.get("limit"):  # categorías de sobra (CSV grande): solo las 30 mayores
        info = next((c for c in ds.columns if c.name == x), None)
        if info and info.kind == "text" and info.n_unique > 30:
            tr["limit"] = 30
            tr.setdefault("sort", "-y")
    for k in ("limit", "bins"):
        if t.get(k):
            tr[k] = t[k]
    if t.get("filters"):
        tr["filters"] = [{"column": f["col"], "op": f.get("op", "=="), "value": _coerce(ds, f["col"], f.get("value"), f.get("op", "=="))}
                         for f in t["filters"] if isinstance(f, dict) and "col" in f]

    style: dict[str, Any] = {}
    if t.get("horizontal"):
        style["orientation"] = "horizontal"
    for k in ("stacked", "donut", "smooth"):
        if t.get(k):
            style[k] = True

    out: dict[str, Any] = {"type": typ, "title": t.get("title") or None, "encoding": enc}
    if t.get("view"):   # solo lo generan las consultas del programa, no el modelo
        out["view"] = t["view"]
    if tr:
        out["transform"] = tr
    if style:
        out["style"] = style
    return out
