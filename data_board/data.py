"""Carga de datos y transformaciones (Polars).

Dos funciones públicas:

* ``load_frame(source, base_dir)``  -> pl.DataFrame crudo del fichero.
* ``prepare(spec, df)``             -> pl.DataFrame "tidy" listo para pintar.

Todo es determinista y sin estado: misma spec + mismo fichero = misma salida.
Eso permite testearlo sin ventana y, en el futuro, que el agente lo use como
herramienta sin sorpresas.
"""

from __future__ import annotations

import csv
import difflib
from datetime import datetime
from pathlib import Path


import polars as pl

from .spec import ChartSpec, Filter, Source


class DataError(ValueError):
    """Error de datos con mensaje pensado para un humano (o un LLM)."""


# ------------------------------------------------------------------ carga
def resolve_path(source: Source, base_dir: Path) -> Path:
    p = Path(source.path).expanduser()
    return p if p.is_absolute() else (base_dir / p).resolve()


def _sniff_delimiter(path: Path, encoding: str) -> str:
    enc = "utf-8" if encoding.startswith("utf8") else encoding
    with open(path, encoding=enc, errors="replace") as fh:
        sample = fh.read(8192)
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def load_frame(source: Source, base_dir: Path) -> pl.DataFrame:
    path = resolve_path(source, base_dir)
    if not path.exists():
        raise DataError(f"No existe el fichero de datos: {path}")

    fmt = source.format or {".tsv": "tsv", ".parquet": "parquet", ".json": "json"}.get(
        path.suffix.lower(), "csv"
    )
    if fmt == "parquet":
        return pl.read_parquet(path)
    if fmt == "json":
        return pl.read_json(path)

    sep = source.delimiter or ("\t" if fmt == "tsv" else _sniff_delimiter(path, source.encoding))
    if sep == "," and source.decimal == ",":
        raise DataError("delimiter=',' y decimal=',' a la vez es ambiguo; revisa el CSV.")
    return pl.read_csv(
        path,
        separator=sep,
        decimal_comma=source.decimal == ",",
        encoding=source.encoding,
        try_parse_dates=True,
        infer_schema_length=10_000,
    )


# ----------------------------------------------------------- validaciones
def _require_columns(df: pl.DataFrame, cols: list[str]) -> None:
    for c in cols:
        if c not in df.columns:
            hint = difflib.get_close_matches(c, df.columns, n=1)
            extra = f" ¿Querías decir '{hint[0]}'?" if hint else ""
            raise DataError(f"La columna '{c}' no existe. Columnas: {df.columns}.{extra}")


def _require_numeric(df: pl.DataFrame, cols: list[str]) -> None:
    for c in cols:
        if not df[c].dtype.is_numeric():
            raise DataError(
                f"La columna '{c}' no es numérica (es {df[c].dtype}). "
                "¿Separador decimal o delimitador mal puestos en 'source'?"
            )


# ---------------------------------------------------------- transformación
def _filter_value(f: Filter, dtype: pl.DataType | None):
    """Una fecha llega como texto ISO (la spec es JSON): con columna de fecha se compara como fecha."""
    if dtype is not None and dtype.is_temporal() and isinstance(f.value, str) and f.op != "contains":
        try:
            d = datetime.fromisoformat(f.value)
        except ValueError:
            return f.value
        return d if dtype == pl.Datetime else d.date()
    return f.value


def _filter_expr(f: Filter, dtype: pl.DataType | None = None) -> pl.Expr:
    col = pl.col(f.column)
    f = f.model_copy(update={"value": _filter_value(f, dtype)})
    match f.op:
        case "==": return col == f.value
        case "!=": return col != f.value
        case ">": return col > f.value
        case ">=": return col >= f.value
        case "<": return col < f.value
        case "<=": return col <= f.value
        case "in": return col.is_in(f.value if isinstance(f.value, list) else [f.value])
        case "not_in": return ~col.is_in(f.value if isinstance(f.value, list) else [f.value])
        case "contains": return col.cast(pl.Utf8).str.contains(str(f.value), literal=True)
    raise AssertionError(f.op)


_BUCKET = {"day": "1d", "week": "1w", "month": "1mo", "quarter": "1q", "year": "1y"}
_AGG = {
    "sum": lambda c: pl.col(c).sum(),
    "mean": lambda c: pl.col(c).mean(),
    "median": lambda c: pl.col(c).median(),
    "min": lambda c: pl.col(c).min(),
    "max": lambda c: pl.col(c).max(),
}


def _histogram(df: pl.DataFrame, col: str, bins: int) -> pl.DataFrame:
    s = df[col].drop_nulls().cast(pl.Float64)
    lo, hi = s.min(), s.max()
    width = (hi - lo) / bins or 1.0
    idx = ((s - lo) / width).floor().cast(pl.Int64).clip(0, bins - 1)
    counts = idx.value_counts().sort(idx.name)
    full = pl.DataFrame({idx.name: range(bins)}).join(counts, on=idx.name, how="left").fill_null(0)
    labels = [f"{lo + i * width:.3g}–{lo + (i + 1) * width:.3g}" for i in range(bins)]
    return pl.DataFrame({col: labels, "count": full["count"]})


def profile_table(kind: str, df: pl.DataFrame) -> pl.DataFrame:
    """Propiedades del dataset como tabla (una fila por columna): para graficar nulos o valores distintos por columna."""
    if kind == "nulos":
        vals = list(df.null_count().row(0))
    elif kind == "distintos":
        vals = [df[c].n_unique() for c in df.columns]
    else:
        raise DataError(f"Vista desconocida: {kind!r}")
    return pl.DataFrame({"columna": df.columns, kind: vals})


def prepare(spec: ChartSpec, df: pl.DataFrame, sample: bool = True) -> pl.DataFrame:
    """Devuelve una tabla con columnas [x, (group), *y] ya filtrada/agrupada.

    Tras esto, ``y_columns(spec)`` dice cómo se llaman las columnas de valores
    (p. ej. 'count' cuando aggregate='count' o en histogramas).
    ``sample=False`` no recorta scatter/líneas enormes (``downsample``): es la tabla completa, la que debe leer el
    código que calcula cifras (facts.py), para que no salgan de una muestra."""
    e, t = spec.encoding, spec.transform
    if spec.analisis is not None:   # el test trabaja sobre la tabla entera (stats/ elige columnas y filtra nulos)
        return df
    if spec.view:   # propiedades del dataset: la tabla es el perfil, no los datos
        df = profile_table(spec.view, df)
    needed = [c for c in [e.x, e.group, e.size, *e.y] if c] + [f.column for f in t.filters]
    _require_columns(df, needed)

    for f in t.filters:
        df = df.filter(_filter_expr(f, df.schema.get(f.column)))
    if df.is_empty():
        raise DataError("Tras aplicar los filtros no queda ninguna fila.")

    if spec.type == "histogram":
        _require_numeric(df, [e.x])
        return _histogram(df, e.x, t.bins)

    if t.time_bucket:
        if not df[e.x].dtype.is_temporal():
            raise DataError(f"time_bucket necesita que '{e.x}' sea fecha (es {df[e.x].dtype}).")
        df = df.with_columns(pl.col(e.x).dt.truncate(_BUCKET[t.time_bucket]))

    keys = [e.x] + ([e.group] if e.group else [])
    if t.aggregate == "count":
        df = df.group_by(keys, maintain_order=True).agg(pl.len().alias("count"))
    elif t.aggregate:
        _require_numeric(df, e.y)
        df = df.group_by(keys, maintain_order=True).agg([_AGG[t.aggregate](c) for c in e.y])
    else:
        _require_numeric(df, e.y + ([e.size] if e.size else []))

    ys = y_columns(spec)
    if t.time_bucket or (df[e.x].dtype.is_temporal() and not t.sort):
        df = df.sort(e.x)  # las series temporales siempre en orden cronológico

    # sort + limit operan sobre CATEGORÍAS de x (importante si hay group).
    if t.sort or t.limit:
        order = df.group_by(e.x, maintain_order=True).agg(pl.col(ys[0]).sum().alias("_v"))
        if t.sort:
            by = e.x if t.sort.lstrip("-") == "x" else "_v"
            order = order.sort(by, descending=t.sort.startswith("-"))
        if t.limit:
            order = order.head(t.limit)
        df = order.select(e.x).with_row_index("_o").join(df, on=e.x, how="inner").sort("_o", maintain_order=True).drop("_o")

    return downsample(spec, df) if sample else df


def downsample(spec: ChartSpec, df: pl.DataFrame) -> pl.DataFrame:
    """Solo para DIBUJAR: scatter/líneas con más de ``max_points`` puntos se recortan."""
    t = spec.transform
    if spec.analisis is None and not spec.view and spec.type in ("scatter", "line", "area") and df.height > t.max_points:
        # scatter: muestra aleatoria reproducible; líneas: uno de cada k (conserva la forma).
        df = (
            df.sample(t.max_points, seed=0)
            if spec.type == "scatter"
            else df.gather_every(df.height // t.max_points + 1)
        )
    return df


def y_columns(spec: ChartSpec) -> list[str]:
    if spec.type == "histogram" or spec.transform.aggregate == "count":
        return ["count"]
    return spec.encoding.y
