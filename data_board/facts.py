"""Cifras clave calculadas por código para el [ANALISIS].

Un modelo pequeño lee bien una tabla, pero suma, resta y saca porcentajes mal (y despacio: cada cifra son tokens
de "pensar"). Aquí se calculan de forma exacta los números que casi toda respuesta necesita y se adjuntan a la
tabla de cada gráfico, en una línea:

  categorías (bar/pie)    máximo, mínimo, total, % del máximo, cuántas veces el 1.º al 2.º
  series (fecha/línea)    primero → último (cambio y %), pico y valle con su fecha
  scatter                 correlación de Pearson y n
  histogram               intervalo más frecuente
  con group               grupo con más total y su %

El modelo sigue redactando (el chat no cambia); solo deja de hacer cuentas.

Reglas de integridad:
- Las cifras se calculan sobre la tabla COMPLETA del gráfico (sin el recorte de puntos del dibujo).
- Total, «% del total» y sumar series de varios grupos solo tienen sentido si el agregado es aditivo (sum/count):
  con medias, medianas, mínimos o máximos no se dan.
- Formato de cifras en español (coma decimal), el mismo que usa stats/: Qwen las copia sin reformatear.
  (Idioma fijo por ahora: si el proyecto pasa a varios idiomas, esto debe depender del idioma.)
- Si el primer o el último periodo de una serie agrupada por fecha está incompleto, se avisa.
"""

from __future__ import annotations

import polars as pl

from .data import _filter_expr, y_columns
from .spec import ChartSpec
from .stats.formato import num

_BUCKET = {"day": "1d", "week": "1w", "month": "1mo", "quarter": "1q", "year": "1y"}
_BUCKET_ES = {"day": "día", "week": "semana", "month": "mes", "quarter": "trimestre", "year": "año"}
ADDITIVE = ("sum", "count")


def _n(v) -> str:
    """Cifra para Qwen: 4 cifras significativas, coma decimal (stats.formato.num). Texto/fechas tal cual."""
    if v is None:
        return "—"
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return num(v, 4)
    return str(v)[:40]


def _pct(a: float, b: float) -> str:
    return f"{num(a / b * 100, 3)} %" if b else "—"


def additive(spec: ChartSpec) -> bool:
    """¿Tiene sentido sumar los valores del gráfico (total, % del total)? Con sum/count, en un histograma y en una
    tarta sin agregado (una fila por porción: el propio gráfico ya los presenta como partes de un todo)."""
    agg = spec.transform.aggregate
    return spec.type == "histogram" or agg in ADDITIVE or (spec.type == "pie" and agg is None)


def chart_facts(spec: ChartSpec, df: pl.DataFrame, raw: pl.DataFrame | None = None) -> str:
    """Una línea 'Cifras clave: ...' (vacía si no hay nada fiable que decir). ``df`` es la tabla del gráfico SIN
    recortar; ``raw`` (opcional) los datos originales, para saber si el primer/último periodo está incompleto."""
    try:
        parts = _facts(spec, df, raw)
    except Exception:  # noqa: BLE001 - las cifras son un extra: nunca rompen el turno
        return ""
    return ("Cifras clave (calculadas, exactas): " + "; ".join(parts)) if parts else ""


def incomplete_periods(spec: ChartSpec, raw: pl.DataFrame | None) -> list[str]:
    """Primer/último periodo de una serie con ``time_bucket`` con muchas menos fechas distintas que lo habitual
    (p. ej. diciembre con 3 días cuando los demás meses tienen 30): sus totales no son comparables."""
    t, x = spec.transform, spec.encoding.x
    if raw is None or not t.time_bucket or x not in raw.columns or not raw[x].dtype.is_temporal():
        return []
    df = raw
    for f in t.filters:
        df = df.filter(_filter_expr(f, df.schema.get(f.column)))
    d = (df.select(pl.col(x)).drop_nulls().unique()
         .with_columns(pl.col(x).dt.truncate(_BUCKET[t.time_bucket]).alias("_p"))
         .group_by("_p").agg(pl.len().alias("_n")).sort("_p"))
    if d.height < 3:
        return []
    usual = d["_n"][1:-1].median()
    if not usual or usual < 2:                 # datos de un punto por periodo: no se puede saber
        return []
    out = []
    for i, label in ((0, "primer"), (d.height - 1, "último")):
        n = d["_n"][i]
        if n < 0.6 * usual:
            out.append(f"el {label} {_BUCKET_ES[t.time_bucket]} ({_n(d['_p'][i])}) está INCOMPLETO: {n} fechas "
                       f"distintas frente a ~{_n(usual)} habituales, su valor no es comparable con el resto")
    return out


def _facts(spec: ChartSpec, df: pl.DataFrame, raw: pl.DataFrame | None = None) -> list[str]:
    if df.is_empty():
        return []
    e, t = spec.encoding, spec.type
    x = e.x
    ys = y_columns(spec)

    if t == "histogram":
        y = "count"
        top = df.sort(y, descending=True).row(0, named=True)
        total = df[y].sum()
        return [f"n={_n(total)}", f"intervalo más frecuente {top[x]} ({_n(top[y])} valores, {_pct(top[y], total)})"]

    if t == "scatter":
        y = ys[0]
        d = df.select(pl.col(x).cast(pl.Float64), pl.col(y).cast(pl.Float64)).drop_nulls()
        if d.height < 3:
            return []
        r = d.select(pl.corr(x, y)).item()
        return [f"n={_n(d.height)}", f"correlación de Pearson entre {x} y {y}: r={num(r, 3)}"]

    y = ys[0]
    add = additive(spec)
    agg = spec.transform.aggregate
    out: list[str] = []
    if not add:
        out.append(f"valores = {agg or 'valor por fila'} de {y}: no se suman (sin total ni porcentajes)")
    if e.group:
        if add:  # varias series: quién pesa más en total
            g = df.group_by(e.group).agg(pl.col(y).sum()).sort(y, descending=True)
            total = g[y].sum()
            top = g.row(0, named=True)
            out.append(f"{g.height} grupos de {e.group}; el mayor es {top[e.group]} con {_n(top[y])} "
                       f"({_pct(top[y], total)} del total)")
            df = df.group_by(x, maintain_order=True).agg(pl.col(y).sum())
        else:   # medias/medianas por grupo: nunca se suman entre grupos; máximo y mínimo por celda
            vals = df[y]
            if vals.drop_nulls().is_empty():
                return out
            hi, lo = df.row(vals.arg_max(), named=True), df.row(vals.arg_min(), named=True)
            out.append(f"{df[e.group].n_unique()} grupos de {e.group}")
            out.append(f"máximo {_n(hi[x])} · {hi[e.group]} = {_n(hi[y])}")
            out.append(f"mínimo {_n(lo[x])} · {lo[e.group]} = {_n(lo[y])}")
            return out + incomplete_periods(spec, raw)

    vals = df[y]
    if vals.drop_nulls().is_empty():
        return out
    series = df[x].dtype.is_temporal() or (t in ("line", "area") and spec.transform.sort in (None, "x", "-x"))
    imax, imin = vals.arg_max(), vals.arg_min()
    xmax, xmin = df[x][imax], df[x][imin]
    total = vals.sum()
    nonneg = (vals.drop_nulls() >= 0).all()

    if series and df.height >= 2:
        first, last = df.row(0, named=True), df.row(df.height - 1, named=True)
        a, b = first[y], last[y]
        change = (b - a) if a is not None and b is not None else None
        rel = f" ({'+' if change >= 0 else ''}{_pct(change, abs(a))})" if change is not None and a else ""
        out.append(f"{df.height} puntos de {_n(first[x])} a {_n(last[x])}")
        out.append(f"primero {_n(a)} → último {_n(b)}: cambio {'+' if (change or 0) >= 0 else ''}{_n(change)}{rel}")
        out.append(f"pico {_n(vals[imax])} en {_n(xmax)}; valle {_n(vals[imin])} en {_n(xmin)}")
        out.append(f"media de los puntos {_n(vals.mean())}")
        return out + incomplete_periods(spec, raw)

    out.append(f"{df.height} categorías de {x}")
    share = f" ({_pct(vals[imax], total)} de lo mostrado)" if add and nonneg and total else ""
    out.append(f"máximo {_n(xmax)} = {_n(vals[imax])}{share}")
    out.append(f"mínimo {_n(xmin)} = {_n(vals[imin])}")
    if add and nonneg:
        out.append(f"total mostrado {_n(total)}")
    if df.height >= 2:
        second = vals.sort(descending=True)[1]
        if second and second > 0 and vals[imax] > 0:
            out.append(f"el 1.º es {num(vals[imax] / second, 3)} veces el 2.º")
    return out
