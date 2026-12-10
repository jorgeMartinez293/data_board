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
"""

from __future__ import annotations

import polars as pl

from .data import y_columns
from .spec import ChartSpec


def _n(v) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        if v.is_integer() and abs(v) < 1e15:
            return str(int(v))
        return f"{v:.2f}" if abs(v) >= 1 else f"{v:.4g}"
    return str(v)[:40]


def _pct(a: float, b: float) -> str:
    return f"{a / b * 100:.1f}%" if b else "—"


def chart_facts(spec: ChartSpec, df: pl.DataFrame) -> str:
    """Una línea 'Cifras clave: ...' (vacía si no hay nada fiable que decir)."""
    try:
        parts = _facts(spec, df)
    except Exception:  # noqa: BLE001 - las cifras son un extra: nunca rompen el turno
        return ""
    return ("Cifras clave (calculadas, exactas): " + "; ".join(parts)) if parts else ""


def _facts(spec: ChartSpec, df: pl.DataFrame) -> list[str]:
    if df.is_empty():
        return []
    e, t = spec.encoding, spec.type
    x = e.x
    ys = y_columns(spec)

    if t == "histogram":
        y = "count"
        top = df.sort(y, descending=True).row(0, named=True)
        total = df[y].sum()
        return [f"n={total}", f"intervalo más frecuente {top[x]} ({top[y]} valores, {_pct(top[y], total)})"]

    if t == "scatter":
        y = ys[0]
        d = df.select(pl.col(x).cast(pl.Float64), pl.col(y).cast(pl.Float64)).drop_nulls()
        if d.height < 3:
            return []
        r = d.select(pl.corr(x, y)).item()
        return [f"n={d.height}", f"correlación de Pearson entre {x} y {y}: r={_n(r)}"]

    y = ys[0]
    out: list[str] = []
    if e.group:  # varias series: quién pesa más en total
        g = df.group_by(e.group).agg(pl.col(y).sum()).sort(y, descending=True)
        total = g[y].sum()
        top = g.row(0, named=True)
        out.append(f"{g.height} grupos de {e.group}; el mayor es {top[e.group]} con {_n(top[y])} ({_pct(top[y], total)} del total)")
        df = df.group_by(x, maintain_order=True).agg(pl.col(y).sum())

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
        out.append(f"media {_n(vals.mean())}")
        return out

    out.append(f"{df.height} categorías de {x}")
    share = f" ({_pct(vals[imax], total)} de lo mostrado)" if nonneg and total else ""
    out.append(f"máximo {_n(xmax)} = {_n(vals[imax])}{share}")
    out.append(f"mínimo {_n(xmin)} = {_n(vals[imin])}")
    if nonneg:
        out.append(f"total mostrado {_n(total)}")
    if df.height >= 2:
        second = vals.sort(descending=True)[1]
        if second and second > 0 and vals[imax] > 0:
            out.append(f"el 1.º es {vals[imax] / second:.2f} veces el 2.º")
    return out
