"""The rows a test, a model or a query is about: the same filters a chart takes, resolved against the real columns.

`resolve` runs once, when the plan is read: values are corrected ("spain" -> "Spain") and the result, plain JSON, stays in
the request as "filtros", so reopening a chart computes the same thing. `rows_of` applies it just before computing.
"""

from __future__ import annotations

import json
from typing import Any

import polars as pl

from .checks import norm
from .data import _filter_expr
from .spec import Filter


def resolve(ds, filters: Any) -> list[dict]:
    """[{"col","op","value"}] as the model writes it -> [{"column","op","value"}]. Two "==" on one column mean either of
    them: nobody asks for the rows that are Austin and Dallas at the same time."""
    from .template import _coerce

    out: list[dict] = []
    for f in filters if isinstance(filters, list) else []:
        if isinstance(f, dict) and "column" in f:
            out.append(f)                                      # already resolved
            continue
        if not isinstance(f, dict) or "col" not in f:
            continue
        op, raw = f.get("op", "=="), f.get("value")
        values = [_coerce(ds, f["col"], v, "==" if op == "in" else op) for v in (raw if isinstance(raw, list) else [raw])]
        same = next((o for o in out if o["column"] == f["col"] and o["op"] in ("==", "in")), None)
        if op in ("==", "in") and same:
            same.update(op="in", value=[*(same["value"] if same["op"] == "in" else [same["value"]]), *values])
        elif op in ("==", "in") and len(values) > 1:
            out.append({"column": f["col"], "op": "in", "value": values})
        else:
            out.append({"column": f["col"], "op": op, "value": values[0]})
    return out


def share(plan: dict, text: str) -> None:
    """"Which group does better in Maths?": a filter whose value the question names, written in one part of the plan only,
    also holds for its charts, tests and model. Otherwise the test of all the subjects is told as the one of Maths."""
    def items(*keys) -> list[dict]:
        found = [plan.get(k) for k in keys]
        return [x for v in found for x in (v if isinstance(v, list) else [v]) if isinstance(x, dict)]

    said: dict[str, list[dict]] = {}
    for f in (f for it in items("charts", "stats", "model", "queries") for f in it.get("filters") or [] if isinstance(f, dict)):
        same = said.setdefault(str(f.get("col")), [])
        if f not in same:
            same.append(f)
    for col, filters in said.items():
        f = filters[0]
        if len(filters) > 1 or f.get("op", "==") != "==" or len(norm(f.get("value"))) < 3 or norm(f["value"]) not in norm(text):
            continue
        for it in items("charts", "stats", "model"):
            if f'"{col}"' not in json.dumps(it, ensure_ascii=False):      # it neither filters nor compares that column
                it["filters"] = [*(it.get("filters") or []), dict(f)]


def problems(ds, plan: dict) -> list[str]:
    """Filters of `stats`, `model` and `queries` that name a value the column does not have. The model corrects them."""
    out = []
    for key in ("stats", "model", "queries"):
        items = plan.get(key)
        for it in items if isinstance(items, list) else [items]:
            if isinstance(it, dict) and it.get("filters"):
                try:
                    if not keep(ds.df, resolve(ds, it["filters"])).height:
                        out.append(f"{key}: no row meets the filters {it['filters']}")
                except (ValueError, KeyError, TypeError, pl.exceptions.PolarsError) as exc:
                    out.append(f"{key}: {exc}")
    return out


def keep(df: pl.DataFrame, filters: list[dict]) -> pl.DataFrame:
    for f in filters:
        if f["column"] not in df.columns:
            raise ValueError(f"column {f['column']!r} does not exist")
        df = df.filter(_filter_expr(Filter(**f), df.schema[f["column"]]))
    return df


def words(filters: list[dict]) -> str:
    """city = Houston and year >= 2010"""
    said = {"==": "=", "in": "="}
    return ", ".join(f"{f['column']} {said.get(f['op'], f['op'])} "
                     + (" | ".join(map(str, f["value"])) if isinstance(f["value"], list) else str(f["value"])) for f in filters)


def year_as_date(df: pl.DataFrame, col: str | None) -> pl.DataFrame:
    """A date written as a number: 2016, or 2000.083 (year and twelfths, as statistics offices do)."""
    if col not in df.columns or not df[col].dtype.is_numeric() or not df.height:
        return df
    v = df[col].cast(pl.Float64)
    twelfths = (v - v.floor()) * 12
    if v.drop_nulls().is_empty() or not (1000 <= v.min() and v.max() < 2200) or (twelfths - twelfths.round()).abs().max() > 0.06:
        return df
    months = (v * 12).round().cast(pl.Int64)
    return df.with_columns(pl.date(months // 12, months % 12 + 1, 1).alias(col))


def titled(title: str | None, request: dict) -> str | None:
    return f"{title} ({words(request['filtros'])})" if title and request.get("filtros") else title


def rows_of(df: pl.DataFrame, request: dict) -> tuple[pl.DataFrame, dict, str]:
    """(the rows, the request without "filtros", the notice for the result card)."""
    filters = request.get("filtros") or []
    sub = year_as_date(keep(df, filters), request.get("fecha"))
    note = f"Solo las filas con {words(filters)} ({sub.height} de {df.height})." if filters else ""
    return sub, {k: v for k, v in request.items() if k != "filtros"}, note
