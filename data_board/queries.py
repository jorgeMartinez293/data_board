"""Consultas bajo demanda: el modelo pide RESÚMENES, nunca filas.

Con un CSV enorme el contexto no da para verlo, ni falta hace: Polars calcula sobre el fichero completo y el
modelo solo recibe una tabla pequeña (con presupuesto de caracteres). Es la "capa 2" de la ingesta:

  capa 1  perfil compacto en el prompt de sistema (profile.py): columnas, tipos, rangos, categorías
  capa 2  consultas (este módulo): describe / top / agg / corr / missing / quantiles / sample / quality /
          calc (una fórmula con un solo valor)
  capa 3  los gráficos (builder): ya vienen agregados

Cada consulta devuelve texto corto. Nada aquí lanza: un error se convierte en una línea de texto, para que
el modelo (o el usuario) vea qué falló sin romper el turno.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

import polars as pl

from . import subset
from .formulas import calculate
from .profile import Dataset
from .protocol.computed import calc
from .protocol.numbers import num

OPS = ["describe", "top", "agg", "corr", "missing", "unique", "quantiles", "sample", "quality", "calc"]
AGGS = ["sum", "mean", "median", "count", "min", "max"]
MAX_QUERIES = 4
RESULT_CHARS = 1600       # tope por consulta
BUDGET_CHARS = 5200       # tope por turno (~1500 tokens)
MAX_COLS_DESCRIBE = 12
MAX_GROUPS = 50            # a category with more values than this says nothing in a ranking of columns
ENUM_LIMIT = 150          # por encima, el esquema no lista columnas (sería enorme) y se valida después


def _enum(names: list[str]) -> dict:
    return {"type": "string", "enum": names} if 0 < len(names) <= ENUM_LIMIT else {"type": "string"}


def filters_schema(cols: list[str]) -> dict:
    return {"type": "array", "maxItems": 2, "items": {"type": "object", "properties": {
        "col": _enum(cols), "op": {"type": "string", "enum": ["==", "!=", ">", ">=", "<", "<=", "contains"]},
        "value": {"type": "string"}}, "required": ["col", "op", "value"], "additionalProperties": False}}


def query_schema(ds: Dataset) -> dict:
    cols = [c.name for c in ds.columns]
    return {
        "type": "array", "maxItems": MAX_QUERIES,
        "items": {"type": "object", "properties": {
            "op": {"type": "string", "enum": OPS},
            "col": _enum(cols),
            "by": _enum(cols),
            "agg": {"type": "string", "enum": AGGS},
            "n": {"type": "integer", "minimum": 1, "maximum": 15},
            "cols": {"type": "array", "maxItems": 8, "items": _enum(ds.by_kind("numeric"))},
            "name": {"type": "string", "maxLength": 40}, "formula": {"type": "string", "maxLength": 300},
            "filters": filters_schema(cols),
        }, "required": ["op"], "additionalProperties": False},
    }


def _fmt(v: Any) -> str:
    """4 cifras significativas, como facts.py (el modelo copia, no reformatea)."""
    if v is None:
        return "-"
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return num(v, 4)
    return str(v)[:40]


def _table(df: pl.DataFrame, limit_rows: int = 20) -> str:
    head = df.head(limit_rows)
    lines = [" | ".join(head.columns)]
    lines += [" | ".join(_fmt(v) for v in row) for row in head.iter_rows()]
    if df.height > limit_rows:
        lines.append(f"... ({df.height} rows in total)")
    return "\n".join(lines)


def _need(ds: Dataset, col: Any) -> str:
    if col not in ds.df.columns:
        raise ValueError(f"column {col!r} does not exist")
    return col


def _describe(ds: Dataset, q: dict) -> str:
    df = ds.df
    if q.get("col"):
        cols = [_need(ds, q["col"])]
    else:
        cols = ds.by_kind("numeric")[:MAX_COLS_DESCRIBE] or [c.name for c in ds.columns[:MAX_COLS_DESCRIBE]]
    rows = []
    for c in cols:
        s = df[c]
        n, nulls = s.len(), s.null_count()
        if s.dtype.is_numeric():
            qs = [s.quantile(p) for p in (0.25, 0.5, 0.75)]
            rows.append({"col": c, "n": n - nulls, "nulls": nulls, "mean": s.mean(), "sd": s.std(), "min": s.min(),
                         "q1": qs[0], "median": qs[1], "q3": qs[2], "max": s.max(),
                         "range": s.max() - s.min() if n > nulls and s.dtype != pl.Boolean else None,
                         "skewness": s.skew() if n - nulls > 2 else None,
                         "excess kurtosis": s.kurtosis() if n - nulls > 3 else None, "mode": _mode(s)})
        else:
            vc = s.drop_nulls().cast(pl.Utf8).value_counts(sort=True).head(3)
            top = ", ".join(f"{v}({k})" for v, k in zip(vc[c].to_list(), vc["count"].to_list()))
            rows.append({"col": c, "n": n - nulls, "nulls": nulls, "distinct": s.n_unique(), "min": s.min() if s.dtype.is_temporal() else None,
                         "max": s.max() if s.dtype.is_temporal() else None, "most frequent": top,
                         **({"mean": _hms(s.mean()), "median": _hms(s.median())} if s.dtype == pl.Time and n > nulls else {})})
    where = _where(ds, cols[0]) if q.get("col") and df[cols[0]].dtype.is_numeric() else ""
    return "describe\n" + _rows_to_text(rows) + where


def _hms(t: Any) -> str:
    return t.strftime("%H:%M:%S")


def _where(ds: Dataset, col: str) -> str:
    """When, or to whom, the minimum and the maximum belong: dates, years and the text columns that tell rows apart."""
    year = [c.name for c in ds.columns if c.kind == "numeric" and re.fullmatch(r"year|a[ñn]o", c.name, re.I)]
    texts = sorted((c.name for c in ds.columns if c.kind not in ("numeric", "date") and ds.df[c.name].n_unique() > 2),
                   key=lambda n: -ds.df[n].n_unique())[:2]
    labels = [n for n in [*ds.by_kind("date")[:1], *year[:1], *texts] if n != col]
    out = []
    for name, value in (("min", ds.df[col].min()), ("max", ds.df[col].max())):
        rows = ds.df.filter(pl.col(col) == value).select(labels) if labels and value is not None else None
        if rows is not None and 1 <= rows.height <= 3:
            out.append(f"\n{name} {_fmt(value)} is at: " + "; ".join(", ".join(f"{k} {_fmt(v)}" for k, v in r.items()) for r in rows.to_dicts()))
    return "".join(out)


def _mode(s: pl.Series) -> str | None:
    """The most repeated value with its count; nothing when hardly any value repeats (a continuous column)."""
    vc = s.drop_nulls().value_counts(sort=True)
    if not vc.height or vc["count"][0] < max(2, 0.01 * s.len()):
        return None
    return f"{_fmt(vc[s.name][0])} ({vc['count'][0]} times)"


def _rows_to_text(rows: list[dict]) -> str:
    keys: list[str] = []
    for r in rows:
        for k in r:
            if k not in keys and any(x.get(k) is not None for x in rows):
                keys.append(k)
    out = [" | ".join(keys)]
    out += [" | ".join(_fmt(r.get(k)) for k in keys) for r in rows]
    return "\n".join(out)


def _top(ds: Dataset, q: dict) -> str:
    c, n = _need(ds, q.get("col")), int(q.get("n") or 8)
    total = ds.df.height
    vc = ds.df[c].drop_nulls().cast(pl.Utf8).value_counts(sort=True)
    out = vc.head(n).with_columns((pl.col("count") / total * 100).round(1).alias("%"))
    return f"top {c} ({vc.height} distinct values)\n" + _table(out)


def _agg(ds: Dataset, q: dict) -> str:
    by, n = _need(ds, q.get("by")), int(q.get("n") or 10)
    agg = q.get("agg") or ("count" if not q.get("col") else "sum")
    if agg == "count" or not q.get("col"):
        res = ds.df.group_by(by).agg(pl.len().alias("count"))
        key, label = "count", "count"
    else:
        c = _need(ds, q["col"])
        if not ds.df[c].dtype.is_numeric():
            raise ValueError(f"{c!r} is not numeric")
        res = ds.df.group_by(by).agg(getattr(pl.col(c), agg)().alias(f"{agg}_{c}"))
        key, label = f"{agg}_{c}", f"{agg} of {c}"
    res = res.sort(key, descending=True, nulls_last=True)
    return f"{label} by {by} ({res.height} groups, largest first)\n" + _table(res.head(n), n)


def _ranking(ds: Dataset, col: str) -> str:
    """Every column against one: Pearson r with numbers, eta (0 to 1, how much the groups separate it) with categories."""
    found = []
    for c in ds.columns:
        pair = ds.df.select(pl.col(col).cast(pl.Float64).alias("y"), pl.col(c.name).alias("x")).drop_nulls()
        if c.name == col or c.kind == "date" or pair.height < 3:
            continue
        if c.kind == "numeric":
            r, how = pair.select(pl.corr("x", "y")).item(), "r"
        elif 2 <= pair["x"].n_unique() <= MAX_GROUPS:
            means = pair.select(pl.col("y").mean().over("x"))["y"]
            total = pair["y"].var()
            r, how = ((means.var() / total) ** 0.5 if total else None), "eta"
        else:
            continue
        if r is not None and r == r:
            found.append((abs(r), f"{c.name} | {how} = {num(r, 3)}"))
    found.sort(key=lambda t: -t[0])
    return (f"columns ordered by the strength of their relation with {col} (r: Pearson, with its sign; eta: 0 to 1, for "
            f"categories). {len(found)} columns\n" + "\n".join(t for _, t in found[:12]))


def _corr(ds: Dataset, q: dict) -> str:
    if q.get("col") in ds.by_kind("numeric") and len(q.get("cols") or []) < 2:
        return _ranking(ds, q["col"])
    cols = [c for c in (q.get("cols") or ds.by_kind("numeric")) if c in ds.df.columns][:8]
    if len(cols) < 2:
        raise ValueError("at least 2 numeric columns are needed")
    d = ds.df.select(cols).drop_nulls()
    # pl.corr por pares (la matriz completa de Polars exige numpy, que no hace falta instalar)
    vals = d.select([pl.corr(a, b).alias(f"{i}_{j}") for i, a in enumerate(cols) for j, b in enumerate(cols)]).row(0)
    m = pl.DataFrame({"": cols, **{c: [round(vals[i * len(cols) + j] or 0, 2) for i in range(len(cols))] for j, c in enumerate(cols)}})
    return "Pearson correlation\n" + _table(m, 8)


def _missing(ds: Dataset, q: dict) -> str:
    n = ds.df.height or 1
    nulls = ds.df.null_count().row(0)
    rows = sorted(((c, k) for c, k in zip(ds.df.columns, nulls) if k), key=lambda t: -t[1])[:15]
    if not rows:
        return "nulls: no column has empty values"
    return "nulls per column\n" + "\n".join(f"{c} | {k} | {num(k / n * 100, 3)}%" for c, k in rows)


def _unique(ds: Dataset, q: dict) -> str:
    rows = sorted(((c, ds.df[c].n_unique()) for c in ds.df.columns), key=lambda t: -t[1])[:30]
    return "distinct values per column\n" + "\n".join(f"{c} | {k}" for c, k in rows)


def _quantiles(ds: Dataset, q: dict) -> str:
    c = _need(ds, q.get("col"))
    s = ds.df[c]
    if not s.dtype.is_numeric():
        raise ValueError(f"{c!r} is not numeric")
    ps = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
    return f"quantiles of {c}\n" + " | ".join(f"p{round(p * 100)}={_fmt(s.quantile(p))}" for p in ps)


def _sample(ds: Dataset, q: dict) -> str:
    n = min(int(q.get("n") or 3), 5)
    df = ds.df.sample(min(n, ds.df.height), seed=0) if ds.df.height else ds.df
    cols = df.columns[:14]
    return f"sample of {n} rows" + (f" (first 14 of {len(df.columns)} columns)" if len(df.columns) > 14 else "") + "\n" + _table(df.select(cols), n)


def _quality(ds: Dataset, q: dict) -> str:
    from .quality import quality_text  # import tardío: quality importa profile, como este módulo

    return quality_text(ds)


def _narrow(ds: Dataset, filters: Any) -> tuple[Dataset, str]:
    """The rows the query is about, with the same filters a chart takes, and a line that says so."""
    flt = [f for f in filters if isinstance(f, dict) and f.get("col")] if isinstance(filters, list) else []
    if not flt:
        return ds, ""
    resolved = subset.resolve(ds, flt)
    df, said = subset.keep(ds.df, resolved), subset.words(resolved)
    if not df.height:
        raise ValueError(f"no row has {said}")
    return replace(ds, df=df), f"\n(only the {df.height} of {ds.df.height} rows with {said})"


_RUN = {"describe": _describe, "top": _top, "agg": _agg, "corr": _corr, "missing": _missing, "unique": _unique, "quantiles": _quantiles,
        "sample": _sample, "quality": _quality, "calc": calc}


def run_queries(ds: Dataset, queries: list[dict] | None, budget: int = BUDGET_CHARS) -> list[str]:
    """Ejecuta las consultas (sobre TODOS los datos) y devuelve textos que caben en ``budget`` caracteres."""
    out, used = [], 0
    for q in (queries or [])[:MAX_QUERIES]:
        if not isinstance(q, dict) or q.get("op") not in _RUN:
            continue
        try:
            only, note = _narrow(ds, q.get("filters"))
            text = _RUN[q["op"]](only, q) + note
        except Exception as exc:  # noqa: BLE001 - cualquier fallo se cuenta como texto
            text = f"{q['op']}: could not be computed ({str(exc)[:160]})"
        if len(text) > RESULT_CHARS:
            text = text[:RESULT_CHARS].rsplit("\n", 1)[0] + "\n... (cut)"
        if used + len(text) > budget:
            out.append("(context budget used up: remaining queries skipped)")
            break
        used += len(text)
        out.append("## QUERY " + text)
    return out + _gap(ds, queries or [])


def _gap(ds: Dataset, queries: list[dict]) -> list[str]:
    return _gap_of_means(ds, queries) or _gap_of_figures(ds, queries)


def _gap_of_figures(ds: Dataset, queries: list[dict]) -> list[str]:
    """The same formula for two groups ("% of attendance at weddings and at company events"): how far apart they are."""
    asked = [q for q in queries[:MAX_QUERIES] if isinstance(q, dict) and q.get("op") == "calc" and not q.get("filters")]
    shapes = {re.sub(r"\"[^\"]*\"|'[^']*'", '""', str(q.get("formula"))) for q in asked}
    if len(asked) != 2 or len(shapes) != 1 or asked[0].get("formula") == asked[1].get("formula"):
        return []
    a, b = (calculate(ds.df, str(q["formula"])) for q in asked)
    if not all(r["ok"] and isinstance(r["value"], (int, float)) and not isinstance(r["value"], bool) for r in (a, b)):
        return []
    return [f"## DIFFERENCE: {asked[0].get('name')} minus {asked[1].get('name')} = {_fmt(a['value'] - b['value'])}"]


def _gap_of_means(ds: Dataset, queries: list[dict]) -> list[str]:
    """"How much warmer was it with AFS than with MLR?" planned as the two means: the model must not subtract, so the
    difference is worked out here."""
    asked = [q for q in queries[:MAX_QUERIES] if isinstance(q, dict) and q.get("op") == "describe" and q.get("filters")]
    if len(asked) != 2 or asked[0].get("col") != asked[1].get("col") or asked[0].get("col") not in ds.by_kind("numeric"):
        return []
    try:
        (a, said_a), (b, said_b) = (_narrow(ds, q["filters"]) for q in asked)
    except Exception:  # noqa: BLE001 - the query itself already says what failed
        return []
    x, y = (d.df[asked[0]["col"]].mean() for d in (a, b))
    if x is None or y is None or said_a == said_b:
        return []
    first, second = (s.split(" rows with ", 1)[-1].rstrip(")") for s in (said_a, said_b))
    return [f"## DIFFERENCE of the means of {asked[0]['col']}: {first} {_fmt(x)} minus {second} {_fmt(y)} = {_fmt(x - y)}"
            + (f" ({_fmt((x - y) / abs(y) * 100)}% of the second)" if y else "")]
