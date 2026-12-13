"""Consultas bajo demanda: el modelo pide RESÚMENES, nunca filas.

Con un CSV enorme el contexto no da para verlo, ni falta hace: Polars calcula sobre el fichero completo y el
modelo solo recibe una tabla pequeña (con presupuesto de caracteres). Es la "capa 2" de la ingesta:

  capa 1  perfil compacto en el prompt de sistema (profile.py): columnas, tipos, rangos, categorías
  capa 2  consultas (este módulo): describe / top / agg / corr / missing / quantiles / sample / quality
  capa 3  los gráficos (builder): ya vienen agregados

Cada consulta devuelve texto corto. Nada aquí lanza: un error se convierte en una línea de texto, para que
el modelo (o el usuario) vea qué falló sin romper el turno.
"""

from __future__ import annotations

from typing import Any

import polars as pl

from .profile import Dataset
from .stats.formato import num

OPS = ["describe", "top", "agg", "corr", "missing", "unique", "quantiles", "sample", "quality"]
AGGS = ["sum", "mean", "median", "count", "min", "max"]
MAX_QUERIES = 4
RESULT_CHARS = 1600       # tope por consulta
BUDGET_CHARS = 5200       # tope por turno (~1500 tokens)
MAX_COLS_DESCRIBE = 12
ENUM_LIMIT = 150          # por encima, el esquema no lista columnas (sería enorme) y se valida después


def _enum(names: list[str]) -> dict:
    return {"type": "string", "enum": names} if 0 < len(names) <= ENUM_LIMIT else {"type": "string"}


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
        }, "required": ["op"], "additionalProperties": False},
    }


def _fmt(v: Any) -> str:
    """4 cifras significativas y coma decimal, como stats/ y facts.py (Qwen copia, no reformatea).
    Formato español fijo por ahora: si el proyecto pasa a varios idiomas, debe depender de él."""
    if v is None:
        return "—"
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return num(v, 4)
    return str(v)[:40]


def _table(df: pl.DataFrame, limit_rows: int = 20) -> str:
    head = df.head(limit_rows)
    lines = [" | ".join(head.columns)]
    lines += [" | ".join(_fmt(v) for v in row) for row in head.iter_rows()]
    if df.height > limit_rows:
        lines.append(f"… ({df.height} filas en total)")
    return "\n".join(lines)


def _need(ds: Dataset, col: Any) -> str:
    if col not in ds.df.columns:
        raise ValueError(f"la columna {col!r} no existe")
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
            rows.append({"col": c, "n": n - nulls, "nulos": nulls, "media": s.mean(), "desv": s.std(), "min": s.min(),
                         "p25": qs[0], "mediana": qs[1], "p75": qs[2], "max": s.max(),
                         "asimetría": s.skew() if n - nulls > 2 else None})
        else:
            vc = s.drop_nulls().cast(pl.Utf8).value_counts(sort=True).head(3)
            top = ", ".join(f"{v}({k})" for v, k in zip(vc[c].to_list(), vc["count"].to_list()))
            rows.append({"col": c, "n": n - nulls, "nulos": nulls, "distintos": s.n_unique(), "min": s.min() if s.dtype.is_temporal() else None,
                         "max": s.max() if s.dtype.is_temporal() else None, "top": top})
    return "describe\n" + _rows_to_text(rows)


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
    return f"top {c} ({vc.height} valores distintos)\n" + _table(out)


def _agg(ds: Dataset, q: dict) -> str:
    by, n = _need(ds, q.get("by")), int(q.get("n") or 10)
    agg = q.get("agg") or ("count" if not q.get("col") else "sum")
    if agg == "count" or not q.get("col"):
        res = ds.df.group_by(by).agg(pl.len().alias("count"))
        key, label = "count", "count"
    else:
        c = _need(ds, q["col"])
        if not ds.df[c].dtype.is_numeric():
            raise ValueError(f"{c!r} no es numérica")
        res = ds.df.group_by(by).agg(getattr(pl.col(c), agg)().alias(f"{agg}_{c}"))
        key, label = f"{agg}_{c}", f"{agg} de {c}"
    res = res.sort(key, descending=True, nulls_last=True)
    return f"{label} por {by} ({res.height} grupos, mayores primero)\n" + _table(res.head(n), n)


def _corr(ds: Dataset, q: dict) -> str:
    cols = [c for c in (q.get("cols") or ds.by_kind("numeric")) if c in ds.df.columns][:8]
    if len(cols) < 2:
        raise ValueError("hacen falta al menos 2 columnas numéricas")
    d = ds.df.select(cols).drop_nulls()
    # pl.corr por pares (la matriz completa de Polars exige numpy, que no hace falta instalar)
    vals = d.select([pl.corr(a, b).alias(f"{i}_{j}") for i, a in enumerate(cols) for j, b in enumerate(cols)]).row(0)
    m = pl.DataFrame({"": cols, **{c: [round(vals[i * len(cols) + j] or 0, 2) for i in range(len(cols))] for j, c in enumerate(cols)}})
    return "correlación de Pearson\n" + _table(m, 8)


def _missing(ds: Dataset, q: dict) -> str:
    n = ds.df.height or 1
    nulls = ds.df.null_count().row(0)
    rows = sorted(((c, k) for c, k in zip(ds.df.columns, nulls) if k), key=lambda t: -t[1])[:15]
    if not rows:
        return "nulos: ninguna columna tiene valores vacíos"
    return "nulos por columna\n" + "\n".join(f"{c} | {k} | {num(k / n * 100, 3)} %" for c, k in rows)


def _unique(ds: Dataset, q: dict) -> str:
    rows = sorted(((c, ds.df[c].n_unique()) for c in ds.df.columns), key=lambda t: -t[1])[:30]
    return "valores distintos por columna\n" + "\n".join(f"{c} | {k}" for c, k in rows)


def _quantiles(ds: Dataset, q: dict) -> str:
    c = _need(ds, q.get("col"))
    s = ds.df[c]
    if not s.dtype.is_numeric():
        raise ValueError(f"{c!r} no es numérica")
    ps = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
    return f"cuantiles de {c}\n" + " | ".join(f"p{round(p * 100)}={_fmt(s.quantile(p))}" for p in ps)


def _sample(ds: Dataset, q: dict) -> str:
    n = min(int(q.get("n") or 3), 5)
    df = ds.df.sample(min(n, ds.df.height), seed=0) if ds.df.height else ds.df
    cols = df.columns[:14]
    return f"muestra de {n} filas" + (f" (primeras 14 de {len(df.columns)} columnas)" if len(df.columns) > 14 else "") + "\n" + _table(df.select(cols), n)


def _quality(ds: Dataset, q: dict) -> str:
    from .quality import quality_text  # import tardío: quality importa profile, como este módulo

    return quality_text(ds)


_RUN = {"describe": _describe, "top": _top, "agg": _agg, "corr": _corr, "missing": _missing, "unique": _unique, "quantiles": _quantiles,
        "sample": _sample, "quality": _quality}


def run_queries(ds: Dataset, queries: list[dict] | None, budget: int = BUDGET_CHARS) -> list[str]:
    """Ejecuta las consultas (sobre TODOS los datos) y devuelve textos que caben en ``budget`` caracteres."""
    out, used = [], 0
    for q in (queries or [])[:MAX_QUERIES]:
        if not isinstance(q, dict) or q.get("op") not in _RUN:
            continue
        try:
            text = _RUN[q["op"]](ds, q)
        except Exception as exc:  # noqa: BLE001 - cualquier fallo se cuenta como texto
            text = f"{q['op']}: no se pudo calcular ({str(exc)[:160]})"
        if len(text) > RESULT_CHARS:
            text = text[:RESULT_CHARS].rsplit("\n", 1)[0] + "\n… (recortado)"
        if used + len(text) > budget:
            out.append("(presupuesto de contexto agotado: consultas restantes omitidas)")
            break
        used += len(text)
        out.append("## consulta " + text)
    return out
