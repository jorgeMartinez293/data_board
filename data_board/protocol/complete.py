"""What the plan of the model leaves half done, finished by code: which column to use, count or draw.

Each function mends one situation seen with the real model and says which in its docstring. `complete` runs them all.
"""

from __future__ import annotations

import json
import re

import polars as pl

from ..checks import norm
from ..profile import Dataset
from .language import plain
from .plan import anchor_columns

_CONDITION = re.compile(r"\s*count_if\((.+?)\)\s*(/\s*count\(\s*\)\s*(?:\*\s*100)?)?\s*$", re.I)
_NUMBER_CALL = re.compile(r"^(?:number|numero)\(\s*\[?([^\[\]()]+?)\]?\s*\)$", re.I)


def complete(plan: dict, ds: Dataset, text: str) -> dict:
    """What the plan left half done with its columns; each step says which case it mends."""
    _columns_in_their_place(plan)
    plan = _parts_of_the_date(plan, ds)
    _not_empty(plan, ds)
    plan = count_by_condition(read_figures(plan, ds), [c.name for c in ds.columns])
    _draw_the_new_column(plan, text)
    return _one_against_the_rest(_named_against_the_rest(_pairs(plan, ds), ds, text), ds)


def _columns_in_their_place(plan: dict) -> None:
    """A new column written among the charts or the queries ({"type":"columns","name":"Hour","formula":"hour(date)"})."""
    for key in ("charts", "queries"):
        if not isinstance(items := plan.get(key), list):
            continue
        moved = [x for x in items if isinstance(x, dict) and x.get("formula") and x.get("name")
                 and str(x.get("type") or x.get("op")).lower() in ("column", "columns")]
        if moved:
            plan[key] = [x for x in items if x not in moved]
            plan["columns"] = [*(plan.get("columns") or []), *({"name": x["name"], "formula": x["formula"]} for x in moved)]


_PART = re.compile(r"\s*(hour|weekday|month|month_name|day|quarter)\(\s*\[?([^()\[\]]+?)\]?\s*\)\s*$", re.I)
_CYCLES = {"hour": "hour", "hour_of_day": "hour", "weekday": "weekday", "day_of_week": "weekday", "dayofweek": "weekday"}


def _parts_of_the_date(plan: dict, ds: Dataset) -> dict:
    """"Mean use by hour of the day" or "which weekday is the highest?": a chart that groups by date does not answer.
    `bucket` only cuts the calendar, so a bar by hour or by weekday needs a column with that part of the date, and when
    the plan computes that column its chart is drawn with it."""
    plan = anchor_columns(plan, [c.name for c in ds.columns])
    charts = [c for c in plan.get("charts") or [] if isinstance(c, dict)] if isinstance(plan.get("charts"), list) else []
    dates = {c for c, t in ds.df.schema.items() if t.is_temporal()}
    parts = {m[2]: c["name"] for c in plan.get("columns") or [] if isinstance(c, dict) and c.get("name")
             and (m := _PART.match(str(c.get("formula") or ""))) and m[2] in dates}
    used = {c.get("x") for c in charts}
    for c in charts:
        x = c.get("x")
        if c.get("type") not in ("bar", "line") or not isinstance(x, str) or x not in dates:
            continue
        part = _CYCLES.get(str(c.get("bucket")).lower())
        if x in parts and parts[x] not in used and (part or c.get("type") == "bar"):
            c["x"] = parts[x]
        elif part == "hour" and c["type"] == "line":          # an hourly series over time: the rows as they are
            c.pop("bucket")
            continue
        elif part:
            c["x"] = f"{x}_{part}"
            plan = _added(plan, ds, c["x"], f"{part}([{x}])")
        else:
            continue
        c.pop("bucket", None)
    return plan


def _not_empty(plan: dict, ds: Dataset) -> None:
    """"Leave out the books not returned yet" comes as {"col":"returned","op":"!=","value":null}, and a filter needs a value:
    from the lowest one up for dates and numbers, any text for the rest."""
    parts = [x for key in ("charts", "stats", "queries", "model") for x in (plan.get(key) if isinstance(plan.get(key), list) else [plan.get(key)])]
    for f in (f for it in parts if isinstance(it, dict) for f in it.get("filters") or [] if isinstance(f, dict)):
        if f.get("op") != "!=" or f.get("value") not in (None, "") or f.get("col") not in ds.df.columns:
            continue
        lowest = ds.df[f["col"]].min() if not ds.df.schema[f["col"]] == pl.String else None
        if lowest is None or isinstance(lowest, bool):
            f.update(op="contains", value="")
        else:
            f.update(op=">=", value=lowest if isinstance(lowest, (int, float)) else str(lowest)[:10])


def read_figures(plan: dict, ds: Dataset) -> dict:
    """A column of figures that stayed as text ("7,9", "NP", "3:51:51") is used through number(): wherever the plan needs
    it as a number, it gets the calculated column instead, and that column is added to the plan. In the same way, a
    chart by a time of day with a bar per minute is drawn by hour."""
    texts = {c.name for c in ds.columns if c.figures}
    times = {c.name for c in ds.columns if ds.df.schema[c.name] == pl.Time and c.n_unique > 24}
    if not texts and not times:
        return plan
    plan, used = anchor_columns(plan, [c.name for c in ds.columns]), {}
    hours: dict[str, str] = {}

    def number(c):
        if isinstance(c, list):
            return [number(x) for x in c]
        if isinstance(c, str) and (call := _NUMBER_CALL.match(c)):
            c = call[1]
        if not isinstance(c, str) or c not in texts:
            return c
        return used.setdefault(c, f"{c}_num")

    def items(key: str) -> list[dict]:
        v = plan.get(key)
        return [x for x in (v if isinstance(v, list) else [v]) if isinstance(x, dict)]

    for it in items("charts"):
        if it.get("agg") != "count" and it.get("y"):
            it["y"] = number(it["y"])
        if it.get("type") in ("scatter", "histogram"):
            it["x"] = number(it.get("x"))
        if it.get("x") in times and it.get("type") in ("bar", "line"):
            hours[it["x"]] = f"{it['x']}_hour"
            it["x"] = hours[it["x"]]
    for it in items("stats"):
        it["cols"] = number(it.get("cols") or it.pop("col", None) or [])
    for it in items("queries"):
        if it.get("op") in ("describe", "quantiles", "corr", "agg") and it.get("agg") != "count" and it.get("col"):
            it["col"] = number(it["col"])
    for it in items("model"):
        it["target"] = number(it.get("target"))
        it["predictors"] = [{**p, "col": number(p.get("col"))} if isinstance(p, dict) else number(p) for p in it.get("predictors") or []]
        for row in [(it.get("predict") or {}).get("at")] if isinstance(it.get("predict"), dict) else []:
            for r in row if isinstance(row, list) else [row]:
                for c in [c for c in r or {} if c in texts]:
                    r[number(c)] = r.pop(c)
    for it in (x for key in ("charts", "stats", "queries", "model") for x in items(key)):
        for f in it.get("filters") or []:
            if isinstance(f, dict) and f.get("op") in (">", ">=", "<", "<="):
                f["col"] = number(f.get("col"))
    new = [{"name": n, "formula": f"number([{c}])"} for c, n in used.items() if n not in ds.df.columns]
    new += [{"name": n, "formula": f"hour([{c}])"} for c, n in hours.items() if n not in ds.df.columns]
    return {**plan, "columns": [*new, *(plan.get("columns") or [])]} if new else plan


def _added(plan: dict, ds: Dataset, name: str, formula: str) -> dict:
    have = {*ds.df.columns, *(c.get("name") for c in plan.get("columns") or [] if isinstance(c, dict))}
    return plan if name in have else {**plan, "columns": [*(plan.get("columns") or []), {"name": name, "formula": formula}]}


def _pairs(plan: dict, ds: Dataset) -> dict:
    """"Which is the most repeated trip?": counting one station by the other counts departures. Two text columns that share
    their values (origin and destination) are counted as a pair."""
    for c in plan.get("charts") or []:
        if not isinstance(c, dict) or c.get("type") != "bar" or c.get("agg") != "count" or not isinstance(c.get("y"), str):
            continue
        x, y = c.get("x"), c["y"]
        if x == y or any(ds.df.schema.get(k) != pl.Utf8 for k in (x, y)):
            continue
        a, b = (set(ds.df[k].drop_nulls().unique().to_list()) for k in (x, y))
        if len(a & b) >= 0.5 * min(len(a), len(b)) and len(a) > 2:
            name = f"{x} > {y}"
            plan = _added(plan, ds, name, f'concat([{x}], " > ", [{y}])')
            c.update(x=name, sort="-y", limit=c.get("limit") or 10)
            c.pop("y")
    return plan


def _outcomes(plan: dict, ds: Dataset) -> list[str]:
    """The values left in a text target with more than two, once the filters of the model are applied; [] otherwise."""
    m = plan.get("model")
    if not isinstance(m, dict) or ds.df.schema.get(m.get("target")) != pl.Utf8 or m.get("action") == "explain":
        return []
    left = ds.df[m["target"]].drop_nulls().unique().to_list()
    for f in m.get("filters") or []:
        if isinstance(f, dict) and f.get("col") == m["target"]:
            said = {norm(v) for v in (f["value"] if isinstance(f.get("value"), list) else [f.get("value")])}
            left = [v for v in left if (norm(v) in said) != (f.get("op") == "!=")]
    return left if len(left) != 2 else []


def _one_against_the_rest(plan: dict, ds: Dataset) -> dict:
    """"How likely is it to be approved?" with approved, denied and withdrawn: a yes/no model needs approved or not."""
    if not (left := _outcomes(plan, ds)):
        return plan
    m = plan["model"]
    ahead = m.get("predict") if isinstance(m.get("predict"), dict) else {}
    event = m.get("event") or ahead.get("event")
    if len(left) == 1:                                   # it kept only the approved ones: that is the event, not a filter
        event, m["filters"] = left[0], [f for f in m["filters"] if f.get("col") != m["target"]]
    real = next((v for v in ds.df[m["target"]].drop_nulls().unique().to_list() if norm(v) == norm(event)), None)
    if real is None:
        return plan
    name, source = f"{m['target']} = {real}", m["target"]
    m.update(target=name, event="Yes")
    ahead.pop("event", None)
    return _added(plan, ds, name, f'if([{source}] = "{real}", "Yes", "No")')


def _named_against_the_rest(plan: dict, ds: Dataset, text: str) -> dict:
    """"Do more people come when Real Madrid plays?": comparing all the teams does not answer. When the request names one
    value of the grouping column and no other, it is that value against the rest, in either column if two hold it (home
    and away)."""
    said = f" {plain(text)} "
    for it in plan.get("stats") if isinstance(plan.get("stats"), list) else []:
        by = it.get("by") if isinstance(it, dict) and it.get("goal") == "compare" and not it.get("filters") else None
        if not isinstance(by, str) or ds.df.schema.get(by) != pl.String or f" {plain(by).strip()} " in said:
            continue
        values = ds.df[by].drop_nulls().unique().to_list()
        named = [v for v in values if len(v) > 3 and f" {plain(v).strip()} " in said]
        if len(values) < 3 or len(named) != 1:
            continue
        twins = [c for c, t in ds.df.schema.items() if t == pl.String and c != by and named[0] in ds.df[c].unique()
                 and len(set(values) & set(ds.df[c].drop_nulls().unique())) >= 0.5 * len(values)]
        name, label = f"{named[0]}?", str(named[0]).replace('"', "")
        test = " or ".join(f'[{c}] = "{label}"' for c in [by, *twins[:1]])
        it["by"] = name
        for c in plan.get("charts") or []:
            if isinstance(c, dict) and c.get("x") == by and c.get("y") in (it.get("cols") or []):
                c["x"] = name
        plan = _added(plan, ds, name, f'if({test}, "Yes", "No")')
    return plan


def event_problems(plan: dict, ds: Dataset) -> list[str]:
    left = _outcomes(plan, ds)
    return [f'model: "{plan["model"]["target"]}" has {len(left)} values ({", ".join(left[:8])}): write in "event" the one the question is '
            'about; the others count as no'] if 2 < len(left) <= 30 else []


def _draw_the_new_column(plan: dict, text: str) -> None:
    """"How much is a square metre in each city?": it computes price / area and then draws the price. If the only chart
    draws an ingredient of the only new column, and the request does not name that ingredient, it draws the column."""
    new = [c for c in plan.get("columns") or [] if isinstance(c, dict) and c.get("name") and c.get("formula")]
    charts = [c for c in plan.get("charts") or [] if isinstance(c, dict)]
    if len(new) != 1 or len(charts) != 1 or f'"{new[0]["name"]}"' in json.dumps(charts, ensure_ascii=False):
        return
    y = charts[0].get("y")
    if isinstance(y, str) and charts[0].get("agg") not in (None, "count") and y in str(new[0]["formula"]) and norm(y) not in norm(text):
        charts[0]["y"] = new[0]["name"]


def count_by_condition(plan: dict, columns: list[str]) -> dict:
    """"Which subject is failed the most?": the plan computes count_if(mark < 5) over all the rows and draws a bar with
    ALL the rows of each subject. The bar is drawn with that condition: its count, or its percentage if that was asked."""
    calcs = [m for q in plan.get("queries") or [] if isinstance(q, dict) and q.get("op") == "calc"
             and (m := _CONDITION.match(str(q.get("formula"))))]
    charts = [c for c in plan.get("charts") or [] if isinstance(c, dict) and c.get("type") == "bar" and str(c.get("agg")).startswith("count")
              and not c.get("filters") and not c.get("group") and not isinstance(c.get("y"), list) and c.get("y") not in {x.get("name") for x in plan.get("columns") or [] if isinstance(x, dict)}]
    if len(calcs) != 1 or len(charts) != 1 or "count" in calcs[0][1] or str(charts[0].get("x")) in calcs[0][1]:
        return plan
    share = bool(calcs[0][2])
    name = "% of rows" if share else "rows"
    name = next(n for n in (name, *(f"{name} {i}" for i in range(2, 99))) if n not in columns)
    charts[0].update(y=name, agg="mean" if share else "sum")
    return {**plan, "columns": [*(plan.get("columns") or []), {"name": name, "formula": f"if({calcs[0][1]}, {100 if share else 1}, 0)"}]}
