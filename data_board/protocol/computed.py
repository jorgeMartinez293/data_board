"""Calculated columns and one-off figures the plan asks for ("columns" key and the "calc" query).

The model only writes the formula; formulas.py parses it (no code is ever run), checks it against the real columns and
computes it. The new columns are added to a copy of the dataset and travel in the messages, not in the system message:
changing that one would make the server read the whole prompt again.
"""

from __future__ import annotations

import re


from ..formulas import FormulaError, FormulaOp, Node, bracket_columns, calculate, parse, preview
from ..profile import Dataset
from ..stats.verificar import valores
from .numbers import num

MAX_COLUMNS = 3

# Constants a formula may use although nobody wrote them: arithmetic, time, percentages and fixed unit conversions.
_KNOWN = {0, 0.5, 1, 2, 3.6, 7, 12, 24, 30, 30.44, 52, 60, 100, 365, 365.25, 1000, 1440, 3600, 86400, 1e6, 0.01, 0.001,
          1.8, 32, 2.54, 0.3048, 3.28, 3.281, 3.2808, 3.28084, 1.609, 1.6093, 1.60934, 1.609344, 0.6214, 0.621371,
          0.4536, 0.453592, 2.205, 2.2046, 2.20462, 4.184,
          28.35, 28.3495, 0.02835, 0.0283495, 0.035274, 3.785, 3.78541, 0.2642, 0.264172, 2.471, 2.47105, 0.4047, 0.404686}
_DAY = re.compile(r"\bweekday\s*\(", re.I)
_SHARE = re.compile(r"\s*(count_if\(.+\))\s*/\s*(count(?:_if)?\(.*\))\s*\*\s*100\s*$", re.I)
_DAY_NAMES = re.compile(r"(?:mon|tues|wednes|thurs|fri|satur|sun)day\b", re.I)


def _factors(n: Node, inside: bool = False) -> set[float]:
    """Numbers that take part in an operation (+ - * /); thresholds, exponents and function arguments do not count."""
    if n.kind == "num":
        return {abs(float(n.value))} if inside else set()
    arithmetic = n.kind == "neg" and inside or n.kind == "bin" and n.value != "^"
    if n.kind == "bin" and all(a.kind == "num" for a in n.args):
        return set()                                                  # 9/5 is a known ratio written out
    return set().union(*(_factors(a, arithmetic) for a in n.args)) if n.args else set()


def invented(ds: Dataset, formula: str, texts: list[str]) -> list[float]:
    """Constants of a formula that neither the user nor the column names give: a price or a rate nobody stated.
    "21 %" also gives 0.21, 1.21 and 0.79."""
    try:
        used = _factors(parse(bracket_columns(formula, ds.df.columns))) - _KNOWN
    except FormulaError:
        return []
    if {5, 9} <= used and re.search(r"\b32\b", formula):
        used -= {5, 9}                                         # Fahrenheit and Celsius
    said = valores([*texts, *ds.df.columns])
    given = said | {f for v in said for f in (v / 100, 1 + v / 100, abs(1 - v / 100), 100 + v, abs(100 - v), v * 100, 1 + v)}
    return sorted(u for u in used if not any(abs(u - g) <= 1e-6 * max(1, u) for g in given))


def _unknown(ds: Dataset, formula: str, texts: list[str] | None) -> str:
    bad = invented(ds, formula, texts) if texts is not None else []
    return (f"{', '.join(num(v) for v in bad)} is not in the request or the data. Never invent a price, a cost or a rate: "
            'remove this formula and say in "missing" which figure is needed') if bad else ""


def calc_problems(ds: Dataset, queries, texts: list[str]) -> list[str]:
    """What is wrong with the "calc" queries, to send back to the model before computing anything."""
    out = []
    for q in queries if isinstance(queries, list) else []:
        if not isinstance(q, dict) or q.get("op") != "calc" or not q.get("formula"):
            continue
        formula = str(q["formula"])
        problem = _unknown(ds, formula, texts) or "; ".join(calculate(ds.df, formula)["problems"])
        if problem:
            out.append(f"{q.get('name') or 'calc'} = {formula}: {problem}")
    return out


def _other_scale(ds: Dataset, name: str) -> str:
    """Marks out of 10 with a few 47, 68 and 100 among them: a mean that mixes both says nothing."""
    v = ds.df[name].drop_nulls().sort()
    if not v.dtype.is_numeric() or v.len() < 20 or v[0] < 0:
        return ""
    cut = max(range(v.len() * 4 // 5, v.len()), key=lambda i: v[i] - v[i - 1])
    if v[cut - 1] <= 0 or v[cut] < 3 * v[cut - 1]:
        return ""
    return (f". WARNING: {v.len() - cut} values go from {num(v[cut])} to {num(v[-1])} and all the others are at most "
            f"{num(v[cut - 1])}: they may be on another scale or typing errors, and they distort the means")


def add_columns(ds: Dataset, items, texts: list[str] | None = None, spanish: bool = False) -> tuple[Dataset, list[dict], list[str]]:
    """(dataset with the new columns, the operations applied, problems to send back to the model). `texts`: what the user
    wrote, to reject constants nobody gave; `spanish`: the days of the week go to the board, so in the chat language."""
    ops: list[dict] = []
    problems: list[str] = []
    for item in (items if isinstance(items, list) else [])[:MAX_COLUMNS]:
        if not isinstance(item, dict) or not item.get("formula"):
            continue
        name, formula = str(item.get("name") or "").strip(), str(item["formula"]).strip()
        if any(f["column"] == name and f["formula"] == formula for f in ds.formulas):
            continue                                                  # already computed in this conversation
        if problem := _unknown(ds, formula, texts):
            problems.append(f"{name} = {formula}: {problem}")
            continue
        if spanish and not _DAY_NAMES.search(formula):
            formula = _DAY.sub("dia_semana(", formula)
        op = FormulaOp(name, formula)
        shown = preview(ds.df, op)
        if not shown["ok"]:
            problems.append(f"{name} = {formula}: " + "; ".join(shown["problems"]))
        elif shown["rows"] and shown["nulls"] + shown["errors"] == shown["rows"]:
            problems.append(f"{name} = {formula}: empty in every row")
        elif typos := [w for w in shown["warnings"] if "no aparece nunca" in w]:
            problems.append(f"{name} = {formula}: " + "; ".join(typos))
        else:
            ds = ds.with_formulas([op.to_dict()])
            ops.append(op.to_dict())
    return ds, ops, problems


def describe(ds: Dataset, only: list[dict] | None = None) -> list[str]:
    """One line per calculated column: name, formula and the same summary the profile gives for a file column."""
    info = {c.name: c for c in ds.columns}
    return [f'- "{f["column"]}" = {f["formula"]}: {info[f["column"]].summary}{_other_scale(ds, f["column"])}'
            for f in (ds.formulas if only is None else only)]


def calc(ds: Dataset, q: dict) -> str:
    """`{"op":"calc","name","formula"}`: a formula with a single value over all the rows."""
    name, formula = str(q.get("name") or "result"), str(q.get("formula") or "")
    try:
        r = calculate(ds.df, formula)
    except FormulaError as exc:
        r = {"ok": False, "problems": exc.problems}
    if not r["ok"]:
        return f"calc {name}: could not be computed ({'; '.join(r['problems'])[:300]})"
    v = r["value"]
    rows = ""
    if share := _SHARE.match(formula):                                # "how many?" may have been planned as a percentage
        part, whole = (calculate(ds.df, x) for x in share.groups())
        if part["ok"] and whole["ok"]:
            rows = f" ({num(part['value'])} rows of {num(whole['value'])})"
    return f"calc {name} = {num(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else v}{rows}   [{formula}]"
