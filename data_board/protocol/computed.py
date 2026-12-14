"""Calculated columns and one-off figures the plan asks for ("columns" key and the "calc" query).

The model only writes the formula; formulas.py parses it (no code is ever run), checks it against the real columns and
computes it. The new columns are added to a copy of the dataset and travel in the messages, not in the system message:
changing that one would make the server read the whole prompt again.
"""

from __future__ import annotations

import json
import re
from difflib import get_close_matches

from ..formulas import FormulaError, FormulaOp, Node, bracket_columns, calculate, parse, preview, to_text
from ..profile import Dataset
from ..stats.verificar import valores
from .language import LANGUAGES, plain
from .numbers import num
from .plan import anchor

MAX_NAMES = 30      # columns listed to the model when it uses one that does not exist
MAX_COLUMNS = 6     # the guide asks for 3 at most; one more is computed rather than lost without a word

# Constants a formula may use although nobody wrote them: arithmetic, time, percentages and fixed unit conversions.
_KNOWN = {0, 0.5, 1, 2, 3.6, 7, 12, 24, 30, 30.44, 52, 60, 100, 365, 365.25, 1000, 1440, 3600, 86400, 1e6, 0.01, 0.001,
          1.8, 32, 2.54, 0.3048, 3.28, 3.281, 3.2808, 3.28084, 1.609, 1.6093, 1.60934, 1.609344, 0.6214, 0.621371,
          0.4536, 0.453592, 2.205, 2.2046, 2.20462, 4.184,
          28.35, 28.3495, 0.02835, 0.0283495, 0.035274, 273.15, 3.785, 3.78541, 0.2642, 0.264172, 2.471, 2.47105, 0.4047, 0.404686}
_ROWS = {"count", "rows", "row", "n", "records", "frequency", "percentage", "number of rows"}    # how a chart may call the count
_NAMES = ((re.compile(r"\bweekday\s*\(", re.I), "dia_semana("), (re.compile(r"\bmonth_name\s*\(", re.I), "nombre_mes("))
_SHARE = re.compile(r"\s*(count_if\(.+\))\s*/\s*(count(?:_if)?\(.*\))\s*\*\s*100\s*$", re.I)
_DAY_NAMES = re.compile(r"(?:mon|tues|wednes|thurs|fri|satur|sun)day\b|\"(?:January|February|March|April|May|June|July|August|"
                        r"September|October|November|December)\"", re.I)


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


_DECIMALS = re.compile(r"\b(?:(\d|un|una|one|dos|two|tres|three)\s+decimal(?:es|s)?\b|(sin decimales|no decimals|without decimals))", re.I)
_COUNTS = {"un": 1, "una": 1, "one": 1, "dos": 2, "two": 2, "tres": 3, "three": 3}


def _rounded(formula: str, text: str) -> str:
    """The formula with the decimals the request asks for ("con 2 decimales"); empty when it asks for none or is rounded."""
    asked = {0 if none else int(_COUNTS.get(n.lower(), n)) for n, none in _DECIMALS.findall(text) if n or none}
    return f"round({formula}, {asked.pop()})" if len(asked) == 1 and not re.search(r"\bround\s*\(", formula, re.I) else ""


def _unit_of_the_name(name: str, formula: str) -> str:
    """"Time (min)" = hours_between(start, end): the name says the unit, so the function follows it."""
    call = re.fullmatch(r"\s*(?:hours|minutes)_between(\([^()]*\))\s*", formula)
    unit = re.search(r"\b(?:(min|minutes|minutos)|(h|hours|horas))\b", name, re.I)
    return f"{'minutes' if unit[1] else 'hours'}_between{call[1]}" if call and unit else formula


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


def undefined(ds: Dataset, plan: dict) -> list[str]:
    """Names the plan uses as columns that are in neither the data nor "columns": usually a calculated column the model
    forgot to define. A name close to a real one is a spelling slip and is mended later."""
    names, out = [c.name for c in ds.columns], []
    items = [(key, it) for key in ("charts", "stats") for it in plan.get(key) or [] if isinstance(it, dict)]
    for key, it in items:
        used = [it.get(k) for k in (("x", "y") if key == "charts" else ("by",))]
        used += it.get("cols") if isinstance(it.get("cols"), list) else []
        for name in used:
            if isinstance(name, str) and name and plain(name).strip() not in _ROWS and not anchor(name, names) \
                    and not get_close_matches(plain(name), [plain(n) for n in names], 1, 0.75) and name not in out:
                out.append(name)
    return [f'"{n}" is not a column. If it can be calculated from the columns, define it in "columns"; if the data do not hold it, '
            f'say so in "missing". Columns: {", ".join(names[:MAX_NAMES])}' for n in out]


def to_check(ds: Dataset, plan: dict, named: list[str]) -> str:
    """What the plan computes, when it uses a column the request does not name: that is where a similar column can slip in
    for one the data do not have. Empty when there is nothing to look at twice."""
    made = {c.get("name"): str(c.get("formula")) for c in plan.get("columns") or [] if isinstance(c, dict) and c.get("formula")}
    said, used = [f"{n} = {f}" for n, f in made.items()], set()
    for q in (q for q in plan.get("queries") or [] if isinstance(q, dict)):
        if q.get("op") == "calc" and q.get("formula"):
            said.append(f"{q.get('name')} = {q['formula']}")
            made[f"calc {len(made)}"] = str(q["formula"])
        elif q.get("op") in ("describe", "agg", "quantiles") and q.get("col"):
            said.append(f"{q['op']} of {q['col']}")
            used.add(anchor(q["col"], list(ds.df.columns)))
    for f in made.values():
        try:
            used |= _columns(parse(bracket_columns(f, ds.df.columns)))
        except FormulaError:
            continue
    return "; ".join(dict.fromkeys(said)) if {c for c in used if c in ds.df.columns and c not in made} - set(named) else ""


def _columns(n: Node) -> set[str]:
    return {n.value} if n.kind == "col" else set().union(*(_columns(a) for a in n.args)) if n.args else set()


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
    wrote, the last message first, to reject constants nobody gave; `spanish`: the days of the week go to the board, so in the chat language."""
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
        formula = _unit_of_the_name(name, formula)
        if spanish and not _DAY_NAMES.search(formula):
            for call, own in _NAMES:
                formula = call.sub(own, formula)
        op = FormulaOp(name, formula)
        shown = preview(ds.df, op)
        if item is items[-1] and texts and (rounded := _rounded(formula, texts[0])):      # the earlier ones stay exact
            if (r := preview(ds.df, FormulaOp(name, rounded)))["ok"]:
                op, shown = FormulaOp(name, rounded), r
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
    return [f'- "{f["column"]}" = {f["formula"]}: {info[f["column"]].summary}{_other_scale(ds, f["column"])}{gap_signs(ds, f["formula"])}'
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
    return f"calc {name} = {_shown(v)}{rows}{_complete_rows(ds, r)}   [{formula}]"


def _shown(v) -> str:
    return num(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)


def _complete_rows(ds: Dataset, r: dict) -> str:
    """sum(spent) / sum(budget) with a project that has no "spent" yet mixes different rows. When the parts of a figure do
    not use the same rows, the result also says what comes out of the rows that hold every figure."""
    shares = re.search(r"\bcount(_if)?\(", r["formula"], re.I) and not re.search(r"\bis_empty\b", r["formula"], re.I)
    if not shares and not any("no usan las mismas filas" in w for w in r["warnings"]):
        return ""
    whole = ds.df.drop_nulls(r["columns"])
    other = calculate(whole, r["formula"]) if 0 < whole.height < ds.df.height else {"ok": False}
    if not other["ok"] or other["value"] is None or other["value"] == r["value"]:
        return ""
    return f" (with only the {whole.height} of {ds.df.height} rows that have every figure: {_shown(other['value'])})"


# ------------------------------------------------------------------------------------------------ quantities between columns
def _said(pattern: str, text: str) -> bool:
    return any(getattr(x, pattern).search(plain(text)) for x in LANGUAGES.values())


def _parsed(ds: Dataset, formula: str) -> Node | None:
    try:
        return parse(bracket_columns(formula, ds.df.columns))
    except FormulaError:
        return None


def unsigned_gaps(ds: Dataset, items, text: str) -> None:
    """«Mayor diferencia entre garaje y vivienda» is the size of the gap, whichever is larger: `a - b` becomes
    `abs(a - b)` (jorge, 14-dic). Not when the request gives a direction («cuánto más caro», «saldo», «neto»)."""
    if not text or not _said("gap", text) or _said("signed", text):
        return
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict) or not isinstance(item.get("formula"), str):
            continue
        n = _parsed(ds, item["formula"])
        if n is not None and n.kind == "bin" and n.value == "-" and all(_columns(a) for a in n.args):
            item["formula"] = f"abs({item['formula'].strip()})"


def _ys(chart: dict) -> list[str]:
    y = chart.get("y")
    return [y] if isinstance(y, str) else [c for c in y or [] if isinstance(c, str)]


def _sources(ds: Dataset, name: str, seen: tuple = ()) -> set[str]:
    """The file columns a calculated column comes from, also through other calculated columns."""
    formulas = {f["column"]: f["formula"] for f in ds.formulas}
    if name not in formulas or name in seen:
        return {name}
    n = _parsed(ds, formulas[name])
    used = _columns(n) if n is not None else set()
    return used | set().union(*(_sources(ds, u, (*seen, name)) for u in used))


def use_derived(ds: Dataset, plan: dict, made: list[str]) -> bool:
    """The plan defines «dif = gar - viv» and then draws gar and viv, one chart each, under the title «Diferencia»: the
    column it made is what was asked. Each column made for this request and used nowhere replaces the charts that only
    show its parts (those with the same x become one). Returns True when a chart was changed and its title may no
    longer fit (the parts had titles of their own)."""
    charts = [c for c in plan.get("charts") or [] if isinstance(c, dict)]
    rest = json.dumps({k: v for k, v in plan.items() if k != "columns"}, ensure_ascii=False)
    names, retitle = list(ds.df.columns), False
    for name in made:
        if name not in names or name in rest:
            continue                                                   # it is used: a chart, a test or a query
        parts = _sources(ds, name) - {name}
        hits = [c for c in charts if _ys(c) and {anchor(y, names) or y for y in _ys(c)} <= parts]
        if not hits:
            continue
        host = hits[0]
        same = [c for c in hits[1:] if c.get("x") == host.get("x")]
        titles = {str(c.get("title") or "") for c in (host, *same)}
        if len(titles) > 1:                                            # «Total de viviendas», «Total de garajes»...
            host.pop("title", None)
            retitle = True
        host["y"] = name
        for c in same:
            plan["charts"].remove(c)
            charts.remove(c)
        rest = json.dumps({k: v for k, v in plan.items() if k != "columns"}, ensure_ascii=False)
    return retitle


def derived_problems(ds: Dataset, plan: dict, text: str) -> list[str]:
    """«Diferencia / ratio / variación / suma entre A y B» drawn as A and B side by side, with no column that combines
    them: one retry asking for that column. Not when a test, a model or a figure over all rows already answers."""
    if not text or not _said("derived", text) or plan.get("stats") or plan.get("model") \
            or any(isinstance(q, dict) and q.get("op") == "calc" for q in plan.get("queries") or []):
        return []
    names, made = list(ds.df.columns), {f["column"] for f in ds.formulas}
    numeric = {c for c in names if ds.df[c].dtype.is_numeric() and c not in made}
    charts = [c for c in plan.get("charts") or [] if isinstance(c, dict)]
    if any(anchor(y, names) in made for c in charts for y in _ys(c)):
        return []
    by_x: dict = {}
    for c in charts:
        ys = [anchor(y, names) or y for y in _ys(c)]
        if ys and set(ys) <= numeric and c.get("type") != "scatter":
            by_x.setdefault(str(c.get("x")), []).extend(ys)
    parts = next((list(dict.fromkeys(v)) for v in by_x.values() if len(set(v)) >= 2), None)
    if not parts:
        # «Diferencia garaje-vivienda por provincia» over gar-pm2 alone: the title says what the chart does not draw
        lying = [c for c in charts if _said("derived", str(c.get("title") or "")) and c.get("type") not in ("scatter", "histogram")
                 and _ys(c) and {anchor(y, names) or y for y in _ys(c)} <= numeric]
        if not lying:
            return []
        c = lying[0]
        return [f'«{c["title"]}» draws {", ".join(_ys(c))} as it is in the file. If the request asks for one quantity computed '
                'from several columns, define it in "columns" (difference: abs(A - B); ratio: A / B; % change: (A / B - 1) * 100; '
                'total: A + B) and draw that column; if it compares one column between groups, keep the chart with a title '
                'that says what it shows.']
    a, b = parts[0], parts[1]
    return [f'The request asks for ONE quantity computed from {", ".join(parts)}, but the charts draw each of them. Define it in '
            f'"columns" (difference: abs({a} - {b}); ratio: {a} / {b}; % change: ({a} / {b} - 1) * 100; combined total: '
            f'{" + ".join(parts)}) and draw ONE chart whose "y" is that column, with a title that says what it is.']


def gap_signs(ds: Dataset, formula: str) -> str:
    """abs(a - b) hides which side is larger: how many rows have a above b, for the answer («el garaje siempre es más
    barato» must come from a figure, not from a guess)."""
    n = _parsed(ds, formula)
    if n is None or n.kind != "call" or n.value != "abs" or len(n.args) != 1:
        return ""
    inner = n.args[0]
    if inner.kind != "bin" or inner.value != "-":
        return ""
    a, b = (to_text(x, False) for x in inner.args)
    try:
        more, less = (calculate(ds.df, f"contar_si({a} {op} {b})")["value"] for op in (">", "<"))
    except FormulaError:
        return ""
    if not isinstance(more, (int, float)) or not isinstance(less, (int, float)):
        return ""
    (big, n_big), (small, n_small) = sorted(((a, more), (b, less)), key=lambda t: -t[1])
    return f". Which is larger, row by row: {big} in {num(n_big)} rows, {small} in {num(n_small)} rows"
