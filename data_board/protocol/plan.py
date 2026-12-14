"""The model's JSON plan -> engine requests. All the statistics know-how the model does not need lives here.

1. Column names are anchored to the real ones (case, accents, spaces and underscores do not matter).
2. Each `stats` item says WHAT the user wants to know (a goal) and about WHICH columns. The exact test is chosen from
   the data: column types, number of groups, sample size, shape. A `test` named by the user always wins.
3. `model` is translated key by key; giving a `type` or a `base` means the user decides (manual mode).

Every choice comes with a one-line reason, so a professional can see why a test was used and ask for another one.
"""

from __future__ import annotations

import re
from dataclasses import replace
from difflib import get_close_matches
from typing import Any

import numpy as np
import polars as pl
from scipy import stats as sps

from .. import subset
from ..profile import Dataset
from ..repair import norm
from ..stats.datos import MIN_GRUPO, NoAplica, _clave_natural
from ..stats.t_series import FRECUENCIAS, serie as time_series
from . import vocabulary as V
from .language import plain
from .numbers import num

MAX_REQUESTS = 4
FEW_ROWS = 30          # below this, means need the data to look normal
SHAPIRO_MAX = 5000     # Shapiro-Wilk p-values are not reliable above this size
MAX_LEVELS = 20         # a category with more levels than this is not a usable predictor
DISCRETE_LEVELS = 10   # a whole-number column with this many values or fewer can act as a category

Request = dict[str, Any]


# ------------------------------------------------------------------------------------------------ columns
def anchor(name: Any, columns: list[str]) -> str | None:
    """The real column the model means, or None. Never guesses between two candidates."""
    if not isinstance(name, str):
        return None
    if name in columns:
        return name
    key = norm(name)
    same = [c for c in columns if norm(c) == key]
    if len(same) == 1:
        return same[0]
    if same or not key:
        return None
    close = get_close_matches(key, [norm(c) for c in columns], n=2, cutoff=0.9)
    hits = [c for c in columns if norm(c) in close]
    return hits[0] if len(hits) == 1 else None


_COLUMN_KEYS = {"x", "y", "group", "size", "col", "by", "date", "target", "exposure", "col2", "grupo", "sujeto", "fecha",
                "respuesta", "exposicion", "vary", "variar"}
_LIST_KEYS = {"cols", "control"}
_ROW_KEYS = {"at", "fix", "filas", "fijar"}   # {column: value}


def anchor_columns(obj: Any, columns: list[str]) -> Any:
    """Same JSON with every column name replaced by the real one when there is exactly one match."""
    if isinstance(obj, list):
        return [anchor_columns(v, columns) for v in obj]
    if not isinstance(obj, dict):
        return obj
    out = {}
    for k, v in obj.items():
        if k in _ROW_KEYS:
            rows = [{anchor(c, columns) or c: x for c, x in r.items()} for r in (v if isinstance(v, list) else [v])
                    if isinstance(r, dict)]
            out[k] = rows if isinstance(v, list) else rows[0] if rows else {}
        elif k in _COLUMN_KEYS and isinstance(v, str):
            out[k] = anchor(v, columns) or v
        elif k in _LIST_KEYS or (k in _COLUMN_KEYS and isinstance(v, list)):
            out[k] = [anchor(c, columns) or c for c in ([v] if isinstance(v, str) else v or [])]
        elif k in ("predictors", "predictores") and isinstance(v, list):
            out[k] = [anchor(p, columns) or p if isinstance(p, str) else anchor_columns(p, columns) for p in v]
        else:
            out[k] = anchor_columns(v, columns)
    return out


# ------------------------------------------------------------------------------------------------ what the data allow
_PERSON = re.compile(r"(^|[_ .])(subject|sujeto|patient|paciente|participant|participante|person|persona|individuo)([_ .]?id)?$", re.I)
_SUBJECT = re.compile(r"(^|[_ .])(id|subject|sujeto|patient|paciente|participant|participante|person|persona|individuo)\d*$|ID$", re.I)


class Columns:
    """Types and shape of the columns, read once per plan."""

    def __init__(self, ds: Dataset):
        self.df, self.names = ds.df, [c.name for c in ds.columns]
        self.info = {c.name: c for c in ds.columns}

    def levels(self, c: str) -> int:
        return self.df[c].drop_nulls().n_unique()

    def numeric(self, c: str) -> bool:
        return self.info[c].kind == "numeric"

    def categorical(self, c: str) -> bool:
        """Text, yes/no, or a number that only takes two values (0/1 codes)."""
        return not self.numeric(c) and self.info[c].kind != "date" or self.numeric(c) and self.levels(c) <= 2

    def can_group(self, c: str) -> bool:
        return self.categorical(c) or self.numeric(c) and self.levels(c) <= DISCRETE_LEVELS

    def subject(self, by: str) -> str | None:
        """The identifier column that appears exactly once in every group of `by`: the groups are repeated measures."""
        k = self.levels(by)
        for c in self.names:
            if c != by and _SUBJECT.search(c) and k >= 2:
                n = self.df.select(pl.struct(c, by)).drop_nulls().n_unique()
                if 3 <= self.levels(c) and n == self.levels(c) * k == self.df.drop_nulls([c, by]).height:
                    return c
        return None

    def values(self, c: str) -> np.ndarray:
        a = self.df[c].cast(pl.Float64, strict=False).drop_nulls().to_numpy()
        return a[np.isfinite(a)]

    def looks_normal(self, a: np.ndarray) -> bool:
        if len(a) < 3 or np.ptp(a) == 0:
            return False
        if len(a) > SHAPIRO_MAX:
            return bool(abs(sps.skew(a)) < 0.5 and abs(sps.kurtosis(a)) < 1)
        return bool(sps.shapiro(a).pvalue >= 0.05)

    def groups(self, y: str, by: str) -> list[np.ndarray]:
        sub = self.df.select(pl.col(y).cast(pl.Float64, strict=False).alias("y"), pl.col(by).alias("g")).drop_nulls()
        return [g["y"].to_numpy() for g in sub.partition_by("g") if g.height >= MIN_GRUPO]

    def means_are_safe(self, groups: list[np.ndarray]) -> bool:
        """Enough rows for the mean to behave (Cochran: n > 25 skewness^2, and at least 30); or small groups that look
        normal. With more skew, more rows are needed."""
        return bool(groups) and all(
            (len(g) >= FEW_ROWS and len(g) > 25 * sps.skew(g) ** 2) or (len(g) < FEW_ROWS and self.looks_normal(g))
            for g in groups if np.ptp(g) > 0)


_TIME = re.compile(r"(^|[_ .])(time|date|day|week|month|year|age|visit|wave|fecha|d[ií]a|semana|mes|a[ñn]o|edad|visita|tiempo)s?([_ .]|$)", re.I)


def columns_of(requests: list[dict]) -> set[str]:
    """Every text in the requests that may be a column: tests ({"col": ..}), models ({"predictores": [{"col": ..}]})."""
    used = {v for r in requests for x in r.values() for v in (x if isinstance(x, list) else [x]) if isinstance(v, str)}
    return used | {p["col"] for r in requests for p in r.get("predictores") or [] if isinstance(p, dict) and p.get("col")}


def repeated_rows(ds: Dataset, used: set[str] = frozenset()) -> str:
    """Several rows per person make every test and interval too optimistic; nobody else in the flow notices. The unit is
    found by its name, or because it was measured at several moments: (unit, time) never repeats and is nearly complete."""
    n = ds.df.height
    levels = {c.name: ds.df[c.name].drop_nulls().n_unique() for c in ds.columns}
    unit = next((c for c, k in levels.items() if _PERSON.search(c) and 3 <= k <= n / 2), None)
    if not unit and n <= 200_000:
        few = {c: k for c, k in levels.items() if 3 <= k <= n / 3 and not ds.df[c].dtype.is_float()}
        unit = next((c for t in few if _TIME.search(t) for c in few
                     if c != t and c not in used and not _TIME.search(c) and n >= 0.5 * few[c] * few[t]
                     and ds.df.select(pl.struct(c, t).n_unique()).item() == n), None)
    return (f"caution: {n} rows but only {levels[unit]} different {unit}: the rows of one {unit} are not "
            "independent, so the p-values and intervals are too optimistic.") if unit else ""


_KNOWN_SHORT = {"age", "sex", "year", "day", "date", "time", "race", "type", "name", "size", "city", "area", "cost", "team",
                "edad", "sexo", "año", "mes", "dia", "día", "hora", "peso", "raza", "tipo", "país", "zona", "sal", "diet"}


def unexplained(ds: Dataset, used: set[str], text: str) -> str:
    """What the data do not explain and the model would make up: which of "automatic and manual (am)" is 1, or what a
    column called "Po1" measures. A code or a name the user wrote needs no note."""
    asked = set(plain(text).split())
    used = [c for c in ds.df.columns if c in used]
    values = {c: ds.df[c].drop_nulls().unique().sort().to_list() for c in used if ds.df[c].dtype.is_integer()}
    coded = [c for c, v in values.items() if 2 <= len(v) <= 3 and not {str(x) for x in v} & asked]
    short = [c for c in used if len(c) <= 4 and c.lower() not in _KNOWN_SHORT and not set(plain(c).split()) & asked]
    out = []
    if coded:
        out.append(f"note: the data do not say what {' and '.join(str(x) for x in values[coded[0]])} mean in {coded[0]}. Write "
                   f"\"{coded[0]} = {values[coded[0]][0]}\" and say in a few words that the meaning of the codes is not in the data. Do not guess which is which.")
    if short:
        out.append(f"note: the data do not explain the column names {', '.join(short)}. Write them as they are, without a "
                   "meaning in brackets.")
    if mpg := [c for c in used if {"mpg", "kmpl", "kml"} & set(plain(c).split()) or "miles per gallon" in plain(c)]:
        out.append(f"note: {mpg[0]} is distance per unit of fuel: a LOWER {mpg[0]} means the car consumes MORE fuel.")
    return "\n".join(out)


def peaks(ds: Dataset, requests: list[dict]) -> str:
    """Two clear peaks explain why no distribution fits, and no test says so."""
    from scipy.signal import find_peaks
    from scipy.stats import gaussian_kde

    asked = {"shapiro", "anderson", "ajuste", "mejor_distribucion"}
    for col in dict.fromkeys(r.get("col") for r in requests if r.get("test") in asked):
        if col not in ds.df.columns or not ds.df[col].dtype.is_numeric():
            continue
        x = ds.df[col].drop_nulls().cast(pl.Float64).to_numpy()[:20_000]
        if len(x) < 50 or len(np.unique(x)) < 15:
            continue
        grid = np.linspace(x.min(), x.max(), 256)
        density = gaussian_kde(x)(grid)
        found, _ = find_peaks(density, prominence=0.15 * density.max())
        if len(found) >= 2:
            return (f"shape: {col} has {len(found)} separate peaks, near {' and '.join(num(grid[i], 2) for i in found)}: probably "
                    "several groups mixed. That is why a single distribution does not describe it.")
    return ""


# ------------------------------------------------------------------------------------------------ goal -> test
def _normality(c: Columns, cols, item) -> list[tuple[Request, str]]:
    out = []
    for a in [x for x in cols if c.numeric(x)][:MAX_REQUESTS]:
        n = len(c.values(a))
        big = n > SHAPIRO_MAX
        out.append(({"test": "anderson" if big else "shapiro", "col": a},
                    f"more than {SHAPIRO_MAX} rows" if big else f"most powerful normality test for {n} rows"))
    return out


def _fits(c, cols, item):
    dist = V.DISTRIBUTIONS.get(str(item.get("dist") or "").lower())
    if not dist:
        return _best(c, cols, item)
    if dist == "normal":
        return _normality(c, cols, item)
    return [({"test": "bondad_ajuste", "col": a, "distribucion": dist}, "tests that specific distribution")
            for a in cols[:MAX_REQUESTS]]


def _best(c, cols, item):
    return [({"test": "ajuste", "col": a}, "compares candidate distributions by AIC") for a in cols[:MAX_REQUESTS]]


def _split(c: Columns, cols: list[str], item: dict) -> tuple[list[str], str | None]:
    """(value columns, grouping column). The grouping column may come in `by` or mixed into `cols`."""
    by = item.get("by")
    cols = [x for x in cols if x != by]
    if not by and len(cols) == 2 and c.numeric(cols[0]) != c.numeric(cols[1]):
        by = next(x for x in cols if not c.numeric(x))
        cols = [x for x in cols if x != by]
    if by and cols and not c.can_group(by) and c.can_group(cols[0]):   # value and group swapped
        by, cols = cols[0], [by]
    return cols, by


def _same_distribution(c, cols, item):
    cols, by = _split(c, cols, item)
    if by and cols:
        if c.can_group(cols[0]):
            return [({"test": "chi2", "col": cols[0], "col2": by}, "few distinct values, compared by group")]
        if c.levels(by) == 2:
            return [({"test": "ks2", "col": cols[0], "grupo": by}, "compares two whole distributions")]
        return [({"test": "kruskal", "col": cols[0], "grupo": by}, "more than two groups")]
    numbers = len(cols) >= 2 and all(c.numeric(x) and c.levels(x) > 2 for x in cols[:2])   # few distinct values are still amounts
    if len(cols) >= 2 and not numbers and c.can_group(cols[0]) and c.can_group(cols[1]):
        return [({"test": "chi2", "col": cols[0], "col2": cols[1]}, "both columns act as categories")]
    if len(cols) >= 2:
        return [({"test": "ks2", "col": cols[0], "col2": cols[1]}, "compares two whole distributions")]
    return _best(c, cols, item)


def _equal_variance(c, cols, item):
    cols, by = _split(c, cols, item)
    why = "robust to non-normal data"
    if by and cols:
        return [({"test": "levene", "col": cols[0], "grupo": by}, why)]
    if len(cols) >= 2:
        return [({"test": "levene", "col": cols[0], "col2": cols[1]}, why)]
    return []


def _direction(names: list[str], higher: Any, paired: bool = False) -> Request:
    """One-sided only when the request says which side is expected to be higher: "greater" alone does not say of whom.
    The engine reads "mayor" as first > second between groups, and as second > first in paired tests (second - first)."""
    if higher in (None, "") or len(names) != 2 or str(higher) not in names:
        return {}
    return {"alternativa": "mayor" if (str(higher) == names[0]) != paired else "menor"}


def _compare(c: Columns, cols, item):
    cols, by = _split(c, cols, item)
    if by and cols and c.info[by].kind == "date" and c.numeric(cols[0]):
        try:
            season = time_series(c.df, by, cols[0]).periodo_defecto
        except NoAplica:
            season = None
        if not season:                          # yearly, or dates that describe each row (hired on), not a series
            return [({"test": "spearman", "col": by, "col2": cols[0]}, f"a later {by} is a higher value")]
        return [({"test": "stl", "fecha": by, "col": cols[0]}, "a date does not make groups: its trend is what changes")]
    if by and cols:
        y = cols[0]
        sides = sorted(str(v) for v in c.df[by].drop_nulls().unique().to_list())
        alt = _direction(sorted(sides, key=_clave_natural), item.get("higher"))
        subject = c.subject(by)
        if subject and c.numeric(y) and not c.categorical(y) and not item.get("control"):
            if c.levels(by) > 2:
                return [({"test": "friedman", "col": y, "grupo": by, "sujeto": subject}, f"the same {subject} in every group")]
            wide = c.df.drop_nulls([y, by, subject]).pivot(on=by, index=subject, values=y).drop(subject).drop_nulls()
            d = (wide[:, 0].cast(pl.Float64) - wide[:, 1].cast(pl.Float64)).to_numpy()
            return [({"test": "t_pareada" if c.means_are_safe([d]) else "wilcoxon_pareado", "col": y, "grupo": by,
                      "sujeto": subject, **_direction(sides, item.get("higher"), paired=True)}, f"the same {subject} in both groups, so it is paired")]
        if item.get("control"):                 # "does y change with x once z is taken into account?" is about association
            return _association(c, [y, by], {**item, "by": None})
        if c.categorical(y):
            if c.levels(y) == 2 and c.levels(by) == 2:
                extra = {"exito": str(item["event"])} if item.get("event") not in (None, "") else {}
                return [({"test": "proporciones", "col": y, "grupo": by, **extra, **alt}, "two-valued outcome, two groups")]
            return [({"test": "chi2", "col": y, "col2": by}, "both columns are categorical")]
        groups = c.groups(y, by)
        safe = c.means_are_safe(groups)
        why = "group means are reliable" if safe else "small or very skewed groups, so ranks are compared"
        if len(groups) == 2:
            return [({"test": "t_welch" if safe else "mann_whitney", "col": y, "grupo": by, **alt}, why)]
        return [({"test": "anova" if safe else "kruskal", "col": y, "grupo": by}, why)]
    cols = [x for x in cols if c.numeric(x)]
    alt = _direction(cols, item.get("higher"), paired=True)
    if len(cols) == 2:
        d = c.df.select((pl.col(cols[0]).cast(pl.Float64) - pl.col(cols[1]).cast(pl.Float64)).alias("d")).drop_nulls()["d"]
        safe = c.means_are_safe([d.to_numpy()])
        return [({"test": "t_pareada" if safe else "wilcoxon_pareado", "col": cols[0], "col2": cols[1], **alt},
                 "both columns are measured on the same rows")]
    if len(cols) > 2:
        return [({"test": "friedman", "cols": cols}, "several columns measured on the same rows")]
    return []


def _association(c: Columns, cols, item):
    repeated = [x for x in item.get("control") or [] if x in cols]
    if repeated and len(cols) - len(repeated) == 2:      # the control column came in both lists
        cols = [x for x in cols if x not in repeated]
    control = [x for x in item.get("control") or [] if x in c.names and x not in cols]
    if not control and item.get("by") in c.names and item["by"] not in cols and len(cols) == 2:
        control = [item["by"]]
    if len(cols) == 1 and item.get("by") in c.names:
        cols, control = [cols[0], item["by"]], []
    if len(cols) < 2:
        return []
    if len(cols) > 2:
        if all(c.numeric(x) for x in cols):
            return [({"test": "matriz_correlacion", "cols": cols, "distribucion": "spearman"}, "more than two numeric columns")]
        return [r for other in cols[1:] for r in _association(c, [cols[0], other], {})][:MAX_REQUESTS]
    a, b = cols
    if "date" in (c.info[a].kind, c.info[b].kind) and (c.numeric(a) or c.numeric(b)):
        y, by = (a, b) if c.numeric(a) else (b, a)
        return _compare(c, [y], {**item, "by": by, "control": None})
    if control:
        strata = [x for x in control if c.can_group(x)]
        if all(c.levels(x) == 2 for x in (a, b)) and strata:
            return [({"test": "mantel_haenszel", "col": a, "col2": b, "grupo": x},
                     "two two-valued columns within the levels of a third") for x in strata[:MAX_REQUESTS]]
        if all(c.numeric(x) for x in (a, b, *control)):
            return [({"test": "parcial", "col": a, "col2": b, "cols": control}, "removes the effect of the control column")]
    if c.categorical(a) and c.can_group(b) or c.categorical(b) and c.can_group(a):
        return [({"test": "chi2", "col": a, "col2": b}, "both columns act as categories")]
    if c.numeric(a) and c.numeric(b) and not (c.categorical(a) or c.categorical(b)):
        x, y = c.values(a), c.values(b)
        ties = 1 - min(len(np.unique(x)), len(np.unique(y))) / max(min(len(x), len(y)), 1)
        if min(len(x), len(y)) < FEW_ROWS:
            test, why = "kendall", f"fewer than {FEW_ROWS} rows: too few to check that the data are normal"
        elif c.looks_normal(x) and c.looks_normal(y):
            test, why = "pearson", "both columns look normal"
        elif ties > 0.5:
            test, why = "kendall", "many repeated values"
        else:
            test, why = "spearman", "not normal, so ranks are used"
        alt = {"alternativa": V.ALTERNATIVES[item["alt"]]} if item.get("alt") in ("greater", "less") else {}
        return [({"test": test, "col": a, "col2": b, **alt}, why)]
    y, by = (b, a) if c.categorical(a) else (a, b)
    return _compare(c, [y], {**item, "by": by, "control": None})   # one numeric, one categorical: does the level change between groups?


def _one_value(c: Columns, cols, item):
    value = item.get("value")
    if not cols or not isinstance(value, (int, float)) or isinstance(value, bool):
        return []
    a = cols[0]
    alt = {"alternativa": V.ALTERNATIVES[item["alt"]]} if item.get("alt") in ("greater", "less") else {}
    base = {"col": a, "valor_h0": value, **alt}
    if item.get("of") == "variance":
        return [({"test": "varianza_una", **base}, "variance against a fixed value")]
    if item.get("of") == "proportion" or c.categorical(a):
        base["valor_h0"] = value / 100 if 1 < value <= 100 else value
        extra = {"exito": str(item["event"])} if item.get("event") not in (None, "") else {}
        return [({"test": "proporcion_una", **base, **extra}, "proportion against a fixed value")]
    if item.get("of") == "mean" and len(c.values(a)) >= 30:
        return [({"test": "t_una", **base}, "the question is about the mean, and with 30 rows or more the t-test holds")]
    safe = c.means_are_safe([c.values(a)])
    return [({"test": "t_una" if safe else "wilcoxon_una", **base},
             "the mean is reliable" if safe else "small or very skewed sample, so the median is tested")]


def _sample_size(c: Columns, cols, item):
    pet: Request = {"test": "potencia"}
    cols, by = _split(c, cols, item)
    if isinstance(item.get("effect"), (int, float)):
        pet["efecto"] = item["effect"]
    if cols and by:
        kind = "proporciones" if c.categorical(cols[0]) else "t" if c.levels(by) == 2 else "anova"
        pet.update(col=cols[0], grupo=by, referencia=kind)
    elif len(cols) == 2:
        pet["referencia"] = "correlacion"
    else:
        pet["referencia"] = "t"
    return [(pet, "power analysis")]


def _series(test: str):
    def run(c: Columns, cols, item):
        date = item.get("date") if item.get("date") in c.names else next(
            (n for n in c.names if c.info[n].kind == "date"), None)
        cols = [x for x in cols if x != date and c.numeric(x)]
        return [({"test": test, "fecha": date, "col": cols[0]}, "time series")] if date and cols else []
    return run


_RESOLVERS = {
    "normality": _normality, "fits": _fits, "best_distribution": _best, "same_distribution": _same_distribution,
    "equal_variance": _equal_variance, "compare": _compare, "association": _association, "one_value": _one_value,
    "sample_size": _sample_size, "seasonality": _series("stl"), "stationarity": _series("estacionariedad"),
    "autocorrelation": _series("autocorrelacion"),
}
assert set(_RESOLVERS) == set(V.GOALS)

_TWO_COLUMNS = {"chi2", "pearson", "spearman", "kendall", "parcial", "mantel_haenszel", "t_pareada", "wilcoxon_pareado"}


def _named_test(c: Columns, test: str, cols: list[str], item: dict) -> Request:
    """The user asked for this test: only place the columns in its slots."""
    pet: Request = {"test": test}
    control = [x for x in item.get("control") or [] if x in c.names]
    if test in ("matriz_correlacion", "friedman"):
        pet["cols"] = cols
    elif test in _TWO_COLUMNS:
        cols = [*cols, item["by"]] if len(cols) == 1 and item.get("by") in c.names else cols
        pet.update(col=cols[0] if cols else None, col2=cols[1] if len(cols) > 1 else None)
        if test == "parcial":
            pet["cols"] = control or cols[2:]
        elif test == "mantel_haenszel":
            pet["grupo"] = (control or [item.get("by")] + cols[2:])[0]
        elif item.get("by") in c.names and item["by"] not in cols[:2]:
            pet["grupo"] = item["by"]
    elif test in ("stl", "estacionariedad", "autocorrelacion"):
        pet.update(next(iter(_series(test)(c, cols, item)), ({}, ""))[0])
    else:
        cols, by = _split(c, cols, item)
        pet.update(col=cols[0] if cols else None, grupo=by)
        if not by and len(cols) > 1:
            pet["col2"] = cols[1]
    if item.get("subject") in c.names:
        pet["sujeto"] = item["subject"]
    for k, key in (("value", "valor_h0"), ("effect", "efecto"), ("period", "periodo"), ("lags", "retardos"),
                   ("alpha", "alfa"), ("equal_variances", "varianzas_iguales"), ("power", "potencia")):
        if item.get(k) is not None:
            pet[key] = item[k]
    if item.get("event") not in (None, ""):
        pet["exito"] = str(item["event"])
    if item.get("alt") in V.ALTERNATIVES:
        pet["alternativa"] = V.ALTERNATIVES[item["alt"]]
    if item.get("dist"):
        pet["distribucion"] = V.DISTRIBUTIONS.get(str(item["dist"]).lower(), item["dist"])
    return {k: v for k, v in pet.items() if v not in (None, [], "")}


# How a user names a test, in any language. A test the model writes without the user naming it is only its guess at the
# method, and the data choose better: it is read as the goal below.
_NAMED = {
    "shapiro": r"shapiro", "anderson": r"anderson", "qq": r"q-?q\b", "levene": r"levene", "fligner": r"fligner",
    "t_welch": r"welch|student|\bt[- ]?test|\bt de\b|prueba t\b|test t\b", "anova": r"anova|f[- ]test",
    "mann_whitney": r"mann|whitney", "kruskal": r"kruskal", "permutacion": r"permuta", "ks2": r"kolmogorov|smirnov|\bks\b",
    "t_pareada": r"paired|paread|student|\bt[- ]?test", "wilcoxon_pareado": r"wilcoxon", "friedman": r"friedman",
    "t_una": r"student|\bt[- ]?test|\bt de\b", "wilcoxon_una": r"wilcoxon", "chi2": r"\bchi|\bji\b|χ|fisher",
    "pearson": r"pearson", "spearman": r"spearman", "kendall": r"kendall", "parcial": r"partial|parcial",
    "mantel_haenszel": r"mantel", "matriz_correlacion": r"matri|all correlations|todas las correl",
}
_TEST_GOAL = {
    "shapiro": "normality", "anderson": "normality", "qq": "normality", "levene": "equal_variance", "fligner": "equal_variance",
    "t_welch": "compare", "anova": "compare", "mann_whitney": "compare", "kruskal": "compare", "permutacion": "compare",
    "ks2": "same_distribution", "t_pareada": "compare", "wilcoxon_pareado": "compare", "friedman": "compare",
    "t_una": "one_value", "wilcoxon_una": "one_value", "chi2": "association", "pearson": "association",
    "spearman": "association", "kendall": "association", "parcial": "association", "mantel_haenszel": "association",
    "matriz_correlacion": "association",
}


def _asked_by_name(test: str, text: str | None) -> bool:
    """"use a non-parametric test" also counts: the user is choosing the method, and the model turned it into a test."""
    return (text is None or test not in _NAMED
            or re.search(_NAMED[test] + r"|param[eé]tric|robust|rank|rango", text, re.I) is not None)


_ENGINE_KEYS = {"col", "col2", "grupo", "sujeto", "fecha", "valor_h0", "distribucion", "exito", "referencia"}


def _one_by_each(items: Any) -> list[dict]:
    """"by":[a,b] is one item per grouping column."""
    out = []
    for it in items if isinstance(items, list) else []:
        if isinstance(it, dict):
            by = it.get("by")
            out += [{**it, "by": b} for b in by] if isinstance(by, list) and by else [it]
    return out


_BETWEEN = re.compile(r"\b(?:relation|associat|correlat|relaci|asociaci|correlaci)\w*\b.{0,30}?\b(?:between|entre)\b(.+)", re.I | re.S)


def _third_as_control(item: dict, c: Columns, text: str | None) -> dict:
    """"Does smoking change the relationship between cough and pain?": the plan lists the three columns together."""
    cols = [x for x in item.get("cols") or [] if x in c.names]
    if item.get("goal") != "association" or len(cols) != 3 or item.get("control") or not (m := _BETWEEN.search(text or "")):
        return item
    pair, rest = [], []
    for x in cols:
        (pair if plain(x).strip() in plain(m[1]) else rest).append(x)
    if len(pair) != 2 or plain(rest[0]).strip() not in plain(text):
        return item
    return {**item, "cols": pair, "control": rest}


def resolve_stats(items: Any, ds: Dataset, text: str | None = None) -> list[tuple[Request, str]]:
    """`stats` items -> (engine request, reason). Items that cannot be resolved are dropped, never invented.
    `text` is the user's request: it tells a test the user named from one the model picked by itself."""
    whole, out = Columns(ds), []
    for item in _one_by_each(items):
        c, only = whole, {}
        item = _third_as_control(_only_named_groups(item, whole, text), whole, text)
        if item.get("filters"):                                # the data that decide are the rows it asks about
            only = {"filtros": subset.resolve(ds, item["filters"])}
            c = Columns(replace(ds, df=subset.keep(ds.df, only["filtros"])))
            item = {k: v for k, v in item.items() if k != "filters"}
        had = len(out)
        out += _requests(c, item, text)
        if only:
            out[had:] = [({**pet, **only}, why) for pet, why in out[had:]]
    unique: list[tuple[Request, str]] = []
    for pet, why in out:
        if pet not in [p for p, _ in unique]:
            unique.append((pet, why))
    return unique[:MAX_REQUESTS]


def _only_named_groups(item: dict, c: Columns, text: str | None) -> dict:
    """"more in Montreal than in Toronto" compares those two, although the column has more groups."""
    by, filters = item.get("by"), item.get("filters") or []
    if not text or by not in c.names or c.info[by].kind != "text" or item.get("goal") != "compare" \
            or any(isinstance(f, dict) and by in (f.get("col"), f.get("column")) for f in filters):
        return item
    said, levels = f" {plain(text)} ", c.df[by].drop_nulls().unique().to_list()
    named = [v for v in levels if len(plain(v).strip()) > 2 and f" {plain(v).strip()} " in said]
    if not 2 <= len(named) < len(levels) or any(plain(a).strip() in plain(b) for a in named for b in named if a != b):
        return item
    return {**item, "filters": [*filters, {"col": by, "op": "in", "value": sorted(named)}]}


def _requests(c: Columns, item: dict, text: str | None) -> list[tuple[Request, str]]:
    """One `stats` item -> its engine requests."""
    test = item.get("test")
    engine = V.TESTS.get(test, test if test in V.TEST_NAMES else None)
    if engine and _ENGINE_KEYS & set(item):              # already an engine request (history, study, tests)
        return [({**item, "test": engine}, "")]
    raw = item.get("cols") or item.get("col") or []
    cols = list(dict.fromkeys(x for x in ([raw] if isinstance(raw, str) else raw) if x in c.names))
    if item.get("by") not in c.names:
        item = {k: v for k, v in item.items() if k != "by"}
    if engine and not _asked_by_name(engine, text):
        item, engine = {"goal": _TEST_GOAL[engine], **item}, None
    if engine:
        return [(_named_test(c, engine, cols, item), "requested by the user")]
    return _RESOLVERS[item["goal"]](c, cols, item) if item.get("goal") in _RESOLVERS else []


def ranking_instead(items: Any, named: list[str], ds: Dataset) -> tuple[list[dict], list[dict]]:
    """"Which columns go most with the price?" is not four tests: one query orders every column. `named` are the columns
    the request mentions. Returns (the stats items that stay, the queries that replace the others)."""
    stay, queries = [], []
    for it in items if isinstance(items, list) else []:
        cols = it.get("cols") if isinstance(it, dict) else None
        target = [x for x in cols if x in named] if isinstance(cols, list) else []
        if it.get("goal") == "association" and not it.get("control") and cols and len(target) == 1 and len(cols) > MAX_REQUESTS:
            queries.append({"op": "corr", "col": target[0], **({"filters": it["filters"]} if it.get("filters") else {})})
        else:
            stay.append(it)
    return stay, queries


# ------------------------------------------------------------------------------------------------ model
def joint_model(items: Any, ds: Dataset) -> dict[str, Any]:
    """A question about several factors of one column ("weight or power?", "a gap once rank is accounted for?") is not
    answered by one test per factor. If the plan only brought those tests, this is the model that answers it."""
    only = [it.get("filters") for it in _one_by_each(items)]
    if any(f != only[0] for f in only):
        return {}                                              # each test is about different rows
    c, pairs, lists, controls, codes = Columns(ds), [], [], [], set()
    for it in _one_by_each(items):
        if it.get("test") or it.get("goal") not in ("compare", "association"):
            continue
        raw = it.get("cols") or []
        control = [x for x in it.get("control") or [] if x in c.names]
        cols = [x for x in dict.fromkeys([*([raw] if isinstance(raw, str) else raw), it.get("by")])
                if x in c.names and x not in control]
        if len(cols) == 2:
            pairs.append(cols)
            controls += control
        elif len(cols) > 2 and not all(c.numeric(x) for x in cols):      # cols[0] against each of the others
            pairs += [[cols[0], x] for x in cols[1:]]
        elif len(cols) > 2 and len(control) == 1:
            return {"target": control[0], "predictors": cols, **({"filters": only[0]} if only[0] else {})}  # "what goes with having the illness?"
        elif len(cols) > 2:
            lists.append(cols)
        if it.get("by") in c.names and c.numeric(it["by"]):
            codes.add(it["by"])                                          # the plan itself uses that number as groups
    if not pairs and lists and c.levels(lists[0][0]) == 2 < max(c.levels(x) for x in lists[0]):
        return {"target": lists[0][0], "predictors": lists[0][1:], **({"filters": only[0]} if only[0] else {})}  # yes/no column first, then what may go with it
    pairs += [[ls[0], x] for ls in lists if any(ls[0] in p for p in pairs) for x in ls[1:]]
    count = lambda x: sum(x in p for p in pairs)
    mixed = controls and not all(c.numeric(x) for x in [*pairs[0], *controls])      # a partial correlation needs numbers
    often = [x for x in dict.fromkeys(x for p in pairs for x in p) if count(x) > 1 or len(pairs) == 1 and mixed]
    target = next((x for x in often if c.numeric(x) and not c.categorical(x) and x not in codes),
                  next((x for x in often if c.levels(x) == 2), None))
    if not target:
        return {}
    others = dict.fromkeys([x for p in pairs if target in p for x in p if x != target] + controls)
    usable = [x for x in others if c.numeric(x) or c.levels(x) <= MAX_LEVELS and c.info[x].kind != "date"]
    if len(usable) < 2:
        return {}
    return {"target": target, "selection": "none", **({"filters": only[0]} if only[0] else {}),
            "predictors": [{"col": x, "as": "categorical"} if x in codes and c.levels(x) > 2 else x for x in usable[:6]]}


def _value(v: Any) -> Any:
    return V.VALUES.get(v, v) if isinstance(v, str) else v


def resolve_model(block: Any, text: str | None = None) -> dict[str, Any]:
    """English `model` block -> engine block. Engine keys pass through unchanged. `text` is the request."""
    if not isinstance(block, dict) or not block:
        return {}
    out: dict[str, Any] = {}
    loose = {k: block[k] for k in V.PREDICT_KEYS if k in block}      # {"horizon": 12} without the "predict" around it
    if loose:
        block = {**{k: v for k, v in block.items() if k not in loose}, "predict": {**loose, **(block.get("predict") or {})}}
    for k, v in block.items():
        key = V.MODEL_KEYS.get(k, k)
        if v in (None, "", [], {}):
            continue
        if key == "modelo":
            v = V.MODELS.get(v, v)
            if v in ("auto", "sugerir"):
                continue
        elif key == "predictores" and isinstance(v, list):
            v = [p if isinstance(p, str) else {V.PREDICTOR_KEYS.get(a, a): _value(b) for a, b in p.items()}
                 for p in v if isinstance(p, (str, dict))]
        elif key == "prediccion":
            v = _predict(v)
            if not v:
                continue
        elif key == "candidatos" and isinstance(v, list):
            v = [resolve_model(x) for x in v if isinstance(x, dict)]
        elif key == "validacion" and isinstance(v, dict):
            v = {{"type": "tipo", "test_share": "prop_test"}.get(a, a): _value(b) for a, b in v.items()}
        elif key in ("accion", "seleccion", "validacion", "agregacion"):
            v = _value(v)
        out[key] = v
    ahead = out.get("prediccion") or {}
    if out.get("fecha") and not ahead.get("horizonte") and any(out["fecha"] in r and len(r) > 1 for r in ahead.get("filas") or []):
        del out["fecha"]               # "at 285 degrees on 12 February at 12:00" is one case, not a forecast of the series
    if "modo" not in out and out.get("accion", "ajustar") == "ajustar" and (out.get("base") or out.get("modelo")):
        if out.get("base") or out.get("predictores") or out.get("fecha"):
            out["modo"] = "manual"     # a type without predictors keeps the automatic choice of predictors
    if out.get("fecha") and out.get("predictores") and text and not (out.get("base") or out.get("modelo")) and not any(
            plain(p if isinstance(p, str) else str(p.get("col"))) in plain(text) for p in out["predictores"]):
        del out["predictores"]         # a forecast with predictors needs their future values: only if the user names them
    given = [p if isinstance(p, str) else str(p.get("col")) for p in out.get("predictores") or []]
    if given and "seleccion" not in out and (len(given) <= 3 or text and all(plain(g) in plain(text) for g in given)):
        out["seleccion"] = "ninguna"   # the user chose the predictors: none is dropped, the result says which ones matter
    rows = (out.get("prediccion") or {}).get("filas")
    if rows and not out.get("predictores") and not out.get("base"):
        # "what is y when a = 3": the model must contain the columns the user gives, and only those are known
        out["predictores"] = list(dict.fromkeys(k for r in rows for k in r))
        out.setdefault("seleccion", "ninguna")
    return out


_OF_THE_DATA = ("filtros", "respuesta", "fecha", "valor", "periodo", "agregacion", "predictores", "exposicion", "exito")


def keep_the_rest(pet: dict, specs: dict[str, dict]) -> dict:
    """"Use the logarithm of hp": the model writes only the predictor that changes. The others of the base model stay."""
    base, given = specs.get(pet.get("base")) or {}, pet.get("predictores") or []
    if base.get("filtros"):
        pet = {"filtros": base["filtros"], **pet}              # still a model of those rows
    before = {p if isinstance(p, str) else p.get("col"): p for p in base.get("predictores") or []}
    if not given or not all(isinstance(p, dict) and p.get("transformacion") and p.get("col") in before for p in given):
        return pet
    return {**pet, "predictores": list({**before, **{p["col"]: p for p in given}}.values())}


def complete_comparison(pet: dict, specs: dict[str, dict]) -> dict:
    """"Compare it with a gamma model": the options that do not say their columns use those of the model already fitted.
    Without this the program would choose other predictors, or not know the date column. `specs` are the fitted ones."""
    if pet.get("accion") != "comparar" or not pet.get("candidatos"):
        return pet
    named = [c["base"] for c in [*pet["candidatos"], pet] if c.get("base") in specs]
    same = [i for i, s in specs.items() if s.get("respuesta") == pet.get("respuesta")]
    if not named and not same:
        return pet
    ref = specs[(named or same[-1:])[0]]
    known = {k: ref[k] for k in _OF_THE_DATA if ref.get(k) and not pet.get(k)}
    options = []
    for c in pet["candidatos"]:
        own = {k: v for k, v in specs.get(c.get("base"), {}).items() if k not in ("accion", "prediccion", "candidatos", "base")}
        options.append({**known, "seleccion": "ninguna", **own, **{k: v for k, v in c.items() if k != "base"}})
    return {**{k: v for k, v in pet.items() if k != "base"}, **known, "candidatos": options}


def periods_ahead(pet: dict, df: pl.DataFrame) -> dict:
    """"Next month" on daily sales is 30 points, not one: the horizon the user says, in points of this series."""
    ahead = dict(pet.get("prediccion") or {})
    unit = ahead.pop("unidad", None)
    seconds = {"hour": 3600, "day": 86400, **{en: next(f[0] for f in FRECUENCIAS if f[2] == es) for en, es in
                                (("week", "semana"), ("month", "mes"), ("quarter", "trimestre"), ("year", "año"))}}
    try:
        point = next(f[0] for f in FRECUENCIAS if f[2] == time_series(df, pet.get("fecha"), pet.get("respuesta")).frecuencia)
    except NoAplica:
        point = seconds.get(unit, 1)                   # the engine will say why it is not a series
    ahead["horizonte"] = min(500, max(1, round(int(ahead.get("horizonte") or 1) * seconds.get(unit, point) / point)))
    return {**pet, "prediccion": ahead}


def _predict(v: Any) -> dict:
    if not isinstance(v, dict):
        return {}
    out = {V.PREDICT_KEYS.get(a, a): b for a, b in v.items() if b not in (None, "", [], {})}
    if isinstance(out.get("filas"), dict):
        out["filas"] = [out["filas"]]
    rows = out.get("filas")
    if isinstance(rows, list) and len(rows) > 1 and all(isinstance(r, dict) for r in rows):
        keys = [k for r in rows for k in r]
        if len(keys) == len(set(keys)):        # [{"wt": 3}, {"hp": 120}] is one car written in two pieces
            out["filas"] = [{k: x for r in rows for k, x in r.items()}]
    if out.get("fijar") and not (out.get("variar") or out.get("filas")):
        out["filas"] = [out.pop("fijar")]      # fixed values and nothing to vary: it is one concrete case
    return out


# ------------------------------------------------------------------------------------------------ whole plan
_PLAN_KEYS = {"modelo": "model", "estudio": "study", "analyze": "answer"}


def normalize(obj: dict, columns: list[str]) -> dict:
    """One plan shape whatever the spelling: English keys, real column names, lists where lists are expected."""
    if "cols" in obj and ("goal" in obj or "test" in obj):     # a bare stats item, without the envelope
        obj = {"stats": [obj], "answer": True}
    out = {_PLAN_KEYS.get(k, k): v for k, v in obj.items()}
    if "tests" in out:
        out["stats"] = [*(out.get("stats") or []), *(out.pop("tests") or [])]
    queries = [q for q in out.get("queries") or [] if isinstance(q, dict)] if isinstance(out.get("queries"), list) else []
    for q in [q for q in queries if not q.get("op")]:          # {"queries":[..., {"stats":[...]}]}: an envelope inside a list
        if isinstance(q.get("stats"), list):
            out["stats"] = [*(out.get("stats") or []), *q["stats"]]
            queries.remove(q)
            out["queries"] = list(queries)
    for q in queries:
        if q.get("op") == "describe" and isinstance(q.get("by"), str) and q.get("col"):      # "which sex is taller?"
            q.update(op="agg", agg=q.get("agg") or "mean")
        if q.get("op") == "agg" and not q.get("by") and q.get("col") and q.get("agg", "sum") in ("sum", "mean", "min", "max", "count"):
            how = q.pop("agg", "sum")                          # a total without groups is a single figure
            q.update(op="calc", name=f"{how} of {q['col']}", formula=f"{how}([{anchor(q.pop('col'), columns) or q['name'][len(how) + 4:]}])")
    goals = [q for q in queries if q.get("op", q.get("goal")) in V.GOALS]      # {"op":"one_value"}: a goal in the wrong list
    if goals:
        out["queries"] = [q for q in queries if q not in goals]
        out["stats"] = [*(out.get("stats") or []),
                        *({"goal": q.get("op") or q["goal"], "cols": q.get("cols") or [q.get("col")],
                           **{k: v for k, v in q.items() if k not in ("op", "col", "cols")}} for q in goals)]
    if isinstance(out.get("missing"), str) and re.fullmatch(r"\W*(none|no|nothing|null|n/?a)?\W*", out["missing"], re.I):
        out["missing"] = ""
    out = anchor_columns(out, columns)
    for chart in out.get("charts") if isinstance(out.get("charts"), list) else []:
        if isinstance(chart, dict) and chart.get("group") in (chart.get("x"), chart.get("y")):
            chart.pop("group", None)       # a column cannot be an axis and the colour at the same time
    return out


# ------------------------------------------------------------------------------------------------ several series
_SAME_CHART = ("type", "x", "agg", "bucket", "filters", "horizontal", "stacked")


def _ys(chart: dict) -> list[str]:
    y = chart.get("y")
    return [y] if isinstance(y, str) else [c for c in y or [] if isinstance(c, str)]


def one_chart(charts: list, together: bool) -> tuple[list, bool]:
    """«En un solo gráfico»: the charts of the plan that differ only in "y" become one chart with several series
    (the model tends to write one chart per column). Returns the charts and whether any were joined."""
    if not together:
        return charts, False
    out: list = []
    joined = False
    for c in charts:
        if not isinstance(c, dict) or c.get("group") or c.get("type") not in ("line", "area", "bar") or not _ys(c):
            out.append(c)
            continue
        host = next((o for o in out if isinstance(o, dict) and not o.get("group") and _ys(o)
                     and all(o.get(k) == c.get(k) for k in _SAME_CHART)), None)
        if host is None:
            out.append(dict(c))
            continue
        host["y"] = [*_ys(host), *(y for y in _ys(c) if y not in _ys(host))]
        host["title"] = host.get("title") or c.get("title")
        joined = True
    return out, joined


def distinct_titles(charts: list, texts: dict) -> None:
    """Two charts of one plan with the same title and different content («Diferencia garaje-vivienda» over gar and over
    viv): the title says what neither shows, so both take the title of what they draw."""
    titles = [c.get("title") for c in charts if isinstance(c, dict)]
    for c in charts:
        if isinstance(c, dict) and c.get("title") and titles.count(c["title"]) > 1:
            c["title"] = default_title(c, texts)


def default_title(chart: dict, texts: dict) -> str:
    """Title for a chart the model left without one (before: «line: ano»), in the language of the chat."""
    x, ys = chart.get("x") or "", _ys(chart)
    if chart.get("type") == "histogram" or not ys:
        return texts["dist_chart"].format(col=x) if chart.get("type") == "histogram" else texts["count_chart"].format(by=x)
    if chart.get("type") == "scatter":
        return texts["vs_chart"].format(y=ys[0], x=x)
    cols = ys[0] if len(ys) == 1 else ", ".join(ys[:-1]) + texts["and"] + ys[-1]
    return texts["by_chart"].format(cols=cols, x=x)
