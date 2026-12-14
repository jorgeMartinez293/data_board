"""Extended StatQA score: counts the tests added to the engine after the bank was built (Kendall, partial correlation,
Mantel-Haenszel, two-sample KS, uniform fit). The labels in `casos.jsonl` are not touched: this reads the original
StatQA methods (`metodos_statqa`) when scoring, so both scores can be compared run by run.

    python tests/banco_agente/extended_metric.py base e1-ingles ...

A column "x_num" counts as "x": it is the numeric reading the app makes of a text column such as "154lbs".

task    right family of test and every expected column (control columns included when the method needs them)
strict  one of the methods StatQA marks as applicable, or its direct equivalent in the engine, and the columns
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
EQUIVALENT = {  # StatQA method -> engine tests that answer the same question with the same null hypothesis
    "Shapiro-Wilk Test of Normality": {"shapiro"}, "Anderson-Darling Test": {"anderson", "shapiro"},
    "Kolmogorov-Smirnov Test for Normality": {"shapiro", "anderson"}, "Lilliefors Test": {"shapiro", "anderson"},
    "Kolmogorov-Smirnov Test for Exponential distribution": {"bondad_ajuste"},
    "Kolmogorov-Smirnov Test for Gamma distribution": {"bondad_ajuste"},
    "Kolmogorov-Smirnov Test for Uniform distribution": {"bondad_ajuste"},
    "Kolmogorov-Smirnov Test": {"ks2"},
    "Pearson Correlation Coefficient": {"pearson"}, "Spearman Correlation Coefficient": {"spearman"},
    "Kendall Correlation Coefficient": {"kendall"}, "Partial Correlation Coefficient": {"parcial"},
    "Chi-square Independence Test": {"chi2"}, "Fisher Exact Test": {"chi2"}, "Mantel-Haenszel Test": {"mantel_haenszel"},
    "Levene Test": {"levene", "fligner"}, "Mood Variance Test": {"fligner", "levene"}, "Bartlett Test": {"levene", "fligner"},
    "F-Test for Variance": {"levene", "fligner"},
}
FAMILY = {"correlacion": {"pearson", "spearman", "kendall", "parcial", "matriz_correlacion"},
          "tabla_contingencia": {"chi2", "proporciones", "mantel_haenszel"}, "varianza": {"levene", "fligner"},
          "distribucion": {"shapiro", "anderson", "qq", "ajuste", "bondad_ajuste", "ks2"}}


def score(row: dict, case: dict) -> tuple[bool, bool]:
    """(task, strict) for one case."""
    if row["tarea"] == "descriptiva":
        return bool(row.get("tarea_ok")), bool(row.get("estricto_ok"))
    ids, chosen = set(row.get("ids") or []), {c.removesuffix("_num") for c in row.get("columnas_elegidas") or []}
    methods, control = set(case["metodos_statqa"]), set(case["columnas_control"])
    main = set(case["columnas"]) - control
    stratified = bool(methods & {"Partial Correlation Coefficient", "Mantel-Haenszel Test"})
    family = set(FAMILY[row["tarea"]])
    if methods == {"Kolmogorov-Smirnov Test"}:
        family = {"ks2"}                       # two columns against each other: a normality test does not answer it
    ok = set().union(*(EQUIVALENT.get(m, set()) for m in methods))
    if stratified:                             # the same test without the control column answers another question
        family = ok = ok & {"parcial", "mantel_haenszel"}
        main |= control
    cols = main <= chosen
    return bool(ids & family) and cols, bool(ids & ok) and cols


def load_cases() -> dict[str, dict]:
    return {c["id"]: c for c in map(json.loads, open(HERE / "statqa" / "casos.jsonl", encoding="utf-8"))}


def rows(name: str) -> list[dict]:
    return [json.loads(x) for x in open(HERE / "salidas" / name / "resultados.jsonl", encoding="utf-8")]


def main(names: list[str]) -> None:
    cases = load_cases()
    for name in names:
        data = rows(name)
        scored = [(r, *score(r, cases[r["id"]])) for r in data]
        n = len(scored)
        mean = lambda xs: 100 * sum(xs) / len(xs) if xs else 0.0  # noqa: E731
        print(f"{name}: n={n}  extended task {mean([t for _, t, _ in scored]):.1f}  strict {mean([s for _, _, s in scored]):.1f}"
              f"  | original task {mean([bool(r.get('tarea_ok')) for r in data]):.1f} strict "
              f"{mean([bool(r.get('estricto_ok')) for r in data]):.1f}  | {sum(r['segundos'] for r in data) / n:.2f} s, "
              f"prompt {sum(r.get('tokens') or 0 for r in data) // n}, gen {sum(r.get('gen') or 0 for r in data) // n}")
        for task in sorted({r["tarea"] for r in data}):
            part = [x for x in scored if x[0]["tarea"] == task]
            errors = Counter(r.get("error") or "no family/cols" for r, t, _ in part if not t)
            print(f"   {task:20} {len(part):4}  task {mean([t for _, t, _ in part]):5.1f}  strict {mean([s for _, _, s in part]):5.1f}  {dict(errors)}")


if __name__ == "__main__":
    main(sys.argv[1:])
