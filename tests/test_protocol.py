"""protocol/: the model's English JSON -> engine requests, and the chat language kept apart from it."""

import re
from datetime import date, datetime, time, timedelta

import numpy as np
import polars as pl
import pytest

from data_board.agent import queries_to_charts
from data_board.checks import figures
from data_board.data import prepare
from data_board.facts import chart_facts
from data_board.modelos.diseno import define_la_respuesta
from data_board.profile import load_dataset
from data_board.protocol.language import ENGLISH, SPANISH, detect, drop_invented_units, english_values, is_question, localize, other_language, plain, promise
from data_board.protocol.digest import result_digest, stand_outs
from data_board.protocol.plan import (anchor, complete_comparison, joint_model, keep_the_rest, normalize, peaks, periods_ahead, repeated_rows, resolve_model,
                                      resolve_stats, unexplained, columns_of)
from data_board.formulas import bracket_columns, calculate
from data_board.protocol.complete import complete, count_by_condition, event_problems, read_figures
from data_board.protocol.computed import add_columns, calc, calc_problems, describe, undefined
from data_board.queries import run_queries
from data_board.spec import ChartSpec
from data_board.stats.verificar import verificar
from data_board.stats.motor import ejecutar as run_test


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    rng = np.random.default_rng(3)
    n = 200
    x = rng.normal(10, 2, n)
    path = tmp_path_factory.mktemp("p") / "d.csv"
    pl.DataFrame({
        "Height cm": x, "weight": 2 * x + rng.normal(0, 1, n), "skewed": rng.lognormal(0, 1.2, n),
        "dose": rng.choice(["a", "b", "c"], n), "sex": rng.choice(["f", "m"], n), "smokes": rng.integers(0, 2, n),
        "sick ": rng.integers(1, 3, n), "level": rng.integers(0, 4, n), "date": pl.date_range(
            pl.date(2020, 1, 1), pl.date(2020, 1, 1) + pl.duration(days=n - 1), eager=True),
    }).write_csv(path)
    return load_dataset(path)


def pick(ds, item, text=None):
    return [r for r, _ in resolve_stats([item], ds, text)]


def test_names_are_anchored_without_guessing():
    cols = ["SHORTNESS OF BREATH", "sick ", "Año_de_alta", "price", "prices"]
    assert anchor("shortness_of_breath", cols) == "SHORTNESS OF BREATH" and anchor("sick", cols) == "sick "
    assert anchor("ano de alta", cols) == "Año_de_alta" and anchor("cost", cols) is None
    plan = normalize({"charts": [{"x": "SICK", "y": "price", "group": "price"}],
                      "model": {"target": "Price", "predict": {"at": [{"Sick": 1}]}}}, cols)
    assert plan["charts"] == [{"x": "sick ", "y": "price"}]
    assert plan["model"] == {"target": "price", "predict": {"at": [{"sick ": 1}]}}


@pytest.mark.parametrize("item, test", [
    ({"goal": "normality", "cols": ["weight"]}, "shapiro"),
    ({"goal": "fits", "cols": ["skewed"], "dist": "exponential"}, "bondad_ajuste"),
    ({"goal": "association", "cols": ["Height cm", "weight"]}, "pearson"),
    ({"goal": "association", "cols": ["Height cm", "skewed"]}, "spearman"),
    ({"goal": "association", "cols": ["dose", "sex"]}, "chi2"),
    ({"goal": "association", "cols": ["level", "smokes"]}, "chi2"),              # two numeric codes, not paired measures
    ({"goal": "association", "cols": ["smokes", "weight"]}, "t_welch"),          # a 0/1 column and a measure
    ({"goal": "association", "cols": ["smokes", "sick "], "control": ["sex"]}, "mantel_haenszel"),
    ({"goal": "association", "cols": ["sex", "smokes", "sick "], "control": ["sex"]}, "mantel_haenszel"),
    ({"goal": "association", "cols": ["Height cm", "weight"], "control": ["skewed"]}, "parcial"),
    ({"goal": "compare", "cols": ["weight"], "by": "sex"}, "t_welch"),
    ({"goal": "compare", "cols": ["weight"], "by": "dose"}, "anova"),
    ({"goal": "compare", "cols": ["sex"], "by": "weight"}, "t_welch"),            # swapped columns
    ({"goal": "compare", "cols": ["weight", "Height cm"]}, "t_pareada"),
    ({"goal": "compare", "cols": ["smokes"], "by": "sex"}, "proporciones"),
    ({"goal": "equal_variance", "cols": ["weight", "Height cm"]}, "levene"),
    ({"goal": "same_distribution", "cols": ["weight"], "by": "sex"}, "ks2"),
    ({"goal": "same_distribution", "cols": ["smokes", "sick "]}, "chi2"),
    ({"goal": "compare", "cols": ["smokes"], "by": "sick ", "control": ["sex"]}, "mantel_haenszel"),
    ({"goal": "one_value", "cols": ["weight"], "value": 0}, "t_una"),
    ({"goal": "seasonality", "cols": ["weight"]}, "stl"),
])
def test_goal_picks_the_test_from_the_data(ds, item, test):
    assert pick(ds, item)[0]["test"] == test


def test_every_resolved_request_runs(ds):
    from data_board.stats import ejecutar
    for goal, cols in (("association", ["smokes", "weight"]), ("equal_variance", ["weight", "Height cm"]),
                       ("same_distribution", ["weight", "skewed"]), ("association", ["level", "smokes"])):
        for pet in pick(ds, {"goal": goal, "cols": cols}):
            assert ejecutar(ds.df, pet).estado == "ok", pet


def test_a_test_named_by_the_user_wins_and_a_guess_does_not(ds):
    item = {"goal": "association", "cols": ["level", "smokes"], "test": "pearson"}
    assert pick(ds, item, "is level related to smokes?")[0]["test"] == "chi2"
    assert pick(ds, item, "Pearson correlation of level and smokes")[0]["test"] == "pearson"
    item = {"test": "kruskal", "cols": ["weight"], "by": "dose"}
    assert pick(ds, item, "usa un test no paramétrico")[0]["test"] == "kruskal"
    assert pick(ds, item, "does weight change with dose?")[0]["test"] == "anova"


def test_unknown_columns_or_goals_are_dropped(ds):
    assert pick(ds, {"goal": "association", "cols": ["nope", "weight"]}) == []
    assert pick(ds, {"goal": "magic", "cols": ["weight"]}) == []


def test_model_block():
    auto = resolve_model({"target": "y"})
    assert auto == {"respuesta": "y"}
    asked = resolve_model({"target": "y", "predict": {"at": {"x": 3}}})         # the given column must be in the model
    assert asked["prediccion"] == {"filas": [{"x": 3}]} and asked["predictores"] == ["x"] and asked["seleccion"] == "ninguna"
    assert resolve_model({"target": "y", "date": "d", "horizon": 12})["prediccion"] == {"horizonte": 12}
    fixed = resolve_model({"target": "y", "predict": {"fix": {"x": 3}}})
    assert fixed["prediccion"] == {"filas": [{"x": 3}]}
    manual = resolve_model({"base": "m1", "type": "ets"})
    assert manual == {"base": "m1", "modelo": "ets", "modo": "manual"}
    order = resolve_model({"target": "y", "date": "d", "type": "arima", "order": [1, 1, 0]})
    assert order["modo"] == "manual" and order["orden"] == [1, 1, 0]


def test_chat_language_is_independent():
    assert detect("¿Cuál es la media?") is SPANISH and detect("What is the mean of x?") is ENGLISH
    assert detect("mpg wt", ENGLISH) is ENGLISH                                   # no clue: keeps the last one
    assert is_question("Is price normal?") and not is_question("draw price by region")
    text = "It rises 3.345 (p < 0.001), n = 12345; ARIMA(1,1,0), 2024-01-05, 45.2%."
    assert localize(text, ENGLISH) == text
    assert localize(text, SPANISH) == "It rises 3,345 (p < 0,001), n = 12.345; ARIMA(1,1,0), 2024-01-05, 45,2%."
    known = english_values(["MAPE 8.255%, total 1234"])
    assert localize("un 8,255%, un 8.255% y 1.234", SPANISH, known) == "un 8,255%, un 8,255% y 1234"
    assert localize("R² de 0.003", SPANISH, {3.0}) == "R² de 0,003"
    assert localize("son 1,234 y 1.234", SPANISH, {1.234}) == "son 1,234 y 1,234"


def test_currency_is_only_kept_when_the_data_mention_it():
    from data_board.protocol.language import drop_invented_units
    assert drop_invented_units("sube 302 € al mes", ["importe 302"]) == "sube 302 al mes"
    assert drop_invented_units("sube 302 € al mes", ["importe (€)"]) == "sube 302 € al mes"


def test_the_rest_of_a_percentage_counts_as_traced():
    from data_board.stats import verificar
    assert verificar("explica el 17%; el 83% restante no", [], extra=["R² 0.17"])[0]
    assert not verificar("explica el 17%; el 82% restante no", [], extra=["R² 0.17"])[0]


def test_direct_arithmetic_between_traced_figures_is_accepted():
    from data_board.stats import verificar
    src = ["male 8.355, female 8.017; n = 601; 430 rows"]
    assert verificar("male 8.355 frente a 8.017 (0.34 más)", [], extra=src)[0]
    assert verificar("430 de 601 filas, el 71.5%", [], extra=src)[0]
    assert not verificar("male 8.355 frente a 8.017 (0.84 más)", [], extra=src)[0]
    assert verificar("casi 600 filas", [], extra=src)[0] and not verificar("casi 700 filas", [], extra=src)[0]
    assert not verificar("hay 430 filas, el 64.2%", [], extra=src)[0]


# ------------------------------------------------------------------------------------------------ several factors, pairs
def _ds(tmp_path, **cols):
    path = tmp_path / "d.csv"
    pl.DataFrame(cols).write_csv(path)
    return load_dataset(path)


def test_several_factors_of_one_column_bring_a_joint_model(tmp_path):
    rng = np.random.default_rng(1)
    ds = _ds(tmp_path, y=rng.normal(50, 5, 60), a=rng.normal(0, 1, 60), b=rng.normal(0, 1, 60), g=["u", "v", "w"] * 20)
    two = [{"goal": "association", "cols": ["a", "y"]}, {"goal": "association", "cols": ["b", "y"]}]
    assert joint_model(two, ds) == {"target": "y", "predictors": ["a", "b"], "selection": "none"}
    mixed = [{"goal": "association", "cols": ["g", "y"], "control": ["a"]}]
    assert joint_model(mixed, ds)["predictors"] == ["g", "a"]
    assert resolve_stats(mixed, ds)                                  # it used to recurse for ever
    assert not joint_model(two[:1], ds)
    assert joint_model([{"goal": "association", "cols": ["y", "g", "a"]}], ds)["predictors"] == ["g", "a"]
    assert joint_model([{"goal": "compare", "cols": ["y"], "by": ["g", "a"]}], ds)["target"] == "y"
    assert not joint_model([{"goal": "association", "cols": ["a", "y"], "control": ["b"]}], ds)   # partial correlation


def test_same_subject_in_both_groups_is_paired_and_higher_sets_the_side(tmp_path):
    rng = np.random.default_rng(2)
    base = rng.normal(10, 3, 12)
    ds = _ds(tmp_path, extra=[*base, *(base + 2 + rng.normal(0, .5, 12))], drug=[1] * 12 + [2] * 12, ID=[*range(12)] * 2)
    p_of = lambda item: run_test(ds.df, resolve_stats([{"goal": "compare", "cols": ["extra"], "by": "drug", **item}], ds)[0][0])
    r = p_of({})
    assert r.test in ("t_pareada", "wilcoxon_pareado") and r.p < 0.01
    assert p_of({"alt": "greater"}).p == pytest.approx(r.p)                      # nobody said which group: two-sided
    assert p_of({"higher": 2}).p < 0.01 < 0.9 < p_of({"higher": 1}).p


def test_higher_sets_the_side_between_independent_groups(tmp_path):
    rng = np.random.default_rng(3)
    ds = _ds(tmp_path, v=[*rng.normal(10, 1, 40), *rng.normal(12, 1, 40)], g=[9] * 40 + [10] * 40)
    p_of = lambda side: run_test(ds.df, resolve_stats([{"goal": "compare", "cols": ["v"], "by": "g", "higher": side}], ds)[0][0]).p
    assert p_of(10) < 0.01 < 0.9 < p_of(9)


def test_digest_says_when_there_is_no_single_winner(tmp_path):
    rng = np.random.default_rng(4)
    ds = _ds(tmp_path, v=[*rng.normal(5, 1, 40), *rng.normal(5.05, 1, 40), *rng.normal(9, 1, 40)], g=["a"] * 40 + ["b"] * 40 + ["c"] * 40)
    text = result_digest(run_test(ds.df, resolve_stats([{"goal": "compare", "cols": ["v"], "by": "g"}], ds)[0][0]))
    assert "highest: c, different from all the others" in text and "NOT significantly different from" in text


def test_a_forecast_only_takes_predictors_the_user_names():
    block = {"target": "y", "date": "d", "predictors": ["price"], "horizon": 6}
    assert "predictores" not in resolve_model(block, "what will y be in six months?")
    assert resolve_model(block, "forecast y using price")["predictores"] == ["price"]


def test_repeated_rows_of_one_person_are_reported(tmp_path):
    assert "only 5 different Subject" in repeated_rows(_ds(tmp_path, Subject=[*range(5)] * 4, v=range(20)))
    assert not repeated_rows(_ds(tmp_path, Subject=[*range(20)], v=range(20)))


def test_joint_model_target(tmp_path):
    rng = np.random.default_rng(5)
    ds = _ds(tmp_path, ill=[0, 1] * 30, age=rng.normal(50, 9, 60), bmi=rng.normal(25, 3, 60), wage=rng.normal(9, 2, 60),
             diet=[1, 2, 3, 4] * 15, sex=["f", "f", "m"] * 20)
    a = lambda *cols, **k: {"goal": "association", "cols": list(cols), **k}
    by = lambda y, g: {"goal": "compare", "cols": [y], "by": g}
    assert joint_model([a("ill", "age", "bmi")], ds) == {"target": "ill", "predictors": ["age", "bmi"]}
    assert joint_model([a("age", "bmi", "wage", control=["ill"])], ds)["target"] == "ill"
    assert not joint_model([a("wage", "age", "bmi")], ds)                       # only a correlation matrix
    assert joint_model([by("wage", "sex"), a("wage", "age", "bmi")], ds)["predictors"] == ["sex", "age", "bmi"]
    got = joint_model([by("wage", "diet"), by("wage", "sex"), a("sex", "diet")], ds)
    assert got["target"] == "wage" and got["predictors"] == [{"col": "diet", "as": "categorical"}, "sex"]
    assert joint_model([by("ill", "sex"), a("ill", "age")], ds)["target"] == "ill"


def test_options_of_a_comparison_use_the_columns_of_the_fitted_model():
    fitted = {"m1": {"respuesta": "y", "predictores": [{"col": "a"}], "modelo": "lineal", "modo": "manual", "accion": "ajustar"},
              "m2": {"respuesta": "v", "fecha": "d", "modelo": "arima", "orden": [1, 1, 1], "modo": "auto", "accion": "ajustar"}}
    got = complete_comparison({"accion": "comparar", "respuesta": "y", "candidatos": [{"modelo": "lineal"}, {"modelo": "gamma"}]}, fitted)
    assert [c["predictores"] for c in got["candidatos"]] == [[{"col": "a"}]] * 2
    got = complete_comparison({"accion": "comparar", "respuesta": "v", "candidatos": [{"base": "m2"}, {"modelo": "ets"}]}, fitted)
    assert got["fecha"] == "d" and got["candidatos"][0]["orden"] == [1, 1, 1] and got["candidatos"][1]["fecha"] == "d"
    fresh = {"accion": "comparar", "respuesta": "z", "candidatos": [{"modelo": "ets"}]}
    assert complete_comparison(fresh, fitted) == fresh


def test_formulas_with_a_constant_nobody_gave_are_rejected(tmp_path):
    ds = _ds(tmp_path, gas=[10, 20], sales=[100, 200], sale_day=["2026-06-01", "2026-06-02"], start=["18:30", "19:15"])
    add = lambda formula, text, **k: add_columns(ds, [{"name": "c", "formula": formula}], [text], **k)
    assert 'in "missing"' in add("gas * 0.08", "gas cost per batch")[2][0]
    assert add("gas * 0.08", "gas cost at 0,08 € per m3")[1] and add("sales * 1.21", "con el 21% de IVA")[1]
    assert add("sales / 1000 * 3.6", "in other units")[1] and add('if(gas > 15, "big", "small")', "two groups")[1]
    new, _, _ = add("weekday(sale_day)", "por día de la semana", spanish=True)
    assert new.df["c"].to_list() == ["lunes", "martes"]
    assert calc_problems(ds, [{"op": "calc", "name": "n", "formula": "count_if(start >= 19:00)"}], []) == []
    assert calculate(ds.df, "count_if(start >= 19:00)")["value"] == 1
    assert calculate(ds.df, 'mean(days_between("sale_day", 2026-06-03))')["value"] == 1.5


def test_queries_take_the_filters_of_a_chart(tmp_path):
    ds = _ds(tmp_path, kind=["a", "a", "b"], x=[1.5, 2.5, 90.0])
    out = run_queries(ds, [{"op": "describe", "col": "x", "filters": [{"col": "kind", "op": "==", "value": "A"}]}])[0]
    assert "| 2 |" in out and "only the 2 of 3 rows" in out and "90" not in out


def test_changing_one_predictor_keeps_the_others_of_the_base_model():
    specs = {"m2": {"predictores": [{"col": "wt"}, {"col": "hp"}]}}
    log = {"base": "m2", "predictores": [{"col": "hp", "transformacion": "log"}]}
    assert [p["col"] for p in keep_the_rest(log, specs)["predictores"]] == ["wt", "hp"]
    assert keep_the_rest(log, specs)["predictores"][1]["transformacion"] == "log"
    only = {"base": "m2", "predictores": [{"col": "wt"}]}
    assert keep_the_rest(only, specs) == only                          # removing one is the user's choice


def test_numeric_codes_are_not_matched_with_the_names_of_the_question(tmp_path):
    ds = _ds(tmp_path, am=[0, 1, 1], mpg=[10.5, 20.1, 21.2])
    used = columns_of([{"test": "t_welch", "col": "mpg", "grupo": "am"}])
    note = unexplained(ds, used, "¿gastan (mpg) lo mismo los automáticos y los manuales?")
    assert "am = 0" in note and "names am." in note
    assert "am" not in unexplained(ds, used, "does mpg differ between am 0 and 1?").replace("means", "")


def test_units_measured_several_times_are_found_without_a_telling_name(tmp_path):
    rows = [(chick, day, 1 + chick % 2, 40 + 8 * day + chick) for chick in range(20) for day in range(6)]
    ds = _ds(tmp_path, weight=[r[3] for r in rows], Time=[r[1] for r in rows], Chick=[r[0] for r in rows], Diet=[r[2] for r in rows])
    assert "20 different Chick" in repeated_rows(ds, {"weight", "Diet"})
    rng = np.random.default_rng(4)
    ds = _ds(tmp_path, age=rng.integers(20, 40, 120), children=rng.integers(0, 4, 120), x=rng.normal(size=120))
    assert repeated_rows(ds, {"x"}) == ""


def test_two_peaks_are_reported(tmp_path):
    rng = np.random.default_rng(5)
    ds = _ds(tmp_path, two=[*rng.normal(55, 5, 100), *rng.normal(80, 5, 150)], one=rng.normal(0, 1, 250))
    assert "2 separate peaks" in peaks(ds, [{"test": "mejor_distribucion", "col": "two"}])
    assert peaks(ds, [{"test": "shapiro", "col": "one"}]) == ""


def test_automatic_smoothing_follows_a_series_that_grows():
    from data_board.modelos.series import _sf_ets
    t = np.arange(96)
    y = (100 + 3 * t) * (1 + 0.2 * np.sin(2 * np.pi * t / 12)) + np.random.default_rng(1).normal(0, 3, 96)
    assert _sf_ets(y, 12, {}, 12, [95]).media[-1] > y[:12].mean() * 2


def test_one_case_written_in_pieces_is_one_case():
    rows = lambda r: resolve_model({"target": "mpg", "predict": {"rows": r}})["prediccion"]["filas"]
    assert rows([{"wt": 3}, {"hp": 120}]) == [{"wt": 3, "hp": 120}]
    assert rows([{"wt": 3}, {"wt": 4}]) == [{"wt": 3}, {"wt": 4}]


def test_a_goal_among_the_queries_is_still_a_test():
    plan = normalize({"queries": [{"op": "describe", "col": "x"}, {"op": "one_value", "col": "x", "value": 8, "of": "mean"}]}, ["x"])
    assert plan["queries"] == [{"op": "describe", "col": "x"}]
    assert plan["stats"] == [{"goal": "one_value", "cols": ["x"], "value": 8, "of": "mean"}]


def test_groups_named_in_the_question_are_the_ones_compared(tmp_path):
    df = pl.DataFrame({"city": ["Austin"] * 40 + ["Dallas"] * 40 + ["Waco"] * 40 + ["Rare"] * 2,
                       "price": [float(i % 7) for i in range(122)]})
    ds = _ds(tmp_path, **df.to_dict(as_series=False))
    item = [{"goal": "compare", "cols": ["price"], "by": "city"}]
    pet = resolve_stats(item, ds, "is Austin more expensive than Dallas?")[0][0]
    assert pet["test"] == "t_welch" and pet["filtros"][0]["value"] == ["Austin", "Dallas"]
    assert "filtros" not in resolve_stats(item, ds, "does the price change with the city?")[0][0]


def test_groups_too_small_for_the_engine_do_not_choose_the_test(tmp_path):
    df = pl.DataFrame({"g": ["a"] * 40 + ["b"] * 40 + ["c"] * 2, "y": [float(i % 7) for i in range(82)]})
    assert resolve_stats([{"goal": "compare", "cols": ["y"], "by": "g"}], _ds(tmp_path, **df.to_dict(as_series=False)), "y by g")[0][0]["test"] == "t_welch"


@pytest.mark.parametrize("text, ok", [
    ("La media es 8,9 frente a 3,4. Es casi el doble.", False), ("La media es 8,9 frente a 4,4: el doble.", True),
    ("Rises from 3.0 to 9.1, almost twice.", False), ("Es el doble.", True)])
def test_multiples_said_in_words_match_the_figures(text, ok):
    assert verificar(text, [], extra=["8.9 3.4 4.4 3.0 9.1"])[0] is ok


def test_month_chart_of_several_years_says_the_usual_month():
    dates = [date(y, m, 1) for y in (2020, 2021, 2022) for m in range(1, 13)]
    df = pl.DataFrame({"d": dates, "v": [10.0 + (20 if x.month == 7 else 0) + x.year - 2020 for x in dates]})
    spec = ChartSpec.model_validate({"type": "bar", "source": {"path": "d.csv"}, "encoding": {"x": "d", "y": "v"},
                                     "transform": {"aggregate": "mean", "time_bucket": "month"}})
    assert "highest July (mean 31)" in chart_facts(spec, prepare(spec, df), df)


def test_miles_per_gallon_is_explained_as_the_inverse_of_consumption(tmp_path):
    ds = _ds(tmp_path, **{"MPG.city": [20.5, 30.1, 25.2], "Weight": [3000.5, 2000.1, 2500.7]})
    assert "LOWER MPG.city" in unexplained(ds, {"MPG.city", "Weight"}, "peso y consumo")


def test_a_share_also_says_how_many_rows(tmp_path):
    ds = _ds(tmp_path, v=[0.5, 1.5, 2.5, 3.5])
    line = run_queries(ds, [{"op": "calc", "name": "high", "formula": "count_if(v > 1) / count() * 100"}])[0]
    assert "= 75 (3 rows of 4)" in line


def test_text_in_another_alphabet_or_with_invented_units_is_caught():
    assert verificar("No implica因果关系.", [], extra=["a"])[1] == ["因果关系"]
    assert verificar("No implica因果关系.", [], extra=["因果"])[0]
    assert drop_invented_units("error of 19 ppb, 70 kg", ["Ozone", "weight_kg"]) == "error of 19, 70 kg"


def test_dates_that_describe_each_row_are_correlated(tmp_path):
    hired = [date(1990 + i, 1 + i % 12, 3) for i in range(35)]
    ds = _ds(tmp_path, hired=hired, pay=[50000.5 - 500 * i for i in range(35)])
    for item in ({"goal": "association", "cols": ["hired", "pay"]}, {"goal": "compare", "cols": ["pay"], "by": "hired"}):
        pet = resolve_stats([item], ds, "do the veterans earn more?")[0][0]
        assert pet["test"] == "spearman"
        assert run_test(ds.df, pet).estadistico["valor"] == pytest.approx(-1)


def test_horizon_is_said_in_calendar_units(tmp_path):
    days = [date(2024, 1, 1) + timedelta(days=i) for i in range(60)]
    ds = _ds(tmp_path, d=days, v=[float(i % 7) + 0.5 for i in range(60)])
    pet = resolve_model({"target": "v", "date": "d", "predict": {"horizon": 2, "unit": "month"}})
    assert periods_ahead(pet, ds.df)["prediccion"] == {"horizonte": 61}


def test_figures_kept_as_text_can_be_used(tmp_path):
    marks = ["7,9", "5.1", "NP", "Exento", *[f"{i},5" for i in range(1, 10)]]
    ds = _ds(tmp_path, mark=marks, race=["3:30:00", "1h 45m", "48 min", "DNF", *[f"2:{i}0:00" for i in range(6)], "3:00:00", "3:10:00", "3:20:00"])
    assert all("number([" in c.summary for c in ds.columns)
    assert calculate(ds.df, "max(number(mark))")["value"] == 9.5
    assert calculate(ds.df, "max(number(race))")["value"] == 210
    assert calculate(ds.df, "count_if(is_empty(number(mark)))")["value"] == 2


def test_describe_by_group_is_the_mean_of_each_group():
    assert normalize({"queries": [{"op": "describe", "col": "h", "by": "sex"}]}, ["h", "sex"])["queries"] == [
        {"op": "agg", "col": "h", "by": "sex", "agg": "mean"}]


def test_a_plan_that_needs_a_text_column_as_a_number_gets_it(tmp_path):
    ds = _ds(tmp_path, mark=["7,9", "NP", *[f"{i},5" for i in range(1, 10)]], group=["a", "b", "a"] * 3 + ["a", "b"])
    plan = read_figures({"charts": [{"type": "bar", "x": "group", "y": "Mark", "agg": "mean"}, {"type": "bar", "x": "mark", "agg": "count"}],
                         "stats": [{"goal": "compare", "cols": ["mark"], "by": "group"}],
                         "queries": [{"op": "describe", "col": "mark", "filters": [{"col": "mark", "op": ">", "value": 5}]}]}, ds)
    assert plan["columns"] == [{"name": "mark_num", "formula": "number([mark])"}]
    assert plan["charts"][0]["y"] == "mark_num" and plan["charts"][1]["x"] == "mark"
    assert plan["stats"][0]["cols"] == ["mark_num"] and plan["queries"][0]["filters"][0]["col"] == "mark_num"
    more, ops, problems = add_columns(ds, plan["columns"])
    assert not problems and more.df["mark_num"].null_count() == 1
    assert "columns" not in read_figures({"queries": [{"op": "describe", "col": "mark"}]}, more)


def test_a_cut_chart_says_so_and_years_are_not_cut(tmp_path):
    ds = _ds(tmp_path, year=[1949 + i // 2 for i in range(24)], name=[f"n{i}" for i in range(24)], v=[i + 0.5 for i in range(24)])
    tpl = queries_to_charts([{"op": "agg", "by": "year", "col": "v", "agg": "sum"}], ds)[0][0]
    assert "limit" not in tpl and tpl["sort"] == "x"
    spec = ChartSpec.model_validate({"type": "bar", "source": {"path": "d.csv"}, "encoding": {"x": "name", "y": "v"},
                                     "transform": {"aggregate": "sum", "sort": "-y", "limit": 5}})
    assert "only 5 of the 24 values of name" in chart_facts(spec, prepare(spec, ds.df), ds.df)


def test_number_written_as_a_column_and_charts_by_time_of_day(tmp_path):
    ds = _ds(tmp_path, t=["3:30:00", "DNF", *[f"2:{i}0:00" for i in range(6)]] * 6, at=[time(i % 24, i) for i in range(48)])
    plan = read_figures({"queries": [{"op": "describe", "col": "number(t)"}], "charts": [{"type": "bar", "x": "at", "agg": "count"}]}, ds)
    assert plan["queries"][0]["col"] == "t_num" and plan["charts"][0]["x"] == "at_hour"
    assert [c["formula"] for c in plan["columns"]] == ["number([t])", "hour([at])"]
    assert not add_columns(ds, plan["columns"])[2]


def test_values_on_another_scale_are_said(tmp_path):
    ds = _ds(tmp_path, mark=[*[4 + i / 10 for i in range(50)], 68.0, 100.0])
    more, _, _ = add_columns(ds, [{"name": "m", "formula": "mark * 1"}, {"name": "half", "formula": "if(mark > 10, 5, mark)"}])
    m, half = describe(more)
    assert "2 values go from 68 to 100" in m and "WARNING" not in half


def test_the_bar_counts_the_condition_of_the_question(tmp_path):
    ds = _ds(tmp_path, subject=["a", "a", "b", "b"], mark=[3.5, 4.5, 3.5, 9.5])
    plan = {"charts": [{"type": "bar", "x": "subject", "y": "mark", "agg": "count"}],
            "queries": [{"op": "calc", "name": "failed", "formula": "count_if(mark < 5) / count() * 100"}]}
    got = count_by_condition(plan, ds.df.columns)
    assert got["charts"][0]["agg"] == "mean" and got["columns"] == [{"name": "% of rows", "formula": "if(mark < 5, 100, 0)"}]
    more, _, problems = add_columns(ds, got["columns"])
    assert not problems and more.df.group_by("subject").agg(pl.col("% of rows").mean()).sort("subject")["% of rows"].to_list() == [100, 50]
    two = {"charts": [{"type": "bar", "x": "subject", "agg": "count"}], "queries": [{"op": "calc", "formula": "count_if(mark < 5) / count_if(mark > 2)"}]}
    assert "columns" not in count_by_condition(two, ds.df.columns)


def test_the_chart_draws_the_column_made_for_the_question(tmp_path):
    ds = _ds(tmp_path, city=["a", "b"], price=[10.5, 20.5], area=[1.5, 2.5])
    def plan():
        return {"columns": [{"name": "price_m2", "formula": "price / area"}], "charts": [{"type": "bar", "x": "city", "y": "price", "agg": "mean"}]}
    assert complete(plan(), ds, "how much is a square metre in each city?")["charts"][0]["y"] == "price_m2"
    assert complete(plan(), ds, "price by city, and add the price per m2")["charts"][0]["y"] == "price"
    odd = {"charts": [{"type": "bar", "x": "city", "y": "price", "agg": "count_if"}], "queries": [{"op": "calc", "formula": "count_if(price < 15)"}]}
    assert complete(odd, ds, "which city has more cheap ones?")["charts"][0] == {"type": "bar", "x": "city", "y": "rows", "agg": "sum"}


def test_a_goal_written_among_the_queries_is_still_a_test():
    plan = normalize({"queries": [{"op": "describe", "col": "v"}, {"goal": "one_value", "cols": ["v"], "value": 20, "of": "mean"}]}, ["v"])
    assert plan["stats"] == [{"goal": "one_value", "cols": ["v"], "value": 20, "of": "mean"}] and len(plan["queries"]) == 1


def test_nothing_is_significant_without_a_test(tmp_path):
    said = "La diferencia es estadísticamente significativa."
    assert not verificar(said, [], extra=["describe v: mean 21.9"])[0]
    assert verificar(said, [], extra=["## TEST Welch t\np = 0.003"])[0]
    ds = _ds(tmp_path, v=[19.5, 21.5, 20.5, 18.5, 22.5, 20.0, 19.0, 21.0, 20.2, 19.9])
    r = run_test(ds.df, {"test": "t_una", "col": "v", "valor_h0": 20})
    assert r.conclusion["rechaza_h0"] is False
    assert not verificar(said, [r])[0] and verificar("La diferencia no es estadísticamente significativa.", [r])[0]


def test_the_column_outside_the_relationship_is_the_control(tmp_path):
    yes = [1, 2, 2, 1, 2, 1, 1, 2] * 10
    ds = _ds(tmp_path, SMOKING=yes, COUGH=yes[1:] + yes[:1], PAIN=yes[3:] + yes[:3])
    item = [{"goal": "association", "cols": ["SMOKING", "COUGH", "PAIN"]}]
    pet = resolve_stats(item, ds, "Does smoking influence the relationship between cough and pain?")[0][0]
    assert (pet["test"], pet["col"], pet["col2"], pet["grupo"]) == ("mantel_haenszel", "COUGH", "PAIN", "SMOKING")
    assert resolve_stats(item, ds, "relationship between smoking, cough and pain")[0][0]["test"] == "matriz_correlacion"


def test_units_of_one_kind_are_converted_and_others_refused():
    assert figures(["352.0 MWh", "130100kWh", "2 MWh"])["130100kWh"] == pytest.approx(130.1)
    assert set(figures(["5 €", "6 $"]).values()) == {None}
    calls = figures(["0:11:57", "13:09", "11m 55s", "1002", "0:45:10", "48 min"])
    assert calls["13:09"] == 13.15 and calls["1002"] is None and calls["48 min"] == 48


def test_origin_and_destination_are_counted_as_a_pair(tmp_path):
    ds = _ds(tmp_path, start=["a", "b", "c", "a"], end=["b", "c", "a", "b"])
    plan = complete({"charts": [{"type": "bar", "x": "start", "y": "end", "agg": "count"}]}, ds, "which trip is the most repeated?")
    more, _, problems = add_columns(ds, plan["columns"])
    assert not problems and more.df["start > end"].to_list().count("a > b") == 2 and plan["charts"][0]["x"] == "start > end"


def test_the_event_of_a_column_with_many_values_is_one_against_the_rest(tmp_path):
    ds = _ds(tmp_path, state=["Approved", "Denied", "Withdrawn"] * 4, pay=[i + 0.5 for i in range(12)])
    plan = complete({"model": {"target": "state", "predictors": ["pay"], "predict": {"at": [{"pay": 3}], "event": "approved"}}}, ds, "how likely?")
    more, _, problems = add_columns(ds, plan["columns"])
    assert not problems and more.df["state = Approved"].to_list()[:3] == ["Yes", "No", "No"]
    assert plan["model"]["target"] == "state = Approved" and plan["model"]["event"] == "Yes" and "event" not in plan["model"]["predict"]


def test_an_answer_in_another_language_is_noticed():
    said = "The results show the most frequent stations, but they do not identify the most repeated route. Let me count by both."
    assert "Spanish" in other_language(said, SPANISH) and not other_language(said, ENGLISH)
    assert not other_language("La media de weight es 12,3 y la de Time es 4,5, sin diferencias entre los grupos.", SPANISH)


def test_a_model_asks_which_value_is_the_event(tmp_path):
    ds = _ds(tmp_path, state=["Approved", "Denied", "Withdrawn"] * 4, pay=[i + 0.5 for i in range(12)])
    assert "Approved, " in event_problems({"model": {"target": "state"}}, ds)[0] or "event" in event_problems({"model": {"target": "state"}}, ds)[0]
    two = {"model": {"target": "state", "filters": [{"col": "state", "op": "!=", "value": "Withdrawn"}]}}
    assert not event_problems(two, ds) and complete(two, ds, "")["model"]["target"] == "state"
    only = {"model": {"target": "state", "filters": [{"col": "state", "op": "==", "value": "Approved"}]}}
    assert complete(only, ds, "")["model"] == {"target": "state = Approved", "event": "Yes", "filters": []}


def test_horizon_in_hours(tmp_path):
    ds = _ds(tmp_path, d=[datetime(2024, 1, 1) + timedelta(hours=i) for i in range(60)], v=[float(i % 7) + 0.5 for i in range(60)])
    pet = {"fecha": "d", "respuesta": "v", "prediccion": {"horizonte": 24, "unidad": "hour"}}
    assert periods_ahead(pet, ds.df)["prediccion"] == {"horizonte": 24}
    assert periods_ahead({**pet, "fecha": "x"}, ds.df)["prediccion"] == {"horizonte": 24}


def test_a_promise_of_another_answer_is_noticed():
    for said in ("Permíteme rehacerlo correctamente.", "Let me redo this with a grouped query.", "Reintentaré sin esa variable."):
        assert promise(said)
    assert not promise("Los envíos se recalculan cada día y voy a resumir: la media es 3.")


def test_the_source_of_a_calculated_answer_is_not_a_predictor():
    df = pl.DataFrame({"state": ["a", "b", "c"] * 20, "site": ["x", "y", "x", "y"] * 15, "denied": ["No", "Yes", "No"] * 20})
    assert define_la_respuesta(df, "state", "denied") and not define_la_respuesta(df, "site", "denied")


def test_tests_written_inside_the_queries_are_run():
    item = {"goal": "one_value", "cols": ["price"], "value": 20}
    plan = normalize({"queries": [{"op": "describe", "col": "price"}, {"stats": [item]}]}, ["price"])
    assert plan["stats"] == [item] and plan["queries"] == [{"op": "describe", "col": "price"}]


def test_a_question_about_the_mean_is_tested_on_the_mean(tmp_path):
    ds = _ds(tmp_path, v=[float(i * i * i) + 0.5 for i in range(40)])
    item = {"goal": "one_value", "cols": ["v"], "value": 20}
    assert resolve_stats([{**item, "of": "mean"}], ds)[0][0]["test"] == "t_una"


def test_a_named_team_is_compared_with_the_rest(tmp_path):
    ds = _ds(tmp_path, home=["Real Madrid", "Unicaja", "Baskonia"] * 4, away=["Unicaja", "Baskonia", "Real Madrid"] * 4, people=[float(i) for i in range(12)])
    plan = complete({"stats": [{"goal": "compare", "cols": ["people"], "by": "home"}]}, ds, "¿va más gente cuando juega el Real Madrid?")
    assert plan["stats"][0]["by"] == "Real Madrid?" and '[away] = "Real Madrid"' in plan["columns"][0]["formula"]
    for other in ("¿qué equipo lleva más gente?", "¿va más gente con el Real Madrid o con Unicaja?"):
        assert complete({"stats": [{"goal": "compare", "cols": ["people"], "by": "home"}]}, ds, other)["stats"][0]["by"] == "home"


def test_rows_that_stand_out_from_the_model():
    ds = load_dataset("examples/data/liga.csv")
    from data_board.modelos import enlace
    r = enlace.ejecutar_cacheado(ds.df, {"respuesta": "puntos", "predictores": [{"col": "presupuesto_m"}], "seleccion": "ninguna", "accion": "ajustar"})
    text = stand_outs(r, ds.df)
    gap = [float(o) - float(m) for o, m in re.findall(r" (\d[\d.]*) \(model: ([\d.]+)\)", text)]
    assert "by equipo" in text and gap[:3] == sorted(gap[:3], reverse=True) and gap[0] > 0 > gap[3]
    assert stand_outs(r, ds.df.reverse()) == ""


def test_a_column_without_name_and_times_of_day(tmp_path):
    assert bracket_columns("max(a)", ["", "a", "b c"]) == "max(a)"
    ds = _ds(tmp_path, t=[time(0, 30), time(0, 40), time(0, 50)])
    assert "00:40:00" in run_queries(ds, [{"op": "describe", "col": "t"}])[0]


def test_two_number_columns_with_few_values_are_not_categories(tmp_path):
    pl.DataFrame({"thailand": [1, 2, 3, 4, 5, 6], "india": [2, 2, 3, 5, 6, 7], "won": [0, 1, 1, 0, 1, 0], "paid": [1, 1, 0, 0, 1, 0]}).write_csv(tmp_path / "c.csv")
    data = load_dataset(tmp_path / "c.csv")
    same = lambda a, b: resolve_stats([{"goal": "same_distribution", "cols": [a, b]}], data)[0][0]["test"]  # noqa: E731
    assert same("thailand", "india") == "ks2" and same("won", "paid") == "chi2"


def test_a_count_by_two_columns_is_a_grouped_bar(ds):
    charts, keep = queries_to_charts([{"op": "agg", "by": ["sex", "dose"], "agg": "count"}], ds, ENGLISH)
    assert charts[0]["x"] == "sex" and not keep


def test_a_ratio_also_says_what_the_complete_rows_give(tmp_path):
    pl.DataFrame({"spent": [50, None, 30], "budget": [100, 100, 50]}).write_csv(tmp_path / "b.csv")
    data = load_dataset(tmp_path / "b.csv")
    assert "2 of 3 rows that have every figure: 53.33" in calc(data, {"name": "%", "formula": "sum(spent) / sum(budget) * 100"})
    assert "have every figure" not in calc(data, {"name": "%", "formula": "sum(budget)"})


def test_the_gap_between_two_means_is_worked_out(ds):
    ask = [{"op": "describe", "col": "weight", "filters": [{"col": "sex", "op": "==", "value": v}]} for v in "fm"]
    said = run_queries(ds, ask)
    assert said[-1].startswith("## DIFFERENCE of the means of weight") and len(run_queries(ds, ask[:1])) == 1


def test_a_column_nobody_defined_goes_back_to_the_model(ds):
    plan = lambda y: {"charts": [{"type": "bar", "x": "dose", "y": y}]}  # noqa: E731
    assert undefined(ds, plan("price per unit")) and not undefined(ds, plan("Weight")) and not undefined(ds, plan("count"))


def test_totals_without_groups_gaps_between_figures_and_not_empty_filters(tmp_path, ds):
    q = normalize({"queries": [{"op": "agg", "col": "weight", "agg": "sum"}]}, ds.df.columns)["queries"][0]
    assert q["op"] == "calc" and run_queries(ds, [q])[0].startswith("## QUERY calc sum of weight = ")
    two = [{"op": "calc", "name": v, "formula": f'mean_if(weight, sex = "{v}")'} for v in "fm"]
    assert run_queries(ds, two)[-1].startswith("## DIFFERENCE: f minus m")
    pl.DataFrame({"back": [date(2025, 1, 2), None, date(2025, 1, 9)], "who": ["a", "b", None], "late": [1, 0, 1]}).write_csv(tmp_path / "n.csv")
    data = load_dataset(tmp_path / "n.csv")
    for col in ("back", "who", "late"):
        plan = complete({"queries": [{"op": "describe", "col": "late", "filters": [{"col": col, "op": "!=", "value": None}]}]}, data, "")
        assert f"| {3 if col == 'late' else 2} |" in run_queries(data, plan["queries"])[0].replace("late | ", "| ", 1)


def test_the_unit_in_the_name_of_a_column_decides_the_function(tmp_path):
    pl.DataFrame({"start": ["10:00", "23:30"], "end": ["11:30", "00:30"]}).write_csv(tmp_path / "t.csv")
    data = load_dataset(tmp_path / "t.csv")
    for name, want in (("Time (min)", [90, 60]), ("Time (h)", [1.5, 1]), ("Time", [1.5, 1])):
        assert add_columns(data, [{"name": name, "formula": "hours_between(start, end)"}])[0].df[name].to_list() == want


def test_month_names_follow_the_language_of_the_chat(ds):
    item = [{"name": "month", "formula": "month_name(date)"}]
    assert add_columns(ds, item)[0].df["month"][0] == "January" and add_columns(ds, item, spanish=True)[0].df["month"][0] == "enero"


def test_the_decimals_asked_for_are_applied_to_the_last_column(tmp_path):
    pl.DataFrame({"a": [1, 2], "b": [3, 7]}).write_csv(tmp_path / "t.csv")
    data = load_dataset(tmp_path / "t.csv")
    items = [{"name": "r", "formula": "a / b"}, {"name": "p", "formula": "r * 100"}]
    for text, want in (("el % con 1 decimal", [33.3, 28.6]), ("in %, 2 decimals", [33.33, 28.57]), ("sin decimales", [33, 29])):
        df = add_columns(data, items, [text, "con 5 decimales"])[0].df
        assert df["p"].to_list() == want and df["r"][0] == pytest.approx(1 / 3)
    assert add_columns(data, items, ["el porcentaje"])[0].df["p"][0] == pytest.approx(100 / 3)
    name = [{"name": "t", "formula": 'if(a > 1, "x", "y")'}]
    assert add_columns(data, name, ["con 1 decimal"])[0].df["t"].to_list() == ["y", "x"]


def test_a_new_column_written_among_the_charts_is_moved_to_columns(ds):
    from data_board.protocol.complete import complete
    bar = {"type": "bar", "x": "Day", "y": "Price", "agg": "mean"}
    plan = complete({"charts": [{"type": "columns", "name": "Day", "formula": "weekday(date)"}, bar]}, ds, "price by day of the week")
    assert plan["columns"] == [{"name": "Day", "formula": "weekday(date)"}] and [c["x"] for c in plan["charts"]] == ["Day"]


@pytest.mark.parametrize("kind, bucket, columns, x, formula", [
    ("bar", "hour", [], "when_hour", "hour([when])"),
    ("bar", "day_of_week", [], "when_weekday", "weekday([when])"),
    ("bar", "day", [{"name": "Day", "formula": "weekday(when)"}], "Day", "weekday(when)"),
    ("line", "hour", [], "when", None), ("line", "day", [], "when", None)])
def test_a_chart_by_a_part_of_the_date_gets_its_column(tmp_path, kind, bucket, columns, x, formula):
    from data_board.protocol.complete import complete
    pl.DataFrame({"when": [f"2026-01-0{d} {h:02d}:00" for d in (1, 2, 3) for h in range(24)], "kwh": range(72)}).write_csv(tmp_path / "t.csv")
    data = load_dataset(tmp_path / "t.csv")
    chart = {"type": kind, "x": "when", "y": "kwh", "agg": "mean", "bucket": bucket}
    plan = complete({"charts": [chart], "columns": columns}, data, "use")
    assert plan["charts"][0]["x"] == x and [c["formula"] for c in plan.get("columns") or []] == ([formula] if formula else [])
    assert plan["charts"][0].get("bucket") == ("day" if (kind, bucket) == ("line", "day") else None)


def test_kelvin_to_celsius_is_a_known_conversion(ds):
    from data_board.protocol.computed import invented
    assert not invented(ds, "Price - 273.15", ["to celsius"]) and invented(ds, "Price - 271", ["to celsius"])


def test_requests_that_add_to_the_board_are_recognised():
    for lang, yes, no in ((SPANISH, ["añade un histograma", "y también la temperatura", "ponlo al lado", "y otro por mes"],
                           ["¿cuál es el consumo medio por mes?", "valores agregados por región"]),
                          (ENGLISH, ["add a pie chart", "show the price too"], ["average price by address", "top tools"])):
        assert all(lang.adds.search(plain(t)) for t in yes) and not any(lang.adds.search(plain(t)) for t in no)
