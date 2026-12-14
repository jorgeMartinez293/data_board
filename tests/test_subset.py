"""Tests, models and queries on part of the rows (`data_board/subset.py`)."""

import datetime as dt
import json

import numpy as np
import polars as pl
import pytest

from data_board import subset
from data_board.agent import ChartAgent
from data_board.formulas import calculate
from data_board.llm import LLMClient
from data_board.modelos import enlace as models
from data_board.profile import load_dataset
from data_board.protocol.plan import joint_model, ranking_instead, resolve_stats
from data_board.queries import run_queries
from data_board.settings import Settings

from fake_llm import FakeLLM


@pytest.fixture(scope="module")
def homes(tmp_path_factory):
    """Three cities, 60 months each, with the date written as year and twelfths (2000.083)."""
    rng, rows = np.random.default_rng(0), []
    for city, level in (("Austin", 100), ("Dallas", 130), ("Houston", 900)):
        for m in range(60):
            rows.append((city, round(2010 + m / 12, 3), level + 2 * m + 20 * np.sin(m * np.pi / 6) + rng.normal(0, 3), rng.normal(50, 5)))
    p = tmp_path_factory.mktemp("subset") / "homes.csv"
    pl.DataFrame(rows, schema=["city", "date", "sales", "price"], orient="row").write_csv(p)
    return load_dataset(p)


TWO = [{"col": "city", "op": "==", "value": "austin"}, {"col": "city", "op": "==", "value": "Dallas"}]


def test_two_values_of_one_column_mean_either_and_are_corrected(homes):
    f = subset.resolve(homes, TWO)
    assert f == [{"column": "city", "op": "in", "value": ["Austin", "Dallas"]}]
    assert subset.keep(homes.df, f).height == 120
    assert subset.resolve(homes, f) == f


def test_the_test_is_chosen_for_the_rows_it_is_about(homes):
    (pet, _), = resolve_stats([{"goal": "compare", "cols": ["sales"], "by": "city", "filters": TWO}], homes)
    assert pet["test"] in ("t_welch", "mann_whitney") and pet["filtros"][0]["op"] == "in"      # two groups, not three


def test_unknown_value_goes_back_to_the_model(homes):
    bad = [{"col": "city", "op": "==", "value": "Chicago"}]
    assert subset.problems(homes, {"stats": [{"cols": ["sales"], "filters": bad}]})
    assert subset.problems(homes, {"stats": [{"cols": ["sales"], "filters": TWO}], "model": {}}) == []


def test_forecast_of_one_city_with_a_decimal_date_can_be_reopened(homes):
    f = FakeLLM([json.dumps({"model": {"target": "sales", "date": "date", "predict": {"horizon": 6},
                                       "filters": [{"col": "city", "op": "==", "value": "Houston"}]}, "answer": True})])
    try:
        agent = ChartAgent(LLMClient(Settings(base_url=f.url, model="", timeout_s=10)))
        r = agent.ask("predict the sales of Houston for 6 months", homes, [], None, [])
    finally:
        f.close()
    assert r.modelo_resultado["estado"] == "ok"
    assert "computed only on the rows with city = Houston (60 of 180)" in "\n".join(r.tables)
    spec = r.charts[0][0]
    assert "Houston" in spec.title
    models._CACHE.clear()
    assert models.payload(spec, homes.df)
    stored = next(iter(agent.almacen.modelos.values()))["spec"]
    assert stored["filtros"][0]["value"] == "Houston"          # a change to this model is still about Houston


def test_joint_model_keeps_the_rows(homes):
    items = [{"goal": "association", "cols": ["sales", x], "filters": TWO} for x in ("price", "date")]
    assert joint_model(items, homes)["filters"] == TWO


def test_which_columns_go_most_with_one_is_a_ranking(homes):
    cols = ["sales", "a", "b", "c", "d"]
    stay, queries = ranking_instead([{"goal": "association", "cols": cols}], ["sales"], homes)
    assert stay == [] and queries == [{"op": "corr", "col": "sales"}]
    text = run_queries(homes, queries)[0]
    assert text.index("city | eta") < text.index("price | r")


def test_hour_of_the_day():
    df = pl.DataFrame({"t": [dt.datetime(2024, 1, 1, 18, 30), dt.datetime(2024, 1, 1, 0, 5)], "s": ["07:15", "23:59"]})
    assert calculate(df, "max(hour(t))")["value"] == 18
    assert calculate(df, "max(hour(s)) - min(hour(s))")["value"] == 16


def test_file_with_one_column(tmp_path):
    (tmp_path / "one.csv").write_text("dat\n1\n2\n3.5\n")
    assert load_dataset(tmp_path / "one.csv").df["dat"].to_list() == [1, 2, 3.5]


def test_the_case_asked_for_decides_the_predictors():
    pet = {"respuesta": "wage", "predictores": [{"col": "education"}],
           "prediccion": {"filas": [{"gender": "female", "education": 16, "other": 1}]}}
    assert models.limpiar(pet, ["wage", "gender", "education"], [])["predictores"] == [{"col": "education"}, {"col": "gender"}]


def test_describe_says_when_and_whose_the_extremes_are(homes):
    top = homes.df.sort("sales").row(-1, named=True)
    assert f"city {top['city']}" in run_queries(homes, [{"op": "describe", "col": "sales"}])[0].split("max ")[-1]


def test_a_date_does_not_make_groups(tmp_path):
    p = tmp_path / "s.csv"
    pl.DataFrame({"day": pl.date_range(dt.date(2020, 1, 1), dt.date(2020, 4, 1), eager=True)}).with_row_index("y").write_csv(p)
    (pet, _), = resolve_stats([{"goal": "compare", "cols": ["y"], "by": "day"}], load_dataset(p))
    assert pet == {"test": "stl", "fecha": "day", "col": "y"}


def test_fahrenheit_is_not_an_invented_constant(homes):
    from data_board.protocol.computed import invented
    assert invented(homes, "(price - 32) * 5 / 9", ["en grados"]) == []
    assert invented(homes, "price * 5 / 9", ["x"]) == [5, 9]


def test_the_value_the_question_names_filters_the_whole_plan():
    maths = [{"col": "subject", "op": "==", "value": "Maths"}]
    plan = {"stats": [{"goal": "compare", "cols": ["mark"], "by": "group"}], "charts": [{"x": "subject", "y": "mark"}, {"x": "group", "y": "mark"}],
            "queries": [{"op": "describe", "col": "mark", "filters": [*maths, {"col": "group", "op": "==", "value": "2A"}]},
                        {"op": "describe", "col": "mark", "filters": [*maths, {"col": "group", "op": "==", "value": "2B"}]}]}
    subset.share(plan, "which group does better in maths?")
    assert plan["stats"][0]["filters"] == maths and plan["charts"][1]["filters"] == maths
    assert "filters" not in plan["charts"][0]
    other = {"stats": [{"cols": ["mark"]}], "queries": [{"op": "describe", "filters": maths}]}
    subset.share(other, "which group does better?")
    assert "filters" not in other["stats"][0]


def test_counting_a_yes_no_column_shows_each_answer(tmp_path):
    from data_board.template import to_draft
    p = tmp_path / "d.csv"
    pl.DataFrame({"s": ["a", "b"] * 10, "failed": ["Yes", "No", "No", "No"] * 5}).write_csv(p)
    enc = to_draft({"type": "bar", "x": "s", "y": "failed", "agg": "count"}, load_dataset(p))["encoding"]
    assert enc == {"x": "s", "group": "failed"}
