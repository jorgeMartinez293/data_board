"""Cantidades derivadas entre columnas (diferencia, ratio, % de variación, total): la columna calculada es lo que se
dibuja, nunca sus partes por separado, y dos gráficos no comparten título con contenido distinto.

Caso real de jorge (14-dic): «¿Qué provincias tienen mayor diferencia entre garaje y vivienda?» -> Qwen definió
dif-gar-viv = gar-pm2 - viv-pm2 pero dibujó la media de gar-pm2 y la de viv-pm2, las dos con el mismo título."""

from __future__ import annotations

import json

import polars as pl
import pytest

from data_board.agent import ChartAgent
from data_board.llm import LLMResult
from data_board.profile import load_dataset
from data_board.protocol.computed import add_columns, derived_problems, describe, unsigned_gaps, use_derived
from data_board.protocol.language import SPANISH
from data_board.protocol.plan import distinct_titles

PREGUNTA = "¿Qué provincias tienen mayor diferencia entre garaje y vivienda?"
PLAN_JORGE = {
    "charts": [
        {"type": "bar", "title": "Diferencia garaje-vivienda por provincia", "x": "prv", "y": "gar-pm2", "agg": "mean",
         "sort": "-y", "horizontal": True},
        {"type": "bar", "title": "Diferencia garaje-vivienda por provincia", "x": "prv", "y": "viv-pm2", "agg": "mean",
         "sort": "-y", "horizontal": True},
    ],
    "columns": [{"name": "dif-gar-viv", "formula": "gar-pm2 - viv-pm2"}],
    "answer": False,
}


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    p = tmp_path_factory.mktemp("deriv") / "precios.csv"
    prv = ["Madrid", "Bizkaia", "Cádiz", "Lugo"] * 6
    viv = [2700.0, 2780, 1440, 1100] * 6
    gar = [1500.0, 1686, 868, 931] * 6
    pl.DataFrame({"prv": prv, "viv-pm2": viv, "gar-pm2": gar, "tras-pm2": [900.0, 950, 600, 500] * 6,
                  "viv-num": [10, 20, 30, 40] * 6, "gar-num": [1, 2, 3, 4] * 6}).write_csv(p)
    return load_dataset(p)


def _plan(ds, plan, text=PREGUNTA):
    plan = json.loads(json.dumps(plan))
    unsigned_gaps(ds, plan.get("columns"), text)
    ds2, ops, problems = add_columns(ds, plan.get("columns"), [text], True)
    use_derived(ds2, plan, [o["column"] for o in ops])
    return plan, ds2, ops, problems + derived_problems(ds2, plan, text)


def test_jorge_one_chart_of_the_abs_difference(ds):
    plan, ds2, ops, problems = _plan(ds, PLAN_JORGE)
    assert problems == []
    assert ops[0]["formula"] == "abs(gar-pm2 - viv-pm2)"
    assert len(plan["charts"]) == 1
    assert plan["charts"][0]["y"] == "dif-gar-viv"
    assert plan["charts"][0]["title"] == "Diferencia garaje-vivienda por provincia"   # same title in both: kept


def test_answer_gets_which_side_is_larger(ds):
    _plan_, ds2, ops, _p = _plan(ds, PLAN_JORGE)
    line = describe(ds2, ops)[0]
    assert "Which is larger, row by row: [viv-pm2] in 24 rows, [gar-pm2] in 0 rows" in line


@pytest.mark.parametrize("text", [
    "Diferencia: ¿cuánto más cara es la vivienda que el garaje en cada provincia?",
    "diferencia neta entre vivienda y garaje",
    "difference: how much more does a house cost than a garage?",
    "beneficio por provincia",                                   # no difference word: a margin keeps its sign
])
def test_sign_kept_when_the_request_gives_a_direction(ds, text):
    plan = {"columns": [{"name": "d", "formula": "viv-pm2 - gar-pm2"}]}
    unsigned_gaps(ds, plan["columns"], text)
    assert plan["columns"][0]["formula"] == "viv-pm2 - gar-pm2"


def test_only_a_subtraction_of_columns_takes_abs(ds):
    cols = [{"name": "r", "formula": "viv-pm2 / gar-pm2"}, {"name": "m", "formula": "viv-pm2 - 100"},
            {"name": "p", "formula": "(viv-pm2 - gar-pm2) / gar-pm2 * 100"}]
    unsigned_gaps(ds, cols, "diferencia entre vivienda y garaje")
    assert [c["formula"] for c in cols] == ["viv-pm2 / gar-pm2", "viv-pm2 - 100", "(viv-pm2 - gar-pm2) / gar-pm2 * 100"]


def test_one_chart_with_both_parts_as_series(ds):
    plan = {"charts": [{"type": "bar", "title": "Diferencia vivienda-trastero", "x": "prv", "y": ["viv-pm2", "tras-pm2"],
                        "agg": "mean"}], "columns": [{"name": "dif", "formula": "viv-pm2 - tras-pm2"}]}
    plan, *_r, problems = _plan(ds, plan, "mayor diferencia entre vivienda y trastero")
    assert plan["charts"][0]["y"] == "dif" and problems == []


def test_parts_with_titles_of_their_own_lose_them(ds):
    plan = {"charts": [{"type": "bar", "title": f"Total de {c}", "x": "prv", "y": c, "agg": "sum"} for c in ("viv-num", "gar-num")],
            "columns": [{"name": "total", "formula": "viv-num + gar-num"}]}
    plan, *_r = _plan(ds, plan, "compraventas totales sumando viviendas y garajes")
    assert len(plan["charts"]) == 1 and plan["charts"][0]["y"] == "total" and "title" not in plan["charts"][0]


def test_a_used_column_leaves_the_charts_alone(ds):
    plan = {"charts": [{"type": "bar", "title": "Vivienda", "x": "prv", "y": "viv-pm2"},
                       {"type": "bar", "title": "Diferencia", "x": "prv", "y": "dif"}],
            "columns": [{"name": "dif", "formula": "viv-pm2 - gar-pm2"}]}
    plan, *_r, problems = _plan(ds, plan)
    assert [c["y"] for c in plan["charts"]] == ["viv-pm2", "dif"] and problems == []


def test_a_title_that_says_difference_over_one_column_asks_again(ds):
    plan = {"charts": [{"type": "bar", "title": "Diferencia garaje-vivienda por provincia", "x": "prv", "y": "gar-pm2"}]}
    *_r, problems = _plan(ds, plan)
    assert len(problems) == 1 and "draws gar-pm2 as it is" in problems[0]


def test_parts_without_a_column_ask_again(ds):
    plan = {"charts": [{"type": "bar", "title": "Diferencia", "x": "prv", "y": "gar-pm2"},
                       {"type": "bar", "title": "Diferencia", "x": "prv", "y": "viv-pm2"}]}
    *_r, problems = _plan(ds, plan)
    assert len(problems) == 1 and "abs(gar-pm2 - viv-pm2)" in problems[0]


@pytest.mark.parametrize("plan,text", [
    ({"charts": [{"type": "bar", "x": "prv", "y": ["viv-pm2", "gar-pm2"]}]}, "vivienda y garaje por provincia"),
    ({"charts": [{"type": "bar", "x": "prv", "y": ["viv-pm2", "gar-pm2"]}], "stats": [{"goal": "compare"}]},
     "¿hay diferencia entre vivienda y garaje?"),
    ({"charts": [{"type": "scatter", "x": "gar-pm2", "y": "viv-pm2"}]}, "diferencia entre vivienda y garaje"),
])
def test_no_retry_when_parts_are_what_was_asked(ds, plan, text):
    assert derived_problems(ds, plan, text) == []


def test_two_charts_never_share_a_title():
    charts = [{"type": "bar", "title": "Diferencia", "x": "prv", "y": "gar-pm2"},
              {"type": "bar", "title": "Diferencia", "x": "prv", "y": "viv-pm2"},
              {"type": "bar", "title": "Otro", "x": "prv", "y": "viv-num"}]
    distinct_titles(charts, SPANISH.texts)
    assert [c["title"] for c in charts] == ["gar-pm2 por prv", "viv-pm2 por prv", "Otro"]


class _Guion:
    def __init__(self, *respuestas):
        self.respuestas = list(respuestas)

    def chat(self, messages, schema=None, context=None, on_text=None, on_first=None):
        r = self.respuestas.pop(0) if len(self.respuestas) > 1 else self.respuestas[0]
        return LLMResult(r if isinstance(r, str) else json.dumps(r, ensure_ascii=False), 0.1, 100, 10, 0, 0.05, 0.05)


def test_agent_draws_the_difference(ds):
    agent = ChartAgent(_Guion(PLAN_JORGE, {"data_hold_it": True}))
    reply = agent.ask(PREGUNTA, ds)
    assert [sp.title for sp, _p in reply.charts] == ["Diferencia garaje-vivienda por provincia"]
    assert reply.templates[0]["y"] == "dif-gar-viv"
    assert reply.columns[0]["formula"] == "abs(gar-pm2 - viv-pm2)"
