"""A complete study asked for in the chat runs to the end and is explained (`data_board/estudio/chat.py`)."""

import json
from pathlib import Path

import pytest

from data_board.agent import ChartAgent
from data_board.builder import build_payload
from data_board.data import prepare
from data_board.llm import LLMClient
from data_board.profile import load_dataset
from data_board.protocol.language import ENGLISH, SPANISH, detect
from data_board.settings import Settings

from fake_llm import FakeLLM

SALES = load_dataset(Path(__file__).parent.parent / "examples" / "data" / "ventas.csv")


@pytest.fixture
def agent():
    servers = []

    def make(*script):
        f = FakeLLM([s if isinstance(s, str) else json.dumps(s) for s in script])
        servers.append(f)
        return ChartAgent(LLMClient(Settings(base_url=f.url, model="", timeout_s=10)))

    yield make
    for f in servers:
        f.close()


def test_study_is_computed_charted_and_reported(agent):
    a = agent({"study": True, "answer": True}, {"kind": "explain", "target": "importe"}, "El importe depende de las unidades.")
    plan = a.ask("haz un estudio completo del importe", SALES, [])
    assert plan.estudio and plan.analyze and plan.results and plan.modelo_resultado["estado"] == "ok"
    assert 2 <= len(plan.charts) <= 4
    for spec, _ in plan.charts:                                      # they survive reopening the board
        assert build_payload(spec, prepare(spec, SALES.df), SALES.df)
    out = a.analyze("haz un estudio completo del importe", SALES, plan)
    assert out.message == "El importe depende de las unidades."
    assert "COMPLETE STUDY" in a._history[-2]["content"]             # follow-up questions can read it


def test_invented_figures_are_replaced_by_the_report_of_the_code(agent):
    a = agent({"study": True}, {"kind": "explain", "target": "importe"}, "Sube 98765,4 por unidad.", "Sube 98765,4 por unidad.")
    plan = a.ask("haz un estudio completo del importe", SALES, [])
    out = a.analyze("haz un estudio completo del importe", SALES, plan)
    assert "98765" not in out.message and out.message and out.verificacion["modo"] == "sustituida"


def test_goal_without_a_column_says_what_can_be_studied(agent):
    a = agent({"study": True}, {"kind": "explain"}, "Puedes estudiar el importe.")
    plan = a.ask("haz un estudio completo", SALES, [])
    assert plan.analyze and "importe" in plan.tables[0] and not plan.charts
    assert a.analyze("haz un estudio completo", SALES, plan).message == "Puedes estudiar el importe."


def test_short_spanish_requests_are_spanish():
    assert detect("analiza a fondo este fichero", ENGLISH) is SPANISH
    assert detect("show me a chart", SPANISH) is ENGLISH
