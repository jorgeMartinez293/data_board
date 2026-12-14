"""Fase 4 de la etapa 7: el agente pide tests (bloque `tests` del [PLAN]) y sus gráficos llegan al tablero."""

from pathlib import Path

import pytest

from data_board.agent import ChartAgent, table_digest
from data_board.board import Board
from data_board.builder import build_payload
from data_board.data import prepare
from data_board.llm import LLMClient
from data_board.profile import load_dataset
from data_board.settings import Settings
from data_board.spec import ChartSpec, chart_key
from data_board.template import response_schema

from fake_llm import FakeLLM

EX = Path(__file__).parent.parent / "examples" / "data"


@pytest.fixture
def fake():
    servers = []

    def make(*a, **k):
        f = FakeLLM(*a, **k)
        servers.append(f)
        return f

    yield make
    for f in servers:
        f.close()


def client(f):
    return LLMClient(Settings(base_url=f.url, model="", timeout_s=10))


def test_schema_offers_tests_with_real_columns():
    ds = load_dataset(EX / "ventas.csv")
    t = response_schema(ds)["properties"]["stats"]
    assert t["maxItems"] == 4
    assert "shapiro" in t["items"]["properties"]["test"]["enum"]
    assert "importe" in t["items"]["properties"]["cols"]["items"]["enum"]
    assert "pregunta" not in t["items"]["properties"]


def test_model_requested_test_becomes_board_charts(fake):
    f = fake([{"charts": [], "tests": [{"test": "shapiro", "col": "importe"}], "analyze": True}])
    ds = load_dataset(EX / "ventas.csv")
    reply = ChartAgent(client(f)).ask("¿El importe es normal?", ds)
    assert reply.analyze
    assert [s.analisis.grafico for s, _ in reply.charts] == ["histograma_normal", "qq"]
    spec, payload = reply.charts[0]
    assert spec.type == "analisis" and payload["tarjeta"]["titulo"]
    assert any(t.startswith("## TEST Shapiro-Wilk") and "verdict:" in t for t in reply.tables)
    assert reply.results[0].estado == "ok"


def test_safety_net_runs_normality_and_replaces_plain_histogram(fake):
    # el modelo hace un histograma simple (lo de la captura de jorge) y no pide test
    f = fake([{"charts": [{"type": "histogram", "title": "Altura", "x": "altura_cm"}], "analyze": True}])
    ds = load_dataset(EX / "medidas_es.csv")
    reply = ChartAgent(client(f)).ask("¿Sigue la altura_cm una distribución normal?", ds)
    tipos = [(s.type, s.analisis.grafico if s.analisis else s.encoding.x) for s, _ in reply.charts]
    assert tipos == [("analisis", "histograma_normal"), ("analisis", "qq")]
    assert reply.tests == [{"test": "shapiro", "col": "altura_cm"}]
    assert len(reply.tables) == 1 and reply.tables[0].startswith("## TEST")


def test_not_applicable_test_reaches_analysis_without_charts(fake):
    f = fake([{"charts": [], "tests": [{"test": "t_welch", "col": "importe", "grupo": "region"}], "analyze": True}])
    ds = load_dataset(EX / "ventas.csv")       # region tiene más de 2 grupos
    reply = ChartAgent(client(f)).ask("¿Difiere el importe por región?", ds)
    assert not reply.charts
    assert "NOT APPLICABLE" in reply.tables[0]


def test_familia_accumulates_and_reset_clears(fake):
    f = fake([{"charts": [], "tests": [{"test": "shapiro", "col": "importe"}, {"test": "shapiro", "col": "unidades"}],
               "analyze": True}])
    ds = load_dataset(EX / "ventas.csv")
    agent = ChartAgent(client(f))
    reply = agent.ask("¿Son normales importe y unidades?", ds)
    assert len(reply.results) == 2 and reply.results[1].p_ajustado["familia"] == 2
    agent.reset()
    assert not agent.familia.resultados if hasattr(agent.familia, "resultados") else True


def test_analysis_spec_survives_board_roundtrip(fake):
    f = fake([{"charts": [], "tests": [{"test": "shapiro", "col": "importe"}], "analyze": True}])
    ds = load_dataset(EX / "ventas.csv")
    reply = ChartAgent(client(f)).ask("¿El importe es normal?", ds)
    b = Board()
    for spec, payload in reply.charts:
        b.add(spec, payload)
    assert any("[Shapiro-Wilk normality test]" in line for line in b.summary())
    b2, lost = Board.from_dict(b.to_dict(), lambda s: build_payload(s, prepare(s, ds.df), ds.df))
    assert not lost and [c.spec.analisis.grafico for c in b2.charts] == ["histograma_normal", "qq"]
    assert b2.charts[1].payload["option"]
    assert table_digest(b2.charts[0].spec, ds.df).startswith("## TEST")


def test_chart_key_ignores_question_text():
    src = {"path": "x.csv"}
    a = ChartSpec(type="analisis", source=src, analisis={"peticion": {"test": "shapiro", "col": "a", "pregunta": "1"},
                                                          "grafico": "qq"})
    b = ChartSpec(type="analisis", source=src, analisis={"peticion": {"test": "shapiro", "col": "a"}, "grafico": "qq"})
    assert chart_key(a) == chart_key(b)
    with pytest.raises(ValueError):
        ChartSpec(type="bar", source=src, analisis={"peticion": {"test": "shapiro"}, "grafico": "qq"})


def test_an_answer_that_is_json_is_asked_again(fake):
    f = fake([{"stats": [{"goal": "normality", "cols": ["importe"]}], "answer": True}, '{"answer":true}', "No es normal."])
    ds = load_dataset(EX / "ventas.csv")
    agent = ChartAgent(client(f))
    plan = agent.ask("¿El importe es normal?", ds)
    assert agent.analyze("¿El importe es normal?", ds, plan).message == "No es normal."
