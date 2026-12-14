"""Fase M3 de la etapa 8: Qwen pide modelos (bloque `modelo` del [PLAN]); automático por defecto, manual con `base`
cuando el usuario pide un cambio. Sus gráficos llegan al tablero y la vista completa al histórico."""

import json
from pathlib import Path

import pytest

from data_board.agent import ChartAgent, table_digest
from data_board.board import Board
from data_board.builder import build_payload
from data_board.dashboard import DashboardApi
from data_board.data import prepare
from data_board.llm import LLMClient
from data_board.modelos import Almacen
from data_board.modelos import enlace
from data_board.profile import load_dataset
from data_board.settings import Settings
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


def test_schema_offers_model_block_with_real_columns_and_known_bases():
    ds = load_dataset(EX / "ventas.csv")
    m = response_schema(ds)["properties"]["model"]
    assert "importe" in m["properties"]["target"]["enum"]
    assert "base" not in m["properties"] and "pregunta" not in m["properties"]
    m2 = response_schema(ds, None, ["m1", "m2"])["properties"]["model"]
    assert m2["properties"]["base"]["enum"] == ["m1", "m2"]


def test_limpiar_drops_invented_columns_and_unknown_base():
    cols = ["importe", "unidades", "region"]
    assert enlace.limpiar({"accion": "ajustar", "respuesta": "inventada"}, cols, []) == {}
    out = enlace.limpiar({"respuesta": "importe", "predictores": [{"col": "x"}, "unidades"], "base": "m9"}, cols, ["m1"])
    assert out == {"respuesta": "importe", "predictores": [{"col": "unidades"}], "accion": "ajustar"}
    # «predice con el modelo» sin decir cuál: el último ajustado
    assert enlace.limpiar({"accion": "predecir", "prediccion": {"fijar": {"unidades": 3}}}, cols, ["m1", "m2"])["base"] == "m2"


def test_auto_model_reaches_board_analysis_and_store(fake):
    f = fake([{"charts": [], "modelo": {"accion": "ajustar", "respuesta": "importe"}, "analyze": True}])
    ds = load_dataset(EX / "ventas.csv")
    agent = ChartAgent(client(f))
    reply = agent.ask("¿Qué influye en el importe?", ds)
    assert reply.analyze and reply.modelo_resultado["estado"] == "ok"
    assert reply.modelo_resultado["modo"] == "auto"
    assert [s.modelo.grafico for s, _ in reply.charts] == ["prediccion", "residuos_ajustados"]
    assert all(s.type == "modelo" and "base" not in s.modelo.peticion for s, _ in reply.charts)
    assert any(t.startswith("## MODEL") for t in reply.tables)
    assert list(agent.almacen.modelos) == [reply.modelo_resultado["id"]]
    # el contraste global entra en la familia BH de la conversación
    assert reply.results[0].p_ajustado


def test_change_request_goes_manual_from_base_and_prompt_lists_models(fake):
    ds = load_dataset(EX / "ventas.csv")
    f = fake([{"charts": [], "modelo": {"accion": "ajustar", "respuesta": "importe"}, "analyze": True}])
    agent = ChartAgent(client(f))
    first = agent.ask("Predice el importe", ds).modelo_resultado["id"]
    f2 = fake([{"charts": [], "modelo": {"accion": "ajustar", "modo": "manual", "base": first,
                                         "modelo": "lineal_robusta"}, "analyze": True}])
    agent.llm = client(f2)
    reply = agent.ask("Cámbialo a regresión robusta", ds)
    r = reply.modelo_resultado
    assert r["modo"] == "manual" and r["modelo"] == "lineal_robusta" and r["base"] == first
    sent = f2.requests[0]["messages"][-1]["content"]
    assert "MODELS:" in sent and f"{first}:" in sent
    assert f2.requests[0]["response_format"]["json_schema"]["schema"]["properties"]["model"]["properties"]["base"]["enum"] == [first]
    # el historial que ve el modelo recuerda el bloque pedido
    assert first in agent._history[-1]["content"]


def test_explicar_does_not_refit_or_add_charts(fake):
    ds = load_dataset(EX / "ventas.csv")
    f = fake([{"charts": [], "modelo": {"accion": "ajustar", "respuesta": "importe"}, "analyze": True},
              {"charts": [], "modelo": {"accion": "explicar"}, "analyze": True}])
    agent = ChartAgent(client(f))
    mid = agent.ask("Predice el importe", ds).modelo_resultado["id"]
    reply = agent.ask("¿Qué significa el coeficiente de unidades?", ds)
    assert reply.modelo == {"accion": "explicar", "base": mid}
    assert not reply.charts and reply.modelo_resultado is None
    assert reply.tables[0].startswith(f"## MODEL {mid}")


def test_comparison_puts_best_candidate_on_board(fake):
    ds = load_dataset(EX / "ventas.csv")
    f = fake([{"charts": [], "modelo": {"accion": "comparar", "respuesta": "importe",
                                        "candidatos": [{"modelo": "lineal"}, {"modelo": "gamma"}]}, "analyze": True}])
    reply = ChartAgent(client(f)).ask("Compara lineal y gamma para el importe", ds)
    d = reply.modelo_resultado
    assert d["test"] == "comparar_modelos" and d["mejor"]
    assert reply.charts and reply.charts[0][0].modelo.grafico == "prediccion"
    assert reply.tables[0].startswith("## MODEL COMPARISON")


def test_model_chart_survives_board_roundtrip(fake):
    f = fake([{"charts": [], "modelo": {"accion": "ajustar", "respuesta": "importe"}, "analyze": True}])
    ds = load_dataset(EX / "ventas.csv")
    reply = ChartAgent(client(f)).ask("Predice el importe", ds)
    b = Board()
    for spec, payload in reply.charts:
        b.add(spec, payload)
    b2, lost = Board.from_dict(b.to_dict(), lambda s: build_payload(s, prepare(s, ds.df), ds.df))
    assert not lost and b2.charts[0].payload["option"]
    assert table_digest(b2.charts[0].spec, ds.df).startswith("## MODEL")


def test_store_roundtrip_keeps_ids_unique():
    a = Almacen.from_dict({"modelos": {"m900": {"spec": {"respuesta": "y"}, "resultado": {"id": "m900"}}}})
    assert "m900" in a.modelos
    ds = load_dataset(EX / "ventas.csv")
    r = enlace.ejecutar_cacheado(ds.df, {"accion": "ajustar", "respuesta": "importe", "modo": "manual",
                                         "modelo": "lineal", "predictores": [{"col": "unidades"}]}, almacen=a)
    assert int(r.id[1:]) > 900 and len(a.modelos) == 2


def test_dashboard_stacks_model_view_and_persists_store(tmp_path):
    api = DashboardApi(Settings(), mock=True, dataset_path=str(EX / "ventas.csv"), home=tmp_path)
    r = api.send("predice las unidades")
    assert r["ok"] and r["analyze"]
    assert any(c["type"] == "modelo" for c in r["board"]["charts"])
    vistas = [h for h in r["historial"] if h["type"] == "modelo"]
    assert len(vistas) == 1 and len(vistas[0]["vista"]["graficos"]) > 2
    assert not any(h["type"] == "modelo" and h.get("payload") for h in r["historial"] if "vista" not in h)
    assert api.answer()["ok"]
    ids = list(api._ws.agent.almacen.modelos)
    api2 = DashboardApi(Settings(), mock=True, home=tmp_path)
    assert list(api2._ws.agent.almacen.modelos) == ids
    assert any(c["type"] == "modelo" for c in api2.get_state()["board"]["charts"])
    assert api2.new_conversation()["ok"] and not api2._ws.agent.almacen.modelos


@pytest.mark.parametrize("stats, predictors", [
    ([{"goal": "compare", "cols": ["importe"], "by": "region"}, {"goal": "association", "cols": ["importe", "unidades"]}],
     ["region", "unidades"]),
    ([], ["region", "unidades"])])
def test_an_automatic_model_uses_the_factors_the_question_names(fake, stats, predictors):
    f = fake([json.dumps({"stats": stats, "model": {"target": "importe"}, "answer": True})])
    plan = ChartAgent(client(f)).ask("¿cambia el importe con la región, y lo explican las unidades?", load_dataset(EX / "ventas.csv"), [])
    assert (plan.modelo.get("predictores") and [p["col"] for p in plan.modelo["predictores"]]) == predictors


@pytest.mark.parametrize("text, named", [("¿cómo influyen region y unidades en importe?", True),
                                         ("¿qué influye en importe, aparte de region y unidades?", False)])
def test_columns_named_in_the_question_are_the_predictors(fake, text, named):
    f = fake([json.dumps({"model": {"target": "importe"}, "answer": True})])
    plan = ChartAgent(client(f)).ask(text, load_dataset(EX / "ventas.csv"), [])
    assert ([p["col"] for p in plan.modelo.get("predictores") or []] == ["region", "unidades"]) is named


def test_a_predictor_left_with_one_value_by_the_filter_is_dropped(fake):
    f = fake([json.dumps({"model": {"target": "importe", "predictors": ["unidades", "region"], "filters": [
        {"col": "region", "op": "==", "value": "Norte"}]}, "answer": True})])
    plan = ChartAgent(client(f)).ask("¿cuánto influyen las unidades en el importe en el Norte?", load_dataset(EX / "ventas.csv"), [])
    assert [p["col"] for p in plan.modelo["predictores"]] == ["unidades"]


def test_reopening_draws_the_saved_model_and_never_fits_it_again(tmp_path, monkeypatch):
    api = DashboardApi(Settings(), mock=True, dataset_path=str(EX / "ventas.csv"), home=tmp_path)
    api.send("predice las unidades")
    api.answer()
    drawn = {c.id: c.payload for c in api._board.charts}
    enlace._CACHE.clear()
    monkeypatch.setattr(enlace, "ejecutar_modelo", lambda *a, **k: pytest.fail("the model was fitted again"))
    assert {c.id: c.payload for c in DashboardApi(Settings(), mock=True, home=tmp_path)._board.charts} == json.loads(json.dumps(drawn))
    path = next(tmp_path.glob("workspaces/*/board.json"))              # a board saved before the payload was kept
    old = json.loads(path.read_text())
    path.write_text(json.dumps({**old, "data": None, "charts": [{k: v for k, v in c.items() if k != "payload"} for c in old["charts"]]}))
    again = DashboardApi(Settings(), mock=True, home=tmp_path)._board.charts
    assert {c.id for c in again} == set(drawn)
def test_new_model_replaces_previous_model_charts_on_board(tmp_path):
    """Two forecasts at once were confusing and left the new one small: the new model replaces the charts of the
    previous one on the board (they stay in the history)."""
    api = DashboardApi(Settings(), mock=True, dataset_path=str(EX / "ventas.csv"), home=tmp_path)
    r1 = api.send("predice las unidades")
    assert api.answer()["ok"]
    viejos = {c["id"] for c in r1["board"]["charts"] if c["type"] == "modelo"}
    assert viejos
    otros = [c for c in api._ws.agent.almacen.modelos]
    r2 = api.send("predice las unidades del próximo mes")   # another model (time series) on the same column
    assert r2["ok"]
    ids = {c["id"] for c in r2["board"]["charts"]}
    assert not viejos & ids, "the charts of the previous model are still on the board"
    assert any(c["type"] == "modelo" for c in r2["board"]["charts"])
    assert any("modelo anterior" in n for n in r2["notes"])
    assert len(api._ws.agent.almacen.modelos) > len(otros)


def test_turn_reports_steps_with_durations_and_engine_progress(tmp_path):
    """While answering, get_progress() carries the steps of the turn; at the end, the stats summarise them."""
    api = DashboardApi(Settings(), mock=True, dataset_path=str(EX / "ventas.csv"), home=tmp_path)
    vistos: list = []
    orig = api._avance

    def espia(texto, hecho, total):
        orig(texto, hecho, total)
        vistos.append((texto, [p["label"] for p in api.get_progress()["pasos"]]))

    from data_board import avance
    avance.fijar(espia)
    try:
        r = api.send("predice las unidades del próximo mes")
        assert r["ok"]
        a = api.answer()
    finally:
        avance.fijar(orig)
    assert a["ok"]
    labels = [p["label"] for p in a["stats"]["pasos"]]
    assert "Ajustando el modelo" in labels and labels[-1] in ("Analizando los datos", "Redactando la respuesta")
    assert all(p["s"] >= 0 for p in a["stats"]["pasos"])
    assert api.get_progress()["pasos"] == []          # no steps outside a turn
    assert api._ws.chat[-1]["stats"]["pasos"] == a["stats"]["pasos"]   # saved with the message
    # the engine told what it was doing inside «Ajustando el modelo» (search, and validation with its count)
    textos = [t for t, labels in vistos if labels and labels[-1] == "Ajustando el modelo"]
    assert any(t.startswith("Buscando") for t in textos)
    assert any(t.startswith("Validando con datos no vistos") for t in textos)
