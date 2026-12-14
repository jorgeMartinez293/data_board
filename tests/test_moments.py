"""A prediction for a date and a time: the program takes the hour and the weekday from the date (`data_board/modelos/moments.py`).

It comes from a real conversation: the study fitted a model with the hour and the weekday, and the prediction asked
next, for a 12 February at 12:00, ended in "column hora does not exist"."""

import json
from datetime import datetime, timedelta

import numpy as np
import pytest

from data_board.agent import ChartAgent
from data_board.llm import LLMClient
from data_board.modelos import Almacen, enlace
from data_board.profile import load_dataset
from data_board.settings import Settings

from fake_llm import FakeLLM

ASK = "predice el consumo para una temperatura de 12, una humedad de 0.6 y para un 12 de febrero a las 12:00"
AT = {"temperatura": 12, "humedad": 0.6}
WHEN = {"Fecha": "2009-02-12 12:00"}                    # a Thursday


@pytest.fixture(scope="module")
def hourly(tmp_path_factory):
    """60 days: 3000 + 800 more at noon than at midnight, 500 less at weekends, 10 per degree."""
    rng, start = np.random.default_rng(1), datetime(2009, 1, 1)
    lines = ["Fecha;temperatura;humedad;consumo"]
    for i in range(24 * 60):
        t = start + timedelta(hours=i)
        temp, hum = rng.normal(10, 4), rng.uniform(0.4, 0.9)
        y = 3000 + 400 * (1 - np.cos(2 * np.pi * t.hour / 24)) - 500 * (t.weekday() >= 5) + 10 * temp + rng.normal(0, 30)
        lines.append(f"{t:%Y-%m-%d %H:%M:%S};{temp:.2f};{hum:.3f};{y:.0f}")
    path = tmp_path_factory.mktemp("d") / "hourly.csv"
    path.write_text("\n".join(lines))
    return load_dataset(path)


@pytest.fixture
def agent():
    servers = []

    def make(*script):
        servers.append(FakeLLM([s if isinstance(s, str) else json.dumps(s) for s in script]))
        a = ChartAgent(LLMClient(Settings(base_url=servers[-1].url, model="", timeout_s=20)))
        return a, servers[-1]

    yield make
    for s in servers:
        s.close()


STUDY = ({"study": True}, {"kind": "explain", "target": "consumo"})


def plan(**model):
    return {"model": model, "answer": True}


def point(reply):
    p, = reply.modelo_resultado["prediccion"]["puntos"]
    return p


def test_the_model_of_a_study_predicts_a_date_and_a_time(agent, hourly):
    a, server = agent(*STUDY, plan(base="m", predict={"at": [{**AT, **WHEN}]}))
    a.ask("investiga qué factores afectan al consumo", hourly)
    (mid, saved), = a.almacen.modelos.items()
    assert {"hora", "dia_semana"} <= {p["col"] for p in saved["spec"]["predictores"]}
    del saved["spec"]["derivadas"]                       # as the conversations saved before this was kept
    a.almacen = Almacen.from_dict(json.loads(json.dumps(a.almacen.to_dict())))
    server.script[0] = server.script[0].replace('"m"', f'"{mid}"')
    r = a.ask(ASK, hourly)
    assert "hora and dia_semana come from Fecha" in server.requests[-1]["messages"][-1]["content"]
    p = point(r)
    assert p["x"]["hora"] == "12" and p["x"]["dia_semana"] == "4 jueves"
    assert p["media"] == pytest.approx(3920, abs=30)
    spec = next(s for s, _ in r.charts if s.type == "modelo")           # the board draws it again when it is reopened
    enlace._CACHE.clear()
    assert enlace.payload(spec, hourly.df)


@pytest.mark.parametrize("model", [
    {"predict": {"at": [{**AT, **WHEN}]}},
    {"predictors": ["temperatura", "humedad"], "date": "Fecha", "predict": {"at": [AT, WHEN]}}])      # what the real model wrote
def test_without_a_previous_model_the_date_brings_the_hour_and_the_weekday(agent, hourly, model):
    a, _ = agent(plan(target="consumo", **model))
    r = a.ask(ASK, hourly)
    assert [p["col"] for p in r.modelo_resultado["spec"]["predictores"]] == ["temperatura", "humedad", "hora", "dia_semana"]
    assert point(r)["media"] == pytest.approx(3920, abs=30)


def test_a_forgotten_date_is_asked_for_and_never_taken_as_midnight(agent, hourly):
    a, server = agent(*STUDY)
    a.ask("investiga qué factores afectan al consumo", hourly)
    mid, = a.almacen.modelos
    forgotten = json.dumps(plan(base=mid, predict={"at": [AT]}))
    server.script[:] = [forgotten, json.dumps(plan(base=mid, predict={"at": [{**AT, **WHEN}]}))]
    assert point(a.ask(ASK, hourly))["x"]["hora"] == "12"
    assert "hora and dia_semana, taken from Fecha" in server.requests[-1]["messages"][-1]["content"]
    server.script[:] = [forgotten] * 5
    r = a.ask(ASK, hourly)
    assert r.modelo_resultado is None and any("no date was given" in t for t in r.tables)


@pytest.mark.parametrize("value, reason", [("2009-02-12", "Falta la hora"), ("un jueves 12:00", "No se entiende la fecha")])
def test_a_date_that_does_not_say_the_hour_gives_the_reason(hourly, value, reason):
    r = enlace.ejecutar_cacheado(hourly.df, {"accion": "ajustar", "respuesta": "consumo", "predictores": ["temperatura", "Fecha"],
                                             "prediccion": {"filas": [{"temperatura": 12, "Fecha": value}]}}, almacen=Almacen())
    assert r.estado == "no_aplica" and reason in r.motivo
