"""Fase S2 de la etapa 8: gráficos de series (vista completa y tablero), tarjeta, y series en el bloque [MODELO]
que pide Qwen (auto.arima por defecto, cambios a mano con `base`)."""

from pathlib import Path

import pytest

from data_board.agent import ChartAgent
from data_board.board import Board
from data_board.builder import build_payload
from data_board.dashboard import DashboardApi
from data_board.data import prepare
from data_board.llm import LLMClient
from data_board.modelos import Almacen, enlace, graficos
from data_board.modelos.galeria import serie_demo
from data_board.modelos.motor import ejecutar_modelo
from data_board.modelos.tarjeta import tarjeta_modelo
from data_board.profile import load_dataset
from data_board.settings import Settings
from data_board.template import response_schema

from fake_llm import FakeLLM

EX = Path(__file__).parent.parent / "examples" / "data"
BASE = {"respuesta": "ventas", "fecha": "mes"}


@pytest.fixture(scope="module")
def df():
    return serie_demo(n=72)


@pytest.fixture(scope="module")
def res(df):
    alm = Almacen()
    return {
        "auto": ejecutar_modelo(df, {**BASE}, almacen=alm).to_dict(),
        "ets": ejecutar_modelo(df, {**BASE, "modo": "manual", "modelo": "ets"}, almacen=alm).to_dict(),
        "tslm": ejecutar_modelo(df, {**BASE, "modo": "manual", "modelo": "tslm"}, almacen=alm).to_dict(),
        "comp": ejecutar_modelo(df, {"accion": "comparar", **BASE,
                                     "candidatos": [{"modelo": "auto_arima"}, {"modelo": "ets"}]}, almacen=alm).to_dict(),
    }


@pytest.fixture(scope="module")
def csv(tmp_path_factory, df):
    p = tmp_path_factory.mktemp("series") / "ventas_mes.csv"
    df.write_csv(p)
    return p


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
    return LLMClient(Settings(base_url=f.url, model="", timeout_s=30))


# ───────────────────────────────────────────────────────────────── gráficos
def test_juego_completo_de_series(res):
    comunes = ["prediccion_serie", "acf_pacf_diferenciada", "residuos_tiempo", "acf_residuos",
               "histograma_residuos", "error_horizonte"]
    for k, extra in (("auto", ["candidatos_aic"]), ("ets", ["componentes"]), ("tslm", [])):
        d = res[k]
        assert d["estado"] == "ok", d.get("motivo")
        ids = graficos.ids_graficos(d)
        assert set(ids) == set(comunes + extra), (k, ids)
        construidos = graficos.construir_todos(d)
        assert [p["grafico"] for p in construidos] == ids, k       # ninguno se cae
        assert all(p.get("option") and p.get("tarjeta") for p in construidos)


def test_prediccion_serie_con_bandas_80_95(res):
    p = graficos.construir(res["auto"], "prediccion_serie")
    nombres = [s.get("name") for s in p["option"]["series"]]
    assert {"IP 95 %", "IP 80 %", "predicción", "ajustado"} <= set(nombres)
    pred = next(s for s in p["option"]["series"] if s.get("name") == "predicción")
    h = res["auto"]["prediccion"]["horizonte"]
    assert len([x for x in pred["data"] if x is not None]) >= h


def test_candidatos_aic_marca_el_elegido(res):
    cs = res["auto"]["tablas"]["candidatos_aic"]
    elegido = [c for c in cs if c["elegido"]]
    assert len(elegido) == 1 and elegido[0]["delta"] == 0
    p = graficos.construir(res["auto"], "candidatos_aic")
    etiquetas = [x["label"]["formatter"] for x in p["option"]["series"][0]["data"]]
    assert "elegido" in etiquetas


def test_error_horizonte_deja_ver_la_referencia(res):
    p = graficos.construir(res["auto"], "error_horizonte")
    assert p["option"]["yAxis"]["max"] >= 1.1


def test_tarjeta_series(res):
    t = tarjeta_modelo(res["auto"], "acf_residuos")
    texto = " ".join(t["lineas"])
    assert "MASE fuera de muestra" in texto and "rolling" in texto and "AICc" in texto
    assert "Ljung-Box" in texto
    assert t["compacta"][0].startswith("MASE")
    assert "MASE a 1 paso" in " ".join(tarjeta_modelo(res["auto"], "error_horizonte")["lineas"])
    assert "AICc" in " ".join(tarjeta_modelo(res["auto"], "candidatos_aic")["lineas"])


def test_vista_comparacion_series(res):
    v = graficos.vista_comparacion(res["comp"])
    assert v["estado"] == "ok" and len(v["columnas"]) == 2
    assert [c["grafico"] for c in v["cabecera"]] == ["tabla_comparacion", "predicciones_superpuestas"]
    filas = {f["grafico"]: f["celdas"] for f in v["filas"]}
    assert filas["candidatos_aic"][1] is None and filas["componentes"][0] is None   # solo donde tiene sentido
    assert all(filas["prediccion_serie"])


def test_tablero_por_defecto_y_columnas(res):
    assert enlace.graficos_tablero(res["auto"]) == ["prediccion_serie", "acf_residuos"]
    pet = res["auto"]["extra"]["peticion"]
    assert "mes" in enlace.columnas_usadas(pet) and "ventas" in enlace.columnas_usadas(pet)


# ───────────────────────────────────────────────────────────────── Qwen
def test_esquema_ofrece_series_solo_con_columna_de_fecha(csv):
    m = response_schema(load_dataset(csv))["properties"]["modelo"]["properties"]
    assert m["fecha"]["enum"] == ["mes"]
    assert {"auto_arima", "ets", "arima"} <= set(m["modelo"]["enum"])
    assert "orden" in m and "horizonte" in m["prediccion"]["properties"]
    sin = response_schema(load_dataset(EX / "liga.csv"))["properties"]["modelo"]["properties"]
    assert "fecha" not in sin and "auto_arima" not in sin["modelo"]["enum"] and "orden" not in sin


def test_qwen_pide_serie_automatica_y_luego_un_cambio(fake, csv):
    ds = load_dataset(csv)
    f = fake([{"charts": [], "modelo": {"accion": "ajustar", "respuesta": "ventas", "fecha": "mes"}, "analyze": True}])
    agent = ChartAgent(client(f))
    reply = agent.ask("¿Cuánto venderemos los próximos meses?", ds)
    r = reply.modelo_resultado
    assert r["estado"] == "ok" and r["modo"] == "auto" and r["spec"]["elegido_por"] == "auto_arima"
    assert [s.modelo.grafico for s, _ in reply.charts] == ["prediccion_serie", "acf_residuos"]
    assert any("MASE" in t for t in reply.tables if t.startswith("## MODELO"))
    f2 = fake([{"charts": [], "modelo": {"accion": "ajustar", "modo": "manual", "base": r["id"], "modelo": "ets"},
                "analyze": True}])
    agent.llm = client(f2)
    r2 = agent.ask("Prueba con suavizado exponencial", ds).modelo_resultado
    assert r2["modo"] == "manual" and r2["modelo"] == "ets" and r2["base"] == r["id"]
    assert r2["columnas"]["fecha"] == "mes"


def test_grafico_de_serie_sobrevive_al_guardar_el_tablero(fake, csv):
    ds = load_dataset(csv)
    f = fake([{"charts": [], "modelo": {"accion": "ajustar", "respuesta": "ventas", "fecha": "mes"}, "analyze": True}])
    reply = ChartAgent(client(f)).ask("Predice las ventas", ds)
    b = Board()
    for spec, payload in reply.charts:
        b.add(spec, payload)
    b2, lost = Board.from_dict(b.to_dict(), lambda s: build_payload(s, prepare(s, ds.df), ds.df))
    assert not lost and b2.charts[0].payload["grafico"] == "prediccion_serie"


def test_dashboard_mock_apila_la_vista_de_la_serie(tmp_path, csv):
    api = DashboardApi(Settings(), mock=True, dataset_path=str(csv), home=tmp_path)
    r = api.send("predice las ventas de los próximos meses")
    assert r["ok"]
    vistas = [h for h in r["historial"] if h["type"] == "modelo"]
    assert len(vistas) == 1
    assert [g["grafico"] for g in vistas[0]["vista"]["graficos"]][0] == "prediccion_serie"
    assert any(c["type"] == "modelo" for c in r["board"]["charts"])


def test_busqueda_lenta_valida_con_el_modelo_elegido_fijo(df, monkeypatch):
    # series horarias largas (m = 24): la búsqueda de auto.arima tarda más de un minuto; repetirla en cada
    # origen se iba a varios minutos. Se reajusta el orden elegido, con un tope de tiempo.
    from data_board.modelos import motor_series as MS

    monkeypatch.setattr(MS, "PRESUPUESTO_S", 0.001)
    r = ejecutar_modelo(df, {**BASE}, almacen=Almacen()).to_dict()
    v = r["validacion"]
    assert r["estado"] == "ok" and "sin repetirla" in v["aviso_origenes"]
    assert len(v["orígenes"]) >= 3 and v["orígenes"] == sorted(v["orígenes"])
    assert all(o["modelo"].startswith("ARIMA") for o in v["por_origen"])
