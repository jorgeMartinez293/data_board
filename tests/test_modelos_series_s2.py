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
    comunes = ["prediccion_serie", "train_test", "checkresiduals", "acf_pacf_diferenciada", "error_horizonte"]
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
    t = tarjeta_modelo(res["auto"], "checkresiduals")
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
    assert enlace.graficos_tablero(res["auto"]) == ["prediccion_serie", "checkresiduals"]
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
    assert [s.modelo.grafico for s, _ in reply.charts] == ["prediccion_serie", "checkresiduals"]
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
    primero = r["board"]["charts"][0]   # la predicción manda: arriba y a todo lo ancho
    assert primero["type"] == "modelo" and primero["size"] == "w" and primero["title"].startswith("Predicción")
    assert not any(c["size"] in ("w", "l", "g", "f") for c in r["board"]["charts"][1:])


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


def test_checkresiduals_como_en_r(df):
    # mismos números que forecast::checkresiduals / lmtest::bgtest (comprobado con R 4.3.3 en AirPassengers:
    # tslm BG LM = 115,06 con 24 retardos; ARIMA(1,1,0)(0,1,0)[12] Q* = 41,39, df = 23, df del modelo = 1)
    import numpy as np
    from data_board.modelos import series as S
    from data_board.modelos.motor_series import checkresiduals, _df_arma

    ap = np.array([112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118, 115, 126, 141, 135, 125, 149, 170, 170,
                   158, 133, 114, 140, 145, 150, 178, 163, 172, 178, 199, 199, 184, 162, 146, 166, 171, 180, 193, 181,
                   183, 218, 230, 242, 209, 191, 172, 194, 196, 196, 236, 235, 229, 243, 264, 272, 237, 211, 180, 201,
                   204, 188, 235, 227, 234, 264, 302, 293, 259, 229, 203, 229, 242, 233, 267, 269, 270, 315, 364, 347,
                   312, 274, 237, 278, 284, 277, 317, 313, 318, 374, 413, 405, 355, 306, 271, 306, 315, 301, 356, 348,
                   355, 422, 465, 467, 404, 347, 305, 336, 340, 318, 362, 348, 363, 435, 491, 505, 404, 359, 310, 337,
                   360, 342, 406, 396, 420, 472, 548, 559, 463, 407, 362, 405, 417, 391, 419, 461, 472, 535, 622, 606,
                   508, 461, 390, 432], float)
    t = S.ajustar(ap, 12, {"modelo": "tslm"}, 12, (80, 95), None, None)
    bg = checkresiduals(t.residuos, 12, 0, S.diseno_tslm(np.arange(144), 12))
    assert bg["test"] == "Breusch-Godfrey" and bg["df"] == 24 and abs(bg["estadistico"] - 115.06) < 0.01
    a = S.ajustar(ap, 12, {"modelo": "arima", "orden": [1, 1, 0], "estacional": [0, 1, 0], "constante": False},
                  12, (80, 95), None, None)
    lb = checkresiduals(a.residuos, 12, _df_arma(a))
    assert lb["test"] == "Ljung-Box" and lb["df"] == 23 and lb["df_modelo"] == 1 and lb["retardos"] == 24
    assert abs(lb["estadistico"] - 41.39) < 0.5


def test_dinamica_ensena_la_regresion_sin_arima(df):
    r = ejecutar_modelo(df, {**BASE, "predictores": ["temperatura"]}, almacen=Almacen()).to_dict()
    assert r["modelo"] == "regresion_dinamica" and "checkresiduals_regresion" in graficos.ids_graficos(r)
    k = r["tablas"]["checkresiduals_regresion"]
    assert k["test"] == "Breusch-Godfrey" and k["p"] < 0.05      # la serie con AR(1): hace falta el ARIMA
    linea = " ".join(tarjeta_modelo(r, "checkresiduals_regresion")["lineas"])
    assert "hacen falta los errores ARIMA" in linea
    assert graficos.construir(r, "checkresiduals_regresion")["option"]


# ───────────────────────────────────── automático: dinámica con columnas conocibles a futuro
@pytest.fixture(scope="module")
def diaria():
    import datetime as dt
    import numpy as np
    import polars as pl

    rng = np.random.default_rng(3)
    n = 420
    fechas = [dt.date(2023, 1, 2) + dt.timedelta(days=i) for i in range(n)]
    wd = np.array([f.weekday() for f in fechas])
    fest = np.zeros(n)
    fest[rng.choice(n, 14, replace=False)] = 1.0
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = 0.6 * e[i - 1] + rng.normal(0, 4)
    y = 200 + 25 * (wd >= 5) - 80 * fest + e
    return pl.DataFrame({"dia": fechas, "ventas": y, "finde": (wd >= 5).astype(float), "festivo": fest,
                         "lluvia": rng.gamma(2, 3, n)})


def test_columnas_conocibles_a_futuro(diaria):
    from data_board.modelos.motor_series import _datos, conocibles

    d = {"respuesta": "ventas", "fecha": "dia"}
    s, *_ = _datos(diaria, d)
    assert conocibles(diaria, d, s) == ["finde", "festivo"]     # la lluvia no se sabe de antemano


def test_automatico_prueba_la_dinamica_y_se_queda_la_mejor(diaria):
    r = ejecutar_modelo(diaria, {"respuesta": "ventas", "fecha": "dia", "prediccion": {"horizonte": 14}},
                        almacen=Almacen()).to_dict()
    assert r["estado"] == "ok" and r["modelo"] == "regresion_dinamica"   # los festivos pesan mucho
    assert r["columnas"]["predictores"] == ["finde", "festivo"]
    assert "se queda la regresión dinámica" in r["texto"]["eleccion"]
    assert any("no hay festivos" in a for a in r["avisos"])
    assert r["extra"]["peticion"]["predictores"] == ["finde", "festivo"]   # reproducible al reabrir
    # el fin de semana futuro se deduce de la fecha: la predicción sube en sábado y domingo
    pts = r["prediccion"]["puntos"]
    import datetime as dt
    finde = [p["media"] for p in pts if dt.date.fromisoformat(p["fecha"]).weekday() >= 5]
    labor = [p["media"] for p in pts if dt.date.fromisoformat(p["fecha"]).weekday() < 5]
    assert min(finde) > max(labor)
    assert "checkresiduals_regresion" in graficos.ids_graficos(r)


def test_errores_estandar_de_regresores_como_en_r():
    # statsforecast daba ~0,02 para regresores y deriva; se recalculan por MCG con los errores ARIMA.
    # Referencia R 4.3.3: Arima(AirPassengers, c(1,0,0), seasonal=c(0,1,1), include.drift=TRUE, xreg=x)
    import numpy as np
    from data_board.modelos import series as S

    ap = np.array([112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118, 115, 126, 141, 135, 125, 149, 170, 170,
                   158, 133, 114, 140, 145, 150, 178, 163, 172, 178, 199, 199, 184, 162, 146, 166, 171, 180, 193, 181,
                   183, 218, 230, 242, 209, 191, 172, 194, 196, 196, 236, 235, 229, 243, 264, 272, 237, 211, 180, 201,
                   204, 188, 235, 227, 234, 264, 302, 293, 259, 229, 203, 229, 242, 233, 267, 269, 270, 315, 364, 347,
                   312, 274, 237, 278, 284, 277, 317, 313, 318, 374, 413, 405, 355, 306, 271, 306, 315, 301, 356, 348,
                   355, 422, 465, 467, 404, 347, 305, 336, 340, 318, 362, 348, 363, 435, 491, 505, 404, 359, 310, 337,
                   360, 342, 406, 396, 420, 472, 548, 559, 463, 407, 362, 405, 417, 391, 419, 461, 472, 535, 622, 606,
                   508, 461, 390, 432], float)
    t = np.arange(1, 145)
    X = np.column_stack([np.cos(2 * np.pi * t / 7), (t % 5 == 0) * 1.0])
    a = S.ajustar(ap, 12, {"modelo": "arima", "orden": [1, 0, 0], "estacional": [0, 1, 1], "constante": True},
                  12, (80,), X, X[-12:])
    r = {"drift": 0.2981, "ex_1": 1.1537, "ex_2": 1.2830}
    for k, v in r.items():
        assert abs(a.se[k] / v - 1) < 0.15, (k, a.se[k], v)
