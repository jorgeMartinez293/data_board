"""Fase M2: gráficos de la vista de modelo, tarjetas, vista de comparación, histórico y tablero."""

import json

import polars as pl
import pytest

from data_board.builder import build_payload
from data_board.historial import Historial
from data_board.modelos import Almacen, ejecutar_modelo
from data_board.modelos import enlace
from data_board.modelos.galeria import COMPARAR_DEMO, PETICIONES_DEMO, datos_demo
from data_board.modelos.graficos import construir, construir_todos, ids_graficos, vista_comparacion, vista_modelo
from data_board.spec import ChartSpec, chart_key

DF = datos_demo()


@pytest.fixture(scope="module")
def resultados():
    alm = Almacen()
    rs = [ejecutar_modelo(DF, p, almacen=alm) for p in PETICIONES_DEMO]
    assert all(r.estado == "ok" for r in rs), [r.motivo for r in rs]
    return rs


def test_juego_completo_por_familia(resultados):
    esperados = {
        "lineal": {"prediccion", "coeficientes", "validacion", "error_folds", "residuos_ajustados", "qq_residuos",
                   "escala_localizacion", "residuos_leverage", "efecto:temperatura", "efecto:zona"},
        "logistica": {"prediccion", "coeficientes", "error_folds", "roc", "calibracion", "matriz_confusion",
                      "residuos_agrupados", "probabilidad_predictor:temperatura"},
        "binomial_negativa": {"prediccion", "coeficientes", "validacion", "error_folds", "observado_predicho",
                              "residuos_devianza", "rootograma", "efecto:temperatura", "efecto:zona"},
        "gamma": {"prediccion", "coeficientes", "validacion", "error_folds", "observado_predicho", "residuos_devianza",
                  "efecto:temperatura", "efecto:zona"},
    }
    for r in resultados:
        gs = construir_todos(r)
        assert {g["grafico"] for g in gs} == esperados[r.modelo], r.modelo
        assert set(ids_graficos(r)) == esperados[r.modelo]
        for g in gs:
            json.dumps(g)
            assert g["tarjeta"]["titulo"].startswith(r.nombre_modelo)
            assert ("option" in g) != ("tabla" in g)


def test_desde_dict_guardado_sin_reajustar(resultados):
    r = resultados[0]
    d = json.loads(json.dumps(r.to_dict()))
    assert construir(d, "prediccion")["option"] == construir(r, "prediccion")["option"]


def test_prediccion_bandas_y_observados(resultados):
    lineal = resultados[0]
    p = construir(lineal, "prediccion")
    nombres = [s["name"] for s in p["option"]["series"]]
    assert nombres == ["IP 95 %", "IC 95 %", "observado", "predicción"]
    log = construir(resultados[1], "prediccion")
    assert log["option"]["yAxis"]["max"] == 1
    assert "IP 95 %" not in [s["name"] for s in log["option"]["series"]]


def test_prediccion_extrapolacion_marcada():
    r = ejecutar_modelo(DF, {"respuesta": "gasto", "predictores": ["temperatura"],
                             "prediccion": {"variar": "temperatura", "desde": 0, "hasta": 80}})
    serie = construir(r, "prediccion")["option"]["series"][-1]
    assert serie["markArea"]["data"]
    assert "extrapola" in construir(r, "prediccion")["tarjeta"]["lineas"][-1]


def test_coeficientes_ratio_en_escala_log(resultados):
    log = construir(resultados[1], "coeficientes")["option"]
    assert log["xAxis"]["type"] == "log"
    assert construir(resultados[0], "coeficientes")["option"]["xAxis"]["type"] == "value"


def test_tarjeta_modelo(resultados):
    t = construir(resultados[0], "qq_residuos")["tarjeta"]
    assert any("Shapiro" in x for x in t["lineas"])
    assert any("fuera de muestra" in x for x in t["lineas"])
    assert t["punto"] in ("verde", "amarillo", "rojo")
    roc = construir(resultados[1], "roc")["tarjeta"]
    assert any("AUC" in x and "fuera de muestra" in x for x in roc["lineas"])
    manual = construir(resultados[3], "prediccion")["tarjeta"]
    assert manual["aviso"].startswith("Modelo definido a mano")


def test_vista_modelo_y_comparacion(resultados):
    v = vista_modelo(resultados[2])
    assert v["estado"] == "ok" and len(v["graficos"]) == len(ids_graficos(resultados[2]))
    c = ejecutar_modelo(DF, COMPARAR_DEMO)
    vc = vista_comparacion(c)
    assert [x["grafico"] for x in vc["cabecera"]] == ["tabla_comparacion", "predicciones_superpuestas"]
    assert len(vc["columnas"]) == 2 and all(len(f["celdas"]) == 2 for f in vc["filas"])
    assert vc["mejor"] in [k["id"] for k in vc["columnas"]]
    json.dumps(vc)


def test_historial_guarda_vista_y_no_repite(resultados):
    h = Historial()
    r = resultados[0]
    e = h.agregar_modelo(r.to_dict(), "demo.csv", [1, 2])
    assert e and e["type"] == "modelo"
    assert h.agregar_modelo(r.to_dict(), "demo.csv", [1, 2]) is None
    c = ejecutar_modelo(DF, COMPARAR_DEMO)
    h.agregar_modelo(c.to_dict(), "demo.csv", [1, 2])
    h2 = Historial.from_list(json.loads(json.dumps(h.to_list())))
    vista = h2.vista("demo.csv", [1, 2])
    assert vista[0]["vista"]["tipo"] == "comparacion" and vista[1]["vista"]["tipo"] == "modelo"
    assert len(vista[1]["vista"]["graficos"]) == len(ids_graficos(r))
    assert h2.vista("otro.csv", [1, 2])[0]["stale"]


def test_grafico_de_modelo_en_el_tablero(resultados):
    r = resultados[0]
    pet = r.extra["peticion"]
    assert "base" not in pet
    spec = ChartSpec(type="modelo", source={"path": "demo.csv"}, modelo={"peticion": pet, "grafico": "prediccion"})
    p = build_payload(spec, DF)
    assert p["grafico"] == "prediccion" and "option" in p
    otro = ChartSpec(type="modelo", source={"path": "demo.csv"}, modelo={"peticion": pet, "grafico": "coeficientes"})
    assert chart_key(spec) != chart_key(otro)
    with pytest.raises(ValueError):
        ChartSpec(type="modelo", source={"path": "demo.csv"})
    assert enlace.graficos_tablero(r) == ["prediccion", "residuos_ajustados"]
    assert enlace.columnas_usadas(pet)[0] == "gasto"
    assert enlace.digest(r).startswith("## MODELO")


def test_payload_tablero_falla_con_claridad():
    spec = ChartSpec(type="modelo", source={"path": "demo.csv"},
                     modelo={"peticion": {"respuesta": "no_existe"}, "grafico": "prediccion"})
    with pytest.raises(ValueError, match="No existe"):
        build_payload(spec, DF)
