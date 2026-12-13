"""Fase S1 de la etapa 8: modelos de series temporales (tslm, ETS, ARIMA, auto.arima, regresión dinámica).

Las cifras de R salen de tests/referencia_r/series/referencia_series.json (generado con
generar_referencia.py a través de la puerta a R): estos tests no necesitan R.
"""

import json
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from data_board.modelos import Almacen, ejecutar_modelo
from data_board.modelos import series as S

REF = Path(__file__).parent / "referencia_r" / "series"
R = json.loads((REF / "referencia_series.json").read_text())
DATOS = json.loads((REF / "datos" / "clasicas.json").read_text())


def _serie(nombre):
    d = DATOS[nombre]
    return np.asarray(d["y"], float), int(d["m"])


def _rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-9)))


def _mensual(nombre, col="valor"):
    y, _ = _serie(nombre)
    fechas = [date(2000 + i // 12, i % 12 + 1, 1) for i in range(len(y))]
    return pl.DataFrame({"mes": fechas, col: y})


# ------------------------------------------------------------------ contra R
def test_tslm_matches_r_exactly():
    y, m = _serie("AirPassengers")
    ref = R["tslm_air"]
    a = S.ajustar(y, m, ref["spec"], ref["h"])
    assert _rel(a.media, ref["media"]) < 1e-10
    for k in ("80", "95"):
        assert _rel(a.bandas[int(k)][0], ref["bandas"][k][0]) < 1e-8
    assert abs(a.coef["trend"] - ref["coef"]["trend"]) < 1e-8


@pytest.mark.parametrize("caso", ["arima_air_log", "arima_nile_101", "arima_lake_deriva", "auto_wwwusage"])
def test_fixed_and_simple_arima_forecasts_match_r(caso):
    ref = R[caso]
    y, m = _serie(ref["serie"])
    a = S.ajustar(y, m, ref["spec"], ref["h"])
    assert a.orden == tuple(ref["orden"]) and a.estacional == tuple(ref["estacional"])
    assert _rel(a.media, ref["media"]) < 2e-3          # misma predicción a 2 por mil
    assert _rel(a.bandas[95][1], ref["bandas"]["95"][1]) < 1e-2


def test_ets_simple_matches_r():
    ref = R["ets_ann_nile"]
    y, m = _serie("Nile")
    a = S.ajustar(y, m, ref["spec"], ref["h"])
    assert a.descripcion == "ETS(A,N,N)"
    assert abs(a.coef["alpha"] - ref["coef"]["alpha"]) < 0.01
    assert _rel(a.media, ref["media"]) < 1e-3


def test_auto_arima_picks_same_order_as_r_on_textbook_series():
    ref = R["auto_usacc"]
    y, m = _serie("USAccDeaths")
    a = S.ajustar(y, m, {"modelo": "auto_arima"}, ref["h"])
    assert a.descripcion.startswith("ARIMA(0,1,1)(0,1,1)[12]")
    assert _rel(a.media, ref["media"]) < 0.02


def test_dynamic_regression_recovers_coefficient_like_r():
    ref = R["dinamica_sintetica"]
    y, x = np.asarray(ref["y"]), np.asarray(ref["x"])
    a = S.ajustar(y[:150], 1, {"modelo": "regresion_dinamica"}, 10, xreg=x[:150, None], xfut=x[150:, None])
    assert a.orden == tuple(ref["orden"])
    assert abs(a.coef["ex_1"] - ref["coef"]["xreg"]) < 1e-3
    assert _rel(a.media, ref["media"]) < 1e-4


# ------------------------------------------------------------------ rolling origin y métricas
def test_origins_are_the_last_k_with_h_steps_behind():
    assert S.origenes(100, 12, 12) == list(range(77, 89))
    assert S.origenes(100, 12, 12)[-1] + 12 == 100


def test_mase_scale_is_seasonal_naive_mae():
    y = np.array([1, 2, 3, 4, 2, 3, 4, 5], float)
    assert S.escala_mase(y, 4) == 1.0
    assert S.escala_mase(y, 1) == pytest.approx(np.mean(np.abs(np.diff(y))))


def test_rolling_perfect_forecast_has_zero_error():
    # serie estacional determinista: tslm la clava y el MASE fuera de muestra es 0
    t = np.arange(96)
    y = 10 + 0.5 * t + np.tile([3.0, -1.0, 2.0, -4.0], 24)
    r = S.rolling(y, 4, {"modelo": "tslm"}, 4)
    met = r.metricas(y)
    assert met["origenes"] == 12 and met["fallos"] == 0
    assert met["mase"] < 1e-8 and len(met["mase_h"]) == 4


def test_boxcox_log_back_transforms():
    y, m = _serie("AirPassengers")
    a = S.ajustar(y, m, {"modelo": "arima", "orden": [0, 1, 1], "estacional": [0, 1, 1], "lambda": 0}, 12)
    assert (a.bandas[95][0] > 0).all() and (a.media > 300).all()
    assert np.nanmax(np.abs(a.ajustados[13:] - y[13:]) / y[13:]) < 0.2


# ------------------------------------------------------------------ motor de modelos
def test_auto_series_model_resolves_to_concrete_arima_and_validates():
    df = _mensual("USAccDeaths", "muertes")
    al = Almacen()
    r = ejecutar_modelo(df, {"accion": "ajustar", "respuesta": "muertes", "fecha": "mes"}, almacen=al)
    assert r.estado == "ok", r.motivo
    assert r.modelo == "auto_arima" and r.modo == "auto"
    assert r.spec["modelo"] == "arima" and r.spec["orden"] == [0, 1, 1] and r.spec["estacional"] == [0, 1, 1]
    assert r.validacion["tipo"] == "rolling" and r.validacion["origenes"] == 12 and r.validacion["h"] == 12
    assert len(r.prediccion["puntos"]) == 12 and r.prediccion["puntos"][0]["fecha"] == "2006-01-01"
    assert {"ip80", "ip95"} <= set(r.prediccion["puntos"][0])
    assert "MASE" in r.texto["validacion"] and "auto.arima" in r.texto["eleccion"]
    assert {"serie", "residuos", "acf_residuos", "acf_diferenciada", "error_horizonte"} <= set(r.tablas)
    assert r.id in al.modelos


def test_manual_change_from_base_keeps_the_rest():
    df = _mensual("AirPassengers", "pasajeros")
    al = Almacen()
    r = ejecutar_modelo(df, {"accion": "ajustar", "respuesta": "pasajeros", "fecha": "mes"}, almacen=al)
    r2 = ejecutar_modelo(df, {"accion": "ajustar", "modo": "manual", "base": r.id, "estacional": [0, 0, 0]},
                         almacen=al)
    assert r2.estado == "ok", r2.motivo
    assert r2.modo == "manual" and r2.base == r.id and r2.modelo == "arima"
    assert r2.spec["orden"] == r.spec["orden"] and r2.spec["estacional"] == [0, 0, 0]
    r3 = ejecutar_modelo(df, {"accion": "ajustar", "modo": "manual", "base": r.id, "modelo": "ets", "ets": "MAM"},
                         almacen=al)
    assert r3.estado == "ok" and r3.formula.startswith("ETS(M,A") and "orden" not in r3.spec


def test_compare_uses_same_origins_and_picks_best_by_mase():
    df = _mensual("AirPassengers", "pasajeros")
    r = ejecutar_modelo(df, {"accion": "comparar", "respuesta": "pasajeros", "fecha": "mes",
                             "candidatos": [{"modelo": "auto_arima"}, {"modelo": "tslm"}]})
    assert r.estado == "ok", r.motivo
    a, b = r.candidatos
    assert a.validacion["orígenes"] == b.validacion["orígenes"]
    assert r.mejor == min(r.tabla, key=lambda f: f["mase"])["id"]
    assert "MASE" in r.texto["comparacion"]


def test_predict_with_stored_model_and_longer_horizon():
    df = _mensual("USAccDeaths", "muertes")
    al = Almacen()
    r = ejecutar_modelo(df, {"accion": "ajustar", "respuesta": "muertes", "fecha": "mes"}, almacen=al)
    p = ejecutar_modelo(df, {"accion": "predecir", "base": r.id, "prediccion": {"horizonte": 24}}, almacen=al)
    assert p.estado == "ok" and len(p.prediccion["puntos"]) == 24 and p.validacion == r.validacion


def test_daily_rows_are_summed_when_asked():
    dias = [datetime(2024, 1, 1) + timedelta(days=i // 3) for i in range(3 * 120)]
    df = pl.DataFrame({"dia": dias, "ventas": [1.0] * len(dias)})
    r = ejecutar_modelo(df, {"accion": "ajustar", "respuesta": "ventas", "fecha": "dia", "agregacion": "suma",
                             "modelo": "tslm", "modo": "manual"})
    assert r.estado == "ok", r.motivo
    assert r.datos["frecuencia"] == "día" and r.datos["periodo"] == 7
    assert set(r.tablas["serie"]["y"]) == {3.0}
    assert any("suma" in a for a in r.avisos)


def test_dynamic_regression_uses_future_rows_of_regressor():
    ref = R["dinamica_sintetica"]
    y, x = np.asarray(ref["y"]), np.asarray(ref["x"])
    dias = [date(2020, 1, 1) + timedelta(days=i) for i in range(160)]
    df = pl.DataFrame({"dia": dias, "y": list(y[:150]) + [None] * 10, "x": x})
    r = ejecutar_modelo(df, {"accion": "ajustar", "respuesta": "y", "fecha": "dia", "predictores": ["x"],
                             "periodo": 1, "prediccion": {"horizonte": 10}})
    assert r.estado == "ok", r.motivo
    assert r.modelo == "regresion_dinamica" and "x" in {c["termino"] for c in r.coeficientes}
    coef = next(c for c in r.coeficientes if c["termino"] == "x")
    assert coef["ic"][0] < 3 < coef["ic"][1]
    assert _rel([p["media"] for p in r.prediccion["puntos"]], ref["media"]) < 1e-3
    assert not any("repite el último" in a for a in r.avisos)


def test_short_or_invalid_series_are_explained():
    df = pl.DataFrame({"mes": [date(2024, i, 1) for i in range(1, 6)], "v": [1.0, 2, 3, 4, 5]})
    r = ejecutar_modelo(df, {"accion": "ajustar", "respuesta": "v", "fecha": "mes"})
    assert r.estado == "no_aplica" and "puntos" in r.motivo
    df2 = _mensual("USAccDeaths")
    r2 = ejecutar_modelo(df2, {"accion": "ajustar", "respuesta": "valor", "fecha": "mes", "modo": "manual",
                               "modelo": "arima"})
    assert r2.estado == "no_aplica" and "orden" in r2.motivo


def test_result_roundtrips_through_dict():
    from data_board.modelos import ResultadoModelo

    df = _mensual("USAccDeaths", "muertes")
    r = ejecutar_modelo(df, {"accion": "ajustar", "respuesta": "muertes", "fecha": "mes"})
    d = json.loads(json.dumps(r.to_dict()))
    r2 = ResultadoModelo.desde_dict(d)
    assert r2.prediccion == r.prediccion and r2.texto == r.texto
