"""Fase 2 de la etapa 7: gráficos de los análisis, tarjeta de cifras y regla de descarte."""

from __future__ import annotations

import json
import math

import numpy as np
import polars as pl
import pytest

from data_board.builder import build_payload
from data_board.data import prepare
from data_board.spec import ChartSpec
from data_board.stats import TESTS, ejecutar
from data_board.stats.datos import columnas_peso
from data_board.stats.galeria import PETICIONES_DEMO, calcular, datos_demo, html, medidas
from data_board.stats.graficos import construir, construir_todos, descartar, disponibles
from data_board.stats.tarjeta import tarjeta_resultado

RENDER_ITEMS = {"intervalo", "intervalo_h", "bin", "banda"}


@pytest.fixture(scope="module")
def resultados():
    df = datos_demo()
    return {p["test"]: ejecutar(df, p) for p in PETICIONES_DEMO}


def _sin_nan(x):
    if isinstance(x, float):
        assert math.isfinite(x)
    elif isinstance(x, dict):
        for v in x.values():
            _sin_nan(v)
    elif isinstance(x, list):
        for v in x:
            _sin_nan(v)


def test_la_demo_cubre_todos_los_tests():
    assert {p["test"] for p in PETICIONES_DEMO} == set(TESTS)


def test_cada_test_dibuja_sus_graficos(resultados):
    for test, r in resultados.items():
        assert r.estado == "ok", (test, r.motivo)
        for g in TESTS[test].graficos:
            p = construir(r, g)
            if g == "post_hoc" and not r.tablas.get("post_hoc"):
                assert p is None   # solo hay post hoc si el contraste global es significativo
                continue
            assert p is not None, (test, g)
            s = json.dumps(p, allow_nan=False)   # JSON puro: nada de NaN ni funciones
            assert len(s) < 600_000, (test, g, len(s))
            assert p["tarjeta"]["titulo"] and p["tarjeta"]["lineas"], (test, g)
            if "tabla" in p:
                assert p["tabla"]["columnas"]
                continue
            series = p["option"]["series"]
            assert series, (test, g)
            for s_ in series:
                if s_["type"] == "custom":
                    assert s_["renderItem"] in RENDER_ITEMS
            _sin_nan(p["option"])


def test_el_principal_siempre_se_puede_dibujar(resultados):
    for test, r in resultados.items():
        assert disponibles(r)[0] == TESTS[test].graficos[0], test


def test_se_reconstruye_desde_el_resultado_guardado(resultados):
    r = resultados["t_welch"]
    guardado = json.loads(json.dumps(r.to_dict()))
    assert construir(guardado, "medias_ic") == construir(r, "medias_ic")
    assert construir(guardado, r.graficos[1]) is not None   # admite el id «a7.cajas»


def test_no_aplica_no_dibuja():
    r = ejecutar(pl.DataFrame({"x": [1.0, 2.0]}), {"test": "shapiro", "col": "x"})
    assert r.estado == "no_aplica" and construir(r, "qq") is None and construir_todos(r) == []


def test_regla_de_descarte():
    gs = ["a", "b", "c", "d"]
    assert descartar(gs, 1280) == (gs, [])
    assert descartar(gs, 700) == (["a", "b"], ["c", "d"])
    assert descartar(gs, 200) == (["a"], ["b", "c", "d"])   # el principal queda siempre
    assert descartar(gs + ["e"], 5000)[0] == gs              # como mucho 4


def test_tarjeta_de_un_contraste(resultados):
    t = tarjeta_resultado(resultados["t_welch"].to_dict(), "medias_ic")
    assert t["titulo"].startswith("t de Welch · n = ")
    assert "(Student" not in t["titulo"]
    assert t["hipotesis"].startswith("H0:")
    assert t["lineas"][0].startswith("t(") and "p" in t["lineas"][0]
    assert t["lineas"][1].startswith("g = ")
    assert len(t["compacta"]) == 2 and t["compacta"][0].startswith("p")
    assert t["punto"] in ("verde", "amarillo", "rojo")
    assert {s["estado"] for s in t["semaforo"]} <= {"verde", "amarillo", "rojo", "no_requerido"}


def test_tarjeta_con_familia_da_el_p_ajustado():
    df = datos_demo()
    res = calcular(df, [{"test": "shapiro", "col": "peso"}, {"test": "anderson", "col": "precio"}])
    t = res[1]["graficos"][0]["tarjeta"]
    assert "p_BH" in t["lineas"][0] and t["compacta"][0].startswith("p_BH")


def test_tarjeta_sin_p_usa_las_cifras_del_texto(resultados):
    t = tarjeta_resultado(resultados["describir"].to_dict(), "histograma")
    assert any(l.startswith("media ") for l in t["lineas"]) and any(l.startswith("DE ") for l in t["lineas"])
    t = tarjeta_resultado(resultados["qq"].to_dict(), "qq")
    assert sum("R² del QQ" in l for l in t["lineas"]) == 1   # sin repetir la del gráfico


def test_peso_corporal_no_es_peso_muestral():
    rng = np.random.default_rng(0)
    assert columnas_peso(pl.DataFrame({"peso": rng.normal(70, 9, 100)})) == []
    assert columnas_peso(pl.DataFrame({"peso": np.linspace(0.5, 2, 100)})) == ["peso"]
    assert columnas_peso(pl.DataFrame({"factor_elevacion": rng.uniform(50, 900, 100)})) == ["factor_elevacion"]


# ── tarjeta en los gráficos normales del tablero ─────────────────────────────────────────
def _payload(d: dict, df: pl.DataFrame) -> dict:
    spec = ChartSpec.model_validate({**d, "source": {"path": "x.csv"}})
    return build_payload(spec, prepare(spec, df), df)


def _df():
    rng = np.random.default_rng(1)
    n = 200
    return pl.DataFrame({"zona": rng.choice(["A", "B", "C"], n), "importe": rng.gamma(2, 50, n),
                         "x": rng.normal(0, 1, n),
                         "fecha": pl.date_range(pl.date(2024, 1, 1), pl.date(2024, 7, 18), eager=True)}).with_columns(
        (pl.col("x") * 2 + 1).alias("y"))


def test_tarjeta_de_barras_suma():
    t = _payload({"type": "bar", "encoding": {"x": "zona", "y": ["importe"]}, "transform": {"aggregate": "sum"}},
                 _df())["tarjeta"]
    assert t["titulo"].startswith("importe · 3 categorías")
    assert t["lineas"][0].startswith("total ") and t["lineas"][1].startswith("mayor: ")


def test_tarjeta_de_histograma_y_dispersion():
    df = _df()
    t = _payload({"type": "histogram", "encoding": {"x": "importe"}}, df)["tarjeta"]
    assert t["titulo"] == "importe · n = 200" and t["lineas"][0].startswith("media ")
    t = _payload({"type": "scatter", "encoding": {"x": "x", "y": ["y"]}}, df)["tarjeta"]
    assert t["lineas"][0] == "r de Pearson = 1"


def test_tarjeta_de_serie_temporal():
    t = _payload({"type": "line", "encoding": {"x": "fecha", "y": ["importe"]},
                  "transform": {"aggregate": "sum", "time_bucket": "month"}}, _df())["tarjeta"]
    assert t["lineas"][0].startswith("total ") and " a " in t["lineas"][1] and "%" in t["lineas"][1]


def test_sin_cifras_relevantes_no_hay_tarjeta():
    p = _payload({"type": "bar", "view": "nulos", "encoding": {"x": "columna", "y": ["nulos"]}}, _df())
    assert "tarjeta" not in p


def test_galeria_genera_html():
    df = datos_demo()
    res = calcular(df, PETICIONES_DEMO[:3])
    out = html(res, "prueba")
    assert out.startswith("<!DOCTYPE html>") and "makeRenderer" in out and ".tarjeta" in out
    assert medidas("s")[0] < 480 <= medidas("m")[0]   # pequeño: pastilla; mediano ya puede fijarla
