"""Motor de modelos (etapa 8, fase M1): verdad conocida, validación de la spec, modo automático y manual,
validación sin fugas, predicción y robustez (nunca lanza)."""

import json

import numpy as np
import polars as pl
import pytest

from data_board.modelos import Almacen, ejecutar_modelo, esquema
from data_board.modelos.validacion import particiones
from data_board.stats import Familia, verificar


def simulado(n=2000, seed=7):
    rng = np.random.default_rng(seed)
    x = rng.normal(20, 5, n)
    z = rng.choice(["Centro", "Norte", "Sur"], n)
    pob = rng.uniform(1000, 5000, n)
    efecto_z = np.select([z == "Norte", z == "Sur"], [0.3, -0.2], 0)
    mu = np.exp(-6 + 0.05 * x + efecto_z + np.log(pob))
    nb = rng.negative_binomial(3, 3 / (3 + mu))
    pois = rng.poisson(np.exp(0.5 + 0.04 * x + efecto_z))
    prob = 1 / (1 + np.exp(-(-3 + 0.15 * x + efecto_z)))
    yb = np.where(rng.random(n) < prob, "sí", "no")
    yl = 2 + 0.5 * x + 3 * (z == "Norte") + rng.normal(0, 2, n)
    return pl.DataFrame({"temperatura": x, "zona": z, "poblacion": pob, "incidencias": nb, "averias": pois,
                         "baja": yb, "gasto": yl, "id_cliente": np.arange(n)})


DF = simulado()


def ok(r):
    assert r.estado == "ok", (r.motivo, r.extra.get("traza"))
    return r


def coef(r, termino):
    return next(c for c in r.coeficientes if c["termino"] == termino)


# ------------------------------------------------------------------ verdad conocida
@pytest.mark.parametrize("pet,termino,verdad,clave", [
    ({"modelo": "lineal", "respuesta": "gasto", "predictores": ["temperatura", "zona"]}, "temperatura", 0.5, "estimacion"),
    ({"modelo": "lineal", "respuesta": "gasto", "predictores": ["temperatura", "zona"]}, "zona[Norte]", 3.0, "estimacion"),
    ({"modelo": "logistica", "respuesta": "baja", "predictores": ["temperatura", "zona"]}, "temperatura", 0.15, "estimacion"),
    ({"modelo": "poisson", "respuesta": "averias", "predictores": ["temperatura", "zona"]}, "temperatura", 0.04, "estimacion"),
    ({"modelo": "binomial_negativa", "respuesta": "incidencias", "predictores": ["temperatura", "zona"],
      "exposicion": "poblacion"}, "zona[Norte]", 0.3, "estimacion"),
])
def test_recupera_coeficientes(pet, termino, verdad, clave):
    r = ok(ejecutar_modelo(DF, {"modo": "manual", "seleccion": "ninguna", "validacion": "ninguna", **pet}))
    c = coef(r, termino)
    assert c["ic"][0] < verdad < c["ic"][1]


def test_theta_binomial_negativa():
    r = ok(ejecutar_modelo(DF, {"modo": "manual", "modelo": "binomial_negativa", "respuesta": "incidencias",
                                "predictores": ["temperatura", "zona"], "exposicion": "poblacion",
                                "validacion": "ninguna"}))
    assert 2.4 < r.ajuste["theta"] < 3.8


# ------------------------------------------------------------------ modo automático
@pytest.mark.parametrize("respuesta,esperado", [("baja", "logistica"), ("gasto", "lineal"),
                                                ("averias", "poisson"), ("incidencias", "binomial_negativa")])
def test_auto_elige_familia(respuesta, esperado):
    r = ok(ejecutar_modelo(DF, {"respuesta": respuesta, "predictores": ["temperatura", "zona"],
                                "validacion": "ninguna"}))
    assert r.modelo == esperado
    assert r.modo == "auto"
    assert r.texto["eleccion"]


def test_auto_sin_predictores_no_usa_identificadores():
    r = ok(ejecutar_modelo(DF, {"respuesta": "gasto"}))
    assert "id_cliente" not in r.spec["predictores_iniciales"]
    assert set(r.columnas["predictores"]) >= {"temperatura", "zona"}
    assert r.seleccion  # selección por AIC activada por defecto en auto


def test_manual_parte_del_automatico_y_vuelve():
    alm = Almacen()
    auto = ok(ejecutar_modelo(DF, {"respuesta": "incidencias", "predictores": ["temperatura", "zona"],
                                   "exposicion": "poblacion", "validacion": "ninguna"}, almacen=alm))
    man = ok(ejecutar_modelo(DF, {"modo": "manual", "base": auto.id, "modelo": "poisson"}, almacen=alm))
    assert man.modelo == "poisson" and man.base == auto.id
    assert man.columnas["exposicion"] == "poblacion"  # hereda del automático
    otra = ok(ejecutar_modelo(DF, {"accion": "explicar", "base": auto.id}, almacen=alm))
    assert otra.modelo == "binomial_negativa"
    alm2 = Almacen.from_dict(json.loads(json.dumps(alm.to_dict())))
    assert alm2.resultado(man.id).modelo == "poisson"


def test_predecir_reutiliza_modelo():
    alm = Almacen()
    r = ok(ejecutar_modelo(DF, {"respuesta": "gasto", "predictores": ["temperatura", "zona"]}, almacen=alm))
    p = ok(ejecutar_modelo(DF, {"accion": "predecir", "base": r.id,
                                "prediccion": {"filas": [{"temperatura": 25, "zona": "Norte"}]}}, almacen=alm))
    assert p.validacion == r.validacion
    pt = p.prediccion["puntos"][0]
    esperado = coef(r, "(Intercepto)")["estimacion"] + 25 * coef(r, "temperatura")["estimacion"] + coef(r, "zona[Norte]")["estimacion"]
    assert pt["media"] == pytest.approx(esperado)
    assert pt["ic"][0] < pt["media"] < pt["ic"][1]
    assert pt["ip"][0] < pt["ic"][0] and pt["ip"][1] > pt["ic"][1]


# ------------------------------------------------------------------ validación honesta
def test_folds_disjuntos_y_estratificados():
    y = np.array([0] * 90 + [1] * 10)
    folds = particiones(100, "kfold", 5, 0.2, 123, y, estratificar=True)
    todos = np.concatenate(folds)
    assert sorted(todos.tolist()) == list(range(100))
    assert all(y[f].sum() == 2 for f in folds)
    h = particiones(100, "holdout", 5, 0.3, 1)
    assert len(h) == 1 and len(h[0]) == 30


def test_validacion_reproducible_y_fuera_de_muestra():
    pet = {"respuesta": "gasto", "predictores": ["temperatura", "zona"]}
    a = ok(ejecutar_modelo(DF, pet))
    b = ok(ejecutar_modelo(DF, pet))
    assert a.validacion["fuera"] == b.validacion["fuera"]
    v = a.validacion
    assert v["tipo"] == "kfold" and v["k"] == 5 and v["n_predicciones"] == DF.height
    assert v["fuera"]["rmse"] >= v["dentro"]["rmse"] * 0.95
    assert not v["sobreajuste"]


def test_sobreajuste_detectado():
    rng = np.random.default_rng(3)
    n = 40
    d = pl.DataFrame({"y": rng.normal(0, 1, n), **{f"r{i}": rng.normal(0, 1, n) for i in range(9)}})
    r = ok(ejecutar_modelo(d, {"modo": "manual", "modelo": "lineal", "respuesta": "y",
                               "predictores": [f"r{i}" for i in range(9)]}))
    assert r.validacion["sobreajuste"]
    assert any(s.nombre == "Sin sobreajuste" for s in r.supuestos)


def test_pocas_filas_sin_cv():
    r = ok(ejecutar_modelo(DF.head(20), {"respuesta": "gasto", "predictores": ["temperatura"]}))
    assert r.validacion["tipo"] == "ninguna" and "20 filas" in r.validacion["motivo"]


def test_comparar_mismas_filas_y_mejor():
    c = ejecutar_modelo(DF, {"accion": "comparar", "respuesta": "incidencias", "exposicion": "poblacion",
                             "candidatos": [{"modelo": "poisson", "predictores": ["temperatura", "zona"]},
                                            {"modelo": "binomial_negativa", "predictores": ["temperatura", "zona"]}]})
    assert c.estado == "ok", c.motivo
    assert len({f["n"] for f in c.tabla}) == 1
    assert c.aic_comparable
    nb = next(f for f in c.tabla if f["modelo"] == "binomial_negativa")
    po = next(f for f in c.tabla if f["modelo"] == "poisson")
    assert nb["aic"] < po["aic"]
    assert c.texto["comparacion"]


def test_comparar_lineal_vs_logistica_no_compara_aic():
    c = ejecutar_modelo(DF, {"accion": "comparar", "respuesta": "baja",
                             "candidatos": [{"modelo": "lineal", "predictores": ["temperatura"]},
                                            {"modelo": "logistica", "predictores": ["temperatura"]}]})
    assert c.estado == "ok", c.motivo
    assert not c.aic_comparable and "aic" in c.texto
    assert c.metrica == "log_loss"


# ------------------------------------------------------------------ datos y spec
def test_nulos_por_filas_completas():
    d = DF.with_columns(pl.when(pl.int_range(pl.len()) < 50).then(None).otherwise(pl.col("temperatura")).alias("temperatura"))
    r = ok(ejecutar_modelo(d, {"respuesta": "gasto", "predictores": ["temperatura"], "validacion": "ninguna"}))
    assert r.datos["descartadas"] == 50 and r.datos["n"] == DF.height - 50
    assert "50 filas descartadas" in r.texto["n"]


def test_nivel_de_referencia():
    r = ok(ejecutar_modelo(DF, {"modo": "manual", "modelo": "lineal", "respuesta": "gasto", "validacion": "ninguna",
                                "predictores": ["temperatura", {"col": "zona", "referencia": "Norte"}]}))
    assert [c["termino"] for c in r.coeficientes][2:] == ["zona[Centro]", "zona[Sur]"]
    assert coef(r, "zona[Centro]")["estimacion"] < -2


def test_transformaciones_y_extrapolacion():
    r = ok(ejecutar_modelo(DF, {"modo": "manual", "modelo": "lineal", "respuesta": "gasto", "validacion": "ninguna",
                                "predictores": [{"col": "temperatura", "transformacion": "cuadratica"}],
                                "prediccion": {"variar": "temperatura", "desde": 0, "hasta": 60}}))
    assert [c["termino"] for c in r.coeficientes] == ["(Intercepto)", "temperatura", "temperatura²"]
    assert r.prediccion["extrapola"] and "extrapola" in r.texto["prediccion"]
    assert len(r.prediccion["puntos"]) == 60


@pytest.mark.parametrize("pet,trozo", [
    ({"respuesta": "nada"}, "No existe"),
    ({"modo": "manual", "modelo": "poisson", "respuesta": "gasto", "predictores": ["temperatura"]}, "no admite"),
    ({"modo": "manual", "modelo": "magia", "respuesta": "gasto"}, "desconocido"),
    ({"modo": "manual", "modelo": "lineal", "respuesta": "gasto", "predictores": ["gasto"]}, "respuesta"),
    ({"accion": "ajustar", "fecha": "temperatura", "valor": "gasto"}, "no es una columna de fecha"),
    ({"accion": "predecir"}, "base"),
    ({"accion": "ajustar", "modo": "manual", "modelo": "lineal", "respuesta": "gasto",
      "predictores": [{"col": "temperatura", "transformacion": "log"}, "zona"], "interacciones": [["zona", "x"]]}, "interacción"),
    ({"modo": "manual", "modelo": "lineal", "respuesta": "gasto",
      "predictores": [{"col": "gasto", "transformacion": "log"}]}, "respuesta"),
])
def test_spec_invalida_no_lanza(pet, trozo):
    r = ejecutar_modelo(DF, pet)
    assert r.estado == "no_aplica"
    assert trozo in r.motivo


def test_predictores_redundantes():
    d = DF.with_columns((pl.col("temperatura") * 2).alias("doble"))
    r = ejecutar_modelo(d, {"modo": "manual", "modelo": "lineal", "respuesta": "gasto", "validacion": "ninguna",
                            "predictores": ["temperatura", "doble"]})
    assert r.estado == "no_aplica" and "redundantes" in r.motivo


def test_separacion_perfecta_avisa():
    x = np.arange(60, dtype=float)
    d = pl.DataFrame({"x": x, "y": (x > 30).astype(int)})
    r = ok(ejecutar_modelo(d, {"modo": "manual", "modelo": "logistica", "respuesta": "y", "predictores": ["x"],
                               "validacion": "ninguna"}))
    assert any("Separación" in a for a in r.avisos)
    assert any(s.nombre == "Sin separación perfecta" and s.estado == "rojo" for s in r.supuestos)


def test_familia_y_verificador():
    fam = Familia()
    r = ok(ejecutar_modelo(DF, {"respuesta": "gasto", "predictores": ["temperatura", "zona"]}, familia=fam))
    ok(ejecutar_modelo(DF, {"respuesta": "baja", "predictores": ["temperatura"]}, familia=fam))
    assert len(fam.resultados) == 2 and r.p_ajustado["familia"] == 2
    bien, raras = verificar(r.texto["efectos"] + " " + r.texto["validacion"], [r])
    assert bien, raras
    mal, raras = verificar("cada grado suma 7,77 euros", [r])
    assert not mal and "7,77" in raras


def test_resultado_serializable_y_esquema():
    r = ok(ejecutar_modelo(DF, {"respuesta": "baja"}))
    json.dumps(r.to_dict())
    json.dumps(r.resumen())
    assert "puntos" not in r.resumen()["prediccion"]
    e = esquema(DF.columns)
    assert e["properties"]["modo"]["enum"] == ["auto", "manual"]
    assert "auto_arima" not in e["properties"]["modelo"]["enum"]


def test_automatic_predictors_leave_out_row_numbers_and_the_column_that_defines_the_answer():
    rng = np.random.default_rng(8)
    weight, age = rng.normal(3000, 500, 120), rng.normal(30, 5, 120)
    df = pl.DataFrame({"rownames": range(120), "weight": weight, "low": (weight < 2700).astype(int), "age": age,
                       "grams": weight * 1000, "smoke": rng.integers(0, 2, 120)}).sort("low")
    df = df.with_columns(rownames=pl.Series(range(120)))
    r = ejecutar_modelo(df, {"respuesta": "low"})
    used = {p["col"] for p in r.spec["predictores"]} | set(r.spec["predictores_iniciales"])
    assert not used & {"rownames", "weight", "grams"} and any("determina por completo" in a for a in r.avisos)
    assert "grams" not in ejecutar_modelo(df, {"respuesta": "weight"}).spec["predictores_iniciales"]
