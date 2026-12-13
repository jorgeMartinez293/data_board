"""Contraste con R del motor de modelos (etapa 8, fase M1).

Los valores de R están en referencia_r/modelos/referencia_modelos.json, generados con
referencia_r/modelos/referencia_modelos.R (R 4.3.3; MASS, sandwich, lmtest, car). Tolerancia 1e-6 relativa
salvo la binomial negativa (θ por optimización numérica: 1e-4).
"""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy import stats

from data_board.modelos import ejecutar_modelo

DIR = Path(__file__).parent / "referencia_r" / "modelos"
REF = json.loads((DIR / "referencia_modelos.json").read_text())
TOL = dict(rel=1e-6, abs=1e-9)


def datos(nombre: str) -> pl.DataFrame:
    return pl.read_csv(DIR / "datos" / f"{nombre}.csv")


def ajustar(nombre, **pet):
    pet = {"accion": "ajustar", "modo": "manual", "seleccion": "ninguna", "validacion": {"tipo": "ninguna"}, **pet}
    r = ejecutar_modelo(datos(nombre), pet)
    assert r.estado == "ok", (r.motivo, r.extra.get("traza"))
    return r


def coefs(r, clave="estimacion"):
    return [c[clave] for c in r.coeficientes]


def comprobar_coef(r, ref, tol=TOL):
    assert coefs(r) == pytest.approx(ref["b"], **tol)
    assert coefs(r, "ee") == pytest.approx(ref["se"], **tol)
    assert coefs(r, "estadistico") == pytest.approx(ref["est"], **tol)
    assert coefs(r, "p") == pytest.approx(ref["p"], **tol)


def test_lineal():
    r = ajustar("lineal", modelo="lineal", respuesta="y", predictores=["x1", "x2", "g"],
                prediccion={"filas": [{"x1": 5, "x2": 1, "g": "A"}, {"x1": 10, "x2": 2, "g": "B"},
                                      {"x1": 15, "x2": 3, "g": "C"}]})
    ref = REF["lineal"]
    assert [c["termino"] for c in r.coeficientes] == ["(Intercepto)", "x1", "x2", "g[B]", "g[C]"]
    comprobar_coef(r, ref)
    ic = np.array([c["ic"] for c in r.coeficientes])
    assert ic.ravel().tolist() == pytest.approx(np.array(ref["ic"]).ravel().tolist(), **TOL)
    for k, kr in [("r2", "r2"), ("r2_ajustado", "r2a"), ("sigma", "sigma"), ("aic", "aic"), ("bic", "bic")]:
        assert r.ajuste[k] == pytest.approx(ref[kr], **TOL)
    assert r.estadistico["valor"] == pytest.approx(ref["f"], **TOL)
    assert r.p == pytest.approx(ref["f_p"], **TOL)
    pts = r.tablas["puntos"]
    assert pts["leverage"] == pytest.approx(ref["hat"], **TOL)
    assert pts["cook"] == pytest.approx(ref["cook"], **TOL)
    vif = r.extra["diagnostico"]["vif"]
    assert [v["gvif"] for v in vif] == pytest.approx(ref["gvif"], **TOL)
    assert [v["gvif_ajustado"] for v in vif] == pytest.approx(ref["gvif_aj"], **TOL)
    bp = r.extra["diagnostico"]["breusch_pagan"]
    assert bp["bp"] == pytest.approx(ref["bp"], **TOL)
    assert bp["p"] == pytest.approx(ref["bp_p"], **TOL)
    p = r.prediccion["puntos"]
    assert [x["media"] for x in p] == pytest.approx(ref["pred"], **TOL)
    assert [x["ic"][0] for x in p] == pytest.approx(ref["ic_inf"], **TOL)
    assert [x["ic"][1] for x in p] == pytest.approx(ref["ic_sup"], **TOL)
    assert [x["ip"][0] for x in p] == pytest.approx(ref["ip_inf"], **TOL)
    assert [x["ip"][1] for x in p] == pytest.approx(ref["ip_sup"], **TOL)


def test_lineal_robusta_hc3():
    r = ajustar("lineal", modelo="lineal_robusta", respuesta="y", predictores=["x1", "x2", "g"])
    ref = REF["robusta"]
    comprobar_coef(r, ref)
    ic = np.array([c["ic"] for c in r.coeficientes])
    assert ic.ravel().tolist() == pytest.approx(np.array(ref["ic"]).ravel().tolist(), **TOL)
    assert r.estadistico["valor"] == pytest.approx(ref["wald_f"], **TOL)


def _eta_ic(eta, se, nivel=0.95):
    z = stats.norm.ppf((1 + nivel) / 2)
    return np.array(eta) - z * np.array(se), np.array(eta) + z * np.array(se)


def test_logistica():
    r = ajustar("logistica", modelo="logistica", respuesta="yb", predictores=["x1", "g"],
                prediccion={"filas": [{"x1": -1, "g": "alto"}, {"x1": 0, "g": "bajo"}, {"x1": 1, "g": "medio"}]})
    ref = REF["logistica"]
    assert [c["termino"] for c in r.coeficientes] == ["(Intercepto)", "x1", "g[bajo]", "g[medio]"]
    assert r.datos["exito"] == "1"
    comprobar_coef(r, ref)
    ic = np.array([c["ic"] for c in r.coeficientes])
    assert ic.ravel().tolist() == pytest.approx(np.array(ref["ic"]).ravel().tolist(), **TOL)
    assert r.ajuste["aic"] == pytest.approx(ref["aic"], **TOL)
    assert r.ajuste["bic"] == pytest.approx(ref["bic"], **TOL)
    assert r.ajuste["devianza"] == pytest.approx(ref["dev"], **TOL)
    assert r.ajuste["devianza_nula"] == pytest.approx(ref["dev0"], **TOL)
    assert r.estadistico["valor"] == pytest.approx(ref["lr"], **TOL)
    inv = lambda e: 1 / (1 + np.exp(-np.asarray(e)))  # noqa: E731
    lo, hi = _eta_ic(ref["eta"], ref["se_eta"])
    p = r.prediccion["puntos"]
    assert [x["media"] for x in p] == pytest.approx(inv(ref["eta"]), **TOL)
    assert [x["ic"][0] for x in p] == pytest.approx(inv(lo), **TOL)
    assert [x["ic"][1] for x in p] == pytest.approx(inv(hi), **TOL)
    assert [c["efecto"] for c in r.coeficientes] == pytest.approx(np.exp(ref["b"]), **TOL)


def test_poisson_con_exposicion():
    r = ajustar("poisson", modelo="poisson", respuesta="k", predictores=["x1", "g"], exposicion="expo",
                prediccion={"filas": [{"x1": 0.5, "g": "A", "expo": 2}, {"x1": 1.5, "g": "B", "expo": 5}]})
    ref = REF["poisson"]
    comprobar_coef(r, ref)
    assert r.ajuste["aic"] == pytest.approx(ref["aic"], **TOL)
    assert r.ajuste["devianza"] == pytest.approx(ref["dev"], **TOL)
    assert r.estadistico["valor"] == pytest.approx(ref["lr"], **TOL)
    assert r.extra["diagnostico"]["dispersion"] == pytest.approx(ref["disp"], **TOL)
    lo, hi = _eta_ic(ref["eta"], ref["se_eta"])
    p = r.prediccion["puntos"]
    assert [x["media"] for x in p] == pytest.approx(np.exp(ref["eta"]), **TOL)
    assert [x["ic"][0] for x in p] == pytest.approx(np.exp(lo), **TOL)
    assert [x["ic"][1] for x in p] == pytest.approx(np.exp(hi), **TOL)


def test_binomial_negativa():
    r = ajustar("negbin", modelo="binomial_negativa", respuesta="k", predictores=["x1", "g"])
    ref = REF["negbin"]
    tol = dict(rel=1e-4, abs=1e-7)
    comprobar_coef(r, ref, tol)
    assert r.ajuste["theta"] == pytest.approx(ref["theta"], **tol)
    assert r.ajuste["aic"] == pytest.approx(ref["aic"], **tol)
    assert r.ajuste["loglik"] == pytest.approx(ref["loglik"], **tol)
    assert r.ajuste["devianza"] == pytest.approx(ref["dev"], **tol)


def test_gamma_log():
    r = ajustar("gamma", modelo="gamma", respuesta="y", predictores=["x1"])
    ref = REF["gamma"]
    comprobar_coef(r, ref)
    assert r.ajuste["aic"] == pytest.approx(ref["aic"], **TOL)
    assert r.ajuste["dispersion"] == pytest.approx(ref["disp"], **TOL)
    assert r.ajuste["devianza"] == pytest.approx(ref["dev"], **TOL)
    assert r.ajuste["devianza_nula"] == pytest.approx(ref["dev0"], **TOL)


def test_seleccion_como_step():
    r = ajustar("seleccion", modelo="lineal", respuesta="y", predictores=["x1", "x2", "x3", "x4", "x5", "g"],
                seleccion="aic_atras")
    assert r.columnas["predictores"] == REF["step_lm"]["terminos"]
    r = ajustar("poisson_ruido", modelo="poisson", respuesta="k", predictores=["x1", "g", "ruido"],
                exposicion="expo", seleccion="aic_atras")
    assert r.columnas["predictores"] == REF["step_poisson"]["terminos"]
