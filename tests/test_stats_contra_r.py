"""Contraste con R: el motor de Python debe dar las mismas cifras que R en conjuntos pequeños fijos.

Los valores de R están en referencia_r/referencia.json (generados con referencia_r/referencia.R, R 4.3.3,
paquetes car, tseries y nortest). Tolerancia 1e-6 relativa salvo donde se documenta otra cosa.
"""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from statsmodels.tsa.stattools import adfuller, kpss

from data_board.stats import ejecutar

DIR = Path(__file__).parent / "referencia_r"
REF = json.loads((DIR / "referencia.json").read_text())
TOL = dict(rel=1e-6, abs=1e-9)


def datos(nombre: str, **kw) -> pl.DataFrame:
    return pl.read_csv(DIR / "datos" / f"{nombre}.csv", try_parse_dates=True, **kw)


def run(nombre, **pet):
    r = ejecutar(datos(nombre), pet)
    assert r.estado == "ok", r.motivo
    return r


def test_t_welch():
    r = run("dos_grupos", test="t_welch", col="y", grupo="g")
    ref = REF["t_welch"]
    assert r.estadistico["valor"] == pytest.approx(ref["t"], **TOL)
    assert r.estadistico["gl"] == pytest.approx(ref["gl"], **TOL)
    assert r.p == pytest.approx(ref["p"], **TOL)
    assert r.ic.ic == pytest.approx(ref["ic"], **TOL)


def test_t_student_y_unilateral():
    r = run("dos_grupos", test="t_welch", col="y", grupo="g", varianzas_iguales=True)
    assert r.p == pytest.approx(REF["t_student"]["p"], **TOL)
    r = run("dos_grupos", test="t_welch", col="y", grupo="g", alternativa="menor")
    assert r.p == pytest.approx(REF["t_welch_menor"]["p"], **TOL)


def test_mann_whitney():
    r = run("dos_grupos", test="mann_whitney", col="y", grupo="g")
    assert r.estadistico["valor"] == pytest.approx(REF["mann_whitney"]["w"])
    assert r.p == pytest.approx(REF["mann_whitney"]["p"], **TOL)


def test_una_muestra():
    r = run("una_muestra", test="t_una", col="x", valor_h0=0.3, alternativa="mayor")
    assert r.estadistico["valor"] == pytest.approx(REF["t_una"]["t"], **TOL)
    assert r.p == pytest.approx(REF["t_una"]["p"], **TOL)
    r = run("una_muestra", test="wilcoxon_una", col="x", valor_h0=0.3)
    assert r.p == pytest.approx(REF["wilcoxon_una"]["p"], **TOL)


def test_pareados():
    r = run("pareados", test="t_pareada", col="antes", col2="despues")
    assert r.estadistico["valor"] == pytest.approx(REF["t_pareada"]["t"], **TOL)
    assert r.p == pytest.approx(REF["t_pareada"]["p"], **TOL)
    assert r.ic.ic == pytest.approx(REF["t_pareada"]["ic"], **TOL)
    r = run("pareados", test="wilcoxon_pareado", col="antes", col2="despues")
    assert r.p == pytest.approx(REF["wilcoxon_pareado"]["p"], **TOL)


def test_normalidad():
    r = run("normalidad", test="shapiro", col="x")
    assert r.estadistico["valor"] == pytest.approx(REF["shapiro"]["w"], rel=1e-5)
    assert r.p == pytest.approx(REF["shapiro"]["p"], rel=1e-4)
    r = run("normalidad", test="anderson", col="x")
    assert r.estadistico["valor"] == pytest.approx(REF["anderson"]["a"], **TOL)
    assert r.p == pytest.approx(REF["anderson"]["p"], **TOL)


def test_anova_kruskal_varianzas():
    r = run("tres_grupos", test="anova", col="y", grupo="g")
    ref = REF["anova_welch"] if r.extra["anova_welch"] else REF["anova"]
    assert r.estadistico["valor"] == pytest.approx(ref["f"], **TOL)
    assert r.p == pytest.approx(ref["p"], **TOL)
    r = run("tres_grupos", test="kruskal", col="y", grupo="g")
    assert r.estadistico["valor"] == pytest.approx(REF["kruskal"]["h"], **TOL)
    assert r.p == pytest.approx(REF["kruskal"]["p"], **TOL)
    r = run("tres_grupos", test="levene", col="y", grupo="g")
    assert r.estadistico["valor"] == pytest.approx(REF["levene"]["f"], **TOL)
    assert r.p == pytest.approx(REF["levene"]["p"], **TOL)
    r = run("tres_grupos", test="fligner", col="y", grupo="g")
    assert r.estadistico["valor"] == pytest.approx(REF["fligner"]["x2"], **TOL)
    assert r.p == pytest.approx(REF["fligner"]["p"], **TOL)


def test_tukey():
    from data_board.stats.datos import grupos
    from data_board.stats.t_grupos import _tukey

    g = grupos(datos("tres_grupos"), "y", "g")
    ps = [p["p_ajustado"] for p in _tukey(g)["pares"]]
    # R y scipy integran la distribución del rango estudentizado de forma distinta: coinciden a 1e-4
    assert ps == pytest.approx(REF["tukey"]["p"], abs=1e-4)


def test_friedman():
    r = run("friedman", test="friedman", cols=["t1", "t2", "t3"])
    assert r.estadistico["valor"] == pytest.approx(REF["friedman"]["x2"], **TOL)
    assert r.p == pytest.approx(REF["friedman"]["p"], **TOL)


def test_chi2_y_fisher():
    r = run("contingencia", test="chi2", col="f", col2="c")
    assert r.estadistico["valor"] == pytest.approx(REF["chi2"]["x2"], **TOL)
    assert r.estadistico["gl"] == REF["chi2"]["gl"]
    assert r.p == pytest.approx(REF["chi2"]["p"], **TOL)
    r = run("fisher", test="proporciones", col="r", grupo="g", exito="si")
    assert r.extra["metodo"] == "Fisher exacto"
    assert r.p == pytest.approx(REF["fisher"]["p"], **TOL)


def test_correlaciones():
    r = run("correlacion", test="pearson", col="x", col2="y")
    assert r.estadistico["valor"] == pytest.approx(REF["pearson"]["r"], **TOL)
    assert r.p == pytest.approx(REF["pearson"]["p"], **TOL)
    assert r.efecto.ic == pytest.approx(REF["pearson"]["ic"], **TOL)
    r = run("correlacion", test="spearman", col="x", col2="y")
    assert r.estadistico["valor"] == pytest.approx(REF["spearman"]["rho"], **TOL)
    # R (exact = FALSE) usa la aproximación t, igual que scipy
    assert r.p == pytest.approx(REF["spearman"]["p"], **TOL)


def test_proporciones():
    r = run("proporcion", test="proporcion_una", col="r", valor_h0=0.25, exito="si")
    assert r.estadistico["valor"] ** 2 == pytest.approx(REF["prop_una"]["x2"], **TOL)
    assert r.p == pytest.approx(REF["prop_una"]["p"], **TOL)
    r = run("proporcion_pequena", test="proporcion_una", col="r", valor_h0=0.25, exito="si")
    assert r.extra["metodo"] == "binomial exacta"
    assert r.p == pytest.approx(REF["binomial"]["p"], **TOL)
    r = run("dos_proporciones", test="proporciones", col="r", grupo="g", exito="si")
    assert r.estadistico["valor"] ** 2 == pytest.approx(REF["prop_dos"]["x2"], **TOL)
    assert r.p == pytest.approx(REF["prop_dos"]["p"], **TOL)


def test_series():
    r = run("serie", test="autocorrelacion", fecha="fecha", col="v", retardos=10)
    assert r.estadistico["valor"] == pytest.approx(REF["ljung_box"]["q"], **TOL)
    assert r.p == pytest.approx(REF["ljung_box"]["p"], **TOL)
    assert r.tablas["acf"][1:11] == pytest.approx(REF["acf"]["valores"], abs=1e-9)
    assert r.tablas["pacf"][1:11] == pytest.approx(REF["pacf"]["valores"], abs=1e-9)


def test_adf_kpss_misma_configuracion():
    """El motor usa ADF con constante y retardos por AIC, y KPSS en nivel con retardos automáticos;
    tseries usa tendencia y retardos fijos. Con la MISMA configuración, statsmodels coincide con R."""
    v = datos("serie")["v"].to_numpy()
    adf = adfuller(v, maxlag=3, regression="ct", autolag=None)
    assert adf[0] == pytest.approx(REF["adf_ct_k3"]["estadistico"], rel=1e-6)
    kp = kpss(v, regression="c", nlags=int(REF["kpss_nivel"]["lag"]))
    assert kp[0] == pytest.approx(REF["kpss_nivel"]["estadistico"], rel=1e-6)
