"""Banco de verdad conocida: datos generados con parámetros fijados; el motor debe recuperarlos."""

import datetime as dt

import numpy as np
import polars as pl
import pytest

from data_board.stats import Familia, benjamini_hochberg, ejecutar, formato as F, verificar
from data_board.stats.catalogo import TESTS

rng = np.random.default_rng(7)


def run(df, **pet):
    r = ejecutar(df, pet)
    assert r.estado == "ok", r.motivo
    return r


def dos(a, b):
    return pl.DataFrame({"v": np.r_[a, b], "g": ["A"] * len(a) + ["B"] * len(b)})


# ── normalidad y ajuste ──────────────────────────────────────────────────────────────────────────────────

def test_normal():
    df = pl.DataFrame({"x": np.random.default_rng(1).normal(50, 10, 200)})
    assert run(df, test="shapiro", col="x").p >= 0.05
    assert run(df, test="anderson", col="x").p >= 0.05
    d = run(df, test="describir", col="x")
    assert d.ic.ic[0] < 50 < d.ic.ic[1]


def test_no_normal_y_ajuste_elige_lognormal():
    df = pl.DataFrame({"x": np.random.default_rng(2).lognormal(0, 0.8, 200)})
    assert run(df, test="shapiro", col="x").p < 0.05
    assert run(df, test="anderson", col="x").p < 0.05
    r = run(df, test="ajuste", col="x")
    assert r.extra["mejor"] == "lognormal"
    assert r.conclusion["rechaza_h0"] is False  # el ajuste absoluto no la rechaza


def test_ninguna_candidata_ajusta():
    g = np.random.default_rng(3)
    df = pl.DataFrame({"x": np.r_[g.normal(0, 1, 300), g.normal(8, 1, 300)]})
    r = run(df, test="ajuste", col="x")
    assert r.conclusion["rechaza_h0"] is True
    assert any("Ninguna" in a for a in r.avisos)


# ── grupos ───────────────────────────────────────────────────────────────────────────────────────────────

def test_dos_grupos_con_efecto():
    g = np.random.default_rng(4)
    r = run(dos(g.normal(0, 1, 100), g.normal(0.5, 1, 100)), test="t_welch", col="v", grupo="g")
    assert r.p < 0.05
    lo, hi = r.efecto.ic
    assert lo < -0.5 < hi  # A − B = −0,5


def test_varianzas_distintas_y_semaforo():
    g = np.random.default_rng(5)
    df = dos(g.normal(0, 1, 150), g.normal(0, 3, 150))
    assert run(df, test="levene", col="v", grupo="g").p < 0.05
    assert run(df, test="fligner", col="v", grupo="g").p < 0.05
    t = run(df, test="t_welch", col="v", grupo="g")
    assert [s.estado for s in t.supuestos if s.nombre == "varianzas iguales"] == ["no_requerido"]


def test_tres_grupos_iguales():
    g = np.random.default_rng(6)
    df = pl.DataFrame({"v": g.normal(0, 1, 300), "g": np.repeat(["a", "b", "c"], 100)})
    assert run(df, test="anova", col="v", grupo="g").p >= 0.05
    assert run(df, test="kruskal", col="v", grupo="g").p >= 0.05


def test_anova_post_hoc_senala_el_grupo_distinto():
    g = np.random.default_rng(8)
    df = pl.DataFrame({"v": np.r_[g.normal(0, 1, 80), g.normal(0, 1, 80), g.normal(1, 1, 80)],
                       "g": np.repeat(["a", "b", "c"], 80)})
    r = run(df, test="anova", col="v", grupo="g")
    sig = {(p["a"], p["b"]) for p in r.extra["post_hoc"]["pares"] if p["p_ajustado"] < 0.05}
    assert sig == {("a", "c"), ("b", "c")}


# ── pareados ─────────────────────────────────────────────────────────────────────────────────────────────

def test_pareado_detecta_lo_que_la_no_pareada_no():
    g = np.random.default_rng(9)
    antes = g.normal(100, 15, 50)
    df = pl.DataFrame({"antes": antes, "despues": antes + g.normal(3, 5, 50)})
    r = run(df, test="t_pareada", col="antes", col2="despues")
    assert r.p < 0.05 and r.ic.ic[0] < 3 < r.ic.ic[1]
    largo = dos(antes, df["despues"].to_numpy())
    assert run(largo, test="t_welch", col="v", grupo="g").p >= 0.05


def test_pareado_formato_largo_igual_que_ancho():
    g = np.random.default_rng(10)
    a = g.normal(10, 2, 30)
    b = a + g.normal(1, 1, 30)
    ancho = pl.DataFrame({"a": a, "b": b})
    largo = pl.DataFrame({"s": np.r_[np.arange(30), np.arange(30)], "m": ["a"] * 30 + ["b"] * 30, "v": np.r_[a, b]})
    p1 = run(ancho, test="t_pareada", col="a", col2="b").p
    p2 = run(largo, test="t_pareada", col="v", grupo="m", sujeto="s").p
    assert p1 == pytest.approx(p2)


def test_medidas_repetidas():
    g = np.random.default_rng(11)
    base = g.normal(10, 2, (30, 1))
    m = base + g.normal([0, 0, 1.5, 0], 1, (30, 4))
    df = pl.DataFrame({f"t{i}": m[:, i] for i in range(4)})
    r = run(df, test="friedman", cols=["t0", "t1", "t2", "t3"])
    assert r.p < 0.05
    sig = [p for p in r.extra["post_hoc"]["pares"] if p["p_ajustado"] < 0.05]
    assert sig and all("t2" in (p["a"], p["b"]) for p in sig)


# ── proporciones y asociación ───────────────────────────────────────────────────────────────────────────

def test_proporciones():
    g = np.random.default_rng(12)
    df = pl.DataFrame({"r": np.r_[g.random(300) < 0.30, g.random(300) < 0.45], "g": ["A"] * 300 + ["B"] * 300})
    r = run(df, test="proporciones", col="r", grupo="g")
    assert r.p < 0.05
    assert r.ic.ic[0] < -0.15 < r.ic.ic[1]
    or_real = (0.30 / 0.70) / (0.45 / 0.55)
    assert r.efecto.ic[0] < or_real < r.efecto.ic[1]


def test_correlacion():
    g = np.random.default_rng(13)
    xy = g.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], 300)
    r = run(pl.DataFrame({"x": xy[:, 0], "y": xy[:, 1]}), test="pearson", col="x", col2="y")
    assert r.efecto.ic[0] < 0.6 < r.efecto.ic[1]


def _tabla_con_v(v: float, n: int, g) -> pl.DataFrame:
    # mezcla de independencia y asociación perfecta en la diagonal: V ≈ peso de la diagonal
    a = g.integers(0, 3, n)
    b = np.where(g.random(n) < v, a, g.integers(0, 3, n))
    return pl.DataFrame({"a": a.astype(str), "b": b.astype(str)})


def test_asociacion_y_independencia():
    g = np.random.default_rng(14)
    r = run(_tabla_con_v(0.3, 3000, g), test="chi2", col="a", col2="b")
    assert r.p < 0.05 and r.efecto.ic[0] < 0.3 < r.efecto.ic[1]
    r = run(pl.DataFrame({"a": g.integers(0, 3, 500).astype(str), "b": g.integers(0, 3, 500).astype(str)}),
            test="chi2", col="a", col2="b")
    assert r.p >= 0.05


# ── potencia ─────────────────────────────────────────────────────────────────────────────────────────────

def test_potencia_tablas_de_cohen():
    r = run(pl.DataFrame({"x": [1.0]}), test="potencia", referencia="t", efecto=0.5)
    assert r.extra["n_necesario"] == 64  # Cohen (1988), tabla 2.4.1
    r = run(pl.DataFrame({"x": [1.0]}), test="potencia", referencia="correlacion", efecto=0.3)
    assert r.extra["n_necesario"] == 85


# ── multiplicidad y nulos ───────────────────────────────────────────────────────────────────────────────

def test_bh_coincide_con_statsmodels():
    from statsmodels.stats.multitest import multipletests

    ps = list(np.random.default_rng(15).random(30) ** 2)
    assert benjamini_hochberg(ps) == pytest.approx(list(multipletests(ps, method="fdr_bh")[1]))


def test_bh_controla_fdr():
    from scipy import stats

    g = np.random.default_rng(16)
    fdr = []
    for _ in range(300):
        ps = [stats.ttest_ind(g.normal(0, 1, 30), g.normal(0, 1, 30)).pvalue for _ in range(20)]
        ps += [stats.ttest_ind(g.normal(0, 1, 30), g.normal(1, 1, 30)).pvalue for _ in range(5)]
        rech = np.array(benjamini_hochberg(ps)) < 0.05
        fdr.append(rech[:20].sum() / max(rech.sum(), 1))
    assert np.mean(fdr) < 0.05


def test_familia_marca_lo_que_deja_de_ser_significativo():
    g = np.random.default_rng(17)
    fam = Familia()
    df = pl.DataFrame({f"x{i}": g.normal(0, 1, 40) for i in range(12)} | {"g": ["A"] * 20 + ["B"] * 20})
    rs = [ejecutar(df, {"test": "t_welch", "col": f"x{i}", "grupo": "g"}, familia=fam) for i in range(12)]
    assert all(r.p_ajustado["familia"] == 12 for r in rs)
    assert all(r.p_ajustado["valor"] >= r.p for r in rs)


def test_nulos_sesgados_ponen_amarillo():
    g = np.random.default_rng(18)
    v = g.normal(0, 1, 400)
    v[:40] = np.nan  # 20 % de nulos, todos en A
    df = pl.DataFrame({"v": v, "g": ["A"] * 200 + ["B"] * 200}).with_columns(pl.col("v").fill_nan(None))
    r = run(df, test="t_welch", col="v", grupo="g")
    assert any(s.nombre == "casos completos representativos" and s.estado == "amarillo" for s in r.supuestos)


def test_aviso_de_columna_de_peso():
    df = pl.DataFrame({"x": np.arange(50.0), "peso": np.linspace(0.5, 2, 50)})
    assert any("peso muestral" in a for a in run(df, test="describir", col="x").avisos)


# ── series ───────────────────────────────────────────────────────────────────────────────────────────────

def _serie(v):
    return pl.DataFrame({"t": pl.date_range(dt.date(2000, 1, 1), dt.date(2000, 1, 1) + dt.timedelta(days=len(v) - 1),
                                            "1d", eager=True), "v": v})


def test_ar1():
    g = np.random.default_rng(19)
    e, x = g.normal(0, 1, 500), np.zeros(500)
    for i in range(1, 500):
        x[i] = 0.7 * x[i - 1] + e[i]
    r = run(_serie(x), test="autocorrelacion", fecha="t", col="v")
    assert r.p < 0.05 and r.extra["pacf_corta_en"] == 1


def test_paseo_aleatorio_no_estacionario():
    r = run(_serie(np.cumsum(np.random.default_rng(20).normal(0, 1, 500))), test="estacionariedad", fecha="t", col="v")
    assert r.extra["veredicto"] == "no_estacionaria"
    assert r.extra["diferenciada"]["estacionaria"]


def test_estacional_periodo_12():
    g = np.random.default_rng(21)
    i = np.arange(144)
    v = 10 + 0.05 * i + 3 * np.sin(2 * np.pi * i / 12) + g.normal(0, 0.5, 144)
    df = pl.DataFrame({"t": pl.date_range(dt.date(2010, 1, 1), dt.date(2021, 12, 1), "1mo", eager=True), "v": v})
    r = run(df, test="stl", fecha="t", col="v")
    assert r.extra["periodo"] == 12 and r.extra["fuerza_estacionalidad"] > 0.64
    from data_board.stats.t_series import detectar_periodo
    assert detectar_periodo(v) == 12


def test_serie_irregular_se_agrega():
    g = np.random.default_rng(22)
    t = np.sort(g.choice(np.arange(0, 2000), 1500, replace=True))
    df = pl.DataFrame({"t": [dt.datetime(2020, 1, 1) + dt.timedelta(hours=int(h)) for h in t], "v": g.normal(0, 1, 1500)})
    r = run(df, test="autocorrelacion", fecha="t", col="v")
    assert any("agrega" in a for a in r.avisos)


# ── aplicabilidad, reproducibilidad, formato, verificador ───────────────────────────────────────────────

@pytest.mark.parametrize("pet, alternativa", [
    ({"test": "anova", "col": "v", "grupo": "g"}, "t_welch"),
    ({"test": "kruskal", "col": "v", "grupo": "g"}, "mann_whitney"),
    ({"test": "t_welch", "col": "g", "grupo": "v"}, None),
    ({"test": "shapiro", "col": "no_existe"}, None),
    ({"test": "chi2", "col": "g"}, None),
    ({"test": "inventado"}, None),
])
def test_no_aplica_con_motivo(pet, alternativa):
    r = ejecutar(dos(np.arange(10.0), np.arange(10.0)), pet)
    assert r.estado == "no_aplica" and r.motivo
    assert r.alternativa == alternativa


def test_todos_los_tests_tienen_funcion_y_graficos():
    for t in TESTS.values():
        assert callable(t.funcion) and t.graficos, t.id


def test_reproducible_con_datos_grandes():
    g = np.random.default_rng(23)
    df = pl.DataFrame({"x": g.normal(0, 1, 1_000_000), "g": g.choice(["A", "B", "C"], 1_000_000)})
    a = ejecutar(df, {"test": "shapiro", "col": "x"})
    b = ejecutar(df, {"test": "shapiro", "col": "x"})
    assert a.p == b.p and a.datos["n_usado"] == 5000 and a.datos["metodo"] == "muestra"
    k = ejecutar(df, {"test": "kruskal", "col": "x", "grupo": "g"})
    assert k.extra["segundos"] < 3


@pytest.mark.parametrize("p, txt", [(0.00065, "p < 0,001"), (0.0321, "p = 0,032"), (0.05, "p = 0,05"),
                                    (0.4123, "p = 0,412"), (0.001, "p = 0,001")])
def test_formato_p(p, txt):
    assert F.p(p) == txt


def test_formato_ic_y_miles():
    assert F.ic(0.78, 2.9) == "[0,78; 2,9]"
    assert F.num(1234567) == "1 234 567"


def test_verificador():
    g = np.random.default_rng(24)
    r = run(dos(g.normal(0, 1, 50), g.normal(1, 1, 50)), test="t_welch", col="v", grupo="g")
    bueno = f"La diferencia es {r.texto['diferencia']} con IC {r.texto['ic']} ({r.texto['p']})."
    assert verificar(bueno, [r])[0]
    ok, raras = verificar("La diferencia es 7,35 y el efecto enorme.", [r])
    assert not ok and raras == ["7.35"]
