"""Calibración bajo H0 y cobertura de los IC bootstrap, por simulación (lento: DATABOARD_LENTO=1 uv run pytest tests/test_stats_calibracion.py).

- Calibración: con H0 cierta, la tasa de rechazo a α = 0,05 debe quedar en la banda binomial del 99,9 %
  alrededor de 0,05 (de 0,027 a 0,073 con 1000 simulaciones).
  Detecta errores de grados de libertad, de una o dos colas y de fórmulas.
- Cobertura: el IC del 95 % debe contener el valor real entre el 93 % y el 97 % de las veces.
"""

import os
import zlib

import numpy as np
import polars as pl
import pytest
from scipy import stats

from data_board.stats import ejecutar
from data_board.stats import remuestreo as R

pytestmark = pytest.mark.skipif(os.environ.get("DATABOARD_LENTO") != "1",
                                reason="simulación lenta (unos 15 min): DATABOARD_LENTO=1 uv run pytest tests/test_stats_calibracion.py")
N = int(os.environ.get("DATABOARD_SIMULACIONES", "1000"))


def _df(g, caso):
    n = 40
    if caso in ("t_welch", "mann_whitney", "levene", "permutacion"):
        return pl.DataFrame({"v": g.normal(0, 1, 2 * n), "g": ["A"] * n + ["B"] * n}), {"col": "v", "grupo": "g"}
    if caso in ("anova", "kruskal", "fligner"):
        return pl.DataFrame({"v": g.normal(0, 1, 3 * n), "g": ["a"] * n + ["b"] * n + ["c"] * n}), {"col": "v", "grupo": "g"}
    if caso in ("t_pareada", "wilcoxon_pareado"):
        a = g.normal(0, 1, n)
        return pl.DataFrame({"a": a, "b": a + g.normal(0, 1, n)}), {"col": "a", "col2": "b"}
    if caso in ("shapiro", "anderson", "t_una"):
        return pl.DataFrame({"x": g.normal(0, 1, n)}), {"col": "x", "valor_h0": 0.0}
    if caso in ("pearson", "spearman"):
        return pl.DataFrame({"x": g.normal(0, 1, n), "y": g.normal(0, 1, n)}), {"col": "x", "col2": "y"}
    if caso == "chi2":
        return pl.DataFrame({"a": g.integers(0, 3, 150).astype(str), "b": g.integers(0, 2, 150).astype(str)}), \
            {"col": "a", "col2": "b"}
    if caso == "proporciones":
        return pl.DataFrame({"r": g.random(200) < 0.3, "g": ["A"] * 100 + ["B"] * 100}), {"col": "r", "grupo": "g"}
    if caso == "autocorrelacion":
        import datetime as dt
        return pl.DataFrame({"t": pl.date_range(dt.date(2000, 1, 1), dt.date(2000, 4, 9), "1d", eager=True),
                             "v": g.normal(0, 1, 100)}), {"fecha": "t", "col": "v"}
    raise KeyError(caso)


@pytest.mark.parametrize("caso", ["t_welch", "mann_whitney", "levene", "fligner", "anova", "kruskal", "t_pareada",
                                  "wilcoxon_pareado", "shapiro", "anderson", "t_una", "pearson", "spearman", "chi2",
                                  "proporciones", "autocorrelacion"])
def test_calibracion_bajo_h0(caso):
    g = np.random.default_rng(zlib.crc32(caso.encode()))
    rech = 0
    for _ in range(N):
        df, pet = _df(g, caso)
        r = ejecutar(df, {"test": caso, **pet})
        assert r.estado == "ok", r.motivo
        rech += r.p < 0.05
    tasa = rech / N
    # banda binomial del 99,9 % alrededor de 0,05 (con 1000 simulaciones, 0,027 a 0,073): con 16 tests, una
    # banda más estrecha (0,035 a 0,065) falla por puro azar en alguno casi la mitad de las veces
    margen = 3.29 * np.sqrt(0.05 * 0.95 / N)
    assert 0.05 - margen <= tasa <= 0.05 + margen, f"{caso}: tasa de rechazo {tasa:.3f}"


@pytest.mark.parametrize("que", ["mediana", "dif_medias", "spearman"])
def test_cobertura_bootstrap(que):
    g = np.random.default_rng({"mediana": 1, "dif_medias": 2, "spearman": 3}[que])
    dentro = 0
    for i in range(N):
        if que == "mediana":
            x = g.lognormal(0, 1, 60)
            ic = R.ic_mediana(x, i)
            real = 1.0  # mediana de una log-normal(0, 1)
        elif que == "dif_medias":
            a, b = g.exponential(1, 40), g.exponential(1, 50) + 0.5
            ic = R.ic(R.dif_medias, (a, b), i, vectorizado=True)
            real = -0.5
        else:
            xy = g.multivariate_normal([0, 0], [[1, 0.5], [0.5, 1]], 80)
            from data_board.stats.efectos import spearman_vec
            ic = R.ic(spearman_vec, (xy[:, 0], xy[:, 1]), i, emparejado=True, vectorizado=True, b=2000)
            real = 6 / np.pi * np.arcsin(0.5 / 2)  # ρ de Spearman de una normal bivariante con r = 0,5
        dentro += ic[0] <= real <= ic[1]
    cob = dentro / N
    assert 0.93 <= cob <= 0.97, f"{que}: cobertura {cob:.3f}"
