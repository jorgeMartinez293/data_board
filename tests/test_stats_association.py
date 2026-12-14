"""Tests added for wide columns, Kendall, partial correlation, Mantel-Haenszel, two-sample KS and the uniform fit."""

import numpy as np
import polars as pl
import pytest

from data_board.stats import ejecutar

rng = np.random.default_rng(3)
N = 120
Z = rng.normal(size=N)
DF = pl.DataFrame({
    "z": Z, "x": Z + rng.normal(size=N) * 0.5, "y": Z + rng.normal(size=N) * 0.5, "wide": rng.normal(size=N) * 4,
    "u": rng.uniform(3, 9, N), "smoker": rng.choice(["no", "yes"], N), "age": rng.choice(["old", "young"], N),
}).with_columns(pl.when(pl.col("age") == "old").then(pl.col("smoker")).otherwise(
    pl.Series(rng.choice(["no", "yes"], N))).alias("sick"))


def run(**pet):
    r = ejecutar(DF, pet)
    assert r.estado == "ok", r.motivo
    return r


def test_partial_removes_the_common_cause():
    simple, partial = run(test="pearson", col="x", col2="y"), run(test="parcial", col="x", col2="y", cols=["z"])
    assert simple.efecto.valor > 0.6 and abs(partial.efecto.valor) < 0.25
    assert partial.estadistico["gl"] == N - 3


def test_wide_columns_compare_like_groups():
    r = run(test="levene", col="x", col2="wide")
    assert r.p < 1e-6 and [g["nombre"] for g in r.grupos] == ["wide", "x"]
    assert r.datos["n_total"] == 2 * N
    long = DF.select("x", "wide").unpivot()
    assert r.p == pytest.approx(ejecutar(long, {"test": "levene", "col": "value", "grupo": "variable"}).p)


def test_mantel_haenszel_strata_and_homogeneity():
    r = run(test="mantel_haenszel", col="smoker", col2="sick", grupo="age")
    assert r.p < 0.001 and len(r.extra["estratos"]) == 2 or r.avisos
    assert ejecutar(DF, {"test": "mantel_haenszel", "col": "x", "col2": "sick", "grupo": "age"}).estado == "no_aplica"


def test_ks_kendall_uniform():
    assert run(test="ks2", col="x", col2="wide").p < 0.001
    assert run(test="kendall", col="x", col2="y").efecto.valor == pytest.approx(0.5, abs=0.15)
    assert run(test="bondad_ajuste", col="u", distribucion="uniforme").p > 0.05
    assert run(test="bondad_ajuste", col="z", distribucion="uniforme").p < 0.05
