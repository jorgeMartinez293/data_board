"""Genera los CSV fijos con los que se compara el motor de modelos contra R (semilla fija)."""

from pathlib import Path

import numpy as np
import polars as pl

DIR = Path(__file__).parent / "datos"
rng = np.random.default_rng(20261213)

n = 80
x1, x2 = rng.normal(10, 3, n), rng.uniform(0, 5, n)
g = rng.choice(["A", "B", "C"], n)
y = 3 + 0.8 * x1 - 1.2 * x2 + np.select([g == "B", g == "C"], [1.5, -0.7], 0) + rng.normal(0, 0.3 * x1, n)
pl.DataFrame({"y": y, "x1": x1, "x2": x2, "g": g}).write_csv(DIR / "lineal.csv")

n = 150
x1 = rng.normal(0, 1, n)
g = rng.choice(["bajo", "medio", "alto"], n)
eta = -0.3 + 1.1 * x1 + np.select([g == "medio", g == "alto"], [0.5, 1.0], 0)
yb = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int)
pl.DataFrame({"yb": yb, "x1": x1, "g": g}).write_csv(DIR / "logistica.csv")

n = 120
x1 = rng.uniform(0, 2, n)
g = rng.choice(["A", "B"], n)
expo = rng.uniform(1, 10, n)
mu = expo * np.exp(0.2 + 0.6 * x1 + np.where(g == "B", -0.4, 0))
pl.DataFrame({"k": rng.poisson(mu), "x1": x1, "g": g, "expo": expo}).write_csv(DIR / "poisson.csv")

n = 150
x1 = rng.normal(0, 1, n)
g = rng.choice(["A", "B", "C"], n)
mu = np.exp(1.5 + 0.5 * x1 + np.select([g == "B", g == "C"], [0.3, -0.5], 0))
theta = 2.5
k = rng.negative_binomial(theta, theta / (theta + mu))
pl.DataFrame({"k": k, "x1": x1, "g": g}).write_csv(DIR / "negbin.csv")

n = 100
x1 = rng.uniform(1, 5, n)
mu = np.exp(1 + 0.4 * x1)
pl.DataFrame({"y": rng.gamma(3, mu / 3), "x1": x1}).write_csv(DIR / "gamma.csv")

n = 100
X = rng.normal(0, 1, (n, 5))
g = rng.choice(["p", "q", "r"], n)
y = 1 + 2 * X[:, 0] - 1 * X[:, 1] + 0.15 * X[:, 2] + rng.normal(0, 1.5, n)
pl.DataFrame({"y": y, **{f"x{i + 1}": X[:, i] for i in range(5)}, "g": g}).write_csv(DIR / "seleccion.csv")
