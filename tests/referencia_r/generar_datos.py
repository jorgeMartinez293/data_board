"""Genera los conjuntos pequeños (semilla fija) que se calculan en R para el contraste.

    uv run python tests/referencia_r/generar_datos.py
    Rscript tests/referencia_r/referencia.R      # escribe referencia.json
"""

from pathlib import Path

import numpy as np
import polars as pl

D = Path(__file__).parent / "datos"
D.mkdir(exist_ok=True)
rng = np.random.default_rng(20261211)


def guardar(nombre: str, df: pl.DataFrame) -> None:
    df.write_csv(D / f"{nombre}.csv")


guardar("dos_grupos", pl.DataFrame({"y": np.r_[rng.normal(10, 2, 11), rng.normal(12, 3, 14)].round(4),
                                    "g": ["A"] * 11 + ["B"] * 14}))
guardar("una_muestra", pl.DataFrame({"x": rng.normal(0.5, 1, 30).round(4)}))
a = rng.normal(50, 8, 20).round(3)
guardar("pareados", pl.DataFrame({"antes": a, "despues": (a + rng.normal(2, 3, 20)).round(3)}))
guardar("normalidad", pl.DataFrame({"x": rng.gamma(3, 2, 40).round(4)}))
guardar("tres_grupos", pl.DataFrame({"y": np.r_[rng.normal(5, 1, 12), rng.normal(6, 1.5, 15), rng.normal(5.5, 3, 10)].round(4),
                                     "g": ["a"] * 12 + ["b"] * 15 + ["c"] * 10}))
m = rng.normal(10, 2, (15, 1)) + rng.normal([0, 0.8, 1.5], 1, (15, 3))
guardar("friedman", pl.DataFrame({"t1": m[:, 0].round(3), "t2": m[:, 1].round(3), "t3": m[:, 2].round(3)}))
f = rng.choice(["x", "y", "z"], 200, p=[.5, .3, .2])
c = np.where(f == "x", rng.choice(["p", "q"], 200, p=[.7, .3]), rng.choice(["p", "q"], 200, p=[.45, .55]))
guardar("contingencia", pl.DataFrame({"f": f, "c": c}))
guardar("fisher", pl.DataFrame({"r": ["si"] * 1 + ["no"] * 11 + ["si"] * 6 + ["no"] * 6, "g": ["A"] * 12 + ["B"] * 12}))
guardar("proporcion_pequena", pl.DataFrame({"r": ["si"] * 3 + ["no"] * 17}))
x = rng.normal(0, 1, 60)
guardar("correlacion", pl.DataFrame({"x": x.round(4), "y": (0.5 * x + rng.normal(0, 1, 60)).round(4)}))
guardar("proporcion", pl.DataFrame({"r": ["si"] * 37 + ["no"] * 83}))
guardar("dos_proporciones", pl.DataFrame({"r": ["si"] * 45 + ["no"] * 155 + ["si"] * 70 + ["no"] * 130,
                                          "g": ["A"] * 200 + ["B"] * 200}))
e = rng.normal(0, 1, 150)
ar = np.zeros(150)
for i in range(1, 150):
    ar[i] = 0.5 * ar[i - 1] + e[i]
guardar("serie", pl.DataFrame({"fecha": pl.date_range(pl.date(2014, 1, 1), pl.date(2026, 6, 1), "1mo", eager=True),
                               "v": ar.round(4)}))
print("ok")
