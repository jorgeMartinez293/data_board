"""Genera referencia_series.json con R (forecast) a través de la puerta a R del motor (`series.ajustar_r`).

    uv run python tests/referencia_r/series/generar_referencia.py

Los tests (tests/test_modelos_series.py) comparan el motor Python con este JSON: no necesitan R.
"""

import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).parent
sys.path.insert(0, str(AQUI.parents[2]))

from data_board.modelos import series as S  # noqa: E402

CASOS = {
    "tslm_air": ("AirPassengers", {"modelo": "tslm"}, 12),
    "arima_air_log": ("AirPassengers", {"modelo": "arima", "orden": [0, 1, 1], "estacional": [0, 1, 1], "lambda": 0}, 24),
    "arima_nile_101": ("Nile", {"modelo": "arima", "orden": [1, 0, 1]}, 10),
    "arima_lake_deriva": ("LakeHuron", {"modelo": "arima", "orden": [1, 1, 0]}, 8),
    "ets_ann_nile": ("Nile", {"modelo": "ets", "ets": "ANN"}, 10),
    "ets_aaa_usacc": ("USAccDeaths", {"modelo": "ets", "ets": "AAA"}, 12),
    "auto_usacc": ("USAccDeaths", {"modelo": "auto_arima"}, 12),
    "auto_wwwusage": ("WWWusage", {"modelo": "auto_arima"}, 10),
}


def main():
    datos = json.loads((AQUI / "datos" / "clasicas.json").read_text())
    out = {}
    for caso, (serie, spec, h) in CASOS.items():
        d = datos[serie]
        a = S.ajustar_r(np.asarray(d["y"], float), d["m"], spec, h)
        out[caso] = {"serie": serie, "spec": spec, "h": h, "descripcion": a.descripcion, "media": a.media.tolist(),
                     "bandas": {str(k): [lo.tolist(), hi.tolist()] for k, (lo, hi) in a.bandas.items()},
                     "coef": a.coef, "se": a.se, "aic": a.aic, "aicc": a.aicc, "bic": a.bic, "sigma2": a.sigma2,
                     "orden": a.orden, "estacional": a.estacional}
        print(caso, a.descripcion)
    # regresión dinámica sobre una serie sintética con verdad conocida (y = 10 + 3·x + AR(1))
    rng = np.random.default_rng(7)
    x = rng.normal(0, 1, 160).cumsum() * 0.3 + rng.normal(0, 1, 160)
    e = np.zeros(160)
    for t in range(1, 160):
        e[t] = 0.6 * e[t - 1] + rng.normal(0, 1)
    y = 10 + 3 * x + e
    a = S.ajustar_r(y[:150], 1, {"modelo": "regresion_dinamica"}, 10, xreg=x[:150, None], xfut=x[150:, None])
    out["dinamica_sintetica"] = {"y": y.tolist(), "x": x.tolist(), "descripcion": a.descripcion,
                                 "media": a.media.tolist(), "coef": a.coef, "se": a.se, "orden": a.orden}
    print("dinamica_sintetica", a.descripcion, a.coef)
    (AQUI / "referencia_series.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
