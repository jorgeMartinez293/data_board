"""Descarga los datasets REALES del banco (Rdatasets y seaborn-data, en GitHub) a datos/<nombre>.csv.

    uv run python tests/banco_agente/descargar.py            # los que falten
    uv run python tests/banco_agente/descargar.py --rehacer  # todos otra vez

Se guardan sin tocar (salvo quitar la columna de índice «rownames» si es solo 1..n). Los ficheros descargados SE
COMMITEAN: el banco no depende de la red para correr. Nombre del fichero = «<paquete>_<dataset>.csv».
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
import urllib.request
from pathlib import Path

DATOS = Path(__file__).resolve().parent / "datos"
RD = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/{pkg}/{item}.csv"
SB = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/{item}.csv"

# (origen, paquete, dataset)
LISTA = [
    ("rd", "datasets", "mtcars"), ("rd", "datasets", "ToothGrowth"), ("rd", "datasets", "PlantGrowth"),
    ("rd", "datasets", "InsectSprays"), ("rd", "datasets", "airquality"), ("rd", "datasets", "iris"),
    ("rd", "datasets", "warpbreaks"), ("rd", "datasets", "ChickWeight"), ("rd", "datasets", "trees"),
    ("rd", "datasets", "faithful"), ("rd", "datasets", "esoph"), ("rd", "datasets", "sleep"),
    ("rd", "datasets", "AirPassengers"), ("rd", "datasets", "Nile"),
    ("rd", "datasets", "nottem"), ("rd", "datasets", "UKgas"), ("rd", "datasets", "USAccDeaths"),
    ("rd", "MASS", "birthwt"), ("rd", "MASS", "quine"), ("rd", "MASS", "Pima.tr"), ("rd", "MASS", "Boston"),
    ("rd", "MASS", "Cars93"), ("rd", "MASS", "survey"), ("rd", "MASS", "UScrime"), ("rd", "MASS", "Animals"),
    ("rd", "carData", "Salaries"), ("rd", "carData", "Prestige"), ("rd", "carData", "Davis"),
    ("rd", "carData", "Duncan"), ("rd", "carData", "Chile"), ("rd", "carData", "Greene"),
    ("rd", "AER", "CPS1985"), ("rd", "AER", "CASchools"), ("rd", "AER", "NMES1988"), ("rd", "AER", "Affairs"),
    ("rd", "wooldridge", "wage1"), ("rd", "wooldridge", "hprice1"), ("rd", "wooldridge", "crime2"),
    ("rd", "openintro", "email"), ("rd", "openintro", "ncbirths"), ("rd", "openintro", "babies"),
    ("rd", "openintro", "hfi"),
    ("rd", "survival", "lung"), ("rd", "survival", "veteran"),
    ("rd", "modeldata", "ames"), ("rd", "modeldata", "attrition"), ("rd", "modeldata", "crickets"),
    ("rd", "Stat2Data", "Titanic"), ("rd", "Stat2Data", "HousesNY"), ("rd", "Stat2Data", "FirstYearGPA"),
    ("rd", "Ecdat", "Caschool"), ("rd", "Ecdat", "Fair"), ("rd", "Ecdat", "Hmda"),
    ("rd", "ggplot2", "mpg"), ("rd", "ggplot2", "economics"), ("rd", "ggplot2", "txhousing"),
    ("rd", "nlme", "Orthodont"), ("rd", "nlme", "Oats"),
    ("sb", "seaborn", "penguins"), ("sb", "seaborn", "tips"), ("sb", "seaborn", "titanic"),
    ("sb", "seaborn", "flights"), ("sb", "seaborn", "planets"), ("sb", "seaborn", "exercise"),
    ("sb", "seaborn", "healthexp"), ("sb", "seaborn", "taxis"),
]
MAX_BYTES = 6_000_000
SERIES = {"AirPassengers": 12, "Nile": 1, "UKgas": 4, "USAccDeaths": 12, "nottem": 12}   # observaciones por año


def _serie_a_fecha(txt: str, frec: int) -> str:
    rows = list(csv.reader(io.StringIO(txt)))[1:]
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(["fecha", "valor"])
    for t, v in rows:
        t = float(t)
        anio = int(t + 1e-6)
        k = round((t - anio) * frec)
        mes = 1 + k * (12 // frec)
        w.writerow([f"{anio}-{mes:02d}-01", v])
    return out.getvalue()


def url(o, pkg, item):
    return (RD if o == "rd" else SB).format(pkg=pkg, item=item)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rehacer", action="store_true")
    a = ap.parse_args(argv)
    DATOS.mkdir(parents=True, exist_ok=True)
    ok = fallos = 0
    for o, pkg, item in LISTA:
        dest = DATOS / f"{pkg}_{item.replace('.', '_')}.csv"
        if dest.exists() and not a.rehacer:
            continue
        try:
            raw = urllib.request.urlopen(url(o, pkg, item), timeout=60).read()
        except Exception as e:  # noqa: BLE001
            print(f"FALLA {pkg}/{item}: {e}", file=sys.stderr)
            fallos += 1
            continue
        if len(raw) > MAX_BYTES:
            print(f"salto {pkg}/{item}: {len(raw)} bytes")
            continue
        txt = raw.decode("utf-8", "replace")
        if o == "rd":   # quitar «rownames» cuando solo es 1..n
            rows = list(csv.reader(io.StringIO(txt)))
            if rows and rows[0] and rows[0][0] in ("rownames", "", "rownames "):
                idx = [r[0] for r in rows[1:]]
                if idx == [str(i) for i in range(1, len(idx) + 1)]:
                    out = io.StringIO()
                    csv.writer(out, lineterminator="\n").writerows([r[1:] for r in rows])
                    txt = out.getvalue()
        if item in SERIES:   # las series de R traen el tiempo como 1949.083: se pasa a fecha real (fecha, valor)
            txt = _serie_a_fecha(txt, SERIES[item])
        dest.write_text(txt, encoding="utf-8")
        ok += 1
    print(f"descargados {ok}, fallos {fallos}, total en datos/: {len(list(DATOS.glob('*.csv')))}")
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())
