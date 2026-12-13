"""Ejecuta la ruta de referencia de cada caso de conclusiones con el motor de la app y guarda lo que ve Qwen en el
[ANALISIS] (los digests) en conclusiones/evidencia/<id>.txt. Sirve para (1) que yo redacte las conclusiones de
referencia a partir de ESAS cifras y (2) el modo «evidencia» del runner (Qwen recibe mi misma evidencia).

    uv run python tests/banco_agente/evidencia.py [id ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1]))
sys.path.insert(0, str(AQUI))

from data_board.modelos import Almacen  # noqa: E402
from data_board.modelos import enlace as ml  # noqa: E402
from data_board.profile import load_dataset  # noqa: E402
from data_board.stats import enlace as sl  # noqa: E402
from data_board.stats.multiplicidad import Familia  # noqa: E402
from rutas import RUTAS  # noqa: E402

SALIDA = AQUI / "conclusiones" / "evidencia"


def evidencia(csv: str, ruta: list[dict], pregunta: str) -> list[str]:
    ds = load_dataset(AQUI / "datos" / f"{csv}.csv")
    fam, alm = Familia(), Almacen()
    out = []
    for paso in ruta:
        if "stats" in paso:
            r = sl.ejecutar_cacheado(ds.df, {**paso["stats"], "pregunta": pregunta}, familia=fam)
            out.append(sl.digest(r))
        else:
            r = ml.ejecutar_cacheado(ds.df, {**paso["modelo"], "pregunta": pregunta}, familia=fam, almacen=alm)
            out.append(ml.digest(r))
    return out


def main(ids: list[str]) -> int:
    SALIDA.mkdir(parents=True, exist_ok=True)
    for id_, csv, pregunta, ruta in RUTAS:
        if ids and id_ not in ids:
            continue
        txt = "\n\n".join(evidencia(csv, ruta, pregunta))
        (SALIDA / f"{id_}.txt").write_text(txt, encoding="utf-8")
        print(f"## {id_} — {pregunta}\n{txt}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
