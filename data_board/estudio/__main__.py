"""Ejecuta un estudio guiado desde la línea de comandos, sin Qwen (textos del código).

    uv run python -m data_board.estudio datos.csv --tipo explicar --respuesta consumo_kwh
    uv run python -m data_board.estudio datos.csv --tipo comparar --respuesta nota --grupo grupo --guardar /tmp/est
"""

from __future__ import annotations

import argparse
import sys
import time

from ..profile import load_dataset
from ..workspaces import fingerprint
from . import (
    Contexto,
    Estudios,
    Objetivo,
    ObjetivoInvalido,
    construir,
    ejecutar_estudio,
    estimar_segundos,
    motor_texto,
    validar_objetivo,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="data_board.estudio", description=__doc__.splitlines()[0])
    ap.add_argument("csv")
    ap.add_argument("--tipo", default="explicar", choices=["describir", "explicar", "comparar", "relacionar", "predecir"])
    ap.add_argument("--respuesta")
    ap.add_argument("--grupo")
    ap.add_argument("--otra")
    ap.add_argument("--fecha")
    ap.add_argument("--horizonte", type=int)
    ap.add_argument("--factores", nargs="*", default=[])
    ap.add_argument("--texto", default="")
    ap.add_argument("--solo-plan", action="store_true", help="enseña el plan y no lo ejecuta")
    ap.add_argument("--guardar", help="carpeta donde guardar el estudio (como en el espacio de trabajo)")
    a = ap.parse_args(argv)

    ds = load_dataset(a.csv)
    obj = Objetivo(tipo=a.tipo, texto=a.texto, respuesta=a.respuesta, grupo=a.grupo, otra=a.otra, fecha=a.fecha,
                   horizonte=a.horizonte, factores=a.factores)
    try:
        obj = validar_objetivo(obj, ds.df)
    except ObjetivoInvalido as e:
        print(f"Objetivo no válido: {e.motivo}")
        if e.candidatos:
            print(f"Elige {e.campo} entre: " + ", ".join(e.candidatos))
        return 2
    store = Estudios(a.guardar) if a.guardar else None
    est = construir(obj, ds.df, id_=store.nuevo_id() if store else "e1")
    print(f"# {est.titulo}  ({obj.describe()})")
    for i, p in enumerate(est.pasos, 1):
        print(f"{i:>2}. [{p.id}] {p.titulo} — {motor_texto(p)}" + (f"  (depende de {', '.join(p.depende_de)})"
                                                                 if p.depende_de else ""))
    print(f"Tiempo estimado: ~{estimar_segundos(est, ds.df)} s")
    if a.solo_plan:
        return 0
    est.aprobar()

    def al_cambiar(e, p):
        if p is not None and p.estado not in ("en_curso",):
            print(f"  {p.id} {p.estado:<10} {p.segundos or 0:>6.1f} s  {p.hallazgo}")
        if store:
            store.guardar(e)

    ctx = Contexto(dataset=ds, fichero=ds.source.path, datos=fingerprint(ds.source.path), al_cambiar=al_cambiar)
    t0 = time.perf_counter()
    ejecutar_estudio(est, ctx)
    print(f"\nEstado: {est.estado} en {time.perf_counter() - t0:.1f} s\n")
    fin = est.pasos[-1]
    print(fin.texto)
    return 0


if __name__ == "__main__":
    sys.exit(main())
