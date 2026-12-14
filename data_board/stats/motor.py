"""Punto de entrada del motor: petición → `ResultadoTest`.

    from data_board.stats import ejecutar
    r = ejecutar(df, {"test": "t_welch", "col": "precio", "grupo": "tienda"})

Nunca lanza por culpa de los datos: si el test no aplica devuelve `estado = "no_aplica"` con el motivo y la
alternativa; si algo falla por dentro, `estado = "error"`.
"""

from __future__ import annotations

import itertools
import time
import traceback
import warnings
from typing import Any

import polars as pl

from .catalogo import TESTS
from .comun import Peticion
from .datos import Contexto, contexto
from .errores import NoAplica
from .multiplicidad import Familia
from .resultado import ResultadoTest, no_aplica

_ids = itertools.count(1)


def ejecutar(df: pl.DataFrame, peticion: dict[str, Any] | Peticion, *, ctx: Contexto | None = None,
             familia: Familia | None = None, fichero_hash: str | None = None) -> ResultadoTest:
    pet = peticion if isinstance(peticion, Peticion) else Peticion.desde(peticion)
    test = TESTS.get(pet.test)
    if test is None:
        return no_aplica(pet.test, f"Test desconocido «{pet.test}».")
    faltan = [c for c in test.requeridos if not getattr(pet, c)]
    if faltan:
        return no_aplica(pet.test, "Faltan parámetros: " + ", ".join(faltan) + ".")
    if pet.alternativa != "bilateral" and not test.alternativa_unilateral:
        pet.alternativa = "bilateral"
    ctx = ctx or contexto(df, fichero_hash)
    t0 = time.perf_counter()
    try:
        if test.motor != "python":
            raise NoAplica(f"El motor «{test.motor}» todavía no está disponible.")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = test.funcion(df, pet, ctx)
    except NoAplica as e:
        r = no_aplica(pet.test, e.motivo, e.alternativa, pregunta=pet.pregunta)
        r.datos = {"fichero_hash": ctx.fichero_hash, "n_total": ctx.n_filas}
    except Exception as e:  # noqa: BLE001 — el turno no se rompe nunca por un test
        r = ResultadoTest(test=pet.test, estado="error", motivo=f"{type(e).__name__}: {e}"[:300],
                          pregunta=pet.pregunta)
        r.extra["traza"] = traceback.format_exc(limit=4)[-1200:]
    r.motor = test.motor
    r.id = r.id or f"a{next(_ids)}"
    r.graficos = [f"{r.id}.{g}" for g in test.graficos] if r.estado == "ok" else []
    r.extra["segundos"] = round(time.perf_counter() - t0, 3)
    if r.estado == "ok":
        r.texto.setdefault("test", test.nombre)
        if familia is not None:
            familia.agregar(r)
    return r
