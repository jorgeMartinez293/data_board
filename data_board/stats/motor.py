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
from dataclasses import replace
from typing import Any

import polars as pl

from .catalogo import TESTS
from .comun import Peticion
from .datos import Contexto, contexto, es_numerica
from .errores import NoAplica
from .multiplicidad import Familia
from .resultado import ResultadoTest, no_aplica

_ids = itertools.count(1)

# Tests of `col` by `grupo` that also accept two numeric columns side by side (wide format).
ANCHO = ("levene", "fligner", "t_welch", "permutacion", "mann_whitney", "ks2", "anova", "kruskal")


def _a_largo(df: pl.DataFrame, pet: Peticion) -> tuple[pl.DataFrame, Peticion]:
    """Two or more numeric columns -> one value column and one column saying which it came from."""
    cols = list(dict.fromkeys(c for c in (pet.col, pet.col2, *pet.cols) if c))
    if pet.test not in ANCHO or pet.grupo or len(cols) < 2:
        return df, pet
    for c in cols:
        if c not in df.columns or not es_numerica(df, c):
            raise NoAplica(f"«{c}» no existe o no es numérica.")
    largo = df.select([pl.col(c).cast(pl.Float64) for c in cols]).unpivot(variable_name="variable", value_name="valor")
    return largo, replace(pet, col="valor", grupo="variable", col2=None, cols=[])


def ejecutar(df: pl.DataFrame, peticion: dict[str, Any] | Peticion, *, ctx: Contexto | None = None,
             familia: Familia | None = None, fichero_hash: str | None = None) -> ResultadoTest:
    pet = peticion if isinstance(peticion, Peticion) else Peticion.desde(peticion)
    test = TESTS.get(pet.test)
    if test is None:
        return no_aplica(pet.test, f"Test desconocido «{pet.test}».")
    ctx = ctx or contexto(df, fichero_hash)
    try:
        datos, pet = _a_largo(df, pet)
    except NoAplica as e:
        return no_aplica(pet.test, e.motivo, e.alternativa, pregunta=pet.pregunta)
    if datos is not df:
        ctx = replace(ctx, n_filas=datos.height)
    faltan = [c for c in test.requeridos if getattr(pet, c) in (None, [])]
    if faltan:
        return no_aplica(pet.test, "Faltan parámetros: " + ", ".join(faltan) + ".")
    if pet.alternativa != "bilateral" and not test.alternativa_unilateral:
        pet.alternativa = "bilateral"
    t0 = time.perf_counter()
    try:
        if test.motor != "python":
            raise NoAplica(f"El motor «{test.motor}» todavía no está disponible.")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = test.funcion(datos, pet, ctx)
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
