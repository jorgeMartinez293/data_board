"""Avisos de progreso desde código profundo (lectura del prompt, motor de modelos, tests) hasta la ventana.

El motor no recibe callbacks: llama a ``informar("Validando con datos no vistos", 3, 12)`` y, si hay alguien
escuchando (la ventana durante un turno, con ``escuchar(fn)``), le llega. Sin oyente no hace nada.
Un solo turno a la vez (lo garantiza el candado del modelo), así que basta con un oyente global.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Iterator

Oyente = Callable[[str, "int | None", "int | None"], None]
_oyente: Oyente | None = None


def informar(texto: str, hecho: int | None = None, total: int | None = None) -> None:
    """Qué se está haciendo ahora mismo dentro del paso en curso (y, si se sabe, cuánto lleva de cuánto)."""
    fn = _oyente
    if fn is None:
        return
    try:
        fn(texto, hecho, total)
    except Exception:  # noqa: BLE001 - un aviso nunca puede romper el cálculo
        pass


def fijar(fn: Oyente | None) -> None:
    """Oyente permanente (la ventana: solo apunta los avisos mientras hay un turno en marcha)."""
    global _oyente
    _oyente = fn


@contextmanager
def escuchar(fn: Oyente) -> Iterator[None]:
    global _oyente
    prev, _oyente = _oyente, fn
    try:
        yield
    finally:
        _oyente = prev
