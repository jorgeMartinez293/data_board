"""Progress notices from deep code (prompt reading, model engine, tests) up to the window.

The engine takes no callbacks: it calls ``informar("Validando con datos no vistos", 3, 12)`` and whoever is
listening (the window, during a turn) receives it. Without a listener it does nothing. The texts are shown to the
user, so they are in the language of the interface. Only one turn runs at a time (the model lock guarantees it),
so one global listener is enough.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Iterator

Oyente = Callable[[str, "int | None", "int | None"], None]
_oyente: Oyente | None = None


def informar(texto: str, hecho: int | None = None, total: int | None = None) -> None:
    """What the current step is doing right now (and, when known, how much of the total is done)."""
    fn = _oyente
    if fn is None:
        return
    try:
        fn(texto, hecho, total)
    except Exception:  # noqa: BLE001 - a notice must never break the calculation
        pass


def fijar(fn: Oyente | None) -> None:
    """Permanent listener (the window, which only records notices while a turn is running)."""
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
