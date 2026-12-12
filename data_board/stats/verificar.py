"""Verificador de cifras: toda cifra que Qwen escriba en su respuesta debe aparecer en el resultado.

Si no pasa, la respuesta se sustituye por la frase de respaldo (`conclusion.frase`), que genera el código.
"""

from __future__ import annotations

import re
from typing import Any

from .resultado import ResultadoTest

# números con coma o punto decimal y espacios finos de miles: 1 234,5 · −0,49 · 0.032 · 95 %
_NUM = re.compile(r"(?<![\w])[−-]?\d{1,3}(?:[   ]\d{3})+(?:[.,]\d+)?|(?<![\w])[−-]?\d+(?:[.,]\d+)?")


def _normaliza(s: str) -> str:
    s = s.replace("−", "-").replace(" ", "").replace(" ", "").replace(" ", "")
    return s.replace(",", ".")


def cifras(texto: str) -> list[str]:
    return [_normaliza(m.group(0)) for m in _NUM.finditer(texto)]


def _todas(x: Any, out: set[str]) -> None:
    if isinstance(x, dict):
        for v in x.values():
            _todas(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _todas(v, out)
    elif isinstance(x, str):
        out.update(cifras(x))
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        out.add(_normaliza(str(x)))


def permitidas(r: ResultadoTest) -> set[str]:
    out: set[str] = set()
    d = r.resumen()
    _todas(d.get("texto", {}), out)
    _todas(d.get("conclusion", {}), out)
    _todas(d.get("hipotesis", {}), out)
    _todas(d.get("avisos", []), out)
    _todas(d.get("columnas", {}), out)
    _todas(d.get("parametros", {}), out)
    _todas(d.get("pregunta", ""), out)
    out.update({"95", "0.05", "5", "1", "2", "0"})  # niveles y ordinales habituales
    return out


def verificar(texto: str, resultados: list[ResultadoTest], extra: list[str] | None = None) -> tuple[bool, list[str]]:
    """(ok, cifras que no aparecen en ningún resultado). `extra`: otros textos de la misma respuesta (tablas ya
    calculadas, la pregunta...) cuyas cifras también valen."""
    ok_set: set[str] = set()
    for r in resultados:
        ok_set |= permitidas(r)
    for t in extra or []:
        ok_set.update(cifras(t))
    extrañas = [c for c in cifras(texto) if c not in ok_set and c.lstrip("-") not in ok_set]
    return not extrañas, extrañas
