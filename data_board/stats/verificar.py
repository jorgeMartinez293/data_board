"""Verificador de cifras: toda cifra que Qwen escriba en su respuesta debe salir de lo calculado en el turno.

Valen las cifras de los resultados de los tests y de los textos que se le pasaron (tablas, «Cifras clave»,
consultas, perfil, la pregunta). Se acepta un redondeo de una cifra válida («12 346» o «12 300» por 12 345,67;
«45 %» por 0,452 o 45,2 %) y se entienden los dos formatos de miles/decimales («1.234,5», «1 234,5», «1,234.5»).

Con tests, si no pasa, la respuesta se sustituye por la frase de respaldo (`conclusion.frase`), que genera el
código. Sin tests, el agente pide a Qwen una corrección y, si sigue sin pasar, la respuesta se marca.
"""

from __future__ import annotations

import math
import re
from typing import Any

from .resultado import ResultadoTest

_NUM = re.compile(
    r"(?<![\w.,])[−-]?(?:\d{1,3}(?:[ \u00a0\u202f\u2009.,]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)(?![\d])"
    r"(?P<pct>\s?%|\s?por\s?ciento)?"
)
# niveles, ordinales y conteos pequeños que aparecen en cualquier explicación
_SIEMPRE = {float(i) for i in range(11)} | {90.0, 95.0, 99.0, 100.0, 0.05, 0.01, 0.1}


def interpretaciones(token: str) -> list[tuple[float, int]]:
    """Valores posibles (valor absoluto, decimales mostrados) de una cifra escrita. «1.234» puede ser mil
    doscientos treinta y cuatro (miles en español) o 1,234 (decimal en inglés): se devuelven las dos."""
    t = token.replace("−", "").replace("-", "")
    for sp in " \u00a0\u202f\u2009":
        t = t.replace(sp, "")
    out: list[tuple[float, int]] = []
    if "." in t and "," in t:                                  # el último es el decimal
        dec = "." if t.rfind(".") > t.rfind(",") else ","
        mil = "," if dec == "." else "."
        ent, _, frac = t.replace(mil, "").partition(dec)
        out.append((float(f"{ent}.{frac}"), len(frac)))
    elif "." in t or "," in t:
        sep = "." if "." in t else ","
        partes = t.split(sep)
        if len(partes) > 2:                                    # 1.234.567: solo miles
            out.append((float("".join(partes)), 0))
        else:
            ent, frac = partes
            out.append((float(f"{ent}.{frac}"), len(frac)))    # decimal
            if len(frac) == 3 and ent and ent != "0":          # o miles
                out.append((float(ent + frac), 0))
    else:
        out.append((float(t), 0))
    return out


def cifras(texto: str) -> list[str]:
    """Las cifras escritas en un texto (tal como aparecen, sin el %)."""
    return [m.group(0)[: m.start("pct") - m.start()] if m.group("pct") else m.group(0) for m in _NUM.finditer(texto)]


def _valores_texto(texto: str, out: set[float]) -> None:
    for c in cifras(texto):
        out.update(v for v, _ in interpretaciones(c))


def _todas(x: Any, out: set[float]) -> None:
    if isinstance(x, dict):
        for v in x.values():
            _todas(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            _todas(v, out)
    elif isinstance(x, str):
        _valores_texto(x, out)
    elif isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x):
        out.add(abs(float(x)))


def permitidas(r: ResultadoTest) -> set[float]:
    out: set[float] = set()
    d = r.resumen()
    for k in ("texto", "conclusion", "hipotesis", "avisos", "columnas", "parametros", "pregunta"):
        _todas(d.get(k, {}), out)
    return out


def _redondeo(a: float, dec: int, v: float) -> bool:
    """¿`a` (escrita con `dec` decimales) es `v` redondeada? También a menos cifras significativas (12 300)."""
    if abs(a - v) <= 0.5 * 10 ** -dec + 1e-9 * max(1.0, abs(v)):
        return True
    if dec == 0 and a >= 100:
        digitos = str(int(a))
        sig = len(digitos.rstrip("0"))
        if sig >= 2:
            paso = 10 ** (len(digitos) - sig)
            return abs(round(v / paso) * paso - a) < 1e-9
    return False


def _cuadra(token: str, pct: bool, ok: set[float]) -> bool:
    for a, dec in interpretaciones(token):
        if a in ok:
            return True
        for v in ok:
            if _redondeo(a, dec, v) or (pct and _redondeo(a, dec, v * 100)):
                return True
    return False


def verificar(texto: str, resultados: list[ResultadoTest], extra: list[str] | None = None) -> tuple[bool, list[str]]:
    """(ok, cifras que no salen de ningún resultado ni de los textos de `extra`: tablas ya calculadas, la
    pregunta, el perfil...)."""
    ok: set[float] = set(_SIEMPRE)
    for r in resultados:
        ok |= permitidas(r)
    for t in extra or []:
        _valores_texto(t, ok)
    extrañas = []
    for m in _NUM.finditer(texto):
        token = m.group(0)[: m.start("pct") - m.start()] if m.group("pct") else m.group(0)
        if not _cuadra(token, bool(m.group("pct")), ok):
            extrañas.append(token.strip())
    return not extrañas, extrañas
