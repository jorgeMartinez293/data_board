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


def valores(textos: list[str]) -> set[float]:
    """Todos los valores que se pueden leer en unos textos."""
    out: set[float] = set()
    for t in textos:
        _valores_texto(t, out)
    return out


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
    sueltas, escritas = [], set()        # escritas: valores comprobados que el propio texto menciona
    for m in _NUM.finditer(texto):
        pct = bool(m.group("pct"))
        token = m.group(0)[: m.start("pct") - m.start()] if pct else m.group(0)
        if _cuadra(token, pct, ok) or (_APROX.search(texto[max(0, m.start() - 14): m.start()]) and _a_ojo(token, ok)):
            escritas |= {v for v, _ in interpretaciones(token)}
        else:
            sueltas.append((token, pct))
    extrañas = [t.strip() for t, pct in sueltas if not _cuenta(t, pct, escritas)] + _multiplos(texto)
    extrañas += _sin_contraste(texto, resultados, extra or [])
    if not any(_OTRO_ALFABETO.search(t) for t in extra or []):
        extrañas += _OTRO_ALFABETO.findall(texto)
    return not extrañas, extrañas


# el modelo, de vez en cuando, acaba una frase en chino: se trata como una cifra que no sale de los resultados
_OTRO_ALFABETO = re.compile(r"[\u0400-\u04ff\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]+")
_MULTIPLOS = ((re.compile(r"\b(?:el doble|twice|double)\b", re.I), 1.75, 2.3), (re.compile(r"\b(?:el triple|triple|three times)\b", re.I), 2.6, 3.4))


def _multiplos(texto: str) -> list[str]:
    """«casi el doble» escrito junto a 8,9 y 3,4: un múltiplo dicho con palabras que no da ningún par de cifras de una
    misma frase. Sin dos cifras con que compararlo no se opina."""
    frases = [valores([f]) for f in re.split(r"(?<=[.;!?])\s+", texto)]
    sueltos = set().union(*frases) if frases else set()
    pares = [x / y for f in frases for x in f for y in f if x > y > 0]
    return [m.group(0) for rx, lo, hi in _MULTIPLOS if pares and (m := rx.search(texto))
            and not any(lo <= v <= hi for v in [*pares, *sueltos])]


_SIGNIFICA = re.compile(r"\b(?:estad[ií]sticamente|statistically|significativ\w*|significant\w*|contraste estad[ií]stico)\b", re.I)
_CONTRASTE = re.compile(r"\bp\s*[=<>≈]\s*[0-9]", re.I)
_AFIRMA = re.compile(r"\b(?:es|son|fue|resulta|is|are|was|were)\s+(?:estad[ií]sticamente\s+|statistically\s+)?signific\w*", re.I)
_NIEGA = re.compile(r"\b(?:no|not|ni|sin|tampoco|ning[uú]n\w*|neither|nor|none|without|if|si)\b|n't\b", re.I)


def _sin_contraste(texto: str, resultados: list[ResultadoTest], extra: list[str]) -> list[str]:
    """«La diferencia es significativa» sin que se haya calculado ningún contraste, o cuando ninguno rechaza H0."""
    if not resultados and not any(_CONTRASTE.search(t) for t in extra):
        return [m.group(0)] if (m := _SIGNIFICA.search(texto)) else []
    hechos = [r.conclusion.get("rechaza_h0") for r in resultados if r.estado == "ok"]
    if not hechos or any(h is not False for h in hechos):
        return []
    return [m.group(0) for f in re.split(r"(?<=[.;!?])\s+", texto) if (m := _AFIRMA.search(f)) and not _NIEGA.search(f[: m.start()])]


_APROX = re.compile(r"(?:[~≈±]|\b(?:unos|unas|casi|cerca de|alrededor de|menos de|más de|en torno a|about|around|nearly|almost|"
                    r"roughly|less than|more than|over|under))\s*[~≈±]?\s*$", re.I)


def _a_ojo(token: str, ok: set[float]) -> bool:
    """«unos 50», «SD ≈ 4000»: dicho como aproximación, vale una cifra redonda a menos del 5 % de una comprobada."""
    return any(len(str(int(a)).rstrip("0")) <= 2 and any(v and abs(a - v) <= 0.05 * v for v in ok)
               for a, dec in interpretaciones(token) if dec == 0 and a >= 10)


def _cuenta(token: str, pct: bool, escritas: set[float]) -> bool:
    """¿Es una cuenta directa entre dos cifras comprobadas del mismo texto? Diferencia («8,36 frente a 8,02: 0,34
    más»), cociente («1,3 veces»), porcentaje («430 de 601, el 71,5 %») o lo que falta hasta el 100 %."""
    for a, dec in interpretaciones(token):
        if pct and any(_redondeo(a, dec, 100 - v) for v in escritas):
            return True
        for x in escritas:
            for y in escritas:
                if x > y and (_redondeo(a, dec, x - y) or (y and dec and _redondeo(a, dec, x / y))
                              or (pct and x and _redondeo(a, dec, 100 * y / x))
                              or (pct and y and _redondeo(a, dec, 100 * (x - y) / y))):
                    return True
    return False
