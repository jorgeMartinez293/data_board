"""Puente entre el motor estadístico y el tablero (fase 4).

El agente pide tests en el bloque `tests` del [PLAN]; aquí se ejecutan, se convierten en gráficos del tablero
(`ChartSpec(type="analisis")`) y en el texto que lee Qwen para redactar. Un gráfico de test se guarda solo con su
petición: al reabrir el CSV se recalcula (con caché, para no repetir el test por cada gráfico).
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import OrderedDict
from typing import Any

import polars as pl

from ..subset import rows_of
from .catalogo import TESTS
from .graficos import construir
from .motor import ejecutar
from .multiplicidad import Familia
from .resultado import ResultadoTest

GRAFICOS_POR_TEST = 2  # el principal y el siguiente del catálogo; el resto se puede pedir aparte
MAX_TESTS = 4
NORMALIDAD = ("shapiro", "anderson", "qq", "ajuste", "bondad_ajuste")

_CACHE: OrderedDict[tuple, dict] = OrderedDict()
_CACHE_MAX = 24


def _clave(df: pl.DataFrame, pet: dict) -> tuple:
    limpia = {k: v for k, v in pet.items() if k != "pregunta" and v is not None}
    return id(df), df.height, tuple(df.columns), json.dumps(limpia, sort_keys=True, default=str)


def limpiar(pet: dict, columnas: list[str]) -> dict:
    """Quita lo vacío y lo que no es del esquema; nunca inventa columnas."""
    out = {k: v for k, v in (pet or {}).items() if v not in (None, "", [])}
    for k in ("col", "col2", "grupo", "sujeto", "fecha"):
        if k in out and out[k] not in columnas:
            out.pop(k)
    if "cols" in out:
        out["cols"] = [c for c in out["cols"] if c in columnas] or None
        if out["cols"] is None:
            out.pop("cols")
    return out


def ejecutar_cacheado(df: pl.DataFrame, pet: dict, familia: Familia | None = None) -> ResultadoTest | dict:
    """Con `familia` (turno del agente) se ejecuta siempre y entra en la corrección BH; sin ella (reconstruir el
    tablero) se reutiliza el resultado si ya se calculó con esta tabla."""
    clave = _clave(df, pet)
    if familia is None and clave in _CACHE:
        _CACHE.move_to_end(clave)
        return _CACHE[clave]
    filas, pet, nota = rows_of(df, pet)
    r = ejecutar(filas, pet, familia=familia)
    if nota:
        r.avisos.insert(0, nota)
    if r.estado == "ok":
        _CACHE[clave] = r.to_dict()
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
    return r


def payload(spec: Any, df: pl.DataFrame) -> dict:
    """Payload de un `ChartSpec(type="analisis")`. Lanza ValueError si el test ya no se puede calcular."""
    a = spec.analisis
    r = ejecutar_cacheado(df, a.peticion)
    d = r.to_dict() if hasattr(r, "to_dict") else r
    if d.get("estado") != "ok":
        raise ValueError(d.get("motivo") or "El test no se puede calcular con estos datos.")
    p = construir(d, a.grafico)
    if p is None:
        raise ValueError(f"El test no trae datos para el gráfico «{a.grafico}».")
    return p


def graficos(r: ResultadoTest, maximo: int = GRAFICOS_POR_TEST) -> list[tuple[str, dict]]:
    """(id, payload) de los primeros gráficos del catálogo del test que se pueden dibujar."""
    test = TESTS.get(r.test)
    out = []
    for g in (test.graficos if test else ()):
        p = construir(r, g)
        if p is not None:
            out.append((g, p))
        if len(out) >= maximo:
            break
    return out


def digest(r: ResultadoTest | dict) -> str:
    """Lo que lee Qwen en el [ANALISIS]: las cifras ya formateadas, la conclusión y los avisos."""
    d = r.to_dict() if hasattr(r, "to_dict") else (r or {})
    t = d.get("texto") or {}
    columnas = d.get("columnas") or {}
    cols = ", ".join(str(v) for v in columnas.values() if v) if isinstance(columnas, dict) else ""
    head = f"## RESULTADO {t.get('test') or d.get('test')}" + (f" ({cols})" if cols else "")
    if d.get("estado") != "ok":
        alt = f" Alternativa: {d['alternativa']}." if d.get("alternativa") else ""
        return f"{head}\nNO APLICA: {d.get('motivo') or 'no se pudo calcular'}{alt}"
    lines = [v for k, v in t.items() if k != "test" and v]
    pa = d.get("p_ajustado") or {}
    if (pa.get("familia") or 1) > 1 and pa.get("valor") is not None:
        lines.append(f"p ajustada (BH, {pa['familia']} contrastes en esta conversación) = "
                     + f"{pa['valor']:.3g}".replace(".", ","))
    frase = (d.get("conclusion") or {}).get("frase")
    if frase:
        lines.append(f"conclusión: {frase}")
    lines += [f"aviso: {a}" for a in (d.get("avisos") or [])[:3]]
    return head + "\n" + "\n".join(lines)


def columnas_usadas(pet: dict) -> list[str]:
    cols = [pet[k] for k in ("fecha", "sujeto", "grupo", "col", "col2") if pet.get(k)]
    return cols + [c for c in (pet.get("cols") or []) if c not in cols]


# ------------------------------------------------------------------ red de seguridad (sin modelo)
def _plano(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in s if not unicodedata.combining(c))


_NORMAL = re.compile(r"\bnormal(es|idad)?\b|gaussian|campana de gauss")


def automaticos(texto: str, columnas_num: list[str], mencionadas: list[str], pedidos: list[dict]) -> list[dict]:
    """Si la pregunta es de normalidad y el modelo no pidió ningún test de normalidad para esas columnas, se añade
    Shapiro-Wilk: para las columnas numéricas mencionadas o, si no menciona ninguna, para las numéricas (hasta 2)."""
    if not _NORMAL.search(_plano(texto)):
        return []
    hechas = {p.get("col") for p in pedidos if p.get("test") in NORMALIDAD}
    cols = [c for c in mencionadas if c in columnas_num] or (columnas_num if len(columnas_num) <= MAX_TESTS else [])
    return [{"test": "shapiro", "col": c} for c in cols if c not in hechas][:MAX_TESTS]
