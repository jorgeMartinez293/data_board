"""Puente entre el motor de modelos y el tablero / histórico.

Un gráfico de modelo en el tablero (`ChartSpec(type="modelo")`) se guarda con su petición reproducible (el
bloque [MODELO] ya resuelto, sin `base`) y se recalcula al reabrir, con caché para no reajustar el modelo una
vez por gráfico. En el histórico se guarda el resultado entero y la vista se redibuja sin reajustar.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from typing import Any

import polars as pl

from ..stats.multiplicidad import Familia
from .graficos import construir
from .motor import Almacen, ejecutar_modelo
from .resultado import ResultadoModelo

GRAFICOS_TABLERO = 2  # por defecto el tablero recibe la predicción y el diagnóstico principal

_CACHE: OrderedDict[tuple, dict] = OrderedDict()
_CACHE_MAX = 12


def _clave(df: pl.DataFrame, pet: dict) -> tuple:
    limpia = {k: v for k, v in pet.items() if k not in ("pregunta", "base") and v is not None}
    return id(df), df.height, tuple(df.columns), json.dumps(limpia, sort_keys=True, default=str)


def ejecutar_cacheado(df: pl.DataFrame, pet: dict, familia: Familia | None = None,
                      almacen: Almacen | None = None) -> ResultadoModelo | dict:
    clave = _clave(df, pet)
    if familia is None and clave in _CACHE and not pet.get("base"):
        _CACHE.move_to_end(clave)
        return _CACHE[clave]
    r = ejecutar_modelo(df, pet, familia=familia, almacen=almacen)
    if r.estado == "ok" and isinstance(r, ResultadoModelo):
        d = r.to_dict()
        _CACHE[_clave(df, r.extra.get("peticion") or pet)] = d
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
    return r


def payload(spec: Any, df: pl.DataFrame) -> dict:
    """Payload de un `ChartSpec(type="modelo")`. Lanza ValueError si el modelo ya no se puede ajustar."""
    m = spec.modelo
    r = ejecutar_cacheado(df, m.peticion)
    d = r.to_dict() if hasattr(r, "to_dict") else r
    if d.get("estado") != "ok":
        raise ValueError(d.get("motivo") or "El modelo no se puede ajustar con estos datos.")
    p = construir(d, m.grafico)
    if p is None:
        raise ValueError(f"El modelo no trae datos para el gráfico «{m.grafico}».")
    return p


def graficos_tablero(r: ResultadoModelo | dict) -> list[str]:
    """Los que van al tablero por defecto: la predicción y el diagnóstico principal de su familia."""
    from .graficos import ids_graficos

    ids = ids_graficos(r)
    principal = {"lineal": "residuos_ajustados", "lineal_robusta": "residuos_ajustados", "logistica": "roc",
                 "poisson": "rootograma", "binomial_negativa": "rootograma", "gamma": "residuos_devianza"}
    d = r.to_dict() if hasattr(r, "to_dict") else r
    out = [g for g in ("prediccion", principal.get(d.get("modelo", ""))) if g in ids]
    return out[:GRAFICOS_TABLERO]


def digest(r: Any) -> str:
    """Lo que lee Qwen: las cifras ya formateadas, la conclusión y los avisos."""
    d = r.to_dict() if hasattr(r, "to_dict") else (r or {})
    t = d.get("texto") or {}
    if d.get("test") == "comparar_modelos":
        head = f"## COMPARACIÓN DE MODELOS {d.get('id', '')}"
        if d.get("estado") != "ok":
            return f"{head}\nNO APLICA: {d.get('motivo')}"
        partes = [v for v in t.values() if v]
        for c in d.get("candidatos") or []:
            partes.append(digest(c))
        return head + "\n" + "\n".join(partes)
    head = f"## MODELO {d.get('id', '')} {d.get('nombre_modelo', '')}".rstrip()
    if d.get("estado") != "ok":
        alt = f" Alternativa: {d['alternativa']}." if d.get("alternativa") else ""
        return f"{head}\nNO APLICA: {d.get('motivo') or 'no se pudo ajustar'}{alt}"
    lineas = [f"modo: {d.get('modo')}" + (f" (a partir de {d['base']})" if d.get("base") else "")]
    lineas += [v for v in t.values() if v]
    lineas += [f"aviso: {a}" for a in (d.get("avisos") or [])[:3]]
    return head + "\n" + "\n".join(lineas)


def columnas_usadas(pet: dict) -> list[str]:
    cols = [pet[k] for k in ("respuesta", "exposicion") if pet.get(k)]
    for p in pet.get("predictores") or []:
        c = p.get("col") if isinstance(p, dict) else p
        if c and c not in cols:
            cols.append(c)
    return cols
