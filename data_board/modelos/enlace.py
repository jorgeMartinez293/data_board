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

from ..stats.errores import NoAplica
from ..stats.multiplicidad import Familia
from ..subset import rows_of
from .graficos import construir
from .moments import with_calendar
from .motor import Almacen, ejecutar_modelo
from .motor_series import es_serie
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
    filtros = pet.get("filtros")
    filas, pet, nota = rows_of(df, pet)
    base = (almacen.modelos.get(pet.get("base")) or {}).get("spec") if almacen is not None else None
    if not es_serie(pet, base):
        try:
            filas, pet = with_calendar(filas, pet, base)
        except NoAplica as e:
            return ResultadoModelo(estado="no_aplica", motivo=e.motivo, alternativa=e.alternativa,
                                   pregunta=str(pet.get("pregunta", "")))
    r = ejecutar_modelo(filas, pet, familia=familia, almacen=almacen)
    if filtros:
        for x in [r, *getattr(r, "candidatos", [])]:            # cada modelo recuerda de qué filas salió
            x.avisos.insert(0, nota)
            if isinstance(x, ResultadoModelo) and x.estado == "ok":
                x.spec["filtros"] = filtros
                x.extra["peticion"] = {**(x.extra.get("peticion") or pet), "filtros": filtros}
                if almacen is not None and x.id in almacen.modelos:
                    almacen.guardar(x)
    if r.estado == "ok" and isinstance(r, ResultadoModelo):
        d = r.to_dict()
        _CACHE[_clave(df, r.extra.get("peticion") or pet)] = d
        while len(_CACHE) > _CACHE_MAX:
            _CACHE.popitem(last=False)
    return r


def remember(df: pl.DataFrame, results: list[dict], requests: list[dict]) -> None:
    """Saved results for the model charts of a board that is being reopened, so that they are drawn and not fitted
    again: an automatic ARIMA of an hourly series takes minutes, and the window does not open until it ends."""
    wanted = {_clave(df, r) for r in requests}
    for d in results:
        pet = (d.get("extra") or {}).get("peticion")
        if d.get("estado") == "ok" and pet and (key := _clave(df, pet)) in wanted:
            _CACHE[key] = d
    while len(_CACHE) > _CACHE_MAX:
        _CACHE.popitem(last=False)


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
    if "prediccion_serie" in ids:   # series: la predicción con bandas y el checkresiduals (residuos, ACF, histograma y test)
        return [g for g in ("prediccion_serie", "checkresiduals") if g in ids][:GRAFICOS_TABLERO]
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


def limpiar(pet: dict, columnas: list[str], ids: list[str]) -> dict:
    """Quita lo vacío, las columnas que no existen y un `base` que no está en el almacén (nunca inventa nada).
    Sin `respuesta` ni `base` no hay modelo que ajustar: devuelve {}."""
    out = {k: v for k, v in (pet or {}).items() if v not in (None, "", [], {})}
    out.pop("pregunta", None)
    for k in ("respuesta", "exposicion", "fecha", "valor"):
        if k in out and out[k] not in columnas:
            out.pop(k)
    if "base" in out and out["base"] not in ids:
        out.pop("base")
    if "predictores" in out:
        preds = []
        for p in out["predictores"]:
            p = {"col": p} if isinstance(p, str) else p
            if isinstance(p, dict) and p.get("col") in columnas:
                preds.append({k: v for k, v in p.items() if v not in (None, "")})
        pred = out.get("prediccion") if isinstance(out.get("prediccion"), dict) else {}
        asked = [c for fila in [*(pred.get("filas") or []), pred.get("fijar") or {}] if isinstance(fila, dict) for c in fila]
        given = {p["col"] for p in preds}
        preds += [{"col": c} for c in dict.fromkeys(asked)       # el caso que se pide describe también los predictores
                  if preds and not out.get("base") and c in columnas and c not in given and c != out.get("respuesta")]
        out["predictores"] = preds
        if not preds:
            out.pop("predictores")
    if "interacciones" in out:
        out["interacciones"] = [i for i in out["interacciones"]
                                if isinstance(i, list) and len(i) == 2 and all(c in columnas for c in i)]
        if not out["interacciones"]:
            out.pop("interacciones")
    pred = out.get("prediccion")
    if isinstance(pred, dict) and pred.get("variar") and pred["variar"] not in columnas:
        pred.pop("variar")
    accion = out.setdefault("accion", "ajustar")
    if accion in ("predecir", "explicar") and not out.get("base"):
        if ids:
            out["base"] = ids[-1]            # «predice con el modelo» sin decir cuál: el último
        else:
            out["accion"] = accion = "ajustar"
    if not out.get("respuesta") and not out.get("base"):
        return {}
    return out


def graficos(r: Any) -> list[tuple[dict, str, dict]]:
    """(petición reproducible, id de gráfico, payload) de lo que va al tablero. En una comparación, los del mejor
    candidato; la vista completa (todos los gráficos de todos) va al histórico."""
    d = r.to_dict() if hasattr(r, "to_dict") else (r or {})
    if d.get("estado") != "ok":
        return []
    if d.get("test") == "comparar_modelos":
        cands = d.get("candidatos") or []
        d = next((c for c in cands if c.get("id") == d.get("mejor")), cands[0] if cands else {})
    pet = (d.get("extra") or {}).get("peticion")
    if not pet:
        return []
    out = []
    for g in graficos_tablero(d):
        p = construir(d, g)
        if p is not None:
            out.append((pet, g, p))
    return out


def columnas_usadas(pet: dict) -> list[str]:
    cols = [pet[k] for k in ("respuesta", "exposicion", "fecha") if pet.get(k)]
    for p in pet.get("predictores") or []:
        c = p.get("col") if isinstance(p, dict) else p
        if c and c not in cols:
            cols.append(c)
    return cols
