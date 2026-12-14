"""A date inside a regression model: what explains the target is its hour and its weekday, not the date itself.

The models of a study have predictors that are not in the file (the hour, the weekday, the month of a date column). Here
they are computed again from that column whenever the model is used outside the study, and a moment the user asks about
("12 February at 12:00") becomes the hour and the weekday the model knows. The model in the chat only copies the date.
"""

from __future__ import annotations

import copy
from typing import Any

import polars as pl

from ..stats.datos import es_fecha
from ..stats.errores import NoAplica


def names(predictors: Any) -> list[str]:
    return [p if isinstance(p, str) else p.get("col") for p in predictors or []]


def _origin(df: pl.DataFrame, used: list[str], known: dict[str, dict]) -> dict[str, dict]:
    """{"hora": {"fecha": "Fecha", "tipo": "hora"}} for the predictors that are not in the file."""
    from ..estudio.plantillas import calendario

    lost = [n for n in used if n not in df.columns and n not in known]
    dates = [c for c in df.columns if es_fecha(df, c)]
    if lost and len(dates) == 1:                          # fitted before the request kept where they come from
        known = {**known, **{n: d for n, d in calendario(df, dates[0]).items() if n in lost}}
    return known


def from_dates(df: pl.DataFrame, spec: dict) -> dict[str, list[str]]:
    """{"Fecha": ["hora", "dia_semana"]}: what a fitted model takes from each date."""
    used, out = names(spec.get("predictores")), {}
    for n, d in _origin(df, used, spec.get("derivadas") or {}).items():
        if n in used:
            out.setdefault(d["fecha"], []).append(n)
    return out


def moment_problems(df: pl.DataFrame, model: Any, specs: dict[str, dict]) -> list[str]:
    """A concrete case asked of a model that uses the time, without saying when. The model in the chat corrects it."""
    if not isinstance(model, dict) or model.get("base") not in specs or model.get("predictors"):
        return []
    at = (model.get("predict") or {}).get("at") if isinstance(model.get("predict"), dict) else None
    rows = [r for r in (at if isinstance(at, list) else [at]) if isinstance(r, dict)]
    spec = specs[model["base"]]
    return [f'model: {model["base"]} uses {" and ".join(parts)}, taken from {date}. If the request says when, add "{date}":"YYYY-MM-DD HH:MM" '
            f'to "at" (a year of the data if it gives none). If it does not, leave "base" out: {{"target":"{spec.get("respuesta")}","predict":...}}'
            for date, parts in from_dates(df, spec).items() if any(date not in r and not set(parts) <= set(r) for r in rows)]


def with_calendar(df: pl.DataFrame, pet: dict, base: dict | None = None) -> tuple[pl.DataFrame, dict]:
    """(rows with the calendar columns the model needs, request with every date replaced by them). `base` is the spec of
    the fitted model the request starts from. Raises NoAplica when the date cannot be used."""
    from ..estudio.plantillas import calendario, con_derivadas, determinadas

    dates = [c for c in df.columns if es_fecha(df, c)]
    if not dates:
        return df, pet
    base, pet = base or {}, copy.deepcopy(pet)
    options = [c for c in pet.get("candidatos") or [] if isinstance(c, dict)]
    predictors = pet.get("predictores") or base.get("predictores") or []
    used = [*names(predictors), *(n for c in options for n in names(c.get("predictores")))]
    known = dict(_origin(df, used, {**(base.get("derivadas") or {}), **(pet.get("derivadas") or {})}))

    ahead = pet.get("prediccion") or {}
    rows = [r for r in [*(ahead.get("filas") or []), ahead.get("fijar")] if isinstance(r, dict)]
    for date in dates:
        asked = [r for r in rows if date in r]
        if not asked and date not in names(predictors):
            continue
        parts = {n: d for n, d in known.items() if d["fecha"] == date and n in names(predictors)} or calendario(df, date)
        if not parts and not asked:
            continue                                      # the engine says what is wrong with it
        if not parts:
            raise NoAplica(f"La columna «{date}» no tiene horas, días de la semana ni meses que un modelo pueda usar.",
                           "una predicción de la serie a lo largo del tiempo")
        known |= parts
        for r in asked:
            r.update(_parts(df, date, r.pop(date), parts, con_derivadas))
        new = [n for n in parts if n not in names(predictors)]
        if new or date in names(predictors):
            predictors = [p for p in predictors if names([p])[0] != date]
            given = {c for r in rows for c in r}
            repeated = determinadas(con_derivadas(df, parts), [*names(predictors), *parts])     # weekday dummies
            predictors = [*(p for p in predictors if names([p])[0] not in repeated or names([p])[0] in given),
                          *({"col": n} for n in new)]
            pet["predictores"] = predictors
    if not known:
        return df, pet
    for r in ahead.get("filas") or []:                    # midnight of a Monday would be a figure nobody asked for
        if absent := [n for n in known if n in names(predictors) and n not in r]:
            raise NoAplica(f"Falta decir cuándo: el modelo usa {', '.join(absent)} de «{known[absent[0]]['fecha']}».")
    pet["derivadas"] = known
    for c in options:
        c["derivadas"] = known
    return con_derivadas(df, {n: d for n, d in known.items() if n not in df.columns}), pet


def _parts(df: pl.DataFrame, date: str, value: Any, parts: dict[str, dict], derive: Any) -> dict[str, str]:
    """{"hora": "12", "dia_semana": "4 jueves"} of the moment asked."""
    from ..template import _to_date

    try:
        moment = _to_date(value, pl.Datetime)
    except ValueError as exc:
        raise NoAplica(f"No se entiende la fecha «{value}» de la predicción; hace falta AAAA-MM-DD HH:MM.") from exc
    if "hora" in {d["tipo"] for d in parts.values()} and ":" not in str(value):
        raise NoAplica(f"Falta la hora: el modelo usa la hora del día y «{value}» solo dice el día.")
    one = pl.DataFrame({date: [moment]}).with_columns(pl.col(date).str.to_datetime())
    return derive(one, parts).select(list(parts)).row(0, named=True)
