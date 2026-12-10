"""Reparación DETERMINISTA de plantillas de gráfico que no validan.

Antes, cualquier fallo de validación volvía al modelo ("estos gráficos fallaron...") y costaba otra llamada
entera al LLM (segundos en Strata). Muchos fallos son mecánicos y tienen UN arreglo obvio que no cambia lo que
se pidió: un histograma con ``y``, una tarta con ``group``, un ``bucket`` sobre una columna que no es fecha...

``repair`` solo se usa cuando la plantilla YA ha fallado: si el arreglo no la hace válida, el error original
vuelve al modelo como siempre. Nunca cambia el tipo de gráfico ni inventa columnas: solo quita lo que sobra,
pone el agregado "count" cuando no hay valor que sumar, o corrige un nombre de columna que solo difiere en
mayúsculas/espacios/acentos.
"""

from __future__ import annotations

import unicodedata
from typing import Any

from .profile import Dataset

COLUMN_KEYS = ("x", "y", "group", "size")


def norm(s: Any) -> str:
    """minúsculas, sin acentos, sin espacios/guiones/guiones bajos: 'Precio_Unitario ' == 'precio unitario'."""
    t = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    return "".join(ch for ch in t if ch.isalnum())


def _fix_column(name: Any, ds: Dataset) -> Any:
    if not isinstance(name, str) or name in ds.df.columns:
        return name
    matches = [c for c in ds.df.columns if norm(c) == norm(name)]
    return matches[0] if len(matches) == 1 else name


def repair(t: dict, ds: Dataset) -> tuple[dict, list[str]]:
    """Devuelve (plantilla arreglada, lista de arreglos hechos). Si no hay nada que arreglar, la lista va vacía."""
    if not isinstance(t, dict):
        return t, []
    t = dict(t)
    notes: list[str] = []
    kinds = {c.name: c.kind for c in ds.columns}

    # 1) nombres de columna que solo difieren en mayúsculas/acentos/espacios (pasa cuando el esquema no lleva enum)
    for k in COLUMN_KEYS:
        v = t.get(k)
        fixed = [_fix_column(x, ds) for x in v] if isinstance(v, list) else _fix_column(v, ds)
        if fixed != v:
            t[k] = fixed
            notes.append(f"{k}: «{v}» → «{fixed}»")
    if isinstance(t.get("filters"), list):
        new_filters = []
        for f in t["filters"]:
            if isinstance(f, dict) and "col" in f:
                c = _fix_column(f["col"], ds)
                if c != f["col"]:
                    notes.append(f"filtro: «{f['col']}» → «{c}»")
                    f = {**f, "col": c}
            new_filters.append(f)
        t["filters"] = new_filters

    typ = t.get("type")
    y = t.get("y")
    if isinstance(y, list):  # la plantilla usa una sola y
        y = y[0] if y else None
        t["y"] = y

    # 2) histogram: solo x numérica. "Distribución de importe" a veces llega como x=región, y=importe.
    if typ == "histogram":
        if y and kinds.get(t.get("x")) != "numeric" and kinds.get(y) == "numeric":
            notes.append(f"histogram: x «{t.get('x')}» → «{y}» (la distribución es de la columna numérica)")
            t["x"] = y
        for k in ("y", "agg"):
            if t.get(k) is not None:
                t.pop(k)
                notes.append(f"histogram: quitado {k}")

    # 3) size solo existe en scatter
    if t.get("size") and typ != "scatter":
        t.pop("size")
        notes.append("quitado size (solo vale en scatter)")

    # 4) tarta: sin group
    if typ == "pie" and t.get("group"):
        t.pop("group")
        notes.append("pie: quitado group")

    # 5) bar/line/area/pie sin y ni agg -> recuento (es la única lectura posible)
    if typ in ("bar", "line", "area", "pie") and not t.get("y") and t.get("agg") not in (None, "count"):
        notes.append(f"agg {t['agg']} sin y → count")
        t["agg"] = "count"
    if typ in ("bar", "line", "area", "pie") and not t.get("y") and not t.get("agg"):
        t["agg"] = "count"
        notes.append("sin y: agg count")

    # 6) bucket temporal sobre una x que no es fecha
    if t.get("bucket") and kinds.get(t.get("x")) != "date":
        t.pop("bucket")
        notes.append(f"quitado bucket («{t.get('x')}» no es fecha)")

    return t, notes
