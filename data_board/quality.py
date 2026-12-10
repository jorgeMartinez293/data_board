"""Texto de la consulta "quality" (¿hay errores en el CSV?).

El modelo nunca ve las filas, así que no puede encontrar erratas ni valores raros por sí mismo. La revisión la
hace ``checks.inspect`` (código, sobre todas las filas o una muestra grande) y aquí solo se convierte en una
lista corta que el modelo lee y explica con sus palabras. Al usuario no le llega este texto tal cual.
"""

from __future__ import annotations

from .checks import inspect
from .profile import Dataset

MAX_ISSUES = 14
_ORDER = ["header", "codes", "encoding", "rename", "number", "date", "nulls", "drop", "pair", "total", "dedupe",
          "unify", "typo", "strip", "sentinel", "negative", "outlier", "missing"]


def quality_issues(ds: Dataset) -> list[str]:
    """Lista de problemas, de más a menos grave. Vacía si el CSV parece limpio."""
    found = inspect(ds)
    rank = {k: i for i, k in enumerate(_ORDER)}
    found.sort(key=lambda f: rank.get(f.kind, len(rank)))
    return [f.message for f in found]


def quality_text(ds: Dataset, limit: int = MAX_ISSUES) -> str:
    issues = quality_issues(ds)
    if not issues:
        return "calidad del CSV: no se han encontrado problemas (tipos, nulos, duplicados, erratas, atípicos)"
    more = f"\n… y {len(issues) - limit} más" if len(issues) > limit else ""
    return "calidad del CSV (revisión automática)\n" + "\n".join(f"- {i}" for i in issues[:limit]) + more
