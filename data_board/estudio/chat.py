"""A complete study asked for in the chat: goal -> plan made by code -> every step computed -> conclusions by the model.

The plan card where the user edits the steps before running them is still to come (docs/ESTUDIOS.md, phase E3). Until
then the whole plan runs at once. Only two calls to the model: one to understand the goal, one to write the report.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..modelos import enlace as models
from ..spec import ChartSpec
from ..stats import enlace as tests
from . import hallazgos
from .ejecutor import Contexto, ejecutar_estudio
from .modelo import Estudio
from .plantillas import ObjetivoInvalido, construir
from .qwen import RedactorQwen

MAX_CHARTS = 4
_MAIN = ("contraste", "relacion", "modelo", "cribado", "serie", "matriz", "grupos", "distribuciones", "respuesta")


@dataclass
class ChatStudy:
    study: Estudio
    writer: RedactorQwen
    results: list = field(default_factory=list)
    charts: list[tuple[ChartSpec, dict]] = field(default_factory=list)
    model: dict | None = None
    findings: list[str] = field(default_factory=list)

    def report(self) -> tuple[str, dict]:
        """(the conclusions, how they were checked). If the model's text fails the checks, the code's own report."""
        text, origin, check = self.writer.informe(self.study)
        return (self.study.informe if origin == "qwen" else text), check


def run(llm, dataset, text: str, language, almacen=None, progress=None) -> ChatStudy:
    """Raises ObjetivoInvalido (with the columns to choose from) when the goal names nothing that can be studied."""
    writer = RedactorQwen(llm, dataset, progress=progress)
    writer.idioma = language
    study = construir(writer.objetivo(text), dataset.df)
    study.aprobar()
    writer.progress("estudio_pasos")
    ctx = Contexto(dataset=dataset, **({"almacen": almacen} if almacen is not None else {}))
    ejecutar_estudio(study, ctx)
    writer.vivos = ctx.vivos
    out = ChatStudy(study, writer, results=[r for r in ctx.vivos.values() if r.estado == "ok"], findings=writer._hallazgos(study))
    steps = [p for kind in _MAIN for p in study.pasos if p.tipo == kind and p.estado == "hecho"]
    for step in steps:
        live = [ctx.vivos[c] for c in step.claves if c in ctx.vivos]
        if step.tipo == "modelo" and live and live[0].estado == "ok":
            out.model = live[0].to_dict()
            found = [("modelo", pet, g, p) for pet, g, p in models.graficos(live[0])[:1]]
        else:
            pairs = list(zip(step.params.get("peticiones") or [], live))
            if step.tipo == "cribado":                                   # the two factors that matter most
                names = step.extra.get("factores") or []
                best = [f for f, _ in hallazgos.ranking_cribado(live, names)[:2]]
                pairs = [x for f, x in zip(names, pairs) if f in best]
            found = [("analisis", pet, g, p) for pet, r in pairs[:2] if r.estado == "ok" for g, p in tests.graficos(r, 1)]
        for kind, pet, g, payload in found:
            if len(out.charts) < MAX_CHARTS and _columns(kind, pet) <= set(dataset.df.columns):     # not the calendar ones
                out.charts.append((ChartSpec(type=kind, title=payload.get("titulo"), source=dataset.source,
                                             **{kind: {"peticion": pet, "grafico": g}}), payload))
    return out


def _columns(kind: str, pet: dict[str, Any]) -> set[str]:
    return set((models if kind == "modelo" else tests).columnas_usadas(pet))


__all__ = ["ChatStudy", "ObjetivoInvalido", "run"]
