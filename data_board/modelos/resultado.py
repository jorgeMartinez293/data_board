"""`ResultadoModelo`: lo que devuelve el motor de modelos.

Es una subclase de `ResultadoTest` para que la familia BH-FDR (contraste global del modelo), el verificador de
cifras, la tarjeta y el histórico lo traten igual que a un test. Los números van en crudo; las frases ya
formateadas, en `texto`, para que Qwen copie y no redondee.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..stats.resultado import ResultadoTest, _limpio


@dataclass
class ResultadoModelo(ResultadoTest):
    test: str = "modelo"
    modelo: str = ""
    nombre_modelo: str = ""
    modo: str = "auto"
    accion: str = "ajustar"
    base: str | None = None  # id del modelo del que parte (manual)
    spec: dict[str, Any] = field(default_factory=dict)  # spec resuelta (lo que de verdad se ajustó)
    formula: str = ""
    eleccion: dict[str, Any] = field(default_factory=dict)  # por qué se eligió este modelo (modo auto)
    coeficientes: list[dict[str, Any]] = field(default_factory=list)
    ajuste: dict[str, Any] = field(default_factory=dict)  # R², AIC, BIC, devianza, θ...
    seleccion: list[dict[str, Any]] = field(default_factory=list)  # pasos de la selección por AIC
    validacion: dict[str, Any] = field(default_factory=dict)
    prediccion: dict[str, Any] = field(default_factory=dict)

    def resumen(self) -> dict[str, Any]:
        d = super().resumen()
        d.get("validacion", {}).pop("por_fold", None)
        d.get("prediccion", {}).pop("puntos", None)
        return d


@dataclass
class ResultadoComparacion(ResultadoTest):
    """Varios candidatos ajustados con las mismas filas y los mismos folds."""

    test: str = "comparar_modelos"
    candidatos: list[ResultadoModelo] = field(default_factory=list)
    tabla: list[dict[str, Any]] = field(default_factory=list)
    mejor: str | None = None  # id del mejor por la métrica principal fuera de muestra
    metrica: str = ""
    aic_comparable: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = super().to_dict()
        d["candidatos"] = [c.to_dict() for c in self.candidatos]
        return _limpio(d)

    def resumen(self) -> dict[str, Any]:
        d = super().resumen()
        d["candidatos"] = [c.resumen() for c in self.candidatos]
        return d
