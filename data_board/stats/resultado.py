"""`ResultadoTest`: el objeto único que devuelve todo test del motor.

Lo leen cuatro consumidores: la tarjeta de cifras, el builder de gráficos, el prompt de redacción de Qwen y
el verificador de cifras. Los números van en crudo; el texto ya formateado va en `texto`, para que Qwen
copie y no redondee.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

# Estados del semáforo de supuestos
VERDE, AMARILLO, ROJO, NO_REQUERIDO = "verde", "amarillo", "rojo", "no_requerido"


@dataclass
class Supuesto:
    nombre: str
    estado: str  # verde | amarillo | rojo | no_requerido
    detalle: str = ""


@dataclass
class Efecto:
    nombre: str
    valor: float
    ic: list[float] | None = None
    magnitud: str | None = None  # despreciable | pequeño | mediano | grande
    metodo_ic: str | None = None  # «analítico», «bootstrap BCa, B = 9999»...


@dataclass
class Intervalo:
    que: str
    valor: float
    ic: list[float]
    nivel: float = 0.95
    unidad: str = ""
    metodo: str = "analítico"


@dataclass
class ResultadoTest:
    test: str
    estado: str = "ok"  # ok | no_aplica | error
    id: str = ""
    motor: str = "python"
    pregunta: str = ""
    columnas: dict[str, Any] = field(default_factory=dict)
    parametros: dict[str, Any] = field(default_factory=dict)
    datos: dict[str, Any] = field(default_factory=dict)
    hipotesis: dict[str, str] = field(default_factory=dict)  # {"h0": ..., "h1": ...}
    estadistico: dict[str, Any] | None = None  # {"nombre", "valor", "gl"?}
    p: float | None = None
    p_ajustado: dict[str, Any] | None = None  # {"metodo", "valor", "familia"}
    alfa: float = 0.05
    efecto: Efecto | None = None
    ic: Intervalo | None = None
    intervalos: list[Intervalo] = field(default_factory=list)  # IC adicionales (p. ej. clásico y bootstrap)
    grupos: list[dict[str, Any]] = field(default_factory=list)
    supuestos: list[Supuesto] = field(default_factory=list)
    conclusion: dict[str, Any] = field(default_factory=dict)  # {"rechaza_h0", "plantilla", "frase"}
    avisos: list[str] = field(default_factory=list)
    texto: dict[str, str] = field(default_factory=dict)
    tablas: dict[str, Any] = field(default_factory=dict)  # datos que necesitan los gráficos
    extra: dict[str, Any] = field(default_factory=dict)  # cifras propias del test
    graficos: list[str] = field(default_factory=list)
    motivo: str = ""  # si estado != ok
    alternativa: str | None = None  # test que se propone en su lugar
    creado: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return _limpio(asdict(self))

    @classmethod
    def desde_dict(cls, d: dict[str, Any]) -> "ResultadoTest":
        """Inversa de `to_dict` (se ignoran las claves que ya no existan)."""
        d = dict(d)
        efecto, ic = d.pop("efecto", None), d.pop("ic", None)
        intervalos, supuestos = d.pop("intervalos", None) or [], d.pop("supuestos", None) or []
        r = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        r.efecto = _campos(Efecto, efecto) if efecto else None
        r.ic = _campos(Intervalo, ic) if ic else None
        r.intervalos = [_campos(Intervalo, i) for i in intervalos]
        r.supuestos = [_campos(Supuesto, s) for s in supuestos]
        return r

    def resumen(self) -> dict[str, Any]:
        """Lo que recibe Qwen para redactar: sin tablas de gráficos, con el texto ya formateado."""
        d = self.to_dict()
        d.pop("tablas", None)
        d.pop("creado", None)
        return d

    @property
    def rechaza_h0(self) -> bool | None:
        pv = self.p_usado
        return None if pv is None else pv < self.alfa

    @property
    def p_usado(self) -> float | None:
        if self.p_ajustado and self.p_ajustado.get("familia", 1) > 1:
            return self.p_ajustado["valor"]
        return self.p


def _campos(clase: Any, d: dict[str, Any]) -> Any:
    return clase(**{k: v for k, v in d.items() if k in clase.__dataclass_fields__})


def _limpio(x: Any) -> Any:
    """Convierte tipos de numpy a tipos JSON y NaN a None."""
    import math

    import numpy as np

    if isinstance(x, dict):
        return {k: _limpio(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_limpio(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_limpio(v) for v in x.tolist()]
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return None if math.isnan(v) or math.isinf(v) else v
    return x


def no_aplica(test: str, motivo: str, alternativa: str | None = None, **kw: Any) -> ResultadoTest:
    return ResultadoTest(test=test, estado="no_aplica", motivo=motivo, alternativa=alternativa, **kw)
