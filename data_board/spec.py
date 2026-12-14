"""Esquema del JSON de gráfico ("ChartSpec").

Es el CONTRATO del proyecto: hoy lo escribes tú a mano, mañana lo rellenará
el LLM. Por eso:

* ``extra="forbid"`` en todos los modelos: una clave mal escrita
  ("tittle", "agregate") es un error explícito, no algo que se ignora en
  silencio. Con un LLM esto es oro: el error se le devuelve y se corrige.
* Todo tiene valores por defecto razonables: la spec mínima útil son 4 líneas
  (type, source, encoding.x, encoding.y).
* Las reglas que dependen del tipo de gráfico (p. ej. un pie necesita
  exactamente una columna de valores) se validan en ``_check_by_type``.
* ``ChartSpec.model_json_schema()`` genera el JSON Schema que más adelante
  podremos pasar a Qwen como "structured output" / gramática.

Lo que NO se valida aquí es que las columnas existan en el fichero: eso
necesita leer los datos y se hace en ``data.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ChartType = Literal["bar", "line", "area", "scatter", "pie", "histogram", "analisis", "modelo"]
AggFunc = Literal["sum", "mean", "median", "count", "min", "max"]
TimeBucket = Literal["day", "week", "month", "quarter", "year"]
Easing = Literal[
    "auto", "linear", "cubicOut", "cubicInOut", "quarticOut", "backOut", "elasticOut", "bounceOut"
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------- source
class Source(_Strict):
    """De dónde salen los datos."""

    path: str = Field(description="Ruta al fichero. Si es relativa, se resuelve respecto al JSON.")
    format: Literal["csv", "tsv", "parquet", "json"] | None = Field(
        None, description="Si se omite, se deduce de la extensión."
    )
    delimiter: str | None = Field(
        None, max_length=1, description="Separador CSV. Si se omite, se detecta (, ; tab |)."
    )
    decimal: Literal[".", ","] = Field(".", description="Separador decimal. ',' para CSV europeos.")
    encoding: str = Field("utf8", description="utf8, utf8-lossy, latin-1, cp1252...")


# ----------------------------------------------------------------- encoding
class Encoding(_Strict):
    """Qué columna va a qué canal visual.

    Misma semántica para todos los tipos (más fácil para un LLM):
    * bar/line/area: x = categoría/fecha, y = una o varias columnas numéricas.
    * scatter: x e y numéricas; ``size`` opcional para burbujas.
    * pie: x = nombre de la porción, y = valor (o nada si aggregate="count").
    * histogram: x = columna numérica; y no se usa.
    ``group`` parte los datos en varias series (una por valor de esa columna).
    """

    x: str | None = None
    y: list[str] = Field(default_factory=list)
    group: str | None = None
    size: str | None = None

    @field_validator("y", mode="before")
    @classmethod
    def _y_as_list(cls, v):
        # Permite "y": "ventas" además de "y": ["ventas"].
        if v is None:
            return []
        return [v] if isinstance(v, str) else v


# ---------------------------------------------------------------- transform
FilterOp = Literal["==", "!=", ">", ">=", "<", "<=", "in", "not_in", "contains"]


class Filter(_Strict):
    column: str
    op: FilterOp = "=="
    value: str | int | float | bool | list[str | int | float | bool]


class Transform(_Strict):
    """Operaciones deterministas sobre la tabla, en este orden:
    filters -> time_bucket -> aggregate -> sort -> limit -> max_points."""

    filters: list[Filter] = Field(default_factory=list)
    time_bucket: TimeBucket | None = Field(None, description="Agrupa una x de tipo fecha.")
    aggregate: AggFunc | None = Field(None, description="Agrupa por x (y group) y agrega y.")
    sort: Literal["x", "-x", "y", "-y"] | None = Field(None, description="'-' = descendente.")
    limit: int | None = Field(None, ge=1, description="Top-N categorías de x tras ordenar.")
    bins: int = Field(20, ge=2, le=200, description="Solo histogram.")
    max_points: int = Field(5000, ge=10, description="Muestreo para scatter/line enormes.")


# -------------------------------------------------------------------- style
class Style(_Strict):
    theme: Literal["dark", "light"] = "dark"
    palette: list[str] | None = Field(None, description="Colores hex. Si no, paleta validada por defecto.")
    orientation: Literal["vertical", "horizontal"] = "vertical"  # bar / histogram
    stacked: bool = False  # bar / area / line con group o varias y
    smooth: bool = False  # line / area
    donut: bool = False  # pie
    show_labels: bool = False  # etiqueta de valor en cada marca
    show_legend: bool | None = Field(None, description="None = automático (solo si hay >1 serie).")
    x_label: str | None = None
    y_label: str | None = None


# ---------------------------------------------------------------- animation
class Animation(_Strict):
    """La entrada animada se construye con dos ideas:
    * ``duration_ms``: cuánto tarda CADA elemento (barra, porción...) en aparecer.
    * ``stagger_ms``: retraso entre un elemento y el siguiente (efecto cascada).
    ``max_total_ms`` limita la cascada: con 500 barras, el stagger se reduce
    automáticamente para que todo termine en ese tiempo (nunca estorba)."""

    enabled: bool = True
    duration_ms: int = Field(650, ge=0, le=5000)
    stagger_ms: int = Field(55, ge=0, le=1000)
    max_total_ms: int = Field(1400, ge=0, le=10000)
    easing: Easing = Field("auto", description="'auto' elige una por tipo de gráfico.")
    pie_effect: Literal["sweep", "pop"] = Field(
        "sweep", description="sweep: barrido circular. pop: cada porción brota en cascada."
    )


# ------------------------------------------------------------------- spec
class Analisis(_Strict):
    """Gráfico de un test estadístico (stats/): la petición al motor y cuál de los gráficos de su catálogo."""

    peticion: dict[str, Any] = Field(description="Petición al motor estadístico: {'test': ..., 'col': ...}.")
    grafico: str = Field(description="Id del gráfico en el catálogo del test (histograma_normal, qq...).")


class ModeloGrafico(_Strict):
    """Gráfico de un modelo predictivo (modelos/): la petición reproducible al motor y cuál de sus gráficos."""

    peticion: dict[str, Any] = Field(description="Bloque [MODELO] ya resuelto (sin `base`): {'respuesta': ..., ...}.")
    grafico: str = Field(description="Id del gráfico de la vista de modelo (prediccion, coeficientes, roc...).")


class ChartSpec(_Strict):
    version: Literal[1] = 1
    type: ChartType
    title: str | None = None
    subtitle: str | None = None
    source: Source
    view: Literal["nulos", "distintos"] | None = Field(
        None, description="Propiedades del dataset en vez de sus datos: una fila por columna del CSV, con las columnas "
                          "'columna' y el nombre de la vista (nulos o valores distintos por columna).")
    analisis: Analisis | None = Field(None, description="Solo con type='analisis': el test y su gráfico.")
    modelo: ModeloGrafico | None = Field(None, description="Solo con type='modelo': el modelo y su gráfico.")
    encoding: Encoding = Field(default_factory=Encoding)
    transform: Transform = Field(default_factory=Transform)
    style: Style = Field(default_factory=Style)
    animation: Animation = Field(default_factory=Animation)

    @model_validator(mode="after")
    def _check_by_type(self) -> "ChartSpec":
        e, t, agg = self.encoding, self.type, self.transform.aggregate
        if (t == "analisis") != (self.analisis is not None):
            raise ValueError("type 'analisis' va siempre con el campo analisis (y solo él)")
        if (t == "modelo") != (self.modelo is not None):
            raise ValueError("type 'modelo' va siempre con el campo modelo (y solo él)")
        if t in ("analisis", "modelo"):
            return self
        if not e.x:
            raise ValueError(f"'{t}' necesita encoding.x")
        if self.view and (e.x != "columna" or e.y != [self.view]):
            raise ValueError(f"view '{self.view}' usa encoding.x='columna' y encoding.y=['{self.view}']")
        if t in ("bar", "line", "area", "pie") and not e.y and agg != "count":
            raise ValueError(f"'{t}' necesita encoding.y (o transform.aggregate='count')")
        if t == "pie":
            if len(e.y) > 1:
                raise ValueError("pie admite una sola columna en encoding.y")
            if e.group:
                raise ValueError("pie no admite encoding.group")
        if t == "scatter" and len(e.y) != 1:
            raise ValueError("scatter necesita exactamente una columna en encoding.y")
        if t == "histogram" and (e.y or agg):
            raise ValueError("histogram solo usa encoding.x (el recuento lo calcula él)")
        if e.size and t != "scatter":
            raise ValueError("encoding.size solo tiene sentido en scatter")
        if e.group and len(e.y) > 1:
            raise ValueError("usa encoding.group O varias columnas en y, no ambas")
        return self


def load_spec(path: str | Path) -> ChartSpec:
    """Lee y valida un JSON. Lanza pydantic.ValidationError si algo no cuadra."""
    text = Path(path).read_text(encoding="utf-8")
    return ChartSpec.model_validate_json(text)


def json_schema() -> str:
    return json.dumps(ChartSpec.model_json_schema(), indent=2, ensure_ascii=False)


def chart_key(spec: "ChartSpec") -> str:
    """Identidad de lo que MUESTRA un gráfico: tipo, columnas, agregación, cubo temporal y filtros. Orden, límite,
    estilo y título no cuentan: «importe medio por producto» y «mean de importe por producto» son el mismo gráfico."""
    if spec.analisis is not None:
        pet = {k: v for k, v in spec.analisis.peticion.items() if k != "pregunta" and v is not None}
        return json.dumps(["analisis", sorted(pet.items(), key=lambda kv: kv[0]), spec.analisis.grafico], default=str)
    if spec.modelo is not None:
        pet = {k: v for k, v in spec.modelo.peticion.items() if k != "pregunta" and v is not None}
        return json.dumps(["modelo", sorted(pet.items(), key=lambda kv: kv[0]), spec.modelo.grafico], default=str)
    e, t = spec.encoding, spec.transform
    flt = sorted(f.model_dump_json() for f in t.filters)
    return json.dumps([spec.type, spec.view, e.x, sorted(e.y), e.group, e.size, t.aggregate, t.time_bucket, flt])
