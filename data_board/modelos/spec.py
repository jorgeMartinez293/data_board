"""Especificación de un modelo: el bloque [MODELO] que emite Qwen, ya validado.

Dos modos:
- `auto` (por defecto): Qwen solo dice qué se quiere predecir (y, si quiere, con qué columnas y qué
  predicción). El código elige el modelo (familia según el tipo de respuesta + selección por AIC; en series,
  auto.arima).
- `manual` (puntual): cuando el usuario pide cambiar el modelo después de ver sus gráficas. Qwen rellena los
  campos y define el modelo por sí mismo, normalmente partiendo de un modelo ya ajustado (`base`).

El validador corrige lo trivial (con aviso) y rechaza lo imposible con `SpecInvalida`, cuyo motivo vuelve a
Qwen en un único reintento.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
from typing import Any

import polars as pl

from .catalogo import (ACCIONES, MAX_COMPARAR, MAX_INTERACCIONES, MAX_PREDICTORES, MODELOS, SELECCIONES,
                       TRANSFORMACIONES, VALIDACIONES)


class SpecInvalida(Exception):
    def __init__(self, motivo: str):
        super().__init__(motivo)
        self.motivo = motivo


@dataclass
class Predictor:
    col: str
    tipo: str | None = None  # numerica | categorica (None: se deduce del tipo de la columna)
    transformacion: str = "ninguna"
    referencia: str | None = None  # nivel de referencia de una categórica


@dataclass
class Validacion:
    tipo: str = "kfold"
    k: int = 5
    prop_test: float = 0.2


@dataclass
class Prediccion:
    variar: str | None = None  # predictor que recorre el rango
    desde: float | None = None
    hasta: float | None = None
    pasos: int | None = None
    fijar: dict[str, Any] = field(default_factory=dict)  # valor del resto de predictores
    filas: list[dict[str, Any]] = field(default_factory=list)  # filas nuevas concretas
    horizonte: int | None = None  # series


@dataclass
class SpecModelo:
    accion: str = "ajustar"
    modo: str = "auto"
    modelo: str | None = None
    respuesta: str | None = None
    exito: str | None = None  # nivel que cuenta como 1 en una respuesta binaria
    predictores: list[Predictor] = field(default_factory=list)
    interacciones: list[list[str]] = field(default_factory=list)
    exposicion: str | None = None
    seleccion: str = "ninguna"
    validacion: Validacion = field(default_factory=Validacion)
    prediccion: Prediccion | None = None
    nivel: float = 0.95
    base: str | None = None  # id del modelo del que parte (manual, predecir, explicar)
    candidatos: list[dict[str, Any]] = field(default_factory=list)  # comparar
    # series (fase S1): se aceptan en el esquema para dar un mensaje claro
    fecha: str | None = None
    valor: str | None = None
    pregunta: str = ""
    avisos: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("avisos", None)
        return {k: v for k, v in d.items() if v not in (None, [], {}, "")}

    @property
    def columnas(self) -> list[str]:
        cols = [self.respuesta] if self.respuesta else []
        cols += [p.col for p in self.predictores]
        if self.exposicion:
            cols.append(self.exposicion)
        return list(dict.fromkeys(c for c in cols if c))


def desde_dict(d: dict[str, Any]) -> SpecModelo:
    """Construye la spec sin mirar los datos (solo forma)."""
    if not isinstance(d, dict):
        raise SpecInvalida("El bloque [MODELO] debe ser un objeto JSON.")
    d = copy.deepcopy(d)
    s = SpecModelo()
    for k in ("accion", "modo", "modelo", "respuesta", "exito", "exposicion", "seleccion", "base", "fecha",
              "valor", "pregunta"):
        v = d.get(k)
        if v is not None and v != "":
            setattr(s, k, str(v))
    if "nivel" in d and d["nivel"] is not None:
        try:
            s.nivel = float(d["nivel"][-1] if isinstance(d["nivel"], list) else d["nivel"])
        except (TypeError, ValueError, IndexError):
            s.avisos.append("Nivel de confianza no válido; uso 95 %.")
            s.nivel = 0.95
    preds = d.get("predictores") or []
    if not isinstance(preds, list):
        raise SpecInvalida("`predictores` debe ser una lista.")
    for p in preds:
        if isinstance(p, str):
            p = {"col": p}
        if not isinstance(p, dict) or not p.get("col"):
            raise SpecInvalida("Cada predictor necesita `col`.")
        s.predictores.append(Predictor(col=str(p["col"]), tipo=p.get("tipo"),
                                       transformacion=str(p.get("transformacion") or "ninguna"),
                                       referencia=None if p.get("referencia") is None else str(p["referencia"])))
    inter = d.get("interacciones") or []
    if not isinstance(inter, list) or any(not isinstance(par, (list, tuple)) or len(par) != 2 for par in inter):
        raise SpecInvalida("`interacciones` debe ser una lista de pares de predictores.")
    s.interacciones = [[str(a), str(b)] for a, b in inter]
    v = d.get("validacion")
    if isinstance(v, str):
        v = {"tipo": v}
    if isinstance(v, dict):
        s.validacion = Validacion(tipo=str(v.get("tipo") or "kfold"), k=int(v.get("k") or 5),
                                  prop_test=float(v.get("prop_test") or 0.2))
    pr = d.get("prediccion")
    if isinstance(pr, dict):
        s.prediccion = Prediccion(variar=pr.get("variar"), desde=pr.get("desde"), hasta=pr.get("hasta"),
                                  pasos=pr.get("pasos"), fijar=dict(pr.get("fijar") or {}),
                                  filas=list(pr.get("filas") or []), horizonte=pr.get("horizonte"))
    s.candidatos = list(d.get("candidatos") or [])
    return s


def mezclar(base: dict[str, Any], cambios: dict[str, Any]) -> dict[str, Any]:
    """Spec manual que parte de otra ya ajustada: los campos que trae `cambios` sustituyen a los de `base`."""
    out = copy.deepcopy(base)
    for k, v in cambios.items():
        if k in ("base",):
            continue
        out[k] = copy.deepcopy(v)
    out["modo"] = cambios.get("modo", "manual")
    return out


def validar_forma(s: SpecModelo) -> SpecModelo:
    """Comprobaciones que no necesitan los datos. Corrige lo trivial con aviso."""
    if s.accion not in ACCIONES:
        raise SpecInvalida(f"Acción «{s.accion}» desconocida; usa una de: {', '.join(ACCIONES)}.")
    if s.modo not in ("auto", "manual"):
        s.avisos.append(f"Modo «{s.modo}» desconocido; uso «auto».")
        s.modo = "auto"
    if s.accion in ("predecir", "explicar") and not s.base:
        raise SpecInvalida(f"`{s.accion}` necesita `base`: el id del modelo ya ajustado.")
    if s.accion == "comparar":
        if not 2 <= len(s.candidatos) <= MAX_COMPARAR:
            raise SpecInvalida(f"`comparar` necesita entre 2 y {MAX_COMPARAR} candidatos.")
        return s
    if s.modelo == "sugerir":
        s.modelo, s.modo = None, "auto"
    if s.modo == "manual" and not s.modelo and not s.base and s.accion == "ajustar":
        raise SpecInvalida("En modo manual hay que indicar `modelo` (o partir de un `base`).")
    if s.modelo and s.modelo not in MODELOS:
        raise SpecInvalida(f"Modelo «{s.modelo}» desconocido; usa uno de: {', '.join(MODELOS)}.")
    if not (0.5 <= s.nivel <= 0.999):
        s.avisos.append(f"Nivel {s.nivel} fuera de rango; uso 95 %.")
        s.nivel = 0.95
    if s.nivel > 0.99:
        s.nivel = 0.99
    if s.seleccion not in SELECCIONES:
        s.avisos.append(f"Selección «{s.seleccion}» desconocida; no selecciono variables.")
        s.seleccion = "ninguna"
    if s.validacion.tipo not in VALIDACIONES:
        s.avisos.append(f"Validación «{s.validacion.tipo}» desconocida; uso 5-fold.")
        s.validacion = Validacion()
    if not 3 <= s.validacion.k <= 10:
        s.validacion.k = min(10, max(3, s.validacion.k))
        s.avisos.append(f"k ajustado a {s.validacion.k} (entre 3 y 10).")
    if not 0.1 <= s.validacion.prop_test <= 0.5:
        s.validacion.prop_test = min(0.5, max(0.1, s.validacion.prop_test))
    for p in s.predictores:
        if p.transformacion not in TRANSFORMACIONES:
            s.avisos.append(f"Transformación «{p.transformacion}» no permitida para «{p.col}»; la quito.")
            p.transformacion = "ninguna"
        if p.tipo not in (None, "numerica", "categorica"):
            p.tipo = None
    vistos: set[str] = set()
    unicos = []
    for p in s.predictores:
        if p.col in vistos:
            continue
        vistos.add(p.col)
        unicos.append(p)
    s.predictores = unicos
    if len(s.interacciones) > MAX_INTERACCIONES:
        raise SpecInvalida(f"Como mucho {MAX_INTERACCIONES} interacciones.")
    for a, b in s.interacciones:
        if a == b or a not in vistos or b not in vistos:
            raise SpecInvalida(f"La interacción {a} × {b} debe unir dos predictores distintos del modelo.")
    if len(s.predictores) > MAX_PREDICTORES:
        raise SpecInvalida(f"Como mucho {MAX_PREDICTORES} predictores; hay {len(s.predictores)}.")
    return s


def validar_datos(s: SpecModelo, df: pl.DataFrame) -> SpecModelo:
    """Comprobaciones contra el CSV: columnas que existen, tipos compatibles."""
    from .diseno import es_categorica, es_numerica

    cols = set(df.columns)
    if s.fecha or (s.modelo and MODELOS[s.modelo].fase == "S"):
        raise SpecInvalida("Esta petición es de series temporales (lleva `fecha`): la resuelve motor_series.")
    if not s.respuesta:
        raise SpecInvalida("Falta `respuesta`: la columna que se quiere predecir.")
    if s.respuesta not in cols:
        raise SpecInvalida(f"No existe la columna «{s.respuesta}».")
    for p in s.predictores:
        if p.col not in cols:
            raise SpecInvalida(f"No existe la columna «{p.col}».")
        if p.col == s.respuesta:
            raise SpecInvalida(f"«{p.col}» es la respuesta; no puede ser también predictor.")
        if p.tipo is None:
            p.tipo = "numerica" if es_numerica(df, p.col) and not es_categorica(df, p.col) else "categorica"
        if p.tipo == "numerica" and not es_numerica(df, p.col):
            raise SpecInvalida(f"«{p.col}» no es numérica; úsala como categórica.")
        if p.tipo == "categorica" and p.transformacion != "ninguna":
            s.avisos.append(f"«{p.col}» es categórica; ignoro la transformación «{p.transformacion}».")
            p.transformacion = "ninguna"
    if s.exposicion:
        if s.exposicion not in cols or not es_numerica(df, s.exposicion):
            raise SpecInvalida(f"La exposición «{s.exposicion}» debe ser una columna numérica positiva.")
        if s.modelo not in (None, "poisson", "binomial_negativa"):
            s.avisos.append("La exposición solo se usa en Poisson y binomial negativa; la ignoro.")
            s.exposicion = None
    if s.prediccion and s.prediccion.variar and s.prediccion.variar not in [p.col for p in s.predictores]:
        if s.modo == "manual" or s.predictores:
            s.avisos.append(f"«{s.prediccion.variar}» no está entre los predictores; no puedo recorrer su rango.")
            s.prediccion.variar = None
    return s


def esquema(columnas: list[str], fases: tuple[str, ...] = ("M",)) -> dict[str, Any]:
    """Esquema JSON del bloque [MODELO], con las columnas reales del CSV como enum. Con la fase "S" añade los
    campos de series (Qwen los recibe en la fase S2)."""
    col = {"type": "string", "enum": list(columnas)}
    out: dict[str, Any] = {
        "type": "object",
        "properties": {
            "accion": {"type": "string", "enum": list(ACCIONES)},
            "modo": {"type": "string", "enum": ["auto", "manual"]},
            "modelo": {"type": "string", "enum": [m for m in MODELOS if MODELOS[m].disponible
                                                  and MODELOS[m].fase in fases] + ["sugerir"]},
            "respuesta": col,
            "exito": {"type": "string"},
            "predictores": {"type": "array", "maxItems": MAX_PREDICTORES, "items": {
                "type": "object", "required": ["col"], "properties": {
                    "col": col, "tipo": {"type": "string", "enum": ["numerica", "categorica"]},
                    "transformacion": {"type": "string", "enum": list(TRANSFORMACIONES)},
                    "referencia": {"type": "string"}}}},
            "interacciones": {"type": "array", "maxItems": MAX_INTERACCIONES,
                              "items": {"type": "array", "items": col, "minItems": 2, "maxItems": 2}},
            "exposicion": col,
            "seleccion": {"type": "string", "enum": list(SELECCIONES)},
            "validacion": {"type": "object", "properties": {
                "tipo": {"type": "string", "enum": ["holdout", "kfold", "ninguna"]},
                "k": {"type": "integer", "minimum": 3, "maximum": 10},
                "prop_test": {"type": "number", "minimum": 0.1, "maximum": 0.5}}},
            "prediccion": {"type": "object", "properties": {
                "variar": col, "desde": {"type": "number"}, "hasta": {"type": "number"},
                "fijar": {"type": "object"}, "filas": {"type": "array", "items": {"type": "object"}}}},
            "nivel": {"type": "number", "minimum": 0.8, "maximum": 0.99},
            "base": {"type": "string"},
            "candidatos": {"type": "array", "minItems": 2, "maxItems": MAX_COMPARAR, "items": {"type": "object"}},
        },
        "required": ["accion"],
    }
    if "S" in fases:
        p = out["properties"]
        p["fecha"] = col
        p["orden"] = {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 5}, "minItems": 3, "maxItems": 3}
        p["estacional"] = {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 2}, "minItems": 3, "maxItems": 3}
        p["constante"] = {"type": "boolean"}
        p["ets"] = {"type": "string", "pattern": "^[AMZ][ANMZ][ANMZ]$"}
        p["amortiguada"] = {"type": "boolean"}
        p["lambda"] = {"anyOf": [{"type": "number", "minimum": -1, "maximum": 2}, {"type": "string", "enum": ["auto"]}]}
        p["periodo"] = {"type": "integer", "minimum": 1, "maximum": 400}
        p["agregacion"] = {"type": "string", "enum": ["media", "suma"]}
        p["prediccion"]["properties"]["horizonte"] = {"type": "integer", "minimum": 1, "maximum": 500}
    return out
