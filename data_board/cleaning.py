"""Limpieza del CSV sobre una COPIA, con el modelo como red de seguridad.

Flujo (al abrir un fichero):

  1. ``propose_fixes``  checks.inspect encuentra los problemas; los que tienen arreglo seguro se convierten en
                        propuestas concretas (qué cambia, con ejemplos)
  2. el modelo revisa la lista ([LIMPIEZA] en agent.py) y aprueba los que tienen sentido para ESTE fichero
     (p. ej. rechaza unificar dos categorías parecidas que de verdad son distintas)
  3. ``apply_fixes``    se aplican solo los aprobados
  4. ``write_copy``     se guarda ``<nombre>.limpio.csv`` junto al original y se trabaja con la copia.
                        El fichero original NO se toca nunca.

Arreglos (los detecta checks.inspect), en el orden en que se aplican:
  header     título encima de la cabecera / filas rotas (resuelto al leer; la copia se escribe sin ellos)
  drop_rows  quitar filas vacías, de totales, de pie de página, cabeceras repetidas o imposibles de reparar
  rename     nombres de columna sin espacios sobrantes / mojibake / repetidos
  encoding   texto con mojibake ("CÃ¡diz" -> "Cádiz")
  strip      espacios al principio/final, dobles o no separables
  nulls      "N/A", "NULL", "-", "#DIV/0!"... -> vacío
  unify      la misma categoría escrita de varias formas / sinónimos / formato de código -> la forma habitual
  typo       valor raro casi igual a uno frecuente -> el frecuente
  bool       sí/no escrito de muchas formas -> verdadero/falso
  number     números como texto ("1.234,50 €", "12%", "45 cm", "1,2M", "(3,5)") -> número
  date       fechas como texto (formatos mezclados, meses en español, serie de Excel) -> fecha
  duration   duraciones en formatos distintos -> h:mm:ss
  pad        códigos que perdieron el cero inicial -> texto con ceros
  sentinel   códigos de "sin dato" (-999, 9999...) -> vacío
  thousands  "74.123" leído como decimal entre enteros -> 74123
  scale      unos pocos valores en otra escala (1,72 m entre cm) -> escala mayoritaria
  dedupe     filas repetidas -> se deja la primera
  drop       quitar columnas vacías o duplicadas
Regla general: si al convertir una columna algún valor no se entiende (« <1.0 », «Bajo», «NP», «25-34»), no se
convierte: se avisa, para no perder información. Lo que solo es aviso (atípicos, negativos raros, constantes,
pares código↔nombre, incoherencias entre columnas) no se toca: lo explica el modelo si preguntas.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

from .checks import BOOL_FALSE, BOOL_TRUE, clean_ws, fix_mojibake, inspect, parse_date, parse_duration, parse_number
from .cambios import ROW, Registro
from .profile import Dataset

MAX_FIXES = 20
COPY_SUFFIX = ".limpio.csv"
_ORDER = ["header", "drop_rows", "rename", "encoding", "strip", "nulls", "unify", "typo", "bool", "number", "date",
          "duration", "pad", "sentinel", "thousands", "scale", "dedupe", "drop"]


@dataclass
class Fix:
    id: str
    kind: str
    column: str | None
    description: str
    mapping: dict = field(default_factory=dict)  # valor -> valor (unify/typo/rename)
    params: dict = field(default_factory=dict)  # number: style, date: formats, sentinel/nulls: values, rows: [...]

    def line(self) -> str:
        return f"{self.id} [{self.kind}] {self.description}"


def propose_fixes(ds: Dataset) -> list[Fix]:
    """Arreglos concretos para este dataset. Vacía si no hay nada que limpiar."""
    found = [f for f in inspect(ds) if f.fix]
    rank = {k: i for i, k in enumerate(_ORDER)}
    found.sort(key=lambda f: rank.get(f.fix["kind"], len(rank)))
    out = []
    for i, f in enumerate(found[:MAX_FIXES], 1):
        params = {k: v for k, v in f.fix.items() if k not in ("kind", "mapping")}
        out.append(Fix(f"f{i}", f.fix["kind"], f.column, f.message, f.fix.get("mapping", {}), params))
    return out


def _map_unique(df: pl.DataFrame, c: str, fn, dtype) -> pl.DataFrame:
    """Aplica fn a cada valor DISTINTO (rápido aunque haya millones de filas repetidas)."""
    uniq = df[c].drop_nulls().unique().to_list()
    mapping = {v: fn(v) for v in uniq}
    return df.with_columns(pl.col(c).replace_strict(mapping, default=None, return_dtype=dtype).alias(c))


def apply_fixes(df: pl.DataFrame, fixes: list[Fix], log: "Registro | None" = None) -> pl.DataFrame:
    """Aplica los arreglos. Con ``log`` (cambios.Registro) anota qué cambió para la vista «Datos»."""
    rank = {k: i for i, k in enumerate(_ORDER)}
    if log is not None:
        df = log.start(df)
    # las filas se numeran sobre el fichero original: se quitan todas a la vez, antes que nada
    drop = {r - 1 for f in fixes if f.kind == "drop_rows" for r in f.params.get("rows", [])}
    if drop:
        if log is not None:
            for f in fixes:
                if f.kind == "drop_rows":
                    log.drop_rows(f, df)
        df = df.with_row_index("_i").filter(~pl.col("_i").is_in(list(drop))).drop("_i")
    renamed: dict[str, str] = {}
    for f in sorted(fixes, key=lambda x: rank.get(x.kind, len(rank))):
        c = renamed.get(f.column, f.column) if f.column is not None else None
        k = f.kind
        if c is not None and c not in df.columns:
            continue
        before = df
        df = _apply_one(df, f, c, renamed)
        if log is None:
            continue
        if k == "rename":
            log.rename({a: b for a, b in f.mapping.items() if a in before.columns})
        elif k == "dedupe":
            log.dedupe(f, before, df)
        elif k == "drop":
            log.drop_column(f, c, before)
        elif c is not None and k != "drop_rows":
            log.column(f, c, before, df)
    if log is not None:
        df = df.drop(ROW)
    return df


def _apply_one(df: pl.DataFrame, f: Fix, c: str | None, renamed: dict[str, str]) -> pl.DataFrame:
    k = f.kind
    if k == "rename":
        mapping = {a: b for a, b in f.mapping.items() if a in df.columns}
        df = df.rename(mapping)
        renamed.update(mapping)
    elif k == "encoding":
        df = df.with_columns(pl.col(c).map_elements(fix_mojibake, return_dtype=pl.Utf8))
    elif k == "strip":
        df = _map_unique(df, c, clean_ws, pl.Utf8)
    elif k == "nulls":
        low = [v.lower() for v in f.params["values"]]
        df = df.with_columns(pl.when(pl.col(c).str.strip_chars().str.to_lowercase().is_in(low)).then(None)
                             .otherwise(pl.col(c)).alias(c))
    elif k in ("unify", "typo"):
        df = _map_unique(df, c, lambda v: f.mapping.get(clean_ws(v), clean_ws(v)), pl.Utf8)
    elif k == "bool":
        df = _map_unique(df, c, lambda v: True if clean_ws(v).lower() in BOOL_TRUE
                         else (False if clean_ws(v).lower() in BOOL_FALSE else None), pl.Boolean)
    elif k == "number":
        style, factors = f.params["style"], f.params.get("factors") or {}
        df = _map_unique(df, c, lambda v: parse_number(v, style, factors), pl.Float64)
        vals = df[c].drop_nulls().head(10000).to_list()
        if vals and all(float(v).is_integer() and abs(v) < 2 ** 53 for v in vals):
            df = df.with_columns(pl.col(c).cast(pl.Int64, strict=False))
    elif k == "date":
        fmts, excel = f.params["formats"], f.params.get("excel", False)
        df = _map_unique(df, c, lambda v: parse_date(v, fmts, excel), pl.Date)
    elif k == "duration":
        df = _map_unique(df, c, lambda v: parse_duration(v) or clean_ws(v), pl.Utf8)
    elif k == "pad":
        df = df.with_columns(pl.col(c).cast(pl.Utf8).str.zfill(f.params["width"]))
    elif k == "sentinel":
        vals = pl.Series(f.params["values"]).cast(df[c].dtype)
        df = df.with_columns(pl.when(pl.col(c).is_in(vals.to_list())).then(None).otherwise(pl.col(c)).alias(c))
    elif k == "scale":
        fac, below, above = f.params["factor"], f.params.get("below"), f.params.get("above")
        cond = pl.col(c) < below if below is not None else pl.col(c) > above
        df = df.with_columns(pl.when(cond & (pl.col(c) > 0)).then(pl.col(c).cast(pl.Float64) * fac)
                             .otherwise(pl.col(c).cast(pl.Float64)).alias(c))
    elif k == "thousands":  # «74.123» leído como 74,123 entre enteros: era 74123
        col = pl.col(c).cast(pl.Float64)
        df = df.with_columns(pl.when(col != col.round(0)).then((col * 1000).round(0)).otherwise(col).alias(c))
    elif k == "dedupe":   # la columna de fila (si se está anotando) no cuenta para decidir si se repite
        df = df.unique(subset=[x for x in df.columns if x != ROW], keep="first", maintain_order=True)
    elif k == "drop":
        df = df.drop(c)
    return df


def copy_path(original: str | Path) -> Path:
    p = Path(original)
    stem = p.name[: -len(p.suffix)] if p.suffix else p.name
    return p.with_name(stem + COPY_SUFFIX)


def write_copy(original: str | Path, df: pl.DataFrame) -> Path:
    """Escribe la copia limpia junto al original (CSV estándar: coma, punto decimal, UTF-8). Nunca sobrescribe el
    original. Las columnas de texto se escriben entre comillas para que "08001" siga siendo texto al releer."""
    out = copy_path(original)
    if out.resolve() == Path(original).resolve():
        raise ValueError("la copia coincidiría con el original")
    df.write_csv(out, quote_style="non_numeric")
    return out


def is_copy(path: str | Path) -> bool:
    return str(path).endswith(COPY_SUFFIX)
