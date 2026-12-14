"""Qué cambió la limpieza: lo que la vista «Datos» marca sobre la copia limpia.

Al limpiar (cleaning.apply_fixes con un ``Registro``) se anota:
  columnas    renombradas, editadas (con qué arreglos), convertidas de formato y quitadas
  celdas      solo las que cambiaron de VALOR (unificar, erratas, vacíos, centinelas, escala, miles, espacios,
              codificación, ceros): fila del fichero, columna y valor de antes. Las conversiones de formato
              («1.234,50 €» -> 1234,5) cambian toda la columna: se marcan en la cabecera, no celda a celda.
  filas       las quitadas (vacías, totales, pie, cabeceras repetidas, copias), con su motivo y su texto original

Se guarda en ``<espacio>/cambios/`` (un JSON y tres parquet). La vista solo cruza las filas de la página que enseña
(200), así que aguanta millones de filas: el registro es disperso y el parquet va ordenado por fila.
Las columnas calculadas con fórmula salen del propio dataset (``Dataset.formulas``), no de aquí.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

ROW = "__fila_original"   # índice (desde 0) de la fila en el fichero, viaja con la tabla mientras se limpia
VALUE_KINDS = {"encoding", "strip", "nulls", "unify", "typo", "pad", "sentinel", "scale", "thousands"}
FORMAT_KINDS = {"number": "número", "date": "fecha", "bool": "sí/no", "duration": "duración"}
_DIR = "cambios"


def _txt(s: pl.Series) -> pl.Series:
    return s.cast(pl.Utf8, strict=False)


def _sin_columna(description: str) -> str:
    """«"zona": la misma categoría…» -> «La misma categoría…» (la columna ya se ve en la cabecera)."""
    d = re.sub(r'^"[^"]*":\s*', "", description)
    return d[:1].upper() + d[1:]


def _motivo(description: str) -> str:
    d = description.lower()
    for key, text in (("vacía", "Fila vacía"), ("cabecera", "Cabecera repetida como dato"),
                      ("pie de página", "Pie de página"), ("totales", "Fila de totales"),
                      ("campos", "Fila rota: campos de más o de menos")):
        if key in d:
            return text
    return description.split(":")[0].strip().capitalize()


@dataclass
class Registro:
    """Lo que va anotando apply_fixes. Filas numeradas desde 0 sobre el fichero tal cual se leyó."""
    original: pl.DataFrame
    renamed: dict[str, str] = field(default_factory=dict)          # antes -> ahora
    edited: dict[str, list[str]] = field(default_factory=dict)     # columna (nombre final) -> arreglos
    converted: dict[str, str] = field(default_factory=dict)        # columna -> «número», «fecha»...
    dropped_cols: dict[str, str] = field(default_factory=dict)     # columna -> motivo
    dropped_values: pl.DataFrame | None = None                     # ROW + columnas quitadas (texto)
    cells: list[pl.DataFrame] = field(default_factory=list)        # ROW, columna, antes
    rows: dict[int, str] = field(default_factory=dict)             # fila quitada -> motivo

    # -- llamadas desde cleaning.apply_fixes
    def start(self, df: pl.DataFrame) -> pl.DataFrame:
        return df.with_row_index(ROW)

    def drop_rows(self, fix, df: pl.DataFrame) -> None:
        motivo = _motivo(fix.description)
        for r in fix.params.get("rows", []):
            self.rows.setdefault(int(r) - 1, motivo)

    def dedupe(self, fix, before: pl.DataFrame, after: pl.DataFrame) -> None:
        kept = set(after[ROW].to_list()) if after.height < before.height else None
        if kept is None:
            return
        of = {int(a) - 1: int(b) for a, b in fix.params.get("pairs", [])}
        for r in before[ROW].to_list():
            if r not in kept:
                self.rows.setdefault(r, f"Copia exacta de la fila {of[r]}" if r in of else "Fila repetida")

    def column(self, fix, c: str, before: pl.DataFrame, after: pl.DataFrame) -> None:
        k = fix.kind
        self.edited.setdefault(c, []).append(_sin_columna(fix.description))
        if k in FORMAT_KINDS:
            self.converted[c] = FORMAT_KINDS[k]
            return
        if k not in VALUE_KINDS:
            return
        old, new = _txt(before[c]), _txt(after[c])
        if before[c].dtype.is_numeric() and after[c].dtype.is_numeric():   # 172 y 172.0 son el mismo valor
            mask = before[c].cast(pl.Float64).ne_missing(after[c].cast(pl.Float64))
        else:
            mask = old.ne_missing(new)
        if not mask.any():
            return
        self.cells.append(pl.DataFrame({ROW: before[ROW].filter(mask), "columna": pl.Series([c] * int(mask.sum()),
                                        dtype=pl.Utf8), "antes": old.filter(mask)}))

    def rename(self, mapping: dict[str, str]) -> None:
        for a, b in mapping.items():
            first = next((k for k, v in self.renamed.items() if v == a), a)
            self.renamed[first] = b

    def drop_column(self, fix, c: str, df: pl.DataFrame) -> None:
        self.dropped_cols[c] = _sin_columna(fix.description)
        vals = df.select(ROW, _txt(df[c]).alias(c))
        self.dropped_values = vals if self.dropped_values is None else self.dropped_values.join(vals, on=ROW, how="full",
                                                                                                coalesce=True)

    # -- al terminar
    def save(self, folder: str | Path) -> Path:
        out = Path(folder) / _DIR
        out.mkdir(parents=True, exist_ok=True)
        cells = (pl.concat(self.cells).unique(subset=[ROW, "columna"], keep="first", maintain_order=True).sort(ROW)
                 if self.cells else pl.DataFrame(schema={ROW: pl.UInt32, "columna": pl.Utf8, "antes": pl.Utf8}))
        cells.write_parquet(out / "celdas.parquet")   # «columna» ya es el nombre final: rename va antes
        orig = self.original
        gone = sorted(self.rows)
        rows = (orig.with_row_index(ROW).filter(pl.col(ROW).is_in(gone))
                .select(ROW, *[_txt(orig[c]).gather(gone).alias(c) for c in orig.columns]) if gone else None)
        if rows is not None:
            rows.with_columns(pl.Series("__motivo", [self.rows[r] for r in gone])).write_parquet(out / "filas.parquet")
        else:
            (out / "filas.parquet").unlink(missing_ok=True)
        if self.dropped_values is not None:
            self.dropped_values.sort(ROW).write_parquet(out / "columnas.parquet")
        else:
            (out / "columnas.parquet").unlink(missing_ok=True)
        info = {"n_original": orig.height, "renamed": self.renamed, "edited": self.edited,
                "converted": self.converted, "dropped_cols": self.dropped_cols, "quitadas": gone,
                "con_celdas": sorted(set(cells["columna"].to_list()))}
        (out / "cambios.json").write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
        return out


class Cambios:
    """El registro guardado, leído para la vista «Datos». Nada se carga entero salvo la lista de filas quitadas."""

    def __init__(self, folder: str | Path):
        self.dir = Path(folder) / _DIR
        info = json.loads((self.dir / "cambios.json").read_text(encoding="utf-8"))
        self.n_original: int = info["n_original"]
        self.renamed: dict[str, str] = info["renamed"]
        self.edited: dict[str, list[str]] = info["edited"]
        self.converted: dict[str, str] = info["converted"]
        self.dropped_cols: dict[str, str] = info["dropped_cols"]
        self.con_celdas = set(info.get("con_celdas", []))
        self.gone = np.asarray(info["quitadas"], dtype=np.int64)
        self._adj = self.gone - np.arange(len(self.gone))   # quitadas antes de cada fila limpia: searchsorted

    @staticmethod
    def load(folder: str | Path) -> "Cambios | None":
        try:
            return Cambios(folder)
        except (OSError, ValueError, KeyError):
            return None

    # -- filas
    def to_original(self, clean_idx) -> np.ndarray:
        """Fila del fichero (desde 0) de cada fila de la copia limpia (desde 0)."""
        i = np.asarray(clean_idx, dtype=np.int64)
        return i + np.searchsorted(self._adj, i, side="right")

    def to_clean(self, orig_idx) -> np.ndarray:
        """Fila de la copia de cada fila del fichero que se conservó."""
        o = np.asarray(orig_idx, dtype=np.int64)
        return o - np.searchsorted(self.gone, o, side="left")

    def gone_rows(self, orig_idx) -> pl.DataFrame:
        """Las filas quitadas de esta lista, con su texto original y el motivo."""
        want = [int(o) for o in orig_idx]
        if not want or not (self.dir / "filas.parquet").exists():
            return pl.DataFrame()
        return pl.scan_parquet(self.dir / "filas.parquet").filter(pl.col(ROW).is_in(want)).collect()

    # -- columnas
    def columns(self, current: list[str], formulas: list[dict] | None = None) -> dict[str, dict]:
        """Marca de cada columna: tipo editada/nueva y por qué. Las que no cambiaron no salen."""
        back = {v: k for k, v in self.renamed.items()}
        out: dict[str, dict] = {}
        for c in current:
            why = list(self.edited.get(c, []))
            if c in back:
                why.insert(0, f"Antes se llamaba «{back[c]}»")
            if why:
                out[c] = {"tipo": "editada", "detalle": why, "celdas": c in self.con_celdas,
                          "formato": self.converted.get(c)}
        out.update(Cambios.formula_columns(current, formulas, out))
        return out

    @staticmethod
    def formula_columns(current: list[str], formulas: list[dict] | None, prev: dict | None = None) -> dict[str, dict]:
        """Columnas calculadas con fórmula: nueva (verde) o recalculada encima de una que ya había (azul)."""
        out: dict[str, dict] = {}
        for op in formulas or []:
            c = op.get("column")
            if c not in current:
                continue
            was = (prev or {}).get(c) or out.get(c)
            line = ("Recalculada" if op.get("replace") else "Calculada") + f" con la fórmula {op.get('formula')}"
            if op.get("replace"):
                out[c] = {"tipo": (was or {}).get("tipo", "editada"), "celdas": False,
                          "detalle": [*(was or {}).get("detalle", []), line]}
            else:
                out[c] = {"tipo": "nueva", "celdas": False, "detalle": [line]}
        return out

    def dropped(self) -> list[dict]:
        return [{"name": c, "detalle": [d]} for c, d in self.dropped_cols.items()]

    def dropped_values(self, orig_idx) -> pl.DataFrame:
        if not self.dropped_cols or not (self.dir / "columnas.parquet").exists():
            return pl.DataFrame()
        want = [int(o) for o in orig_idx]
        return pl.scan_parquet(self.dir / "columnas.parquet").filter(pl.col(ROW).is_in(want)).collect()

    # -- celdas
    def cells(self, orig_idx) -> pl.DataFrame:
        want = [int(o) for o in orig_idx]
        if not want or not self.con_celdas:
            return pl.DataFrame(schema={ROW: pl.UInt32, "columna": pl.Utf8, "antes": pl.Utf8})
        return pl.scan_parquet(self.dir / "celdas.parquet").filter(pl.col(ROW).is_in(want)).collect()

    def original_name(self, c: str) -> str:
        return next((k for k, v in self.renamed.items() if v == c), c)


def page_marks(ch: Cambios | None, orig_rows: list[int | None], columns: list[str]) -> list[list[Any]]:
    """[[fila de la página, índice de columna, valor de antes], ...] para las celdas cambiadas de una página."""
    if ch is None:
        return []
    pos = {int(o): i for i, o in enumerate(orig_rows) if o is not None}
    col = {c: j for j, c in enumerate(columns)}
    out = []
    for r, c, a in ch.cells(list(pos)).iter_rows():
        if c in col and r in pos:
            out.append([pos[r], col[c], a])
    return out
