"""Carga de un dataset "para hablar con él" y su perfil de solo lectura.

Qwen NUNCA ve el fichero entero: ve un perfil compacto (columnas, tipos,
rangos, categorías, 3 filas de muestra). Eso cuesta pocos tokens, no filtra
datos de más y es suficiente para elegir columnas y tipo de gráfico.

``load_dataset`` autodetecta lo que en la fase 1 había que poner a mano:
delimitador, separador decimal (coma europea) y codificación.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import polars as pl

from .data import DataError, load_frame
from .protocol.numbers import num
from .spec import Source

_EU_NUMBER = re.compile(r"^-?(\d{1,3}(\.\d{3})+|\d+),\d+$")


@dataclass
class ColumnInfo:
    name: str
    kind: str  # "numeric" | "date" | "text" | "bool"
    n_unique: int
    nulls: int
    summary: str  # descripción de una línea para el prompt
    figures: bool = False  # texto casi todo de cifras («7,9», «NP», «48 min»): number() las lee


@dataclass
class Dataset:
    name: str
    source: Source
    df: pl.DataFrame
    columns: list[ColumnInfo] = field(default_factory=list)
    preamble_rows: int = 0  # líneas de título/notas encima de la cabecera que se saltaron al leer
    preamble_text: str = ""
    load_notes: dict[str, str] = field(default_factory=dict)  # columna -> qué hizo la carga (p. ej. códigos con ceros)
    load_issues: list[str] = field(default_factory=list)  # problemas de estructura resueltos al leer (filas rotas, pies...)
    broken_rows: list[int] = field(default_factory=list)  # filas (desde 1) que no se pudieron reparar: van vacías
    formulas: list[dict] = field(default_factory=list)  # columnas calculadas, en orden (FormulaOp.to_dict)

    @property
    def file_columns(self) -> list[ColumnInfo]:
        """Las del fichero, sin las calculadas (que el modelo ve aparte, para no cambiar el mensaje de sistema)."""
        new = {f["column"] for f in self.formulas}
        return [c for c in self.columns if c.name not in new]

    def with_formulas(self, ops: list[dict]) -> "Dataset":
        """Otro dataset con estas columnas calculadas añadidas. Este no cambia."""
        from .formulas import replay

        df = replay(self.df, ops)
        sample = df.sample(STAT_SAMPLE, seed=0) if df.height > BIG_ROWS else None
        columns = [*self.columns, *(_column_info(df, f["column"], sample) for f in ops)]
        return replace(self, df=df, columns=columns, formulas=[*self.formulas, *ops])


    @property
    def n_rows(self) -> int:
        return self.df.height

    def by_kind(self, kind: str) -> list[str]:
        return [c.name for c in self.columns if c.kind == kind]


# ------------------------------------------------------------------- carga
def _looks_european(df: pl.DataFrame) -> bool:
    """¿Hay columnas de texto cuyos valores parecen '12,5' o '1.234,5'?"""
    for name, dtype in df.schema.items():
        if dtype != pl.Utf8:
            continue
        vals = df[name].drop_nulls().head(200).to_list()
        if len(vals) >= 3 and sum(bool(_EU_NUMBER.match(v.strip())) for v in vals) / len(vals) >= 0.9:
            return True
    return False


def _keep_leading_zeros(df: pl.DataFrame, p: Path, sep: str, skip: int, encoding: str) -> tuple[pl.DataFrame, dict]:
    """Columnas leídas como número que en el fichero tienen ceros a la izquierda ("08001", "00123"): son códigos
    (CP, DNI, cuentas). Se leen como texto para no perder los ceros."""
    ints = [c for c, t in df.schema.items() if t.is_integer()]
    if not ints:
        return df, {}
    try:
        raw = pl.read_csv(p, separator=sep, skip_rows=skip, encoding=encoding, infer_schema=False, columns=ints,
                          n_rows=20000)
    except Exception:  # noqa: BLE001
        return df, {}
    notes = {}
    for c in ints:
        z = raw[c].drop_nulls().str.strip_chars()
        hit = z.filter(z.str.contains(r"^0\d+$"))
        if hit.len():
            full = pl.read_csv(p, separator=sep, skip_rows=skip, encoding=encoding, infer_schema=False, columns=[c])[c]
            df = df.with_columns(full.str.strip_chars().alias(c))
            notes[c] = (f'"{c}": códigos con ceros a la izquierda (ej. «{hit[0]}»): se han leído como texto para no '
                        "perder los ceros")
    return df, notes


def _robust_read(p: Path) -> tuple[pl.DataFrame, Source, int, str, list[str], pl.DataFrame, list[int]]:
    """Lectura tolerante, para cuando Polars no puede leer el fichero tal cual (exportaciones de Excel y portales):
    título/notas encima de la cabecera, pies de página, filas con un campo de más por un separador sin comillas
    dentro de un texto, codificación latin-1 con BOM... Devuelve (df, source, líneas de preámbulo, primera línea
    del preámbulo, problemas encontrados, df en crudo como texto)."""
    import csv
    import io
    from collections import Counter

    raw = p.read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    lines = text.splitlines()
    head = lines[:80]
    best = None
    for sep in (",", ";", "\t", "|"):
        counts = [len(next(csv.reader([ln], delimiter=sep))) if ln.strip() else 0 for ln in head]
        wide = [c for c in counts if c > 1]
        if not wide:
            continue
        m = Counter(wide).most_common(1)[0][0]
        start = counts.index(m)
        score = sum(c == m for c in counts[start:])
        if best is None or score > best[0]:
            best = (score, start, sep, m)
    if best is None:
        raise DataError(f"No se pudo leer {p.name}: no encuentro un separador de columnas")
    _, start, sep, m = best
    rows = list(csv.reader(lines[start:], delimiter=sep))
    header, body = rows[0], rows[1:]
    good = [r for r in body if len(r) == m]
    num_cols = set()
    for j in range(m):
        vals = [r[j].strip() for r in good if r[j].strip()]
        if vals and sum(bool(_ANY_NUMBER.match(v)) for v in vals) >= 0.9 * len(vals):
            num_cols.add(j)
    shapes = []
    for j in range(m):
        cnt = Counter(_shape_key(r[j]) for r in good)
        shapes.append({k for k, n in cnt.items() if n >= 0.05 * len(good)})
    issues, data, merged, dropped = [], [], [], []
    last_good = max((i for i, r in enumerate(body) if len(r) == m), default=-1)
    footer = [r for i, r in enumerate(body) if i > last_good and any(x.strip() for x in r)]
    for i, r in enumerate(body[: last_good + 1], 1):
        if not any(x.strip() for x in r):
            data.append([""] * m)  # fila vacía: se conserva para que la revisión la vea y la numere
        elif len(r) == m:
            data.append(r)
        elif len(r) > m:
            k = len(r) - m
            fits = []
            for pos in range(m):
                cand = r[:pos] + [sep.join(r[pos:pos + k + 1])] + r[pos + k + 1:]
                if pos not in num_cols and all(not cand[j].strip() or _ANY_NUMBER.match(cand[j].strip()) for j in num_cols):
                    # cuántas columnas quedan con la "forma" habitual de su columna (fecha, código, texto...)
                    score = sum(_shape_key(cand[j]) in shapes[j] for j in range(m))
                    fits.append((score, cand))
            fits.sort(key=lambda t: -t[0])
            if fits and (len(fits) == 1 or fits[0][0] > fits[1][0]):
                data.append(fits[0][1])
                merged.append(i)
            else:
                dropped.append(i)
                data.append([""] * m)  # hueco vacío: la numeración de filas sigue siendo la del fichero
        else:
            data.append(r + [""] * (m - len(r)))
    if merged:
        issues.append(f"{len(merged)} filas tenían campos de más por un «{sep}» dentro de un texto sin comillas "
                      f"(fila {', '.join(map(str, merged[:8]))}): se han vuelto a unir")
    if footer:
        issues.append(f"{len(footer)} líneas de pie de página/notas al final (ej. «{sep.join(footer[0]).strip()[:40]}»): "
                      "no son datos, no se han cargado")
    buf = io.StringIO()
    csv.writer(buf).writerows([header, *data])
    csv_text = buf.getvalue()
    df = _read_text_csv(csv_text)
    raw_df = pl.read_csv(io.StringIO(csv_text), infer_schema=False)
    if sep != "," and _looks_european(df):
        df = _reparse_european(raw_df)
    pre = next((ln.strip() for ln in lines[:start] if ln.strip()), "")
    src = Source(path=str(p), encoding="utf8" if enc.startswith("utf") else enc, delimiter=sep)
    return df, src, start, pre, issues, raw_df, dropped


def _shape_key(v: str) -> str:
    """Forma resumida de un valor: 'Calle Mayor 5' -> 'A A 9', '2024-01-05' -> '9-9-9'."""
    t = re.sub(r"[^\W\d_]+", "A", v.strip())
    return re.sub(r"\d+", "9", t)


_ANY_NUMBER = re.compile(r"^[-+(]?[€$£]?\s*\d[\d.,\s]*\)?\s*%?$")


def _reparse_european(raw_df: pl.DataFrame) -> pl.DataFrame:
    """Columnas de texto con números europeos ('1.234,5') -> número; el resto, como las inferiría Polars."""
    import io

    buf = io.StringIO()
    raw_df.write_csv(buf)
    df = _read_text_csv(buf.getvalue())
    for c in df.columns:
        if df[c].dtype == pl.Utf8:
            vals = df[c].drop_nulls().head(200).to_list()
            if vals and sum(bool(_EU_NUMBER.match(v.strip()) or re.fullmatch(r"-?\d+", v.strip())) for v in vals) >= 0.9 * len(vals):
                df = df.with_columns(pl.col(c).str.strip_chars().str.replace_all(r"\.", "").str.replace(",", ".")
                                     .cast(pl.Float64, strict=False))
    return df


def _zeros_from_raw(df: pl.DataFrame, raw_df: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    notes = {}
    for c, t in df.schema.items():
        if t.is_integer() and c in raw_df.columns:
            z = raw_df[c].drop_nulls().str.strip_chars()
            hit = z.filter(z.str.contains(r"^0\d+$"))
            if hit.len():
                df = df.with_columns(raw_df[c].str.strip_chars().alias(c))
                notes[c] = (f'"{c}": códigos con ceros a la izquierda (ej. «{hit[0]}»): se han leído como texto para no '
                            "perder los ceros")
    return df, notes


def _read_text_csv(text: str) -> pl.DataFrame:
    """Lee CSV ya normalizado; si las fechas vienen en formatos mezclados (polars se queda con el primero y
    falla en el resto), se leen como texto y el motor de limpieza propone unificarlas."""
    try:
        return pl.read_csv(io.StringIO(text), try_parse_dates=True, infer_schema_length=10_000)
    except Exception:  # noqa: BLE001
        return pl.read_csv(io.StringIO(text), infer_schema_length=10_000)


def load_dataset(path: str | Path) -> Dataset:
    p = Path(path).expanduser().resolve()
    src = Source(path=str(p))
    df = None
    for enc in ("utf8", "cp1252"):
        src = Source(path=str(p), encoding=enc)
        try:
            df = load_frame(src, p.parent)
            break
        except DataError:
            raise
        except Exception as exc:  # noqa: BLE001 - polars lanza varios tipos según el fallo
            last = exc
    text_file = p.suffix.lower() in (".csv", ".txt", ".tsv")
    tolerant = None
    if text_file and (df is None or df.width == 1):
        # Polars no puede: título encima de la cabecera, pies, filas rotas... -> lectura tolerante
        try:
            tolerant = _robust_read(p)
        except DataError:
            if df is None:
                raise                                # con una tabla ya leída, es un fichero de una sola columna
        except Exception as exc:  # noqa: BLE001
            raise DataError(f"No se pudo leer {p.name}: {last if df is None else exc}") from exc
    if tolerant:
        df, src, pre_n, pre_txt, issues, raw_df, broken = tolerant
        df, notes = _zeros_from_raw(df, raw_df)
        ds = Dataset(name=p.name, source=src, df=df, load_notes=notes, load_issues=issues, broken_rows=broken)
        ds.preamble_rows, ds.preamble_text = pre_n, pre_txt
    else:
        if df is None:
            raise DataError(f"No se pudo leer {p.name}: {last}")
        notes: dict[str, str] = {}
        if text_file:
            from .data import _sniff_delimiter

            sep = "\t" if p.suffix.lower() == ".tsv" else _sniff_delimiter(p, src.encoding)
            src = src.model_copy(update={"delimiter": sep})
            if sep != "," and _looks_european(df):
                src = src.model_copy(update={"decimal": ","})
                df = load_frame(src, p.parent)
            df, notes = _keep_leading_zeros(df, p, sep, 0, src.encoding)
        ds = Dataset(name=p.name, source=src, df=df, load_notes=notes)
    sample = df.sample(STAT_SAMPLE, seed=0) if df.height > BIG_ROWS else None
    ds.columns = [_column_info(df, c, sample) for c in df.columns]
    return ds


# ------------------------------------------------------------------ perfil
def _fmt(v: float) -> str:
    return num(v) if isinstance(v, float) else str(v)


BIG_ROWS = 500_000      # por encima, categorías y n_unique se estiman sobre una muestra (min/max/media/nulos, exactos)
STAT_SAMPLE = 200_000
PROFILE_CHARS = 6000    # presupuesto del perfil en el prompt de sistema (~1700 tokens), sea cual sea el tamaño del CSV
LINE_CHARS = 230


def _column_info(df: pl.DataFrame, name: str, sample: pl.DataFrame | None = None) -> ColumnInfo:
    s, dtype = df[name], df[name].dtype
    nulls = s.null_count()
    approx = sample is not None and not dtype.is_numeric() and not dtype.is_temporal()
    ss = sample[name] if approx else s
    nun = ss.n_unique()
    tail = f", {nulls} nulls" if nulls else ""
    if dtype == pl.Boolean:
        return ColumnInfo(name, "bool", nun, nulls, f"yes/no{tail}")
    if dtype.is_numeric():
        kind = "whole number" if dtype.is_integer() else "number"
        return ColumnInfo(name, "numeric", nun, nulls,
                          f"{kind}, {nun} distinct: min {_fmt(s.min())}, max {_fmt(s.max())}, mean {_fmt(s.mean())}{tail}")
    if dtype.is_temporal():
        return ColumnInfo(name, "date", nun, nulls, f"date: from {s.min()} to {s.max()}, {nun} distinct{tail}")
    top = [t[:30] for t in ss.drop_nulls().cast(pl.Utf8).value_counts(sort=True).head(8)[name].to_list()]
    est = "≈" if approx else ""
    if nun <= 12:
        cats = f"{est}{nun} categories: " + ", ".join(top)
    else:
        cats = f"{est}{nun} distinct values, most frequent: " + ", ".join(top[:6]) + ", ..."
    figures = _figures_in_text(ss)
    note = f"text with figures (a numeric column from it: number([{name}]), durations in minutes), " if figures else "text, "
    return ColumnInfo(name, "text", nun, nulls, f"{note}{cats}{tail}", figures)


def _figures_in_text(s: pl.Series) -> bool:
    """A column that stayed as text although most of its values are figures (marks with "NP", "48 min", race times).
    Codes do not count: the loader already left the ones that are only digits as they are."""
    if s.dtype != pl.Utf8:
        return False
    values = s.drop_nulls().head(500)
    distinct = values.unique().to_list()
    if len(distinct) < 8 or any(re.fullmatch(r"0\d+", v) for v in distinct) or all(v.isdigit() for v in distinct):
        return False
    from .checks import figures          # checks needs this module

    known = figures(distinct)
    return (sum(known[v] is not None for v in values) >= 0.7 * len(values)
            and not any(re.search(r"\d[-/]\d|\d{10}", v) for v in distinct))      # dates, phone numbers, barcodes


def profile_text(ds: Dataset, sample_rows: int | None = None, budget: int = PROFILE_CHARS) -> str:
    """Perfil que viaja en CADA petición. Tiene presupuesto fijo: con 20 o con 2.000 columnas ocupa lo mismo.
    Lo que no cabe se resume por tipo (los nombres siguen disponibles para el modelo vía el esquema JSON) y el
    detalle se pide con consultas (queries.py)."""
    columns = ds.file_columns
    n_cols = len(columns)
    if sample_rows is None:  # CSV grande: solo las primeras filas (formato real de los valores); el resto, por cálculo
        sample_rows = 5 if ds.n_rows > BIG_ROWS else 2
    head = [f"File: {ds.name}, {ds.n_rows} rows x {n_cols} columns",
            "Columns (EXACT names):"]
    used = sum(len(h) for h in head)
    lines, rest = [], []
    for c in columns:
        line = f'- "{c.name}": {c.summary}'[:LINE_CHARS]
        if used + len(line) + 1 > budget * 0.8 and lines:
            rest.append(c)
        else:
            lines.append(line)
            used += len(line) + 1
    out = head + lines
    if rest:
        kinds = {"numeric": "numeric", "text": "text", "date": "date", "bool": "yes/no"}
        out.append(f"(+{len(rest)} more columns without detail; ask for `describe` if needed)")
        for k, label in kinds.items():
            names = [f'"{c.name}"' for c in rest if c.kind == k]
            if names:
                text = ", ".join(names)
                out.append(f"  {label}: " + (text if len(text) < 700 else text[:700].rsplit(",", 1)[0] + ", ..."))
    cols = [c.name for c in columns[:10]]
    out.append(f"Sample ({sample_rows} rows" + (f", first 10 of {n_cols} columns" if n_cols > 10 else "") + "):")
    for row in ds.df.select(cols).head(sample_rows).iter_rows(named=True):
        out.append("  " + ", ".join(f"{k}={str(v)[:20]}" for k, v in row.items()))
    return "\n".join(out)


def suggestions(ds: Dataset) -> list[str]:
    """Tres peticiones de ejemplo, deterministas, para los botones del chat."""
    num, cat, date = ds.by_kind("numeric"), ds.by_kind("text"), ds.by_kind("date")
    cat = [c for c in cat if 2 <= next(i.n_unique for i in ds.columns if i.name == c) <= 30]
    out = []
    if cat and num:
        out.append(f"Compara {num[0]} por {cat[0]}")
    if date and num:
        out.append(f"Evolución de {num[0]} a lo largo del tiempo")
    if len(num) >= 2:
        out.append(f"Relación entre {num[0]} y {num[1]}")
    if num:
        out.append(f"Distribución de {num[0]}")
    if cat and num:
        out.append(f"Dame un resumen visual con varios gráficos")
    return out[:2]
