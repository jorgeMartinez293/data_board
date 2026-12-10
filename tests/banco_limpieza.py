"""Banco de pruebas de la limpieza: CSV pequeños con errores comunes (examples/sucios/).

Para cada error se comprueba:
  detectado  la revisión (quality.py) lo menciona o la limpieza (cleaning.py) propone un arreglo, o la carga
             ya lo resuelve sola (p. ej. el separador decimal europeo)
  corregido  tras aplicar TODOS los arreglos propuestos (como si el modelo los aprobara) y recargar la copia,
             el problema ha desaparecido. "solo aviso" = se detecta pero a propósito no se cambia (p. ej. atípicos:
             pueden ser reales).

Uso:  uv run python tests/banco_limpieza.py
"""

from __future__ import annotations

import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data_board.cleaning import apply_fixes, propose_fixes, write_copy  # noqa: E402
from data_board.profile import Dataset, load_dataset  # noqa: E402
from data_board.quality import quality_issues  # noqa: E402

SUCIOS = ROOT / "examples" / "sucios"


@dataclass
class Ctx:
    ds: Dataset | None
    load_error: str | None
    issues: list[str] = field(default_factory=list)
    fixes: list = field(default_factory=list)
    clean: Dataset | None = None

    @property
    def text(self) -> str:
        return "\n".join(self.issues + [f.description for f in self.fixes]).lower()

    def kinds(self, col: str | None = None) -> set[str]:
        return {f.kind for f in self.fixes if col is None or f.column == col}

    def col(self, name: str, clean: bool = False) -> pl.Series | None:
        d = self.clean if clean else self.ds
        if d is None:
            return None
        for c in d.df.columns:
            if c.strip().lower() == name.lower():
                return d.df[c]
        return None


def run(path: Path) -> Ctx:
    try:
        ds = load_dataset(path)
    except Exception as exc:  # noqa: BLE001
        return Ctx(None, f"{type(exc).__name__}: {exc}")
    ctx = Ctx(ds, None, quality_issues(ds), propose_fixes(ds))
    if ctx.fixes:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / path.name
            src.write_bytes(path.read_bytes())
            out = write_copy(src, apply_fixes(ds.df, ctx.fixes))
            ctx.clean = load_dataset(out)
    else:
        ctx.clean = ds
    return ctx


def _num(s: pl.Series | None) -> bool:
    return s is not None and s.dtype.is_numeric()


def _has(s: pl.Series | None, *vals) -> bool:
    return s is not None and any(v in s.cast(pl.Utf8).to_list() for v in vals)


# (fichero, tipo de error, detectado(ctx), corregido(ctx) o None si solo se avisa)
CASES = [
    ("01_europeo_moneda_porcentaje.csv", "Separador ';' y coma decimal",
     lambda c: c.ds is not None and c.ds.source.delimiter == ";", lambda c: c.ds is not None and len(c.ds.df.columns) == 4),
    ("01_europeo_moneda_porcentaje.csv", "Importe con miles '.' y símbolo €",
     lambda c: "number" in c.kinds("importe"), lambda c: _num(c.col("importe", True)) and c.col("importe", True).max() > 800),
    ("01_europeo_moneda_porcentaje.csv", "Porcentaje como texto ('12%')",
     lambda c: "number" in c.kinds("descuento"), lambda c: _num(c.col("descuento", True))),
    ("02_coma_decimal_entrecomillada_nd.csv", "Coma decimal entre comillas con separador ','",
     lambda c: "number" in c.kinds("precio"), lambda c: _num(c.col("precio", True)) and c.col("precio", True).max() < 1000),
    ("02_coma_decimal_entrecomillada_nd.csv", "Número mezclado con 'n/d' y '-'",
     lambda c: "number" in c.kinds("stock"), lambda c: _num(c.col("stock", True))),
    ("02_coma_decimal_entrecomillada_nd.csv", "Columna vacía",
     lambda c: "columna vacía" in c.text, lambda c: c.col("notas", True) is None),
    ("03_fechas_us_booleanos_cp.csv", "Fechas en formato US (mm/dd/aaaa) como texto",
     lambda c: "date" in c.kinds("fecha"), lambda c: c.col("fecha", True) is not None and c.col("fecha", True).dtype == pl.Date),
    ("03_fechas_us_booleanos_cp.csv", "Booleano como texto (Sí/No/si/no)",
     lambda c: bool(c.kinds("urgente") & {"bool", "unify"}),
     lambda c: c.col("urgente", True) is not None and (c.col("urgente", True).dtype == pl.Boolean
                                                       or c.col("urgente", True).n_unique() == 2)),
    ("03_fechas_us_booleanos_cp.csv", "Código postal con ceros leído como número",
     lambda c: "codigo" in c.kinds("cp") or ('"cp"' in c.text and "cero" in c.text),
     lambda c: _has(c.col("cp", True), "08001", "03002")),
    ("04_categorias_erratas_espacios.csv", "Espacios al principio/final",
     lambda c: "strip" in c.kinds("ciudad"), lambda c: not _has(c.col("ciudad", True), "MADRID ", " Sevilla")),
    ("04_categorias_erratas_espacios.csv", "Mayúsculas distintas ('madrid', 'MADRID')",
     lambda c: "unify" in c.kinds("ciudad"), lambda c: not _has(c.col("ciudad", True), "madrid", "MADRID")),
    ("04_categorias_erratas_espacios.csv", "Erratas ('Barcleona', 'Valenica')",
     lambda c: "typo" in c.kinds("ciudad") and "valenica" in c.text and "barcleona" in c.text,
     lambda c: not _has(c.col("ciudad", True), "Barcleona", "Valenica")),
    ("05_columnas_redundantes.csv", "Columna duplicada (peso_copia = peso_kg)",
     lambda c: "peso_copia" in c.text and ("redundan" in c.text or "duplicad" in c.text or "idéntica" in c.text),
     lambda c: c.col("peso_copia", True) is None),
    ("05_columnas_redundantes.csv", "Misma medida en otra escala (altura_m = altura_cm/100)",
     lambda c: "altura_m" in c.text and "altura_cm" in c.text, lambda c: c.col("altura_m", True) is None),
    ("05_columnas_redundantes.csv", "Código equivalente a nombre (pais_codigo ↔ pais)",
     lambda c: "pais_codigo" in c.text, None),
    ("05_columnas_redundantes.csv", "Columna constante",
     lambda c: "constante" in c.text and "version" in c.text, None),  # solo aviso: puede ser un dato del fichero
    ("06_duplicados_totales_centinela.csv", "Filas duplicadas",
     lambda c: "dedupe" in c.kinds(), lambda c: c.clean.df.height == c.clean.df.unique().height),
    ("06_duplicados_totales_centinela.csv", "Fila de totales al final",
     lambda c: "fila de totales" in c.text,
     lambda c: c.clean.df.height == 24 and c.col("ventas", True).max() < 1000),
    ("06_duplicados_totales_centinela.csv", "Valor centinela -999",
     lambda c: "sentinel" in c.kinds("temperatura"), lambda c: -999 not in c.col("temperatura", True).to_list()),
    ("07_titulo_encima_cabecera.csv", "Título y línea en blanco encima de la cabecera",
     lambda c: c.ds is not None and "producto" in [x.strip().lower() for x in c.ds.df.columns] or "cabecera" in c.text,
     lambda c: c.clean is not None and "producto" in c.clean.df.columns and _num(c.col("importe", True))),
    ("08_latin1_tabulador_cabecera_espacios.tsv", "Codificación latin-1 (cp1252)",
     lambda c: _has(c.col("provincia"), "Cádiz"), lambda c: _has(c.col("provincia", True), "Cádiz")),
    ("08_latin1_tabulador_cabecera_espacios.tsv", "Separador tabulador",
     lambda c: c.ds is not None and len(c.ds.df.columns) == 3, lambda c: c.ds is not None and len(c.ds.df.columns) == 3),
    ("08_latin1_tabulador_cabecera_espacios.tsv", "Nombres de columna con espacios",
     lambda c: "nombre" in c.text and "espacio" in c.text,
     lambda c: c.clean is not None and all(x == x.strip() for x in c.clean.df.columns)),
    ("09_mojibake.csv", "Texto con mojibake ('CÃ¡diz')",
     lambda c: "mojibake" in c.text or "codificación" in c.text, lambda c: _has(c.col("ciudad", True), "Cádiz")),
    ("10_decimales_mezclados_unidades_null.csv", "Punto y coma decimal mezclados en la misma columna",
     lambda c: "number" in c.kinds("peso"),
     lambda c: _num(c.col("peso", True)) and c.col("peso", True).max() < 11 and c.col("peso", True).null_count() == 0),
    ("10_decimales_mezclados_unidades_null.csv", "Número con unidades ('45 cm')",
     lambda c: "number" in c.kinds("longitud"), lambda c: _num(c.col("longitud", True))),
    ("10_decimales_mezclados_unidades_null.csv", "NULL / NaN escritos como texto",
     lambda c: "null" in c.text or "nan" in c.text, lambda c: _num(c.col("longitud", True))),
    ("11_atipicos_negativos_miles_espacio.csv", "Atípico imposible (edad 250)",
     lambda c: '"edad"' in c.text and ("atípico" in c.text or "fuera de rango" in c.text), None),
    ("11_atipicos_negativos_miles_espacio.csv", "Negativos donde no tiene sentido (altura -170, edad -3)",
     lambda c: "negativ" in c.text, None),
    ("11_atipicos_negativos_miles_espacio.csv", "Miles separados por espacio ('45 123')",
     lambda c: "number" in c.kinds("ingresos"), lambda c: _num(c.col("ingresos", True)) and c.col("ingresos", True).min() > 1000),
    ("12_limpio_control.csv", "Control: CSV limpio (no debe proponer nada)",
     lambda c: not c.fixes and not c.issues, lambda c: not c.fixes),
]


def evaluate() -> list[dict]:
    cache: dict[str, Ctx] = {}
    out = []
    for fname, label, detect, fixed in CASES:
        ctx = cache.setdefault(fname, run(SUCIOS / fname))
        try:
            d = bool(detect(ctx))
        except Exception:  # noqa: BLE001
            d = False
        if fixed is None:
            f = "solo aviso"
        else:
            try:
                f = "sí" if fixed(ctx) else "no"
            except Exception:  # noqa: BLE001
                f = "no"
        out.append({"csv": fname, "error": label, "detectado": "sí" if d else "no", "corregido": f,
                    "load_error": ctx.load_error})
    return out


if __name__ == "__main__":
    rows = evaluate()
    for r in rows:
        print(f"{r['detectado']:>2} | {r['corregido']:<10} | {r['csv']:<44} | {r['error']}"
              + (f"  [carga: {r['load_error'][:80]}]" if r["load_error"] else ""))
    det = sum(r["detectado"] == "sí" for r in rows)
    print(f"\ndetectados {det}/{len(rows)}")
    if "-v" in sys.argv:
        for f in sorted({r['csv'] for r in rows}):
            c = run(SUCIOS / f)
            print("\n==", f, c.ds.df.schema if c.ds else c.load_error)
            for i in c.issues:
                print("  Q", i)
            for x in c.fixes:
                print("  F", x.line())
