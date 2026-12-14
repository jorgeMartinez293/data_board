"""Extracción de columnas para los tests, muestreo reproducible y diagnóstico de nulos.

Las descriptivas se calculan sobre todos los datos. Solo los tests que no escalan usan muestra, con semilla
derivada del hash del fichero y de las columnas: la misma pregunta sobre el mismo CSV da el mismo p-valor.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from .errores import NoAplica

MUESTRA_NORMALIDAD = 5000
MUESTRA_GRUPO = 5000
PUNTOS_GRAFICO = 2000
MAX_GRUPOS = 30
MIN_GRUPO = 3

NUMERICOS = (pl.Float32, pl.Float64, pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32,
             pl.UInt64)


def es_numerica(df: pl.DataFrame, col: str) -> bool:
    return df.schema[col] in NUMERICOS or df.schema[col] == pl.Boolean


def es_fecha(df: pl.DataFrame, col: str) -> bool:
    return df.schema[col] in (pl.Date, pl.Datetime) or isinstance(df.schema[col], pl.Datetime)


def huella(df: pl.DataFrame) -> str:
    """Hash estable del contenido (para semillas y para marcar «desactualizado»)."""
    h = hashlib.sha256()
    h.update(("|".join(f"{c}:{t}" for c, t in df.schema.items()) + f"#{df.height}").encode())
    if df.height:
        h.update(str(int(df.hash_rows().to_numpy().astype(np.uint64).sum(dtype=np.uint64))).encode())
    return h.hexdigest()[:16]


def semilla(fichero_hash: str, *partes: object) -> int:
    h = hashlib.sha256((fichero_hash + "|" + "|".join(map(str, partes))).encode()).hexdigest()
    return int(h[:8], 16) % (2**31 - 1)


@dataclass
class Contexto:
    """Lo que el motor sabe del fichero además de los datos."""

    fichero_hash: str
    n_filas: int
    avisos: list[str] = field(default_factory=list)


def contexto(df: pl.DataFrame, fichero_hash: str | None = None) -> Contexto:
    ctx = Contexto(fichero_hash=fichero_hash or huella(df), n_filas=df.height)
    pesos = columnas_peso(df)
    if pesos:
        ctx.avisos.append(
            f"La columna «{pesos[0]}» parece un peso muestral; estos resultados no la tienen en cuenta.")
    return ctx


_PESO = re.compile(r"^(peso|pesos|ponderaci[oó]n|factor|factor_elevaci[oó]n|fact_?elev|weight|weights|wt|"
                   r"pondera|w_?final|peso_?muestral|sample_?weight|survey_?weight)(_.*)?$", re.I)


# «peso», «factor» o «wt» a secas suelen ser otra cosa (el peso de una persona en kg, un factor de un
# experimento): solo cuentan si sus valores tienen pinta de pesos normalizados (media entre 0,2 y 5).
_PESO_AMBIGUO = re.compile(r"^(peso|pesos|factor|wt|weight|weights)(_(?!.*(muestral|sample|survey|final|elev|pond)).*)?$", re.I)
_UNIDAD_MASA = re.compile(r"_(kg|kgs|g|gr|grs|gramos|kilos|lb|lbs|libras|mg|oz|t|tn|toneladas)$", re.I)


def columnas_peso(df: pl.DataFrame) -> list[str]:
    """Columnas que por nombre y valores parecen pesos muestrales (positivos, no todos iguales)."""
    out = []
    for c in df.columns:
        if not _PESO.match(c.strip()) or _UNIDAD_MASA.search(c.strip()) or not es_numerica(df, c) or df.schema[c] == pl.Boolean:
            continue
        s = df[c].drop_nulls()
        if not (s.len() and float(s.min()) > 0 and s.n_unique() > 1):
            continue
        if _PESO_AMBIGUO.match(c.strip()) and not 0.2 <= float(s.cast(pl.Float64).mean()) <= 5:
            continue
        out.append(c)
    return out


def _col(df: pl.DataFrame, col: str) -> pl.Series:
    if col not in df.columns:
        raise NoAplica(f"No existe la columna «{col}».")
    return df[col]


def numerica(df: pl.DataFrame, col: str) -> tuple[np.ndarray, int]:
    """Valores numéricos sin nulos ni NaN, y cuántos se excluyeron."""
    s = _col(df, col)
    if not es_numerica(df, col):
        raise NoAplica(f"«{col}» no es numérica.")
    a = s.cast(pl.Float64).to_numpy()
    ok = np.isfinite(a)
    return a[ok], int((~ok).sum())


def muestra(a: np.ndarray, tam: int, seed: int) -> tuple[np.ndarray, bool]:
    if len(a) <= tam:
        return a, False
    rng = np.random.default_rng(seed)
    return a[np.sort(rng.choice(len(a), size=tam, replace=False))], True


def etiqueta(v: object) -> str:
    if v is None:
        return "(vacío)"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


@dataclass
class Grupos:
    nombres: list[str]
    valores: list[np.ndarray]
    nulos: int  # filas excluidas por nulos en valor o grupo
    nulos_por_grupo: dict[str, int]
    agrupados: list[str]  # niveles raros reunidos en «Otros»
    n_total: int

    @property
    def n(self) -> int:
        return int(sum(len(v) for v in self.valores))


def grupos(df: pl.DataFrame, valor: str, grupo: str, *, min_n: int = MIN_GRUPO, max_grupos: int = MAX_GRUPOS,
           niveles: int | None = None) -> Grupos:
    """Separa `valor` por los niveles de `grupo`. Los grupos con n < min_n se reúnen en «Otros» (si con eso
    llegan al mínimo) o se descartan; con más de `max_grupos` niveles se rechaza."""
    if grupo not in df.columns:
        raise NoAplica(f"No existe la columna «{grupo}».")
    if not es_numerica(df, valor):
        raise NoAplica(f"«{valor}» no es numérica.")
    sub = df.select(pl.col(valor).cast(pl.Float64).alias("v"), pl.col(grupo).alias("g"))
    nulos_v = sub.filter(pl.col("v").is_null() | pl.col("v").is_nan())
    nulos_por_grupo = {etiqueta(r["g"]): int(r["len"]) for r in
                       nulos_v.group_by("g").len().iter_rows(named=True)}
    sub = sub.filter(pl.col("v").is_not_null() & pl.col("v").is_not_nan() & pl.col("g").is_not_null())
    nulos = df.height - sub.height
    cuentas = sub.group_by("g").len().sort(["len", "g"], descending=[True, False])
    if cuentas.height > max_grupos * 3:
        raise NoAplica(f"«{grupo}» tiene {cuentas.height} niveles; como mucho se comparan {max_grupos}.")
    nombres, valores, raros = [], [], []
    otros: list[np.ndarray] = []
    for g, k in cuentas.iter_rows():
        vals = sub.filter(pl.col("g") == g)["v"].to_numpy()
        if k < min_n or len(nombres) >= max_grupos:
            raros.append(etiqueta(g))
            otros.append(vals)
        else:
            nombres.append(etiqueta(g))
            valores.append(vals)
    if otros:
        o = np.concatenate(otros)
        if len(o) >= min_n and len(nombres) < max_grupos and len(raros) > 1:
            nombres.append("Otros")
            valores.append(o)
    # orden natural de los niveles (como los factores de R); «Otros» al final
    orden = sorted(range(len(nombres)), key=lambda i: (nombres[i] == "Otros", _clave_natural(nombres[i])))
    nombres, valores = [nombres[i] for i in orden], [valores[i] for i in orden]
    if niveles is not None and len(nombres) != niveles:
        raise NoAplica(f"«{grupo}» tiene {len(nombres)} grupos con al menos {min_n} datos; este test necesita "
                       f"exactamente {niveles}.")
    if len(nombres) < 2:
        raise NoAplica(f"«{grupo}» no tiene al menos 2 grupos con {min_n} o más datos.")
    return Grupos(nombres, valores, nulos, nulos_por_grupo, raros, df.height)


def _clave_natural(s: str) -> tuple:
    try:
        return (0, float(s), "")
    except ValueError:
        return (1, 0.0, s.casefold())


def muestra_grupos(g: Grupos, tam: int, seed: int) -> tuple[Grupos, bool]:
    """Muestra estratificada: como mucho `tam` por grupo."""
    nuevos, alguno = [], False
    for i, v in enumerate(g.valores):
        m, hubo = muestra(v, tam, seed + i)
        nuevos.append(m)
        alguno |= hubo
    return Grupos(g.nombres, nuevos, g.nulos, g.nulos_por_grupo, g.agrupados, g.n_total), alguno


def pares(df: pl.DataFrame, a: str, b: str) -> tuple[np.ndarray, np.ndarray, int]:
    """Dos columnas numéricas sin nulos en ninguna de las dos. Una fecha vale como número: el año con decimales."""
    for c in (a, b):
        if es_fecha(df, _col(df, c).name):
            df = df.with_columns(pl.col(c).dt.year() + (pl.col(c).dt.ordinal_day() - 1) / 365.25)
        elif not es_numerica(df, c):
            raise NoAplica(f"«{c}» no es numérica.")
    sub = df.select(pl.col(a).cast(pl.Float64).alias("a"), pl.col(b).cast(pl.Float64).alias("b"))
    x, y = sub["a"].to_numpy(), sub["b"].to_numpy()
    ok = np.isfinite(x) & np.isfinite(y)
    return x[ok], y[ok], int((~ok).sum())


def medidas_repetidas(df: pl.DataFrame, *, cols: list[str] | None = None, valor: str | None = None,
                      grupo: str | None = None, sujeto: str | None = None) -> tuple[np.ndarray, list[str], int]:
    """Matriz sujetos × mediciones sin sujetos incompletos.

    Formato ancho: `cols` (una columna por medición, una fila por sujeto).
    Formato largo: `valor` + `grupo` (la medición) + `sujeto`.
    Devuelve (matriz, nombres de las mediciones, sujetos excluidos por incompletos)."""
    if cols:
        for c in cols:
            if c not in df.columns or not es_numerica(df, c):
                raise NoAplica(f"«{c}» no existe o no es numérica.")
        m = df.select([pl.col(c).cast(pl.Float64) for c in cols]).to_numpy()
        ok = np.isfinite(m).all(axis=1)
        return m[ok], list(cols), int((~ok).sum())
    if not (valor and grupo and sujeto):
        raise NoAplica("Faltan columnas: hace falta `cols` (formato ancho) o `valor`, `grupo` y `sujeto` "
                       "(formato largo).")
    for c in (valor, grupo, sujeto):
        if c not in df.columns:
            raise NoAplica(f"No existe la columna «{c}».")
    largo = (df.select(pl.col(sujeto).alias("s"), pl.col(grupo).cast(pl.String).alias("g"),
                       pl.col(valor).cast(pl.Float64).alias("v"))
             .filter(pl.col("s").is_not_null() & pl.col("g").is_not_null()))
    duplicados = largo.group_by(["s", "g"]).len().filter(pl.col("len") > 1).height
    ancho = largo.group_by(["s", "g"]).agg(pl.col("v").mean()).pivot(on="g", index="s", values="v")
    niveles = sorted(c for c in ancho.columns if c != "s")
    m = ancho.select([pl.col(c) for c in niveles]).to_numpy().astype(float)
    ok = np.isfinite(m).all(axis=1)
    if duplicados:
        raise NoAplica(f"Hay {duplicados} combinaciones sujeto × medición repetidas; no está claro cómo emparejar.")
    return m[ok], niveles, int((~ok).sum())


def categorica(df: pl.DataFrame, col: str) -> tuple[np.ndarray, int]:
    s = _col(df, col)
    a = s.cast(pl.String)
    ok = a.is_not_null()
    return a.filter(ok).to_numpy(), int((~ok).sum())


def nulos_sesgados(g: Grupos) -> str | None:
    """¿Los nulos del valor se concentran en algún grupo? Devuelve el detalle o None."""
    total = g.n + sum(g.nulos_por_grupo.values())
    if not total or not g.nulos_por_grupo:
        return None
    tasa = sum(g.nulos_por_grupo.values()) / total
    for nombre, vals in zip(g.nombres, g.valores):
        k = g.nulos_por_grupo.get(nombre, 0)
        t = k / (k + len(vals)) if (k + len(vals)) else 0
        if t > 0.05 and t > 2 * tasa:
            return f"Los nulos se concentran en «{nombre}» ({round(100 * t)} % frente a {round(100 * tasa)} % en total)."
    return None
