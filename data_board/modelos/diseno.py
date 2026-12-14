"""Matriz de diseño: de un DataFrame y una spec a (X, y, offset) para el ajuste.

- Nulos: eliminación por filas completas (respuesta, predictores, exposición). Sin imputar. El número de
  filas descartadas va a la tarjeta.
- Categóricas: variables ficticias con nivel de referencia explícito; por defecto, el primero en orden
  natural (como los factores de R).
- Todo lo que se aprende de los datos (niveles, media y desviación para estandarizar) se aprende en el
  conjunto de entrenamiento: `Diseno.aprender(train)` y luego `matriz(otro_df)`. Así la validación cruzada no
  tiene fugas.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from ..stats.datos import NUMERICOS, es_fecha
from ..stats.errores import NoAplica
from .catalogo import BINARIA, CONTINUA, POSITIVA, RECUENTO
from .spec import Predictor, SpecModelo

MAX_NIVELES = 30
_SI = {"1", "1.0", "true", "verdadero", "si", "sí", "s", "yes", "y", "t", "x", "positivo", "alta", "baja_si"}
_ID = re.compile(r"(^id$|^id_|_id$|^codigo|^cod_|^uuid|^dni|^nif|^ref$|^referencia$|^n[ºo°]?_?(pedido|factura)?$"
                 r"|^row_?names?$|^row_?(id|num|number)?$|^index$|^unnamed.*$|^fila$)",
                 re.I)


def es_numerica(df: pl.DataFrame, col: str) -> bool:
    return df.schema[col] in NUMERICOS or df.schema[col] == pl.Boolean


def es_categorica(df: pl.DataFrame, col: str) -> bool:
    """Texto, booleano o numérica con muy pocos valores enteros distintos que parecen códigos (≤ 2 no cuenta:
    una 0/1 se trata como numérica, que da el mismo modelo)."""
    t = df.schema[col]
    if t == pl.Boolean:
        return True
    if t not in NUMERICOS:
        return True
    return False


def clave_natural(s: str) -> tuple:
    try:
        return (0, float(s), "")
    except ValueError:
        return (1, 0.0, s.casefold())


def etiqueta(v: object) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def parece_id(df: pl.DataFrame, col: str) -> bool:
    if _ID.search(col.strip()):
        return True
    s = df[col].drop_nulls()
    return df.schema[col] == pl.String and s.len() > 20 and s.n_unique() > 0.9 * s.len()


def tipo_respuesta(df: pl.DataFrame, col: str) -> str:
    """continua | binaria | recuento | positiva (lo que decide la familia en modo automático)."""
    s = df[col].drop_nulls()
    if df.schema[col] == pl.Boolean:
        return BINARIA
    if not es_numerica(df, col):
        if s.n_unique() == 2:
            return BINARIA
        raise NoAplica(f"«{col}» no es numérica ni tiene dos niveles; no se puede modelar como respuesta.",
                       "Si quieres predecir una categoría con más de dos niveles, agrúpala en dos.")
    a = s.cast(pl.Float64).to_numpy()
    a = a[np.isfinite(a)]
    if len(a) == 0:
        raise NoAplica(f"«{col}» no tiene valores.")
    uni = np.unique(a)
    if len(uni) == 2:
        return BINARIA
    enteros = np.all(np.equal(np.mod(a, 1), 0))
    if enteros and a.min() >= 0 and np.median(a) <= 100:
        return RECUENTO
    if a.min() > 0:
        return POSITIVA
    return CONTINUA


@dataclass
class Termino:
    """Un término del modelo: un predictor (con una o varias columnas) o una interacción."""

    nombre: str
    columnas: list[str]
    predictores: tuple[str, ...]  # predictores que lo forman (2 si es interacción)


@dataclass
class Diseno:
    spec: SpecModelo
    terminos: list[Termino] = field(default_factory=list)
    niveles: dict[str, list[str]] = field(default_factory=dict)  # categórica → niveles (referencia primero)
    escala: dict[str, tuple[float, float]] = field(default_factory=dict)  # estandarizar: (media, sd)
    exito: str | None = None  # nivel de la respuesta que vale 1
    nivel_0: str | None = None
    rango: dict[str, tuple[float, float]] = field(default_factory=dict)  # rango observado (extrapolación)
    tipo_resp: str = CONTINUA

    # ------------------------------------------------------------------ aprender del entrenamiento
    @classmethod
    def aprender(cls, df: pl.DataFrame, spec: SpecModelo, tipo_resp: str) -> "Diseno":
        d = cls(spec=spec, tipo_resp=tipo_resp)
        if tipo_resp == BINARIA:
            d._aprender_exito(df)
        for p in spec.predictores:
            if p.tipo == "categorica":
                d._aprender_niveles(df, p)
            else:
                a = df[p.col].cast(pl.Float64).to_numpy()
                d.rango[p.col] = (float(np.nanmin(a)), float(np.nanmax(a)))
                if p.transformacion == "estandarizar":
                    sd = float(np.nanstd(a, ddof=1))
                    if not sd > 0:
                        raise NoAplica(f"«{p.col}» es constante; no aporta nada al modelo.")
                    d.escala[p.col] = (float(np.nanmean(a)), sd)
        d._construir_terminos()
        return d

    def _aprender_exito(self, df: pl.DataFrame) -> None:
        col = self.spec.respuesta
        vals = sorted({etiqueta(v) for v in df[col].drop_nulls().to_list()}, key=clave_natural)
        if len(vals) != 2:
            raise NoAplica(f"«{col}» debe tener exactamente dos valores distintos para un modelo binario; "
                           f"tiene {len(vals)}.")
        if self.spec.exito is not None:
            if etiqueta(self.spec.exito) not in vals:
                raise NoAplica(f"«{self.spec.exito}» no es uno de los valores de «{col}» ({', '.join(vals)}).")
            exito = etiqueta(self.spec.exito)
        else:
            si = [v for v in vals if v.casefold() in _SI]
            exito = si[0] if len(si) == 1 else vals[1]  # como R: el segundo nivel es el «éxito»
        self.exito = exito
        self.nivel_0 = vals[0] if vals[1] == exito else vals[1]

    def _aprender_niveles(self, df: pl.DataFrame, p: Predictor) -> None:
        vals = sorted({etiqueta(v) for v in df[p.col].drop_nulls().to_list()}, key=clave_natural)
        if len(vals) < 2:
            raise NoAplica(f"«{p.col}» solo tiene un valor en los datos usados; no aporta nada al modelo.")
        if len(vals) > MAX_NIVELES:
            raise NoAplica(f"«{p.col}» tiene {len(vals)} niveles; como mucho se usan {MAX_NIVELES}.",
                           "Agrupa los niveles raros o usa otra columna.")
        if p.referencia is not None:
            ref = etiqueta(p.referencia)
            if ref not in vals:
                raise NoAplica(f"El nivel de referencia «{p.referencia}» no existe en «{p.col}».")
            vals = [ref] + [v for v in vals if v != ref]
        self.niveles[p.col] = vals

    def _columnas_predictor(self, p: Predictor) -> list[str]:
        if p.tipo == "categorica":
            return [f"{p.col}[{v}]" for v in self.niveles[p.col][1:]]
        if p.transformacion == "log":
            return [f"log({p.col})"]
        if p.transformacion == "sqrt":
            return [f"sqrt({p.col})"]
        if p.transformacion == "estandarizar":
            return [f"z({p.col})"]
        if p.transformacion == "cuadratica":
            return [p.col, f"{p.col}²"]
        return [p.col]

    def _construir_terminos(self) -> None:
        por_col = {}
        self.terminos = []
        for p in self.spec.predictores:
            t = Termino(nombre=self._columnas_predictor(p)[0] if p.tipo != "categorica" and p.transformacion
                        not in ("cuadratica",) else p.col, columnas=self._columnas_predictor(p),
                        predictores=(p.col,))
            por_col[p.col] = t
            self.terminos.append(t)
        for a, b in self.spec.interacciones:
            ta, tb = por_col[a], por_col[b]
            cols = [f"{x}:{y}" for x in ta.columnas for y in tb.columnas]
            self.terminos.append(Termino(nombre=f"{ta.nombre}:{tb.nombre}", columnas=cols, predictores=(a, b)))

    # ------------------------------------------------------------------ aplicar a unos datos
    @property
    def nombres(self) -> list[str]:
        return ["(Intercepto)"] + [c for t in self.terminos for c in t.columnas]

    def columnas_predictor(self, df: pl.DataFrame, p: Predictor) -> tuple[np.ndarray, np.ndarray]:
        """Columnas de un predictor y máscara de filas válidas (nivel conocido, transformación definida)."""
        n = df.height
        if p.tipo == "categorica":
            niveles = self.niveles[p.col]
            v = np.array([None if x is None else etiqueta(x) for x in df[p.col].to_list()], dtype=object)
            ok = np.isin(v, niveles)
            m = np.column_stack([(v == lv).astype(float) for lv in niveles[1:]])
            return m, ok
        a = df[p.col].cast(pl.Float64).to_numpy().astype(float)
        ok = np.isfinite(a)
        if p.transformacion == "log":
            if np.any(a[ok] <= 0):
                raise NoAplica(f"«{p.col}» tiene valores ≤ 0; no admite logaritmo.", "Usa sqrt o ninguna.")
            a = np.log(np.where(ok, a, 1.0))
        elif p.transformacion == "sqrt":
            if np.any(a[ok] < 0):
                raise NoAplica(f"«{p.col}» tiene valores negativos; no admite raíz cuadrada.")
            a = np.sqrt(np.where(ok, a, 0.0))
        elif p.transformacion == "estandarizar":
            mu, sd = self.escala[p.col]
            a = (a - mu) / sd
        if p.transformacion == "cuadratica":
            return np.column_stack([a, a**2]), ok
        return a.reshape(n, 1), ok

    def matriz(self, df: pl.DataFrame, con_respuesta: bool = True) -> tuple[np.ndarray, np.ndarray | None,
                                                                             np.ndarray | None, np.ndarray]:
        """(X, y, offset, filas_validas). X ya filtrada a las filas válidas."""
        n = df.height
        ok = np.ones(n, dtype=bool)
        bloques: dict[str, np.ndarray] = {}
        for p in self.spec.predictores:
            m, okp = self.columnas_predictor(df, p)
            bloques[p.col] = m
            ok &= okp
        cols = [np.ones((n, 1))]
        por_pred = {p.col: bloques[p.col] for p in self.spec.predictores}
        for t in self.terminos:
            if len(t.predictores) == 1:
                cols.append(por_pred[t.predictores[0]])
            else:
                a, b = por_pred[t.predictores[0]], por_pred[t.predictores[1]]
                cols.append(np.column_stack([a[:, i] * b[:, j] for i in range(a.shape[1]) for j in range(b.shape[1])]))
        X = np.column_stack(cols)
        y = None
        if con_respuesta:
            y, oky = self.respuesta(df)
            ok &= oky
        off = None
        if self.spec.exposicion:
            e = df[self.spec.exposicion].cast(pl.Float64).to_numpy().astype(float)
            oke = np.isfinite(e) & (e > 0)
            if np.any(np.isfinite(e) & (e <= 0)):
                raise NoAplica(f"La exposición «{self.spec.exposicion}» tiene valores ≤ 0.")
            ok &= oke
            off = np.log(np.where(oke, e, 1.0))[ok]
        X = X[ok]
        return X, (None if y is None else y[ok]), off, ok

    def respuesta(self, df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        col = self.spec.respuesta
        if self.tipo_resp == BINARIA:
            v = [None if x is None else etiqueta(x) for x in df[col].to_list()]
            ok = np.array([x is not None for x in v])
            y = np.array([1.0 if x == self.exito else 0.0 for x in v])
            return y, ok
        y = df[col].cast(pl.Float64).to_numpy().astype(float)
        return y, np.isfinite(y)


def filas_completas(df: pl.DataFrame, spec: SpecModelo) -> tuple[pl.DataFrame, int]:
    """Eliminación por filas completas en las columnas del modelo. Devuelve (df, filas descartadas)."""
    cols = spec.columnas
    sub = df.select(cols)
    cond = pl.lit(True)
    for c in cols:
        e = pl.col(c).is_not_null()
        if sub.schema[c] in (pl.Float32, pl.Float64):
            e = e & pl.col(c).is_finite()
        cond = cond & e
    limpio = df.with_row_index("__fila").filter(cond)
    return limpio, df.height - limpio.height


def define_la_respuesta(df: pl.DataFrame, col: str, respuesta: str) -> bool:
    """The answer is computed from this column (low = weight < 2500), or is the same figure in another unit: it would
    win over every other predictor and explain nothing. Also a category whose every value has one answer (state = denied,
    from state). Only checked with enough rows."""
    if df.schema[col] == pl.Utf8 and not (es_numerica(df, respuesta) and df[respuesta].n_unique() > 2):
        g = df.select(pl.col(col), pl.col(respuesta).alias("_y")).drop_nulls().group_by(col).agg(pl.len(), pl.col("_y").n_unique())
        return bool(g.height >= 2 and g["len"].sum() >= 30 and g["len"].mean() >= 5 and g["_y"].max() == 1)
    if not (es_numerica(df, col) and es_numerica(df, respuesta)) or df.schema[col] == pl.Boolean:
        return False
    d = df.select(pl.col(col).cast(pl.Float64).alias("a"), pl.col(respuesta).cast(pl.Float64).alias("y")).drop_nulls()
    a, y = d["a"].to_numpy(), d["y"].to_numpy()
    if len(a) < 30 or len(np.unique(a)) < 3:
        return False
    values = np.unique(y)
    if len(values) == 2:
        one, other = a[y == values[0]], a[y == values[1]]
        return bool(min(len(one), len(other)) >= 5 and (one.max() < other.min() or other.max() < one.min()))
    return bool(len(values) > 2 and a.std() > 0 and abs(np.corrcoef(a, y)[0, 1]) > 0.9999)


def candidatos_predictores(df: pl.DataFrame, respuesta: str, maximo: int) -> list[Predictor]:
    """Predictores para el modo automático cuando no se dan: columnas útiles, ordenadas por relación con la
    respuesta (|Spearman| en numéricas, η² en categóricas), como mucho `maximo`."""
    from ..stats.datos import columnas_peso

    pesos = set(columnas_peso(df))
    y = None
    if es_numerica(df, respuesta):
        y = df[respuesta].cast(pl.Float64).to_numpy().astype(float)
    else:
        vals = df[respuesta].cast(pl.String).to_list()
        primero = next((v for v in vals if v is not None), None)
        y = np.array([np.nan if v is None else float(v == primero) for v in vals])
    puntos: list[tuple[float, Predictor]] = []
    for c in df.columns:
        if c == respuesta or c in pesos or c.startswith("__") or es_fecha(df, c) or parece_id(df, c) \
                or define_la_respuesta(df, c, respuesta):
            continue
        s = df[c].drop_nulls()
        if s.n_unique() < 2 or s.len() < 0.5 * df.height:
            continue
        if es_numerica(df, c) and df.schema[c] != pl.Boolean:
            a = df[c].cast(pl.Float64).to_numpy().astype(float)
            ok = np.isfinite(a) & np.isfinite(y)
            if ok.sum() < 10:
                continue
            from scipy.stats import spearmanr

            r = spearmanr(a[ok], y[ok]).statistic
            puntos.append((0.0 if not math.isfinite(r) else abs(float(r)), Predictor(c, "numerica")))
        else:
            if s.n_unique() > MAX_NIVELES:
                continue
            g = df[c].cast(pl.String).to_numpy()
            ok = np.isfinite(y) & np.array([x is not None for x in g])
            if ok.sum() < 10:
                continue
            yy, gg = y[ok], g[ok]
            media = yy.mean()
            sst = ((yy - media) ** 2).sum()
            ssb = sum(((yy[gg == lv].mean() - media) ** 2) * (gg == lv).sum() for lv in np.unique(gg))
            puntos.append((math.sqrt(ssb / sst) if sst > 0 else 0.0, Predictor(c, "categorica")))
    puntos.sort(key=lambda t: -t[0])
    return [p for _, p in puntos[:maximo]]
