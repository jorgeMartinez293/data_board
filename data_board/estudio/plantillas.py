"""Del objetivo al plan: catálogo cerrado de pasos y una plantilla por tipo de objetivo.

Todo aquí es determinista: el mismo objetivo sobre el mismo CSV da siempre el mismo plan. Qwen no crea pasos ni
parámetros; como mucho redacta títulos y motivos (etapa 9, fase E2) y propone pasos de este mismo catálogo.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from ..modelos.diseno import (
    MAX_NIVELES,
    candidatos_predictores,
    parece_id,
    tipo_respuesta,
)
from ..stats.datos import columnas_peso, es_fecha, es_numerica
from ..stats.errores import NoAplica
from .modelo import TIPOS_OBJETIVO, Estudio, Objetivo, Paso

MAX_FACTORES = 12        # cribado: como mucho 12 factores (decisión 8 del plan)
MAX_PASOS = 10
MAX_GRUPOS_SUPUESTOS = 6
REDUNDANTE = 0.98        # |ρ de Spearman| con la respuesta a partir del cual una columna es la misma magnitud
MAX_DESCRIBIR = 6        # objetivo «describir»: columnas numéricas que se describen
MAX_MATRIZ = 8


@dataclass(frozen=True)
class TipoPaso:
    id: str
    titulo: str          # título por defecto (Qwen puede redactar otro)
    por_que: str         # motivo por defecto
    motor: str           # qué usa, para la tarjeta


CATALOGO: dict[str, TipoPaso] = {t.id: t for t in [
    TipoPaso("calidad", "Revisar la calidad de los datos", "Saber qué problemas del CSV pueden afectar al resultado.",
             "revisión automática del CSV"),
    TipoPaso("limpieza", "Limpiar el CSV", "Corregir errores mecánicos antes de calcular nada.",
             "arreglos propuestos + aprobación"),
    TipoPaso("respuesta", "Cómo es la variable", "Conocer su centro, dispersión y forma antes de explicarla.",
             "descripción + normalidad"),
    TipoPaso("distribuciones", "Cómo es cada variable", "Ver centro, dispersión y forma de las columnas numéricas.",
             "descripción"),
    TipoPaso("cribado", "Qué factores se relacionan con la variable",
             "Medir uno a uno cuánto se relaciona cada factor, con p corregida por hacer muchos contrastes.",
             "un contraste por factor + Benjamini-Hochberg"),
    TipoPaso("matriz", "Qué variables van juntas", "Ver de un vistazo las correlaciones entre numéricas.",
             "matriz de correlación"),
    TipoPaso("grupos", "Diferencias entre grupos", "Comprobar si las numéricas cambian entre los grupos principales.",
             "Kruskal-Wallis"),
    TipoPaso("serie", "Evolución en el tiempo", "Separar tendencia, estacionalidad y memoria de la serie.",
             "STL + estacionariedad + autocorrelación"),
    TipoPaso("supuestos", "Comprobar supuestos", "Decidir si se puede usar la prueba paramétrica.",
             "normalidad por grupo + varianzas"),
    TipoPaso("contraste", "Contrastar la diferencia", "Responder si la diferencia entre grupos es real.",
             "t de Welch / ANOVA, o Mann-Whitney / Kruskal-Wallis"),
    TipoPaso("potencia", "Qué diferencia se podía detectar",
             "Saber qué efecto mínimo detectan estos datos, para leer bien un resultado no significativo.",
             "efecto mínimo detectable"),
    TipoPaso("relacion", "Relación entre las dos variables", "Medir si van juntas y con qué fuerza.",
             "Pearson y Spearman, Kruskal-Wallis o χ²"),
    TipoPaso("modelo", "Modelo", "Cuantificar el efecto de cada factor a la vez y comprobar cómo predice.",
             "modelo automático validado con datos no vistos"),
    TipoPaso("diagnostico", "¿Es fiable el modelo?", "Revisar residuos, supuestos y sobreajuste.",
             "diagnóstico del modelo"),
    TipoPaso("prediccion", "Predicción", "Dar el valor esperado con su intervalo.", "predicción con bandas 80/95 %"),
    TipoPaso("conclusiones", "Conclusiones", "Reunir lo que dice cada paso, con sus cifras.", "informe"),
]}


class ObjetivoInvalido(ValueError):
    """El objetivo no se puede estudiar tal cual. `candidatos`: columnas entre las que el usuario puede elegir."""

    def __init__(self, motivo: str, candidatos: list[str] | None = None, campo: str = "respuesta"):
        super().__init__(motivo)
        self.motivo, self.candidatos, self.campo = motivo, candidatos or [], campo


# ---------------------------------------------------------------------------------------------- columnas
def _categorica(df: pl.DataFrame, c: str) -> bool:
    return not es_numerica(df, c) or df.schema[c] == pl.Boolean


def _niveles(df: pl.DataFrame, c: str) -> int:
    return int(df[c].drop_nulls().n_unique())


def fechas(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if es_fecha(df, c)]


def modelable(df: pl.DataFrame, c: str) -> bool:
    try:
        tipo_respuesta(df, c)
        return True
    except NoAplica:
        return False


def candidatos_respuesta(df: pl.DataFrame, n: int = 4) -> list[str]:
    """Columnas que se pueden estudiar como respuesta, de más a menos probables: numéricas que no son ids, pesos ni
    constantes (con más valores distintos primero), luego binarias."""
    pesos = set(columnas_peso(df))
    nums, bins = [], []
    for c in df.columns:
        if c in pesos or c.startswith("__") or es_fecha(df, c) or parece_id(df, c) or _niveles(df, c) < 2:
            continue
        if es_numerica(df, c) and df.schema[c] != pl.Boolean and _niveles(df, c) > 2:
            nums.append((-_niveles(df, c), df.columns.index(c), c))
        elif _niveles(df, c) == 2:
            bins.append(c)
    return ([c for *_, c in sorted(nums)] + bins)[:n]


def excluidas(df: pl.DataFrame, obj: Objetivo) -> dict[str, str]:
    """Columnas que el estudio no usa como factor, con el motivo (se enseñan en el paso de calidad)."""
    out: dict[str, str] = {}
    pesos = set(columnas_peso(df))
    y = None
    if obj.respuesta and es_numerica(df, obj.respuesta):
        y = df[obj.respuesta].cast(pl.Float64).to_numpy().astype(float)
    for c in df.columns:
        if c in (obj.respuesta, obj.grupo, obj.otra, obj.fecha) or c.startswith("__"):
            continue
        s = df[c].drop_nulls()
        if c in pesos:
            out[c] = "parece un peso muestral"
        elif es_fecha(df, c):
            continue                               # las fechas no son factores; no hace falta decirlo
        elif parece_id(df, c):
            out[c] = "parece un identificador"
        elif s.n_unique() < 2:
            out[c] = "es constante"
        elif s.len() < 0.5 * df.height:
            out[c] = "le faltan más de la mitad de los valores"
        elif y is not None and es_numerica(df, c) and df.schema[c] != pl.Boolean:
            a = df[c].cast(pl.Float64).to_numpy().astype(float)
            ok = np.isfinite(a) & np.isfinite(y)
            if ok.sum() >= 10:
                from scipy.stats import spearmanr

                r = spearmanr(a[ok], y[ok]).statistic
                if math.isfinite(r) and abs(r) >= REDUNDANTE:
                    out[c] = f"es casi la misma magnitud que «{obj.respuesta}» (ρ = {r:.3f})".replace(".", ",")
        elif _categorica(df, c) and s.n_unique() > MAX_NIVELES:
            out[c] = f"tiene demasiadas categorías ({s.n_unique()})"
    return out


def factores(df: pl.DataFrame, obj: Objetivo, fuera: dict[str, str]) -> list[str]:
    """Los factores del cribado: los que nombró el usuario o, si no, los candidatos que ordena el motor de modelos
    (relación con la respuesta), sin los excluidos. Como mucho MAX_FACTORES."""
    if obj.factores:
        return [c for c in obj.factores if c in df.columns and c != obj.respuesta][:MAX_FACTORES]
    cand = candidatos_predictores(df, obj.respuesta, MAX_FACTORES + len(fuera))
    return [p.col for p in cand if p.col not in fuera][:MAX_FACTORES]


# ---------------------------------------------------------------------------------------------- calendario
_DIAS = ["1 lunes", "2 martes", "3 miércoles", "4 jueves", "5 viernes", "6 sábado", "7 domingo"]


def calendario(df: pl.DataFrame, fecha: str) -> dict[str, dict]:
    """Columnas de calendario que se derivan de la fecha para explicar la respuesta (la hora del día, el día de la
    semana, el mes), según la frecuencia de los datos. Son categóricas: la hora 23 no es «23 veces» la hora 1."""
    s = df[fecha].drop_nulls().unique().sort()
    if s.len() < 10:
        return {}
    if s.dtype == pl.Date:
        s = s.cast(pl.Datetime)
    difs = s.diff().drop_nulls().dt.total_seconds()
    paso = float(difs.median())
    span = float((s.max() - s.min()).total_seconds())
    tipos = []
    if paso < 0.9 * 86400:
        tipos += ["hora", "dia_semana"]
    elif paso < 1.5 * 86400:
        tipos += ["dia_semana"]
    if paso < 40 * 86400 and span >= 300 * 86400:
        tipos.append("mes")
    out = {}
    for t in tipos:
        nombre = t if t not in df.columns else f"{t}_{fecha}"
        out[nombre] = {"fecha": fecha, "tipo": t}
    return out


def con_derivadas(df: pl.DataFrame, derivadas: dict[str, dict]) -> pl.DataFrame:
    if not derivadas:
        return df
    exprs = []
    for nombre, d in derivadas.items():
        c = pl.col(d["fecha"])
        if d["tipo"] == "hora":
            e = c.dt.hour().cast(pl.String).str.zfill(2)
        elif d["tipo"] == "dia_semana":
            e = c.dt.weekday().map_elements(lambda w: _DIAS[w - 1], return_dtype=pl.String)
        else:
            e = c.dt.month().cast(pl.String).str.zfill(2)
        exprs.append(e.alias(nombre))
    return df.with_columns(exprs)


def determinadas(df: pl.DataFrame, cols: list[str], max_niveles: int = 60) -> dict[str, str]:
    """Columnas que son función exacta de otra más fina (p. ej. «festivo» cuando es sábado/domingo de
    «dia_semana»): juntas en un modelo son redundantes. Devuelve {la que sobra: la que la determina}."""
    pocas = [c for c in cols if c in df.columns and 1 < df[c].n_unique() <= max_niveles]
    out: dict[str, str] = {}
    for a in pocas:
        for b in pocas:
            if a == b or b in out or a in out or df[b].n_unique() >= df[a].n_unique():
                continue
            sub = df.select(pl.col(a), pl.col(b)).drop_nulls()
            if sub.height and int(sub.group_by(a).agg(pl.col(b).n_unique().alias("k"))["k"].max()) == 1:
                out[b] = a
    return out


# ---------------------------------------------------------------------------------------------- objetivo
def validar_objetivo(d: dict[str, Any] | Objetivo, df: pl.DataFrame) -> Objetivo:
    """Comprueba el objetivo contra el CSV y completa lo obvio. Lanza ObjetivoInvalido con candidatos si falta o no
    vale la respuesta (la tarjeta enseña entonces una elección cerrada: nunca se adivina)."""
    obj = d if isinstance(d, Objetivo) else Objetivo.from_dict(d)
    cols = df.columns
    if obj.tipo not in TIPOS_OBJETIVO:
        raise ObjetivoInvalido(f"Tipo de estudio desconocido «{obj.tipo}».", list(TIPOS_OBJETIVO), "tipo")
    for k in ("respuesta", "grupo", "otra", "fecha"):
        v = getattr(obj, k)
        if v is not None and v not in cols:
            if k == "respuesta":
                raise ObjetivoInvalido(f"No hay ninguna columna «{v}».", candidatos_respuesta(df))
            setattr(obj, k, None)
    obj.factores = [c for c in obj.factores if c in cols and c not in (obj.respuesta, obj.fecha)]
    if obj.fecha and not es_fecha(df, obj.fecha):
        obj.fecha = None
    if obj.tipo == "describir":
        return obj
    if not obj.respuesta:
        raise ObjetivoInvalido("¿Qué variable quieres estudiar?", candidatos_respuesta(df))
    r = obj.respuesta
    if es_fecha(df, r) or parece_id(df, r):
        raise ObjetivoInvalido(f"«{r}» es una fecha o un identificador: no se puede estudiar como respuesta.",
                               candidatos_respuesta(df))
    if obj.tipo in ("explicar", "predecir") and not modelable(df, r):
        raise ObjetivoInvalido(f"«{r}» no es numérica ni tiene dos valores: no se puede modelar.",
                               candidatos_respuesta(df))
    if obj.tipo == "comparar":
        if not es_numerica(df, r) or df.schema[r] == pl.Boolean:
            raise ObjetivoInvalido(f"Para comparar grupos, «{r}» tiene que ser numérica.", candidatos_respuesta(df))
        cats = [c for c in cols if c != r and _categorica(df, c) and 2 <= _niveles(df, c) <= MAX_NIVELES
                and not parece_id(df, c)]
        cats += [c for c in cols if c != r and c not in cats and es_numerica(df, c) and 2 <= _niveles(df, c) <= 6]
        if not obj.grupo or obj.grupo not in cats:
            raise ObjetivoInvalido("¿Entre qué grupos quieres comparar?", cats[:6], "grupo")
    if obj.tipo == "relacionar" and (not obj.otra or obj.otra == r):
        otras = [c for c in candidatos_respuesta(df, 8) if c != r]
        raise ObjetivoInvalido(f"¿Con qué variable quieres relacionar «{r}»?", otras[:6], "otra")
    if obj.tipo in ("explicar", "predecir") and not obj.fecha:
        fs = fechas(df)
        if len(fs) == 1:              # una sola fecha: se usa para ver la evolución (y, si se predice, el futuro)
            obj.fecha = fs[0]
    return obj


# ---------------------------------------------------------------------------------------------- plantillas
def _peticion_factor(df: pl.DataFrame, resp: str, f: str, binaria: bool) -> dict:
    cat = _categorica(df, f)
    if binaria:
        return ({"test": "chi2", "col": f, "col2": resp} if cat else {"test": "mann_whitney", "col": f, "grupo": resp})
    if not cat:
        return {"test": "spearman", "col": f, "col2": resp}
    return ({"test": "mann_whitney", "col": resp, "grupo": f} if _niveles(df, f) == 2
            else {"test": "kruskal", "col": resp, "grupo": f})


def _paso(tipo: str, params: dict | None = None, deps: list[str] | None = None, **kw) -> Paso:
    t = CATALOGO[tipo]
    return Paso(id="", tipo=tipo, titulo=kw.pop("titulo", t.titulo), por_que=kw.pop("por_que", t.por_que),
                params=params or {}, depende_de=deps or [], **kw)


class _Plan:
    """Ayuda para encadenar pasos con ids p1, p2…"""

    def __init__(self):
        self.pasos: list[Paso] = []

    def add(self, p: Paso) -> str:
        p.id = f"p{len(self.pasos) + 1}"
        self.pasos.append(p)
        return p.id


def construir(obj: Objetivo, df: pl.DataFrame, id_: str = "e1", limpieza_pendiente: bool = False,
              titulo: str = "") -> Estudio:
    """El plan de un objetivo ya validado (`validar_objetivo`)."""
    derivadas = calendario(df, obj.fecha) if obj.tipo == "explicar" and obj.fecha else {}
    df = con_derivadas(df, derivadas)
    fuera = excluidas(df, obj)
    pl_ = _Plan()
    base = pl_.add(_paso("calidad", {"excluidas": list(fuera)}))
    if limpieza_pendiente:
        base = pl_.add(_paso("limpieza", deps=[base]))
    r, tipo = obj.respuesta, obj.tipo

    if tipo == "describir":
        nums = [c for c in df.columns if es_numerica(df, c) and df.schema[c] != pl.Boolean and c not in fuera
                and not es_fecha(df, c)]
        if nums:
            pl_.add(_paso("distribuciones", {"peticiones": [{"test": "describir", "col": c}
                                                             for c in nums[:MAX_DESCRIBIR]]}, [base]))
        if len(nums) >= 3:
            pl_.add(_paso("matriz", {"peticiones": [{"test": "matriz_correlacion", "cols": nums[:MAX_MATRIZ]}]},
                          [base]))
        cats = [c for c in df.columns if _categorica(df, c) and 2 <= _niveles(df, c) <= 8 and c not in fuera]
        if cats and nums:
            g = cats[0]
            pl_.add(_paso("grupos", {"peticiones": [_peticion_factor(df, c, g, False) for c in nums[:3]]}, [base],
                          titulo=f"Diferencias por {g}"))
        if obj.fecha is None and len(fechas(df)) == 1 and nums:
            obj.fecha = fechas(df)[0]
        if obj.fecha and nums:
            pl_.add(_paso("serie", {"peticiones": _serie(nums[0], obj.fecha)}, [base],
                          titulo=f"Evolución de {nums[0]} en el tiempo"))

    elif tipo in ("explicar", "predecir"):
        binaria = tipo_respuesta(df, r) == "binaria"
        p_resp = pl_.add(_paso("respuesta", {"peticiones": _peticiones_respuesta(df, r)}, [base],
                               titulo=f"Cómo es {r}"))
        facs = factores(df, obj, fuera)
        p_crib = None
        if facs and not (tipo == "predecir" and obj.fecha):
            p_crib = pl_.add(_paso("cribado", {"factores": facs, "peticiones": [_peticion_factor(df, r, f, binaria)
                                                                                for f in facs]},
                                   [base], titulo=f"Qué se relaciona con {r}"))
        if obj.fecha and not binaria:
            pl_.add(_paso("serie", {"peticiones": _serie(r, obj.fecha)}, [base], titulo=f"Evolución de {r}"))
        pet: dict[str, Any] = {"accion": "ajustar", "respuesta": r}
        if tipo == "predecir" and obj.fecha and not binaria:
            pet["fecha"] = obj.fecha
            if obj.horizonte:
                pet["prediccion"] = {"horizonte": int(obj.horizonte)}
            if obj.factores:
                pet["predictores"] = [{"col": c} for c in obj.factores]
        quitar: dict[str, str] = {}
        if facs and "fecha" not in pet:
            quitar = determinadas(df, facs)
            pet["predictores"] = [{"col": c} for c in facs if c not in quitar]
        deps = [d for d in (p_crib or p_resp,) if d]
        p_mod = pl_.add(_paso("modelo", {"peticion": pet}, deps,
                              titulo=("Modelo de predicción" if tipo == "predecir" else "Qué influye y cuánto")))
        for b, a in quitar.items():
            pl_.pasos[-1].notas.append(f"Plan: «{b}» no entra en el modelo porque «{a}» ya la determina "
                                       "(juntas serían redundantes).")
        pl_.add(_paso("diagnostico", {}, [p_mod]))
        if "fecha" in pet:
            pl_.add(_paso("prediccion", {}, [p_mod], titulo=f"Predicción de {r}"))

    elif tipo == "comparar":
        g = obj.grupo
        k = _niveles(df, g)
        pl_.add(_paso("respuesta", {"peticiones": [{"test": "describir", "col": r}]}, [base], titulo=f"Cómo es {r}"))
        p_sup = pl_.add(_paso("supuestos", {"col": r, "grupo": g, "peticiones": [{"test": "levene", "col": r,
                                                                                  "grupo": g}]}, [base]))
        p_con = pl_.add(_paso("contraste", {"col": r, "grupo": g, "niveles": k}, [p_sup],
                              titulo=f"¿Difiere {r} entre {g}?"))
        pl_.add(_paso("potencia", {"peticiones": [{"test": "potencia", "referencia": "t" if k == 2 else "anova",
                                                   "col": r, "grupo": g}]}, [p_con]))

    elif tipo == "relacionar":
        o = obj.otra
        p1 = pl_.add(_paso("respuesta", {"peticiones": _peticiones_respuesta(df, r, normalidad=False)}, [base],
                           titulo=f"Cómo es {r}"))
        p2 = pl_.add(_paso("respuesta", {"peticiones": _peticiones_respuesta(df, o, normalidad=False)}, [base],
                           titulo=f"Cómo es {o}"))
        pl_.add(_paso("relacion", {"peticiones": _peticiones_relacion(df, r, o)}, [p1, p2],
                      titulo=f"Relación entre {r} y {o}"))
        if modelable(df, r):
            p_mod = pl_.add(_paso("modelo", {"peticion": {"accion": "ajustar", "respuesta": r,
                                                          "predictores": [{"col": o}]}}, [p1, p2],
                                  titulo=f"Cuánto cambia {r} con {o}"))
            pl_.add(_paso("diagnostico", {}, [p_mod]))

    pl_.add(_paso("conclusiones"))
    e = Estudio(id=id_, objetivo=obj, pasos=pl_.pasos[:MAX_PASOS - 1] + [pl_.pasos[-1]] if len(pl_.pasos) > MAX_PASOS
                else pl_.pasos, excluidas=fuera, derivadas=derivadas, titulo=titulo or titulo_por_defecto(obj))
    if derivadas:
        e.pasos[0].notas.append("Plan: de «" + obj.fecha + "» se sacan " + ", ".join(derivadas) +
                                " para ver si el momento influye.")
    e.validar()
    return e


def _peticiones_respuesta(df: pl.DataFrame, col: str, normalidad: bool = True) -> list[dict]:
    if not es_numerica(df, col) or df.schema[col] == pl.Boolean or _niveles(df, col) <= 2:
        return [{"test": "describir", "col": col}] if es_numerica(df, col) else []
    out = [{"test": "describir", "col": col}]
    if normalidad:
        out.append({"test": "shapiro", "col": col})
    return out


def _peticiones_relacion(df: pl.DataFrame, a: str, b: str) -> list[dict]:
    ca, cb = _categorica(df, a), _categorica(df, b)
    if not ca and not cb:
        return [{"test": "pearson", "col": a, "col2": b}, {"test": "spearman", "col": a, "col2": b}]
    if ca and cb:
        return [{"test": "chi2", "col": a, "col2": b}]
    num, cat = (b, a) if ca else (a, b)
    return [{"test": "mann_whitney" if _niveles(df, cat) == 2 else "kruskal", "col": num, "grupo": cat}]


def _serie(col: str, fecha: str) -> list[dict]:
    return [{"test": t, "col": col, "fecha": fecha} for t in ("stl", "estacionariedad", "autocorrelacion")]


def titulo_por_defecto(obj: Objetivo) -> str:
    r = obj.respuesta or ""
    return {"describir": "Descripción del CSV", "explicar": f"Qué mueve {r}", "predecir": f"Predicción de {r}",
            "comparar": f"{r} según {obj.grupo}", "relacionar": f"{r} y {obj.otra}"}[obj.tipo]


# ---------------------------------------------------------------------------------------------- para la tarjeta
_NOMBRES = {"describir": "descripción", "shapiro": "Shapiro-Wilk", "spearman": "Spearman", "pearson": "Pearson",
            "kruskal": "Kruskal-Wallis", "mann_whitney": "Mann-Whitney", "chi2": "χ²", "levene": "Levene",
            "matriz_correlacion": "matriz de correlación", "stl": "STL", "estacionariedad": "ADF + KPSS",
            "autocorrelacion": "autocorrelación", "potencia": "efecto mínimo detectable"}


def motor_texto(p: Paso) -> str:
    """«Spearman × 5, Kruskal-Wallis × 2» (lo que se enseña en gris en la tarjeta)."""
    pets = p.params.get("peticiones") or []
    if pets:
        cuenta: dict[str, int] = {}
        for q in pets:
            n = _NOMBRES.get(q.get("test"), q.get("test"))
            cuenta[n] = cuenta.get(n, 0) + 1
        texto = ", ".join(n if c == 1 else f"{n} × {c}" for n, c in cuenta.items())
        if p.tipo == "supuestos":
            texto += " + normalidad por grupo"
        return texto
    if p.tipo == "modelo":
        pet = p.params.get("peticion") or {}
        if pet.get("fecha"):
            return "auto.arima o regresión dinámica, validación rolling"
        return "modelo automático (tipo por la respuesta, selección por AIC), validación cruzada"
    return CATALOGO[p.tipo].motor


def estimar_segundos(e: Estudio, df: pl.DataFrame) -> int:
    """Estimación gruesa para la tarjeta. Lo caro es el modelo de series con estación larga."""
    total = 0.0
    n = df.height
    for p in e.activos():
        total += 0.4 * len(p.params.get("peticiones") or []) * (1 + n / 50_000)
        pet = p.params.get("peticion") or {}
        if p.tipo == "modelo":
            total += 200 if pet.get("fecha") and n > 1000 else (60 if pet.get("fecha") else 5 + n / 20_000)
    return round(total)
