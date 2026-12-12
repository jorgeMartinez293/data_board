"""Piezas comunes a todos los tests: petición, hipótesis, supuestos, conclusión."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import stats

from . import formato as F
from .datos import MUESTRA_NORMALIDAD, Contexto, muestra
from .resultado import AMARILLO, ROJO, VERDE, ResultadoTest, Supuesto

ALTERNATIVAS = {"bilateral": "two-sided", "mayor": "greater", "menor": "less"}
SIMBOLO_H1 = {"bilateral": "≠", "mayor": ">", "menor": "<"}
SIMBOLO_H0 = {"bilateral": "=", "mayor": "≤", "menor": "≥"}


@dataclass
class Peticion:
    """El bloque [STATS] que emite Qwen, ya validado. Solo `test` es obligatorio; cada test usa sus campos."""

    test: str
    col: str | None = None  # variable principal (numérica o categórica según el test)
    col2: str | None = None  # segunda variable (correlación, chi², pareados en formato ancho)
    grupo: str | None = None  # columna que define los grupos o las mediciones
    sujeto: str | None = None  # columna de sujeto (pareados en formato largo)
    cols: list[str] = field(default_factory=list)  # varias columnas (Friedman ancho, matriz de correlación)
    fecha: str | None = None  # columna de fecha (series)
    valor_h0: float | None = None  # valor de la hipótesis nula (una muestra, proporción, varianza)
    alternativa: str = "bilateral"  # bilateral | mayor | menor
    alfa: float = 0.05
    distribucion: str | None = None  # bondad de ajuste a una distribución concreta
    exito: str | None = None  # nivel que cuenta como «éxito» en proporciones
    periodo: int | None = None  # periodo estacional (series)
    retardos: int | None = None  # ACF/PACF
    referencia: str | None = None  # potencia: t | anova | proporciones | correlacion | t_pareada
    efecto: float | None = None  # potencia: efecto supuesto (d, f, h o r)
    potencia: float = 0.8
    grupos_k: int | None = None  # potencia ANOVA: número de grupos
    varianzas_iguales: bool = False  # t de Student clásica en lugar de Welch
    pregunta: str = ""

    @classmethod
    def desde(cls, d: dict[str, Any]) -> "Peticion":
        campos = {k: v for k, v in d.items() if k in cls.__dataclass_fields__ and v is not None}
        p = cls(**campos)
        if p.alternativa not in ALTERNATIVAS:
            p.alternativa = "bilateral"
        if not (0 < p.alfa < 0.5):
            p.alfa = 0.05
        return p

    @property
    def alt(self) -> str:
        return ALTERNATIVAS[self.alternativa]


def nuevo(pet: Peticion, ctx: Contexto, **kw: Any) -> ResultadoTest:
    r = ResultadoTest(test=pet.test, pregunta=pet.pregunta, alfa=pet.alfa, **kw)
    r.parametros = {k: v for k, v in {"alternativa": pet.alternativa, "valor_h0": pet.valor_h0}.items()
                    if v is not None}
    r.avisos.extend(ctx.avisos)
    r.datos = {"fichero_hash": ctx.fichero_hash, "n_total": ctx.n_filas}
    return r


def hipotesis(r: ResultadoTest, h0: str, h1: str) -> None:
    r.hipotesis = {"h0": h0, "h1": h1}
    r.texto["hipotesis"] = f"H0: {h0} · H1: {h1}"


def hip_alt(r: ResultadoTest, pet: Peticion, izq: str, der: str) -> None:
    """Hipótesis de comparación con la alternativa pedida: «izq = der» frente a «izq ≠/>/< der»."""
    hipotesis(r, f"{izq} {SIMBOLO_H0[pet.alternativa] if pet.alternativa != 'bilateral' else '='} {der}",
              f"{izq} {SIMBOLO_H1[pet.alternativa]} {der}")


def estadistico(r: ResultadoTest, nombre: str, valor: float, gl: Any = None, p: float | None = None) -> None:
    r.estadistico = {"nombre": nombre, "valor": float(valor)}
    if gl is not None:
        r.estadistico["gl"] = gl
    if p is not None:
        r.p = float(p)
    gl_txt = ""
    if gl is not None:
        gl_txt = "(" + "; ".join(F.num(g, 4) for g in (gl if isinstance(gl, (list, tuple)) else [gl])) + ")"
    r.texto["estadistico"] = f"{nombre}{gl_txt} = {F.num(valor, 3)}"
    if r.p is not None:
        r.texto["p"] = F.p(r.p)


def muestra_info(r: ResultadoTest, usados: int, metodo: str | None, seed: int | None, nulos: int) -> None:
    r.datos.update({"n_usado": int(usados), "nulos_excluidos": int(nulos)})
    if metodo:
        r.datos.update({"metodo": metodo, "semilla": seed})
    r.texto["n"] = F.n(r.datos["n_total"] - nulos, usados) if metodo else F.n(usados)
    if metodo:
        r.texto["n"] += f" ({metodo})"
    if nulos:
        excl = nulos / max(r.datos["n_total"], 1)
        r.texto["nulos"] = f"{F.num(nulos)} filas excluidas por nulos ({F.num(100 * excl, 2)} %)"
        if excl > 0.05:
            r.supuestos.append(Supuesto("casos completos representativos", AMARILLO,
                                        f"Se excluye el {F.num(100 * excl, 2)} % de las filas por nulos; sin "
                                        "imputar, el resultado vale si faltan al azar."))


def normalidad(muestras: list[np.ndarray], nombres: list[str], seed: int, *, que: str = "normalidad",
               n_tcl: int = 30) -> Supuesto:
    """Semáforo de normalidad por grupo (Shapiro-Wilk sobre como mucho 5000 datos).

    verde: ningún grupo la rechaza; amarillo: se rechaza pero todos los grupos tienen n ≥ n_tcl (el teorema
    central del límite protege a las medias) o n es tan grande que Shapiro detecta desviaciones triviales;
    rojo: se rechaza en un grupo pequeño."""
    malos, pequenos = [], []
    for i, (m, nom) in enumerate(zip(muestras, nombres)):
        if len(m) < 3 or np.ptp(m) == 0:
            continue
        mm, _ = muestra(m, MUESTRA_NORMALIDAD, seed + 101 * i)
        pv = stats.shapiro(mm).pvalue
        if pv < 0.05:
            malos.append(f"{nom} ({F.p(pv)})")
            if len(m) < n_tcl:
                pequenos.append(nom)
    if not malos:
        return Supuesto(que, VERDE, "Shapiro-Wilk no la rechaza en ningún grupo.")
    det = "Shapiro-Wilk la rechaza en " + ", ".join(malos)
    if pequenos:
        return Supuesto(que, ROJO, det + f"; con n < {n_tcl} el test puede no ser fiable.")
    return Supuesto(que, AMARILLO, det + f", pero todos los grupos tienen n ≥ {n_tcl} (teorema central del límite).")


def concluir(r: ResultadoTest, plantilla: str, si_rechaza: str, si_no: str) -> None:
    """Conclusión con frase de respaldo (la que se usa si la redacción de Qwen no pasa el verificador)."""
    pv = r.p_usado
    if pv is None:
        r.conclusion = {"rechaza_h0": None, "plantilla": plantilla, "frase": si_no}
        return
    rechaza = pv < r.alfa
    p_txt = F.p(pv)
    nivel = F.num(r.alfa)
    frase = (si_rechaza if rechaza else si_no).format(**{**r.texto, "p": p_txt, "alfa": nivel})
    r.conclusion = {"rechaza_h0": bool(rechaza), "plantilla": plantilla + ("_rechaza" if rechaza else "_no_rechaza"),
                    "frase": frase}


def aviso_n_grande(r: ResultadoTest, n: int) -> None:
    if n > 10_000 and r.efecto is not None and r.efecto.magnitud in ("despreciable", "pequeño"):
        r.avisos.append("n muy grande: con tantos datos casi cualquier diferencia es significativa; "
                        f"el efecto es {r.efecto.magnitud}.")


def finito(x: float) -> bool:
    return x is not None and math.isfinite(x)
