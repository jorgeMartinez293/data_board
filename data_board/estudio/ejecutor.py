"""Ejecuta los pasos aprobados de un estudio, en orden, con los motores que ya existen.

El código calcula y decide (qué prueba usar si fallan los supuestos, qué columnas no entran); Qwen solo redacta
(fase E2, a través de `Contexto.redactor`). Sin redactor, el estudio entero sale con los textos del código: así se
prueba que las cifras no dependen de Qwen.
"""

from __future__ import annotations

import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from ..modelos import Almacen
from ..modelos.motor import ejecutar_modelo
from ..modelos.resultado import ResultadoComparacion, ResultadoModelo
from ..profile import Dataset
from ..quality import quality_issues
from ..stats import Familia, ejecutar
from ..stats.resultado import ResultadoTest
from . import hallazgos as H
from .modelo import Estudio, Paso
from .plantillas import MAX_GRUPOS_SUPUESTOS, con_derivadas

N_PARAMETRICA = 30          # con ≥ 30 por grupo y asimetría moderada, la media ya es aproximadamente normal
ASIMETRIA_MAX = 1.0


@dataclass
class Contexto:
    """Lo que necesita el ejecutor además del estudio y los datos."""

    dataset: Dataset
    fichero: str = ""                 # nombre del CSV en uso
    datos: list[int] = field(default_factory=list)   # [tamaño, mtime_ns] del CSV en uso
    familia: Familia = field(default_factory=Familia)
    almacen: Almacen = field(default_factory=Almacen)
    vivos: dict[str, ResultadoTest] = field(default_factory=dict)   # resultados en memoria (con p BH al día)
    limpiar: Callable[[Estudio, Paso, Dataset], tuple[Dataset | None, str]] | None = None
    redactor: Any = None              # fase E2: .paso(estudio, paso, resultados) -> (texto, origen, verificacion)
    parar: threading.Event | None = None
    al_cambiar: Callable[[Estudio, Paso | None], None] | None = None
    derivadas: dict[str, dict] = field(default_factory=dict)   # columnas de calendario del estudio
    _df: tuple | None = None

    @property
    def df(self) -> pl.DataFrame:
        """Los datos en uso con las columnas de calendario del estudio (se calculan una vez por dataset)."""
        clave = (id(self.dataset), tuple(self.derivadas))
        if self._df is None or self._df[0] != clave:
            self._df = (clave, con_derivadas(self.dataset.df, self.derivadas))
        return self._df[1]


def reconstruir(e: Estudio, dataset: Dataset, **kw) -> Contexto:
    """Contexto de un estudio cargado de disco: la familia BH y los resultados vuelven a estar vivos."""
    ctx = Contexto(dataset=dataset, **kw)
    for clave, d in e.resultados.items():
        r = _desde_dict(d)
        ctx.vivos[clave] = r
        if r.estado == "ok" and r.p is not None and not d.get("_fuera_familia"):
            ctx.familia.resultados.append(r)
    if ctx.familia.resultados:
        ctx.familia.ajustar()
    return ctx


def _desde_dict(d: dict) -> ResultadoTest:
    if d.get("test") == "modelo":
        return ResultadoModelo.desde_dict(d)
    return ResultadoTest.desde_dict(d)


# ---------------------------------------------------------------------------------------------- bucle
def ejecutar_estudio(e: Estudio, ctx: Contexto, solo_uno: bool = False) -> Estudio:
    """Ejecuta pasos listos hasta acabar, hasta que se pida parar o (con `solo_uno`) tras un paso."""
    if e.estado in ("borrador", "descartado"):
        raise ValueError("El estudio no está aprobado.")
    e.estado = "en_curso"
    ctx.derivadas = e.derivadas
    _avisar(ctx, e, None)
    while True:
        if ctx.parar is not None and ctx.parar.is_set():
            e.estado = "parado"
            break
        p = e.siguiente()
        if p is None:
            if e.terminado():
                e.estado = "terminado"
            else:
                e.estado = "parado"     # algo falló o quedó desactualizado: el usuario decide
            break
        ejecutar_paso(e, p, ctx)
        if solo_uno:
            e.estado = "terminado" if e.terminado() else "parado"
            break
    _avisar(ctx, e, None)
    return e


def _avisar(ctx: Contexto, e: Estudio, p: Paso | None) -> None:
    e.actualizado = time.time()
    if ctx.al_cambiar is not None:
        ctx.al_cambiar(e, p)


def ejecutar_paso(e: Estudio, p: Paso, ctx: Contexto) -> Paso:
    p.estado, p.motivo, p.notas = "en_curso", "", [n for n in p.notas if n.startswith("Plan:")]
    _avisar(ctx, e, p)
    t0 = time.perf_counter()
    try:
        runner = _RUNNERS[p.tipo]
        resultados, extra = runner(e, p, ctx)
        p.claves = []
        for i, r in enumerate(resultados):
            clave = f"{p.id}.{i + 1}"
            ctx.vivos[clave] = r
            p.claves.append(clave)
        if extra.get("claves_previas"):
            p.claves += extra["claves_previas"]
        _volcar(e, ctx)
        todos = [ctx.vivos[c] for c in p.claves if c in ctx.vivos]
        p.extra = {k: v for k, v in extra.items() if k not in ("informe", "claves_previas")}
        p.hallazgo = "" if extra.get("omitido") else H.linea(p.tipo, p.titulo, todos, extra)
        p.texto, p.texto_origen, p.verificacion = H.texto_paso(p.tipo, todos, extra), "codigo", {}
        if p.tipo == "conclusiones":
            p.texto = extra.get("informe", "")
        if extra.get("omitido"):
            p.estado, p.motivo = "omitido", extra["omitido"]
        elif todos and all(getattr(r, "estado", "ok") != "ok" for r in todos) and p.tipo not in ("calidad",):
            p.estado = "no_aplica"
            p.motivo = "; ".join(sorted({getattr(r, "motivo", "") or "no aplica" for r in todos}))[:300]
        else:
            p.estado = "hecho"
        if ctx.redactor is not None and p.estado == "hecho":
            if hasattr(ctx.redactor, "vivos"):
                ctx.redactor.vivos = ctx.vivos      # el informe comprueba con todos los resultados del estudio
            try:
                texto, origen, verif = ctx.redactor.paso(e, p, todos)
                if texto:
                    p.texto, p.texto_origen, p.verificacion = texto, origen, verif or {}
            except Exception:  # noqa: BLE001, S110 — sin redacción se queda el texto del código
                pass
    except Exception as exc:  # noqa: BLE001 — un paso nunca rompe el estudio
        p.estado, p.motivo = "fallido", f"{type(exc).__name__}: {exc}"[:300]
        p.notas.append("Detalle técnico: " + traceback.format_exc(limit=3)[-400:])
    _refrescar(e, ctx, p)
    p.segundos = round(time.perf_counter() - t0, 2)
    p.huella = {"fichero": ctx.fichero, "datos": list(ctx.datos), "params": _hash(p.params)}
    _avisar(ctx, e, p)
    return p


def _volcar(e: Estudio, ctx: Contexto) -> None:
    """Los resultados vivos -> dicts del estudio (la p ajustada de los anteriores cambia al añadir contrastes)."""
    for clave, r in ctx.vivos.items():
        d = r.to_dict()
        if r not in ctx.familia.resultados:
            d["_fuera_familia"] = True
        e.resultados[clave] = d


def _refrescar(e: Estudio, ctx: Contexto, actual: Paso) -> None:
    """Cada contraste nuevo cambia las p corregidas (BH) de los anteriores: los textos del código de los pasos ya
    hechos se rehacen con las cifras al día. Un texto de Qwen se vuelve a verificar; si ya no cuadra, se cambia por el
    del código y se anota."""
    from ..stats import verificar

    for p in e.pasos:
        if p is actual or p.estado != "hecho" or not p.claves or p.tipo == "conclusiones":
            continue
        todos = [ctx.vivos[c] for c in p.claves if c in ctx.vivos]
        p.hallazgo = H.linea(p.tipo, p.titulo, todos, p.extra)
        codigo = H.texto_paso(p.tipo, todos, p.extra)
        if p.texto_origen == "codigo":
            p.texto = codigo
        elif p.texto:
            ok, raras = verificar(p.texto, todos, extra=[e.objetivo.texto, p.titulo])
            if not ok:
                p.texto, p.texto_origen = codigo, "codigo"
                p.verificacion = {"ok": False, "extrañas": raras, "desfasado": True}
                p.notas.append("El texto se rehízo: las p corregidas cambiaron al añadir más contrastes.")


def _hash(params: dict) -> str:
    import hashlib
    import json

    return hashlib.sha1(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()[:12]


def resultados_de(e: Estudio, ctx: Contexto, tipo: str) -> list[ResultadoTest]:
    """Los resultados vivos del último paso hecho de ese tipo."""
    for p in reversed(e.pasos):
        if p.tipo == tipo and p.estado == "hecho":
            return [ctx.vivos[c] for c in p.claves if c in ctx.vivos]
    return []


# ---------------------------------------------------------------------------------------------- pasos
def _calidad(e: Estudio, p: Paso, ctx: Contexto):
    avisos = quality_issues(ctx.dataset)
    return [], {"avisos": len(avisos), "lista": avisos, "excluidas": dict(e.excluidas)}


def _limpieza(e: Estudio, p: Paso, ctx: Contexto):
    if ctx.limpiar is None:
        return [], {"omitido": "No hay limpiador en este contexto (la limpieza se hace al abrir el CSV)."}
    nuevo, mensaje = ctx.limpiar(e, p, ctx.dataset)
    if nuevo is not None:
        ctx.dataset = nuevo
        p.notas.append("El CSV en uso pasa a ser la copia limpia: los pasos siguientes la usan.")
    return [], {"mensaje": mensaje or ("" if nuevo is None else "CSV limpiado.")}


def _stats(e: Estudio, p: Paso, ctx: Contexto, familia: bool = True):
    out = []
    for pet in p.params.get("peticiones") or []:
        if ctx.parar is not None and ctx.parar.is_set() and out:
            p.notas.append("Parado a mitad: el paso se repetirá al seguir.")
            break
        con_p = familia and pet.get("test") not in ("describir", "shapiro", "potencia", "stl")
        out.append(ejecutar(ctx.df, pet, familia=ctx.familia if con_p else None))
    return out, {"factores": list(p.params.get("factores") or [])}


def _supuestos(e: Estudio, p: Paso, ctx: Contexto):
    col, grupo = p.params["col"], p.params["grupo"]
    res, _ = _stats(e, p, ctx, familia=False)
    df = ctx.df.select(pl.col(col), pl.col(grupo)).drop_nulls()
    niveles = df[grupo].unique(maintain_order=True).to_list()
    normales, motivos = [], []
    from scipy.stats import skew

    for lv in niveles[:MAX_GRUPOS_SUPUESTOS]:
        sub = df.filter(pl.col(grupo) == lv)
        r = ejecutar(sub, {"test": "shapiro", "col": col}, familia=None)
        r.columnas["grupo"] = f"{grupo} = {lv}"
        res.append(r)
        n = sub.height
        a = sub[col].cast(pl.Float64).to_numpy()
        asim = float(skew(a)) if n > 2 and np.std(a) > 0 else 0.0
        ok_norm = r.estado == "ok" and r.p is not None and r.p >= r.alfa
        ok_tcl = n >= N_PARAMETRICA and abs(asim) < ASIMETRIA_MAX
        normales.append(ok_norm or ok_tcl)
        if not (ok_norm or ok_tcl):
            motivos.append(f"{lv} (n = {n}, asimetría {H.F.num(asim)})")
    parametrica = all(normales) and len(niveles) <= MAX_GRUPOS_SUPUESTOS
    lev = res[0] if res and res[0].test == "levene" else None
    var_iguales = bool(lev is not None and lev.estado == "ok" and lev.p is not None and lev.p >= lev.alfa)
    if parametrica:
        motivo = "Se usa la prueba paramétrica: todos los grupos son normales o grandes y poco asimétricos."
    else:
        motivo = ("Se usa la prueba no paramétrica: " + (", ".join(motivos) if motivos else
                                                         "demasiados grupos para comprobarlos") +
                  " no cumplen normalidad ni tamaño suficiente.")
    p.params["eleccion"] = {"parametrica": parametrica, "varianzas_iguales": var_iguales, "motivo": motivo}
    p.notas.append(motivo)
    return res, {"eleccion": motivo}


def _contraste(e: Estudio, p: Paso, ctx: Contexto):
    col, grupo, k = p.params["col"], p.params["grupo"], int(p.params.get("niveles") or 2)
    sup = next((q for q in e.pasos if q.tipo == "supuestos" and q.estado == "hecho"), None)
    if sup is None:
        elec = {"parametrica": False, "varianzas_iguales": False,
                "motivo": "Sin comprobar supuestos se usa la prueba no paramétrica, que no los necesita."}
    else:
        elec = sup.params.get("eleccion") or {}
    if k == 2:
        test = "t_welch" if elec.get("parametrica") else "mann_whitney"
        pet = {"test": test, "col": col, "grupo": grupo}
    else:
        test = "anova" if elec.get("parametrica") else "kruskal"
        pet = {"test": test, "col": col, "grupo": grupo}
        if test == "anova":
            pet["varianzas_iguales"] = bool(elec.get("varianzas_iguales"))
    p.params["peticiones"] = [pet]
    p.notas.append(f"Prueba elegida por el código: {test}. {elec.get('motivo', '')}".strip())
    r = ejecutar(ctx.df, pet, familia=ctx.familia)
    return [r], {"eleccion": elec.get("motivo", "")}


def _modelo(e: Estudio, p: Paso, ctx: Contexto):
    pet = {**(p.params.get("peticion") or {}), **({"derivadas": ctx.derivadas} if ctx.derivadas else {})}
    r = ejecutar_modelo(ctx.df, pet, familia=ctx.familia, almacen=ctx.almacen)
    if isinstance(r, ResultadoComparacion):       # no debería pasar: el estudio no compara
        r = r.candidatos[0] if r.candidatos else r
    return [r], {}


def _del_modelo(e: Estudio, p: Paso, ctx: Contexto):
    """Diagnóstico y predicción no calculan nada nuevo: leen el resultado del modelo del que dependen."""
    for d in p.depende_de:
        q = e.paso(d)
        if q.tipo == "modelo" and q.estado == "hecho" and q.claves:
            return [], {"claves_previas": [q.claves[0]]}
    return [], {"omitido": "No hay modelo del que leer."}


def _conclusiones(e: Estudio, p: Paso, ctx: Contexto):
    from .informe import informe_codigo

    return [], {"informe": informe_codigo(e)}


_RUNNERS: dict[str, Callable] = {
    "calidad": _calidad, "limpieza": _limpieza, "respuesta": _stats, "distribuciones": _stats, "cribado": _stats,
    "matriz": _stats, "grupos": _stats, "serie": _stats, "relacion": _stats, "potencia": _stats,
    "supuestos": _supuestos, "contraste": _contraste, "modelo": _modelo, "diagnostico": _del_modelo,
    "prediccion": _del_modelo, "conclusiones": _conclusiones,
}
