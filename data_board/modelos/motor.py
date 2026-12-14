"""Punto de entrada del motor de modelos: bloque [MODELO] → `ResultadoModelo`.

    from data_board.modelos import ejecutar_modelo, Almacen
    alm = Almacen()
    r = ejecutar_modelo(df, {"accion": "ajustar", "respuesta": "incidencias"}, almacen=alm)   # modo auto
    r2 = ejecutar_modelo(df, {"accion": "ajustar", "modo": "manual", "base": r.id,
                              "modelo": "poisson", "seleccion": "ninguna"}, almacen=alm)   # cambio pedido

Nunca lanza por culpa de los datos o de la spec: devuelve `estado = "no_aplica"` con el motivo (y una
alternativa si la hay) o `estado = "error"`.
"""

from __future__ import annotations

import copy
import itertools
import shutil
import time
import traceback
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl
from scipy import stats

from ..stats import formato as F
from ..stats.datos import huella, semilla
from ..stats.errores import NoAplica
from ..stats.multiplicidad import Familia
from ..stats.resultado import ROJO, AMARILLO
from . import catalogo as C
from . import extras
from . import motor_series as MS
from .ajuste import Ajuste, ajustar, contraste_global
from .diagnostico import supuestos, tablas
from .diseno import Diseno, candidatos_predictores, define_la_respuesta, parece_id, filas_completas, tipo_respuesta
from .resultado import ResultadoComparacion, ResultadoModelo
from .seleccion import hacia_atras
from .spec import Predictor, SpecInvalida, SpecModelo, desde_dict, mezclar, validar_datos, validar_forma
from .validacion import NOMBRES, MAYOR_MEJOR, metricas, particiones, principal, validar

_ids = itertools.count(1)


def _reservar_ids(ids) -> None:
    """Tras cargar un almacén guardado, los ids nuevos siguen después de los suyos (m3 -> el siguiente es m4)."""
    global _ids
    nums = [int(str(i)[1:]) for i in ids if str(i)[1:].isdigit()]
    if nums:
        _ids = itertools.count(max(next(_ids), max(nums) + 1))


@dataclass
class Almacen:
    """Modelos ajustados en la conversación (para `base`, `predecir`, `explicar` y «vuelve al automático»)."""

    modelos: dict[str, dict[str, Any]] = field(default_factory=dict)

    def guardar(self, r: ResultadoModelo) -> None:
        self.modelos[r.id] = {"spec": r.spec, "resultado": r.to_dict()}

    def spec(self, id_: str) -> dict[str, Any]:
        if id_ not in self.modelos:
            raise SpecInvalida(f"No hay ningún modelo con id «{id_}» en esta conversación.")
        return copy.deepcopy(self.modelos[id_]["spec"])

    def resultado(self, id_: str) -> ResultadoModelo:
        self.spec(id_)
        return ResultadoModelo.desde_dict(self.modelos[id_]["resultado"])

    def to_dict(self) -> dict:
        return {"modelos": self.modelos}

    @classmethod
    def from_dict(cls, d: dict | None) -> "Almacen":
        modelos = {k: v for k, v in dict((d or {}).get("modelos") or {}).items()
                   if isinstance(v, dict) and "spec" in v and "resultado" in v}
        _reservar_ids(modelos)
        return cls(modelos=modelos)

    def lineas(self, n: int = 6) -> list[str]:
        """Los últimos modelos ajustados, una línea cada uno, para que Qwen sepa a qué `base` referirse."""
        out = []
        for id_, m in list(self.modelos.items())[-n:]:
            r = m["resultado"]
            modo = "automático" if r.get("modo") == "auto" else "a mano"
            out.append(f"{id_}: {r.get('nombre_modelo', '')} · {r.get('formula', '')} ({modo})")
        return out


def r_disponible() -> bool:
    return shutil.which("Rscript") is not None


# ====================================================================== entrada
def ejecutar_modelo(df: pl.DataFrame, peticion: dict[str, Any], *, familia: Familia | None = None,
                    almacen: Almacen | None = None, fichero_hash: str | None = None) -> ResultadoModelo | ResultadoComparacion:
    t0 = time.perf_counter()
    fh = fichero_hash or huella(df)
    almacen = almacen if almacen is not None else Almacen()
    try:
        d = dict(peticion)
        accion = d.get("accion", "ajustar")
        if accion == "explicar":
            if not d.get("base"):
                raise SpecInvalida("`explicar` necesita `base`.")
            return almacen.resultado(d["base"])
        base_spec = almacen.spec(d["base"]) if d.get("base") else None
        if MS.es_serie(d, base_spec):
            r = _serie(df, d, fh, almacen, base_spec)
        elif accion == "predecir":
            if not d.get("base"):
                raise SpecInvalida("`predecir` necesita `base`.")
            base = almacen.spec(d["base"])
            nueva = mezclar(base, {"prediccion": d.get("prediccion") or {}, "modo": base.get("modo", "auto"),
                                   "validacion": {"tipo": "ninguna"}})
            r = _ajustar(df, nueva, fh, base_id=d["base"])
            if r.estado == "ok":
                previo = almacen.resultado(d["base"])
                r.validacion, r.texto["validacion"] = previo.validacion, previo.texto.get("validacion", "")
                r.accion = "predecir"
        elif accion == "comparar":
            r = _comparar(df, d, fh, almacen)
        else:
            if d.get("base"):
                d = mezclar(almacen.spec(d["base"]), d) if d.get("modo", "manual") == "manual" else d
            r = _ajustar(df, d, fh, base_id=peticion.get("base"))
    except SpecInvalida as e:
        r = ResultadoModelo(estado="no_aplica", motivo=e.motivo, pregunta=str(peticion.get("pregunta", "")))
    except NoAplica as e:
        r = ResultadoModelo(estado="no_aplica", motivo=e.motivo, alternativa=e.alternativa,
                            pregunta=str(peticion.get("pregunta", "")))
    except Exception as e:  # noqa: BLE001 — el turno no se rompe nunca por un modelo
        r = ResultadoModelo(estado="error", motivo=f"{type(e).__name__}: {e}"[:300])
        r.extra["traza"] = traceback.format_exc(limit=5)[-1500:]
    r.extra["segundos"] = round(time.perf_counter() - t0, 3)
    if r.estado == "ok":
        if isinstance(r, ResultadoComparacion):
            for c in r.candidatos:
                almacen.guardar(c)
        else:
            almacen.guardar(r)
            if familia is not None and r.accion == "ajustar":
                familia.agregar(r)
    return r


def _serie(df: pl.DataFrame, d: dict[str, Any], fh: str, almacen: Almacen, base: dict | None):
    """Series temporales (motor_series): mismas acciones que la regresión."""
    accion = d.get("accion", "ajustar")
    if accion == "comparar":
        return MS.comparar_series(df, d, fh, _ids_ref(), base, NOMBRES)
    if accion == "predecir":
        nueva = mezclar(base, {"prediccion": d.get("prediccion") or {}, "modo": base.get("modo", "auto"),
                               "validacion": {"tipo": "ninguna"}})
        r = MS.ajustar_serie(df, nueva, fh, _ids_ref(), base_id=d["base"])
        previo = almacen.resultado(d["base"])
        r.validacion, r.texto["validacion"] = previo.validacion, previo.texto.get("validacion", "")
        r.accion = "predecir"
        r.extra["peticion"] = {k: v for k, v in nueva.items() if k not in ("base", "pregunta")}
        return r
    bid = d.get("base")
    if base is not None and d.get("modo", "manual") == "manual":
        cambios = d
        d = mezclar(base, cambios)
        # órdenes fijados sobre una regresión dinámica: ARIMA fijo con los mismos regresores
        if d.get("modelo") == "regresion_dinamica" and any(k in cambios for k in ("orden", "estacional")):
            d["modelo"] = "arima"
        if cambios.get("modelo") and cambios["modelo"] != "arima":
            for k in ("orden", "estacional", "constante"):   # otro tipo de modelo: los órdenes del base sobran
                if k not in cambios:
                    d.pop(k, None)
        if cambios.get("modelo") and cambios["modelo"] != "ets" and "ets" not in cambios:
            d.pop("ets", None)
            d.pop("amortiguada", None)
    d.pop("elegido_por", None)
    if base is None and d.get("modo", "auto") != "manual" and d.get("modelo") in (None, "", "sugerir") \
            and not d.get("predictores"):
        # automático: auto.arima frente a la regresión dinámica con lo que se conoce del futuro (calendario...)
        r = MS.ajustar_auto(df, d, fh, _ids_ref())
        d = r.extra.pop("peticion_auto", d)
    else:
        r = MS.ajustar_serie(df, d, fh, _ids_ref(), base_id=bid if base is not None else None)
    r.extra["peticion"] = {k: v for k, v in copy.deepcopy(d).items() if k not in ("base", "pregunta")}
    return r


class _IdsRef:
    def __next__(self):
        return next(_ids)


def _ids_ref():
    return _IdsRef()


# ====================================================================== resolución de la spec
def resolver(df: pl.DataFrame, d: dict[str, Any]) -> tuple[SpecModelo, str, dict]:
    """Spec validada + tipo de respuesta + motivo de la elección automática."""
    s = validar_forma(desde_dict(d))
    s = validar_datos(s, df)
    tipo = tipo_respuesta(df, s.respuesta)
    eleccion: dict[str, Any] = {}
    if s.modo == "auto":
        if not s.predictores:
            maximo = max(1, min(C.MAX_PREDICTORES, df.height // 10))
            s.predictores = candidatos_predictores(df, s.respuesta, maximo)
            if not s.predictores:
                raise NoAplica("No encuentro columnas útiles para predecir «" + s.respuesta + "».")
            fuera = [c for c in df.columns if c != s.respuesta and not parece_id(df, c) and define_la_respuesta(df, c, s.respuesta)]
            if fuera:
                s.avisos.append(f"No se usa {', '.join(fuera)}: determina por completo «{s.respuesta}».")
            eleccion["predictores"] = (f"Predictores elegidos automáticamente ({len(s.predictores)}): "
                                       + ", ".join(p.col for p in s.predictores) + ".")
        if "seleccion" not in d:
            s.seleccion = "aic_atras"
        if not s.modelo:
            s.modelo, eleccion["modelo"] = _elegir_modelo(df, s, tipo)
    if not s.modelo:
        raise SpecInvalida("Falta `modelo`.")
    m = C.MODELOS[s.modelo]
    if not m.disponible:
        raise SpecInvalida(f"«{m.nombre}» llega en la fase S1.")
    if tipo not in m.respuestas:
        raise NoAplica(f"«{m.nombre}» no admite una respuesta de tipo {tipo} («{s.respuesta}»).",
                       _sugerido(tipo))
    if tipo == C.BINARIA and s.modelo in ("lineal", "lineal_robusta"):
        s.avisos.append("Modelo lineal sobre una respuesta sí/no (modelo de probabilidad lineal): la logística "
                        "es la opción natural; compáralas.")
    return s, tipo, eleccion


def _sugerido(tipo: str) -> str:
    return {C.BINARIA: "logistica", C.RECUENTO: "poisson", C.POSITIVA: "lineal", C.CONTINUA: "lineal"}[tipo]


def _elegir_modelo(df: pl.DataFrame, s: SpecModelo, tipo: str) -> tuple[str, str]:
    if tipo == C.BINARIA:
        return "logistica", f"Logística porque «{s.respuesta}» toma dos valores."
    if tipo != C.RECUENTO:
        return "lineal", f"Lineal porque «{s.respuesta}» es numérica continua."
    if df[s.respuesta].min() >= 5:   # consumo, notas, edades...: medidas enteras lejos de 0, donde log-Poisson no aporta
        return "lineal", f"Lineal porque «{s.respuesta}» es una medida entera lejos de 0, no un recuento de sucesos."
    # recuentos: Poisson salvo sobredispersión
    s2 = copy.deepcopy(s)
    sub, _ = filas_completas(df, s2)
    try:
        dis = Diseno.aprender(sub, s2, tipo)
        X, y, off, _ = dis.matriz(sub)
        ap = ajustar("poisson", X, y, dis.nombres, off)
    except NoAplica:
        return "poisson", f"Poisson porque «{s.respuesta}» son recuentos."
    disp = float((np.asarray(ap.resultado.resid_pearson) ** 2).sum() / ap.df_resid)
    p_lr = None
    try:
        anb = ajustar("binomial_negativa", X, y, dis.nombres, off)
        lr = max(0.0, 2 * (anb.llf - ap.llf))
        p_lr = float(stats.chi2.sf(lr, 1) / 2)  # θ en la frontera: mezcla χ²
    except NoAplica:
        pass
    if disp > C.UMBRAL_DISPERSION or (p_lr is not None and p_lr < 0.05):
        motivo = (f"Binomial negativa porque «{s.respuesta}» son recuentos con sobredispersión "
                  f"(dispersión de Poisson = {F.num(disp, 3)}" + (f", test de sobredispersión {F.p(p_lr)}" if p_lr is not None else "") + ").")
        if p_lr is not None or disp > C.UMBRAL_DISPERSION:
            return "binomial_negativa", motivo
    return "poisson", f"Poisson porque «{s.respuesta}» son recuentos sin sobredispersión (dispersión = {F.num(disp, 3)})."


# ====================================================================== ajuste de un modelo
def _ajustar(df: pl.DataFrame, d: dict[str, Any], fh: str, base_id: str | None = None,
             filas: pl.DataFrame | None = None, folds: list[np.ndarray] | None = None) -> ResultadoModelo:
    s, tipo, eleccion = resolver(df, d)
    modelo = C.MODELOS[s.modelo]
    reproducible = {k: v for k, v in copy.deepcopy(d).items() if k not in ("base", "pregunta")}
    r = ResultadoModelo(modelo=s.modelo, nombre_modelo=modelo.nombre, modo=s.modo, accion=s.accion, base=base_id,
                        pregunta=s.pregunta, alfa=0.05)
    r.motor = modelo.motor
    if modelo.motor == "r" and not r_disponible():
        r.motor = "python"
        r.avisos.append("R no está instalado: este modelo se ha calculado con el motor de Python.")
    r.avisos.extend(s.avisos)
    r.eleccion = eleccion
    sub, descartadas = filas_completas(df, s) if filas is None else (filas, df.height - filas.height)
    if sub.height == 0:
        raise NoAplica("No queda ninguna fila con todas las columnas del modelo rellenas.")
    seed = semilla(fh, "modelo", s.respuesta, *sorted(s.columnas))
    # selección por AIC sobre todas las filas (en la validación se repite dentro de cada fold)
    s_final = s
    if s.seleccion == "aic_atras" and s.predictores:
        s_final, pasos = hacia_atras(sub, s, tipo, s.modelo)
        r.seleccion = pasos
    dis = Diseno.aprender(sub, s_final, tipo)
    X, y, off, ok = dis.matriz(sub)
    a = ajustar(s.modelo, X, y, dis.nombres, off)
    r.avisos.extend(a.avisos)
    filas_idx = sub["__fila"].to_numpy()[ok]
    # spec resuelta (lo que se ajustó de verdad), para guardar y para el modo manual
    spec_res = s.to_dict()
    spec_res["predictores_iniciales"] = [p.col for p in s.predictores]
    spec_res.update({"predictores": [vars(p) for p in s_final.predictores], "interacciones": s_final.interacciones,
                     "modelo": s.modelo})
    spec_res.pop("candidatos", None)
    if d.get("derivadas"):
        spec_res["derivadas"] = d["derivadas"]        # calendar columns that are not in the file (moments.py)
    r.spec = spec_res
    r.columnas = {"respuesta": s.respuesta, "predictores": [p.col for p in s_final.predictores],
                  **({"exposicion": s.exposicion} if s.exposicion else {})}
    r.formula = _formula(s, dis, s_final)
    r.datos = {"fichero_hash": fh, "n_total": df.height, "n": int(a.n), "descartadas": int(descartadas),
               "excluidas_transformacion": int((~ok).sum())}
    if tipo == C.BINARIA:
        r.datos["exito"], r.datos["no_exito"] = dis.exito, dis.nivel_0
    r.datos["referencias"] = {c: niv[0] for c, niv in dis.niveles.items() if niv}
    r.coeficientes = _coeficientes(a, dis, s.nivel, modelo.efecto)
    r.ajuste = _cifras_ajuste(a, tipo)
    g = contraste_global(a)
    if g:
        r.estadistico = {"nombre": g["nombre"], "valor": g["valor"], "gl": g["gl"]}
        r.p = g["p"]
        r.hipotesis = {"h0": f"ningún predictor está asociado con «{s.respuesta}»",
                       "h1": f"al menos un predictor está asociado con «{s.respuesta}»"}
    r.supuestos, extra = supuestos(a, dis, seed)
    r.extra["diagnostico"] = extra["cifras"]
    r.tablas = tablas(a, extra, seed, filas_idx)
    r.tablas["coeficientes"] = r.coeficientes
    # validación fuera de muestra
    v = validar(sub, copy.deepcopy(s), tipo, s.modelo, seed, folds=folds)
    pred = v.pop("pred_fuera", None)
    if pred is not None:
        r.tablas["validacion"] = _muestra_validacion(pred, seed)
    r.tablas.update(extras.todas(a, dis, s_final, sub, s.nivel, tipo, pred))
    r.validacion = v
    if v.get("sobreajuste"):
        r.supuestos.append(_sup("Sin sobreajuste", AMARILLO, "el error fuera de muestra es más de un 25 % peor que dentro"))
    # predicción con bandas
    r.prediccion = _prediccion(a, dis, s_final, sub, s.nivel)
    r.tablas["prediccion"] = r.prediccion.get("puntos", [])
    v = r.prediccion.get("variar")
    if v and r.prediccion.get("modo") == "rango":
        por_fila = dict(zip(sub["__fila"].to_list(), sub[v].cast(pl.Float64).to_list()))
        r.tablas["puntos"]["x_variar"] = [por_fila.get(f) for f in r.tablas["puntos"]["fila"]]
    r.graficos = [f"{r.id or 'm'}.{gid}" for gid in modelo.graficos]
    r.id = f"m{next(_ids)}"
    r.graficos = [f"{r.id}.{gid}" for gid in modelo.graficos]
    _textos(r, a, s, tipo, dis)
    r.extra["peticion"] = reproducible
    return r


def _sup(nombre, estado, detalle):
    from ..stats.resultado import Supuesto

    return Supuesto(nombre, estado, detalle)


def _formula(s: SpecModelo, dis: Diseno, s_final: SpecModelo) -> str:
    partes = [t.nombre for t in dis.terminos] or ["1"]
    f = f"{s.respuesta} ~ " + " + ".join(partes)
    if s.exposicion:
        f += f" + offset(log({s.exposicion}))"
    return f


def _coeficientes(a: Ajuste, dis: Diseno, nivel: float, efecto: str) -> list[dict]:
    ic = a.ic(nivel)
    out = []
    with np.errstate(over="ignore"):
        return _coef_filas(a, ic, nivel, efecto, out)


def _coef_filas(a: Ajuste, ic: np.ndarray, nivel: float, efecto: str, out: list) -> list[dict]:
    for i, nombre in enumerate(a.nombres):
        c = {"termino": nombre, "estimacion": float(a.params[i]), "ee": float(a.ee[i]),
             "estadistico": float(a.estadisticos[i]), "p": float(a.pvalores[i]), "ic": [float(ic[i, 0]), float(ic[i, 1])],
             "nivel": nivel}
        if efecto != "coef":
            c["efecto"] = float(np.exp(a.params[i]))
            c["efecto_ic"] = [float(np.exp(ic[i, 0])), float(np.exp(ic[i, 1]))]
        out.append(c)
    return out


def _cifras_ajuste(a: Ajuste, tipo: str) -> dict:
    d: dict[str, Any] = {"aic": a.aic, "bic": a.bic, "loglik": float(a.llf), "n": a.n, "gl_residuales": a.df_resid,
                         "coeficientes": int(a.X.shape[1])}
    if a.modelo.startswith("lineal"):
        r = a.resultado
        d.update({"r2": float(r.rsquared), "r2_ajustado": float(r.rsquared_adj), "sigma": a.sigma})
    else:
        d.update({"devianza": a.devianza, "devianza_nula": a.devianza_nula})
        if a.llf_nulo is not None:
            d["pseudo_r2"] = float(1 - a.llf / a.llf_nulo) if a.llf_nulo != 0 else None
    if a.theta is not None:
        d["theta"] = a.theta
    if a.dispersion is not None:
        d["dispersion"] = a.dispersion
    return d


def _muestra_validacion(pred: dict, seed: int) -> dict:
    y, mu = np.asarray(pred["y"]), np.asarray(pred["mu"])
    idx = np.arange(len(y))
    if len(y) > 2000:
        idx = np.sort(np.random.default_rng(seed).choice(len(y), 2000, replace=False))
    return {"real": y[idx].tolist(), "predicho": mu[idx].tolist(), "muestreado": bool(len(y) > 2000)}


# ====================================================================== predicción
def _valor_defecto(sub: pl.DataFrame, p: Predictor, dis: Diseno) -> Any:
    if p.tipo == "categorica":
        return dis.niveles[p.col][0]
    return float(sub[p.col].cast(pl.Float64).mean())


def _prediccion(a: Ajuste, dis: Diseno, s: SpecModelo, sub: pl.DataFrame, nivel: float) -> dict:
    pr = s.prediccion
    preds = {p.col: p for p in s.predictores}
    fijar = dict(pr.fijar) if pr else {}
    base_vals = {c: fijar.get(c, _valor_defecto(sub, p, dis)) for c, p in preds.items()}
    if s.exposicion:
        base_vals[s.exposicion] = fijar.get(s.exposicion, float(sub[s.exposicion].cast(pl.Float64).median()))
    filas: list[dict] = []
    variar = pr.variar if pr and pr.variar in preds else None
    if pr and pr.filas:
        for f in pr.filas:
            filas.append({**base_vals, **{k: v for k, v in f.items() if k in preds or k == s.exposicion}})
        modo = "filas"
    else:
        if variar is None:
            variar = _predictor_principal(a, dis, s)
        if variar is None:
            filas = [dict(base_vals)]
            modo = "media"
        elif preds[variar].tipo == "categorica":
            filas = [{**base_vals, variar: lv} for lv in dis.niveles[variar]]
            modo = "niveles"
        else:
            lo, hi = dis.rango[variar]
            desde = float(pr.desde) if pr and pr.desde is not None else lo
            hasta = float(pr.hasta) if pr and pr.hasta is not None else hi
            pasos = int(pr.pasos) if pr and pr.pasos else C.PUNTOS_PREDICCION
            filas = [{**base_vals, variar: float(x)} for x in np.linspace(desde, hasta, max(2, min(pasos, 500)))]
            modo = "rango"
    if filas[0]:
        nuevo = pl.DataFrame({c: [f[c] for f in filas] for c in filas[0]}, strict=False)
    else:  # modelo sin predictores (solo la constante): una fila
        nuevo = pl.DataFrame({"__fila": [0]})
    for c in nuevo.columns:  # mismos tipos que el CSV para las categóricas numéricas
        if c in preds and preds[c].tipo == "categorica":
            nuevo = nuevo.with_columns(pl.col(c).cast(pl.String))
    X, _, off, ok = dis.matriz(nuevo, con_respuesta=False)
    if not ok.all():
        malos = [filas[i] for i in np.flatnonzero(~ok)]
        raise NoAplica(f"Hay valores de predicción fuera de lo que el modelo conoce (p. ej. {malos[0]}).")
    pz = a.predecir(X, off, nivel)
    puntos = []
    for i, f in enumerate(filas):
        extrap = [c for c, p in preds.items() if p.tipo != "categorica" and isinstance(f.get(c), (int, float))
                  and not (dis.rango[c][0] - 1e-12 <= f[c] <= dis.rango[c][1] + 1e-12)]
        pt = {"x": {c: f[c] for c in f}, "media": float(pz["media"][i]), "ic": [float(pz["ic_inf"][i]), float(pz["ic_sup"][i])],
              "extrapola": extrap}
        if "ip_inf" in pz:
            pt["ip"] = [float(pz["ip_inf"][i]), float(pz["ip_sup"][i])]
        puntos.append(pt)
    fijados = {} if modo == "filas" else {c: v for c, v in base_vals.items() if c != variar}
    return {"modo": modo, "variar": variar, "fijados": fijados,
            "nivel": nivel, "puntos": puntos, "extrapola": any(p["extrapola"] for p in puntos),
            "tipo_ip": _tipo_ip(a.modelo)}


def _tipo_ip(modelo: str) -> str | None:
    return {"lineal": "t", "lineal_robusta": "t", "poisson": "cuantiles Poisson", "binomial_negativa": "cuantiles binomial negativa",
            "gamma": "cuantiles Gamma"}.get(modelo)


def _predictor_principal(a: Ajuste, dis: Diseno, s: SpecModelo) -> str | None:
    """El predictor numérico con mayor |estadístico| (si no hay, la primera categórica)."""
    if not s.predictores:
        return None
    mejor, mejor_z = None, -1.0
    for t in dis.terminos:
        if len(t.predictores) != 1:
            continue
        p = next(p for p in s.predictores if p.col == t.predictores[0])
        if p.tipo == "categorica":
            continue
        z = max(abs(a.estadisticos[a.nombres.index(c)]) for c in t.columnas)
        if z > mejor_z:
            mejor, mejor_z = p.col, z
    if mejor is None:
        mejor = s.predictores[0].col
    return mejor


# ====================================================================== textos para Qwen y la tarjeta
_EFECTO = {"odds_ratio": "OR", "razon_tasas": "IRR", "multiplicativo": "×"}


def _textos(r: ResultadoModelo, a: Ajuste, s: SpecModelo, tipo: str, dis: Diseno) -> None:
    t = r.texto
    t["modelo"] = f"{r.nombre_modelo} · {r.formula}"
    if r.eleccion:
        t["eleccion"] = " ".join(r.eleccion.values())
    t["n"] = F.n(r.datos["n_total"], r.datos["n"]) + (f" ({r.datos['descartadas']} filas descartadas por nulos)"
                                                      if r.datos["descartadas"] else "")
    if tipo == C.BINARIA:
        t["respuesta"] = f"Se modela la probabilidad de «{s.respuesta}» = {dis.exito} (frente a {dis.nivel_0})."
    efecto = C.MODELOS[r.modelo].efecto
    nivel_pct = F.num(100 * s.nivel)
    lineas, frases = [], []
    for c in r.coeficientes:
        if c["termino"] == "(Intercepto)":
            continue
        if efecto == "coef":
            lineas.append(f"{c['termino']}: {F.con_ic('coef', c['estimacion'], *c['ic'])}, {F.p(c['p'])}")
        else:
            lineas.append(f"{c['termino']}: {F.con_ic(_EFECTO[efecto], c['efecto'], *c['efecto_ic'])}, {F.p(c['p'])}")
        frases.append(_frase_coef(c, efecto, s, dis))
    t["coeficientes"] = f"Coeficientes (IC {nivel_pct} %): " + ("; ".join(lineas) if lineas else "solo intercepto.")
    if frases:
        t["efectos"] = " ".join(f for f in frases if f)
    aj = r.ajuste
    if a.modelo.startswith("lineal"):
        t["ajuste"] = (f"R² = {F.num(aj['r2'], 3)} (ajustado {F.num(aj['r2_ajustado'], 3)}), error típico residual = "
                       f"{F.num(aj['sigma'], 3)}, AIC = {F.num(aj['aic'], 4)}")
    else:
        t["ajuste"] = (f"AIC = {F.num(aj['aic'], 4)}, devianza = {F.num(aj['devianza'], 4)}"
                       + (f", pseudo-R² de McFadden = {F.num(aj['pseudo_r2'], 3)}" if aj.get("pseudo_r2") is not None else "")
                       + (f", θ = {F.num(aj['theta'], 3)}" if aj.get("theta") is not None else ""))
    if r.estadistico:
        gl = ", ".join(F.num(g) for g in r.estadistico["gl"])
        t["global"] = f"Contraste global: {r.estadistico['nombre']}({gl}) = {F.num(r.estadistico['valor'], 3)}, {F.p(r.p)}"
    if r.seleccion and len(r.seleccion) > 1:
        q = [p["quitado"] for p in r.seleccion[1:]]
        t["seleccion"] = (f"Selección por AIC hacia atrás: se quitó {', '.join(q)} "
                          f"(AIC {F.num(r.seleccion[0]['aic'], 4)} → {F.num(r.seleccion[-1]['aic'], 4)}).")
    elif r.seleccion:
        t["seleccion"] = "Selección por AIC hacia atrás: no se quitó ningún predictor."
    t["validacion"] = _texto_validacion(r.validacion)
    t["prediccion"] = _texto_prediccion(r.prediccion, s, tipo, dis)
    if r.supuestos:
        t["supuestos"] = "; ".join(f"{x.nombre}: {x.detalle}" for x in r.supuestos)
    malos = [x for x in r.supuestos if x.estado == ROJO]
    frase = t["modelo"] + ". " + (t.get("efectos") or t["coeficientes"])
    if r.validacion.get("fuera"):
        frase += " " + t["validacion"]
    if malos:
        frase += " Atención: " + "; ".join(f"{x.nombre.lower()} ({x.detalle})" for x in malos) + "."
    r.conclusion = {"frase": frase, "rechaza_h0": None if r.p is None else r.p < r.alfa}


def _frase_coef(c: dict, efecto: str, s: SpecModelo, dis: Diseno) -> str:
    term = c["termino"]
    sig = c["p"] < 0.05
    nota = "" if sig else " (no significativo)"
    resp = s.respuesta
    if "[" in term and ":" not in term:
        col, nivel = term.split("[", 1)
        nivel = nivel.rstrip("]")
        ref = dis.niveles[col][0]
        que = f"«{col}» = {nivel} frente a {ref}"
    elif ":" in term:
        que = f"la interacción {term}"
    elif term.endswith("²"):
        return f"«{term[:-1]}» tiene un efecto curvo (término cuadrático){nota}."
    elif term.startswith("log(") and term.endswith(")"):
        col = term[4:-1]
        b = c["estimacion"] * np.log(2)
        if efecto == "coef":
            return (f"Duplicar {col} {'suma' if b >= 0 else 'resta'} {F.num(abs(b), 3)} a «{resp}»{nota}.")
        objeto = {"odds_ratio": f"las odds de «{resp}»", "razon_tasas": f"el recuento esperado de «{resp}»",
                  "multiplicativo": f"la media de «{resp}»"}[efecto]
        return f"Duplicar {col} multiplica {objeto} por {F.num(float(np.exp(b)), 3)}{nota}."
    elif term.startswith(("sqrt(", "z(")):
        que = f"cada unidad más de {term}" + (" (una desviación típica)" if term.startswith("z(") else "")
    else:
        que = f"cada unidad más de {term}"
    if efecto == "coef":
        v = c["estimacion"]
        verbo = "suma" if v >= 0 else "resta"
        return f"{que[0].upper() + que[1:]} {verbo} {F.num(abs(v), 3)} a «{resp}»{nota}."
    v = c["efecto"]
    objeto = {"odds_ratio": f"las odds de «{resp}»", "razon_tasas": f"el recuento esperado de «{resp}»",
              "multiplicativo": f"la media de «{resp}»"}[efecto]
    return f"{que[0].upper() + que[1:]} multiplica {objeto} por {F.num(v, 3)}{nota}."


def _texto_validacion(v: dict) -> str:
    if not v.get("fuera"):
        return v.get("motivo", "Sin validación fuera de muestra.")
    esquema = f"{v['k']}-fold" if v["tipo"] == "kfold" else f"holdout {F.num(100 * v['prop_test'])} %"
    partes = []
    for k, val in v["fuera"].items():
        if val is None or k not in NOMBRES:
            continue
        den = v["dentro"].get(k)
        partes.append(f"{NOMBRES[k]} = {F.num(val, 3)}" + (f" (dentro de muestra {F.num(den, 3)})" if den is not None and k == v["principal"] else ""))
    txt = f"Validación {esquema} sobre datos no vistos: " + ", ".join(partes) + "."
    if v.get("sobreajuste"):
        txt += " Posible sobreajuste: predice bastante peor fuera de muestra que dentro."
    if v.get("excluidas"):
        txt += f" {v['excluidas']} filas de prueba excluidas por tener niveles que no salían en entrenamiento."
    return txt


def _texto_prediccion(pr: dict, s: SpecModelo, tipo: str, dis: Diseno) -> str:
    pts = pr.get("puntos") or []
    if not pts:
        return ""
    nivel = F.num(100 * pr["nivel"])
    if pr["modo"] == "rango":
        elegidos = [pts[0], pts[len(pts) // 2], pts[-1]]
    else:
        elegidos = pts[:6]
    que = "probabilidad" if tipo == C.BINARIA else "valor esperado"
    partes = []
    for p in elegidos:
        if pr["modo"] == "filas":
            cond = "con " + ", ".join(f"{c} = {F.num(v, 3) if isinstance(v, float) else v}" for c, v in p["x"].items())
        elif pr["variar"]:
            x = p["x"][pr["variar"]]
            cond = f"con {pr['variar']} = {F.num(x, 3) if isinstance(x, (int, float)) else x}"
        else:
            cond = "con los predictores en sus valores típicos"
        txt = f"{cond}: {F.num(p['media'], 3)} {F.ic(*p['ic'])}"
        if p.get("ip"):
            txt += f", intervalo de predicción de una observación nueva {F.ic(*p['ip'])}"
        partes.append(txt)
    fij = ", ".join(f"{c} = {F.num(v, 3) if isinstance(v, float) else v}" for c, v in pr["fijados"].items())
    out = f"Predicción ({que}, IC {nivel} %) " + "; ".join(partes) + "."
    if fij:
        out += f" Resto fijado en: {fij}."
    if pr.get("extrapola"):
        out += " Parte de la predicción extrapola fuera del rango observado: tómala con cautela."
    return out


# ====================================================================== comparar
def _comparar(df: pl.DataFrame, d: dict[str, Any], fh: str, almacen: Almacen) -> ResultadoComparacion:
    s = validar_forma(desde_dict(d))
    comunes = {k: v for k, v in d.items() if k not in ("accion", "candidatos", "modelo", "base")}
    base = almacen.spec(d["base"]) if d.get("base") else {}
    specs = []
    for c in s.candidatos:
        sc = {**base, **comunes, **c, "accion": "ajustar"}
        # solo la familia («lineal frente a gamma»): el resto (predictores, selección) sigue siendo automático
        sc.setdefault("modo", "manual" if sc.get("predictores") or d.get("base") else "auto")
        specs.append(sc)
    # mismas filas para todos: completas en la unión de columnas
    resueltas = [resolver(df, copy.deepcopy(sc)) for sc in specs]
    cols = list(dict.fromkeys(c for rs in resueltas for c in rs[0].columnas))
    union = SpecModelo(respuesta=resueltas[0][0].respuesta,
                       predictores=[Predictor(c) for c in cols if c != resueltas[0][0].respuesta])
    sub, descartadas = filas_completas(df, union)
    tipo = resueltas[0][1]
    if any(rs[1] != tipo for rs in resueltas) or len({rs[0].respuesta for rs in resueltas}) > 1:
        raise SpecInvalida("Para comparar, todos los candidatos deben tener la misma respuesta.")
    seed = semilla(fh, "comparar", resueltas[0][0].respuesta, *sorted(cols))
    v = resueltas[0][0].validacion
    y0 = None
    if tipo == C.BINARIA:
        dis0 = Diseno.aprender(sub, resueltas[0][0], tipo)
        y0 = dis0.respuesta(sub)[0]
    folds = particiones(sub.height, v.tipo if v.tipo != "ninguna" else "kfold", v.k, v.prop_test, seed, y0,
                        estratificar=tipo == C.BINARIA) if sub.height >= C.MIN_FILAS_CV else None
    res = ResultadoComparacion(pregunta=s.pregunta)
    for sc in specs:
        r = _ajustar(df, sc, fh, base_id=d.get("base"), filas=sub, folds=folds)
        r.accion = "comparar"
        res.candidatos.append(r)
    clave = principal(tipo)
    res.metrica = clave
    grupos = {"lineal": "continua", "lineal_robusta": "continua", "gamma": "continua", "poisson": "discreta",
              "binomial_negativa": "discreta", "logistica": "binaria"}
    res.aic_comparable = len({grupos[c.modelo] for c in res.candidatos}) == 1
    for c in res.candidatos:
        fila = {"id": c.id, "modelo": c.modelo, "nombre": c.nombre_modelo, "formula": c.formula, "n": c.datos["n"],
                **{k: v for k, v in (c.validacion.get("fuera") or {}).items()}}
        if res.aic_comparable:
            fila.update({"aic": c.ajuste["aic"], "bic": c.ajuste["bic"]})
        res.tabla.append(fila)
    con = [f for f in res.tabla if f.get(clave) is not None]
    if con:
        mejor = (max if clave in MAYOR_MEJOR else min)(con, key=lambda f: f[clave])
        res.mejor = mejor["id"]
    res.id = f"c{next(_ids)}"
    res.datos = {"fichero_hash": fh, "n_total": df.height, "n": sub.height, "descartadas": descartadas}
    partes = []
    for f in res.tabla:
        m = f.get(clave)
        partes.append(f"{f['nombre']} ({f['id']}): {NOMBRES.get(clave, clave)} = {F.num(m, 3)}"
                      + (f", AIC = {F.num(f['aic'], 4)}" if res.aic_comparable else ""))
    res.texto["comparacion"] = ("Comparación con las mismas filas y los mismos folds, sobre datos no vistos: "
                                + "; ".join(partes) + ".")
    if res.mejor:
        nm = next(f["nombre"] for f in res.tabla if f["id"] == res.mejor)
        res.texto["mejor"] = f"Predice mejor fuera de muestra: {nm} ({res.mejor})."
    if not res.aic_comparable:
        res.texto["aic"] = "Los AIC no son comparables entre estas familias; se comparan solo las métricas fuera de muestra."
    res.conclusion = {"frase": res.texto["comparacion"] + " " + res.texto.get("mejor", "")}
    res.tablas = {"comparacion": res.tabla}
    return res
