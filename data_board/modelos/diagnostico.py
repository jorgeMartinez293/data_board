"""Diagnóstico de supuestos y tablas para los gráficos de la vista de modelo.

Cada supuesto sale de una cifra (semáforo verde/amarillo/rojo), nunca de mirar un gráfico.
"""

from __future__ import annotations

import warnings

import numpy as np
from scipy import stats

from ..stats.datos import MUESTRA_NORMALIDAD, PUNTOS_GRAFICO, muestra
from ..stats import formato as F
from ..stats.resultado import AMARILLO, ROJO, VERDE, Supuesto
from .ajuste import Ajuste
from .catalogo import UMBRAL_DISPERSION
from .diseno import Diseno


def gvif(X: np.ndarray, diseno: Diseno) -> list[dict]:
    """VIF generalizado por término (como `car::vif`): para un término de una columna es el VIF clásico; para
    una categórica o cuadrática se da también GVIF^(1/(2·gl)), comparable con √VIF."""
    Z = X[:, 1:]
    if Z.shape[1] < 2:
        return []
    with np.errstate(invalid="ignore", divide="ignore"):
        R = np.corrcoef(Z, rowvar=False)
    if not np.all(np.isfinite(R)):
        return []
    det_r = np.linalg.det(R)
    out, j = [], 0
    nombres = diseno.nombres[1:]
    for t in diseno.terminos:
        idx = [nombres.index(c) for c in t.columnas]
        resto = [i for i in range(Z.shape[1]) if i not in idx]
        if not resto:
            continue
        g = np.linalg.det(R[np.ix_(idx, idx)]) * np.linalg.det(R[np.ix_(resto, resto)]) / det_r
        gl = len(idx)
        out.append({"termino": t.nombre, "gvif": float(g), "gl": gl, "gvif_ajustado": float(g ** (1 / (2 * gl)))})
        j += 1
    return out


def influencia(a: Ajuste) -> dict[str, np.ndarray]:
    nan = np.full(a.n, np.nan)
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        try:
            inf = a.resultado.get_influence()
            h = np.asarray(inf.hat_matrix_diag)
            cook = np.asarray(inf.cooks_distance[0])
        except (np.linalg.LinAlgError, ValueError):  # p. ej. separación perfecta en la logística
            return {"leverage": nan, "cook": nan, "residuos_std": nan}
        try:
            rstud = np.asarray(inf.resid_studentized_internal if a.modelo.startswith("lineal")
                               else inf.resid_studentized)
        except Exception:  # noqa: BLE001
            rstud = np.full(a.n, np.nan)
    return {"leverage": h, "cook": cook, "residuos_std": rstud}


def residuos(a: Ajuste) -> dict[str, np.ndarray]:
    r = a.resultado
    if a.modelo.startswith("lineal"):
        e = a.y - a.ajustados
        return {"respuesta": e, "pearson": e / a.sigma, "devianza": e}
    return {"respuesta": np.asarray(r.resid_response), "pearson": np.asarray(r.resid_pearson),
            "devianza": np.asarray(r.resid_deviance)}


def supuestos(a: Ajuste, diseno: Diseno, semilla: int) -> tuple[list[Supuesto], dict]:
    sup: list[Supuesto] = []
    cifras: dict = {}
    inf = influencia(a)
    res = residuos(a)
    k = a.X.shape[1]
    if a.modelo.startswith("lineal"):
        e = res["respuesta"]
        em, _ = muestra(e, MUESTRA_NORMALIDAD, semilla)
        if len(em) >= 3:
            w, p = stats.shapiro(em)
            cifras["shapiro_residuos"] = {"w": float(w), "p": float(p), "n": int(len(em))}
            estado = VERDE if p >= 0.05 else (AMARILLO if a.n > 200 or abs(stats.skew(e)) < 1 else ROJO)
            sup.append(Supuesto("Normalidad de residuos", estado,
                                f"Shapiro-Wilk W = {F.num(w, 3)}, {F.p(p)}" +
                                (" (con muchas filas, desviaciones pequeñas salen significativas)" if p < 0.05 and a.n > 200 else "")))
        if k > 1:
            from statsmodels.stats.diagnostic import het_breuschpagan

            lm, p_bp, _, _ = het_breuschpagan(e, a.X)
            cifras["breusch_pagan"] = {"bp": float(lm), "gl": k - 1, "p": float(p_bp)}
            if a.modelo == "lineal":
                estado = VERDE if p_bp >= 0.05 else AMARILLO
                det = f"Breusch-Pagan BP = {F.num(lm, 3)}, {F.p(p_bp)}"
                if p_bp < 0.05:
                    det += "; considera la versión con errores robustos (lineal_robusta)"
            else:
                estado, det = VERDE, f"Breusch-Pagan {F.p(p_bp)}; los errores robustos HC3 ya lo cubren"
            sup.append(Supuesto("Varianza constante", estado, det))
    else:
        if a.modelo == "poisson":
            disp = float((res["pearson"] ** 2).sum() / a.df_resid)
            cifras["dispersion"] = disp
            estado = VERDE if disp <= UMBRAL_DISPERSION else (AMARILLO if disp <= 2 else ROJO)
            sup.append(Supuesto("Sin sobredispersión", estado,
                                f"dispersión de Pearson = {F.num(disp, 3)}" +
                                ("; usa binomial negativa" if disp > UMBRAL_DISPERSION else "")))
        if a.modelo == "logistica":
            ev = int(min(a.y.sum(), (1 - a.y).sum()))
            epv = ev / max(1, k - 1)
            cifras["eventos_por_variable"] = epv
            if k > 1:
                sup.append(Supuesto("Eventos por variable", VERDE if epv >= 10 else (AMARILLO if epv >= 5 else ROJO),
                                    f"{F.num(epv, 3)} eventos de la clase menos frecuente por coeficiente"))
            if any("Separación" in x for x in a.avisos):
                sup.append(Supuesto("Sin separación perfecta", ROJO, "algún predictor separa las clases sin error"))
    vifs = gvif(a.X, diseno)
    if vifs:
        peor = max(vifs, key=lambda v: v["gvif_ajustado"])
        cifras["vif"] = vifs
        g2 = peor["gvif_ajustado"] ** 2  # comparable con el VIF clásico
        sup.append(Supuesto("Sin multicolinealidad", VERDE if g2 < 5 else (AMARILLO if g2 < 10 else ROJO),
                            f"VIF máximo = {F.num(g2, 3)} («{peor['termino']}»)"))
    cook = inf["cook"]
    n_inf = int(np.sum(cook > 4 / a.n))
    graves = int(np.sum(cook > 1))
    if not np.isfinite(cook).any():
        return sup, {"influencia": inf, "residuos": res, "cifras": cifras}
    cifras["influyentes"] = {"cook_4n": n_inf, "cook_1": graves, "max_cook": float(np.nanmax(cook))}
    sup.append(Supuesto("Puntos influyentes", ROJO if graves else (AMARILLO if n_inf > 0.05 * a.n else VERDE),
                        f"{graves} con distancia de Cook > 1; {n_inf} por encima de 4/n"))
    return sup, {"influencia": inf, "residuos": res, "cifras": cifras}


def tablas(a: Ajuste, extra: dict, semilla: int, filas: np.ndarray) -> dict:
    """Puntos para los gráficos de diagnóstico (como mucho PUNTOS_GRAFICO, muestra reproducible)."""
    n = a.n
    idx = np.arange(n)
    if n > PUNTOS_GRAFICO:
        rng = np.random.default_rng(semilla)
        idx = np.sort(rng.choice(n, PUNTOS_GRAFICO, replace=False))
    inf, res = extra["influencia"], extra["residuos"]
    return {"puntos": {
        "fila": filas[idx].tolist(),
        "observado": a.y[idx].tolist(), "ajustado": a.ajustados[idx].tolist(), "eta": a.eta[idx].tolist(),
        "residuo": res["respuesta"][idx].tolist(), "residuo_pearson": res["pearson"][idx].tolist(),
        "residuo_devianza": res["devianza"][idx].tolist(), "residuo_std": inf["residuos_std"][idx].tolist(),
        "leverage": inf["leverage"][idx].tolist(), "cook": inf["cook"][idx].tolist(),
    }, "muestreado": bool(n > PUNTOS_GRAFICO), "n": n}
