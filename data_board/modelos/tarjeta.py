"""Tarjeta de cifras de los gráficos de modelo (mismo formato que stats/tarjeta.py).

La calcula el código; chart.js la pinta como un punto arriba a la derecha que se despliega al pasar el ratón.
"""

from __future__ import annotations

from typing import Any

from ..stats import formato as F
from ..stats.tarjeta import _p_texto, _peor
from .validacion import NOMBRES as METRICAS


def _metrica(d: dict, corto: bool = False) -> str | None:
    v = d.get("validacion") or {}
    if v.get("tipo") == "rolling":
        if v.get("mase") is None:
            return None
        if corto:
            return f"MASE = {F.num(v['mase'], 3)}"
        return (f"MASE fuera de muestra = {F.num(v['mase'], 3)} (rolling, {v.get('origenes')} orígenes, "
                f"{v.get('h')} pasos)")
    k = v.get("principal")
    if not v.get("fuera") or not k or v["fuera"].get(k) is None:
        return None
    nombre = METRICAS.get(k, k)
    if corto:
        return f"{nombre} = {F.num(v['fuera'][k], 3)}"
    esquema = f"{v['k']}-fold" if v.get("tipo") == "kfold" else "holdout"
    txt = f"{nombre} fuera de muestra = {F.num(v['fuera'][k], 3)} ({esquema})"
    if v.get("dentro", {}).get(k) is not None:
        txt += f" · dentro {F.num(v['dentro'][k], 3)}"
    return txt


def _ajuste(d: dict) -> str | None:
    a = d.get("ajuste") or {}
    if a.get("r2") is not None:
        return f"R² = {F.num(a['r2'], 3)} · AIC = {F.num(a['aic'], 4)}"
    partes = []
    if a.get("pseudo_r2") is not None:
        partes.append(f"pseudo-R² = {F.num(a['pseudo_r2'], 3)}")
    if a.get("aic") is not None:
        partes.append(f"AIC = {F.num(a['aic'], 4)}")
    if a.get("aicc") is not None and a.get("aic") is not None and not partes[1:]:
        partes = [f"AICc = {F.num(a['aicc'], 4)}"] + ([f"σ² = {F.num(a['sigma2'], 3)}"] if a.get("sigma2") is not None else [])
    if a.get("theta") is not None:
        partes.append(f"θ = {F.num(a['theta'], 3)}")
    return " · ".join(partes) or None


def _linea_grafico(d: dict, g: str) -> str | None:
    t, tb, ex = d.get("texto") or {}, d.get("tablas") or {}, (d.get("extra") or {}).get("diagnostico") or {}
    pr = d.get("prediccion") or {}
    if g == "prediccion":
        nivel = F.num(100 * pr.get("nivel", 0.95))
        tiene_ip = any(p.get("ip") for p in pr.get("puntos") or [])
        txt = f"IC {nivel} %: media esperada" + (f" · IP {nivel} %: una observación nueva" if tiene_ip else "")
        return txt + (" · parte extrapola" if pr.get("extrapola") else "")
    if g == "coeficientes":
        cs = [c for c in d.get("coeficientes") or [] if c["termino"] != "(Intercepto)"]
        return f"{sum(c['p'] < 0.05 for c in cs)} de {len(cs)} términos con p < 0,05" if cs else None
    if g in ("residuos_ajustados", "escala_localizacion") and ex.get("breusch_pagan"):
        b = ex["breusch_pagan"]
        return f"Breusch-Pagan BP = {F.num(b['bp'], 3)}, {F.p(b['p'])}"
    if g == "qq_residuos" and ex.get("shapiro_residuos"):
        s = ex["shapiro_residuos"]
        return f"Shapiro-Wilk W = {F.num(s['w'], 3)}, {F.p(s['p'])}"
    if g == "residuos_leverage" and ex.get("influyentes"):
        i = ex["influyentes"]
        return f"{i['cook_1']} con Cook > 1 · {i['cook_4n']} por encima de 4/n"
    if g in ("rootograma", "residuos_devianza", "observado_predicho") and ex.get("dispersion") is not None:
        return f"dispersión de Pearson (Poisson) = {F.num(ex['dispersion'], 3)}"
    if g == "roc" and tb.get("roc"):
        auc = ((d.get("validacion") or {}).get("fuera") or {}).get("auc")
        return (f"AUC = {F.num(auc, 3)} (fuera de muestra)" if auc is not None and tb["roc"].get("fuera_de_muestra")
                else "curva con las predicciones en la muestra")
    if g == "calibracion":
        b = ((d.get("validacion") or {}).get("fuera") or {}).get("brier")
        return f"Brier = {F.num(b, 3)} (fuera de muestra)" if b is not None else None
    if g in ("efecto", "probabilidad_predictor"):
        return "resto de predictores en su valor típico"
    sup = {s["nombre"]: s for s in d.get("supuestos") or []}
    if g == "prediccion_serie" and pr.get("puntos"):
        return f"bandas IP 80 % y 95 % · {pr.get('horizonte', len(pr['puntos']))} periodos por delante"
    if g in ("acf_residuos", "residuos_tiempo") and "Residuos sin autocorrelación" in sup:
        return sup["Residuos sin autocorrelación"]["detalle"]
    if g == "histograma_residuos" and "Residuos normales" in sup:
        return sup["Residuos normales"]["detalle"]
    if g == "acf_pacf_diferenciada":
        a = tb.get("acf_diferenciada") or {}
        return f"serie con d = {a.get('d', 0)}, D = {a.get('D', 0)} diferencias" if a else None
    if g == "candidatos_aic" and tb.get("candidatos_aic"):
        cs = tb["candidatos_aic"]
        otros = [x for x in cs if not x.get("elegido") and x.get("delta") is not None]
        mejores = sum(x["delta"] < 0 for x in otros)
        cerca = sum(0 <= x["delta"] < 2 for x in otros)
        txt = f"{len(otros)} órdenes vecinos · {cerca} a menos de 2 puntos de AICc del elegido"
        return txt + (f" · {mejores} con AICc menor" if mejores else "")
    if g == "error_horizonte":
        mh = (d.get("validacion") or {}).get("mase_h") or []
        if mh and mh[0] is not None and mh[-1] is not None:
            return f"MASE a 1 paso = {F.num(mh[0], 3)} · a {len(mh)} pasos = {F.num(mh[-1], 3)}"
    if g in ("checkresiduals", "checkresiduals_regresion") and tb.get(g):
        k = tb[g]
        nombre = "LM" if k["test"] == "Breusch-Godfrey" else "Q*"
        txt = f"{k['test']}: {nombre} = {F.num(k['estadistico'], 4)}, df = {k['df']}, {F.p(k['p'])}"
        if g == "checkresiduals_regresion":
            txt += (" · residuos autocorrelacionados: hacen falta los errores ARIMA" if k["p"] < 0.05
                    else " · sin autocorrelación: bastaría la regresión lineal")
        return txt
    if g == "train_test":
        po = [p for p in (d.get("validacion") or {}).get("por_origen") or [] if p.get("prediccion")]
        if po:
            return f"entrenado hasta el periodo {po[-1]['origen']}; el test son los {len(po[-1]['prediccion'])} siguientes"
    if g == "componentes":
        return "descomposición del ETS: nivel, pendiente y estacionalidad"
    if g in ("validacion", "error_folds"):
        return t.get("validacion", "")[:160] or None
    return None


def tarjeta_modelo(d: dict, grafico: str | None = None) -> dict | None:
    if not d or d.get("estado") != "ok":
        return None
    t = d.get("texto") or {}
    dt = d.get("datos") or {}
    titulo = f"{d.get('nombre_modelo', 'Modelo')} · {F.n(dt.get('n_total', 0), dt.get('n'))}"
    lineas: list[str] = []
    if t.get("global"):
        g = t["global"].replace("Contraste global: ", "")
        pa = d.get("p_ajustado") or {}
        if pa.get("familia", 1) > 1 and pa.get("valor") is not None:
            g += f" · p_BH {F.p(pa['valor']).replace('p ', '', 1)} ({pa['familia']} contrastes)"
        lineas.append(g)
    for x in (_ajuste(d), _metrica(d), _linea_grafico(d, grafico or "")):
        if x and x not in lineas:
            lineas.append(x)
    sem = [{"nombre": s["nombre"], "estado": s["estado"], "detalle": s.get("detalle", "")} for s in d.get("supuestos") or []]
    compacta = [x for x in (_p_texto(d, corto=True), _metrica(d, corto=True)) if x] or lineas[:2]
    out: dict[str, Any] = {"titulo": titulo, "lineas": lineas[:5], "compacta": compacta[:2], "semaforo": sem,
                           "punto": _peor(sem)}
    if t.get("hipotesis") or d.get("hipotesis"):
        h = d.get("hipotesis") or {}
        out["hipotesis"] = f"H0: {h.get('h0')} · H1: {h.get('h1')}" if h else t["hipotesis"]
    if d.get("modo") == "manual":
        out["aviso"] = "Modelo definido a mano" + (f" a partir de {d['base']}" if d.get("base") else "")
    elif d.get("avisos"):
        out["aviso"] = d["avisos"][0]
    return out


def tarjeta_comparacion(c: dict) -> dict | None:
    if not c or c.get("estado") != "ok":
        return None
    lineas = [x for x in ((c.get("texto") or {}).get("mejor"), (c.get("texto") or {}).get("aic")) if x]
    return {"titulo": f"Comparación · {len(c.get('candidatos') or [])} modelos · {F.n((c.get('datos') or {}).get('n', 0))}",
            "lineas": lineas, "compacta": lineas[:1], "semaforo": [], "punto": "neutro"}
