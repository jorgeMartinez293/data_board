"""Validación honesta: toda métrica de «lo bien que predice» sale de datos que el modelo no vio.

- k-fold (estratificado si la respuesta es binaria) u holdout, con semilla = hash del fichero + spec.
- Todo lo que se aprende de los datos (niveles, estandarización, selección por AIC) se hace dentro de cada
  fold. Las filas del fold de prueba con un nivel que no aparece en entrenamiento se excluyen (y se cuentan).
- Las métricas dependen del tipo de respuesta, no del modelo, para poder comparar una lineal con una
  logística o una Poisson con una binomial negativa.
"""

from __future__ import annotations

import copy

import numpy as np
import polars as pl

from ..stats.errores import NoAplica
from .ajuste import ajustar
from .catalogo import BINARIA, MIN_FILAS_CV, RECUENTO, UMBRAL_SOBREAJUSTE
from .diseno import Diseno
from .seleccion import hacia_atras
from .spec import SpecModelo

# métrica principal por tipo de respuesta (la que decide «mejor» y el aviso de sobreajuste); menor es mejor
PRINCIPAL = {BINARIA: "log_loss", RECUENTO: "devianza_media"}
NOMBRES = {"mase": "MASE", "rmse": "RMSE", "mae": "MAE", "r2": "R² fuera de muestra", "auc": "AUC", "brier": "Brier",
           "log_loss": "log-loss", "exactitud": "exactitud (umbral 0,5)", "sensibilidad": "sensibilidad (umbral 0,5)",
           "especificidad": "especificidad (umbral 0,5)", "devianza_media": "devianza de Poisson media",
           "mape": "MAPE (%)"}
MAYOR_MEJOR = {"auc", "r2", "exactitud", "sensibilidad", "especificidad"}


def principal(tipo_resp: str) -> str:
    return PRINCIPAL.get(tipo_resp, "rmse")


def particiones(n: int, tipo: str, k: int, prop_test: float, semilla: int, y: np.ndarray | None = None,
                estratificar: bool = False) -> list[np.ndarray]:
    """Lista de índices de prueba (uno por fold)."""
    rng = np.random.default_rng(semilla)
    if tipo == "holdout":
        if estratificar and y is not None:
            test = []
            for c in np.unique(y):
                idx = np.flatnonzero(y == c)
                rng.shuffle(idx)
                test.append(idx[: max(1, round(prop_test * len(idx)))])
            return [np.sort(np.concatenate(test))]
        idx = rng.permutation(n)
        return [np.sort(idx[: max(1, round(prop_test * n))])]
    folds = [[] for _ in range(k)]
    if estratificar and y is not None:
        desplaz = 0
        for c in np.unique(y):
            idx = np.flatnonzero(y == c)
            rng.shuffle(idx)
            for j, i in enumerate(idx):
                folds[(j + desplaz) % k].append(i)
            desplaz += len(idx)
    else:
        for j, i in enumerate(rng.permutation(n)):
            folds[j % k].append(i)
    return [np.sort(np.array(f, dtype=int)) for f in folds]


def auc(y: np.ndarray, p: np.ndarray) -> float | None:
    pos, neg = y == 1, y == 0
    if pos.sum() == 0 or neg.sum() == 0:
        return None
    from scipy.stats import rankdata

    r = rankdata(p)
    return float((r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * neg.sum()))


def metricas(tipo_resp: str, y: np.ndarray, mu: np.ndarray, media_train: float | None = None) -> dict[str, float | None]:
    if tipo_resp == BINARIA:
        p = np.clip(mu, 1e-12, 1 - 1e-12)
        clase = p >= 0.5
        pos, neg = y == 1, y == 0
        return {
            "auc": auc(y, p),
            "brier": float(np.mean((p - y) ** 2)),
            "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
            "exactitud": float(np.mean(clase == pos)),
            "sensibilidad": float(np.mean(clase[pos])) if pos.any() else None,
            "especificidad": float(np.mean(~clase[neg])) if neg.any() else None,
        }
    err = y - mu
    out = {"rmse": float(np.sqrt(np.mean(err**2))), "mae": float(np.mean(np.abs(err)))}
    base = y.mean() if media_train is None else media_train
    sst = float(((y - base) ** 2).sum())
    out["r2"] = None if sst == 0 else float(1 - (err**2).sum() / sst)
    if tipo_resp == RECUENTO:
        m = np.clip(mu, 1e-12, None)
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(y > 0, y * np.log(y / m), 0.0)
        out["devianza_media"] = float(np.mean(2 * (t - (y - m))))
    return out


def _ajustar_spec(df: pl.DataFrame, spec: SpecModelo, tipo_resp: str, modelo: str):
    if spec.seleccion == "aic_atras" and spec.predictores:
        spec, _ = hacia_atras(df, spec, tipo_resp, modelo)
    d = Diseno.aprender(df, spec, tipo_resp)
    X, y, off, _ = d.matriz(df)
    return d, ajustar(modelo, X, y, d.nombres, off)


def validar(df: pl.DataFrame, spec: SpecModelo, tipo_resp: str, modelo: str, semilla: int,
            folds: list[np.ndarray] | None = None) -> dict:
    """`df` ya son las filas completas. Devuelve métricas fuera y dentro de muestra, por fold y el aviso."""
    v = spec.validacion
    n = df.height
    if v.tipo == "ninguna":
        return {"tipo": "ninguna"}
    if n < MIN_FILAS_CV:
        return {"tipo": "ninguna", "motivo": f"Con {n} filas no hay validación cruzada fiable (mínimo {MIN_FILAS_CV}); "
                                            "las métricas son en la propia muestra y no se compara."}
    if folds is None:
        y0 = Diseno.aprender(df, copy.deepcopy(spec), tipo_resp).respuesta(df)[0] if tipo_resp == BINARIA else None
        folds = particiones(n, v.tipo, v.k, v.prop_test, semilla, y0, estratificar=tipo_resp == BINARIA)
    ys, mus, medias, por_fold, dentro, excluidas, fallos = [], [], [], [], [], 0, 0
    for i, test in enumerate(folds):
        mask = np.ones(n, dtype=bool)
        mask[test] = False
        tr, te = df.filter(pl.Series(mask)), df.filter(pl.Series(~mask))
        try:
            d, a = _ajustar_spec(tr, copy.deepcopy(spec), tipo_resp, modelo)
            Xt, yt, offt, ok = d.matriz(te)
        except NoAplica:
            fallos += 1
            continue
        excluidas += int((~ok).sum())
        if len(yt) == 0:
            continue
        mu = a.predecir_media(Xt, offt)
        media_tr = float(a.y.mean())
        m = metricas(tipo_resp, yt, mu, media_tr)
        m["fold"] = i + 1
        m["n_test"] = int(len(yt))
        por_fold.append(m)
        dentro.append(metricas(tipo_resp, a.y, a.ajustados))
        ys.append(yt)
        mus.append(mu)
        medias.append(media_tr)
    if not por_fold:
        return {"tipo": "ninguna", "motivo": "No se pudo ajustar el modelo en ningún fold."}
    y_all, mu_all = np.concatenate(ys), np.concatenate(mus)
    fuera = metricas(tipo_resp, y_all, mu_all)
    if tipo_resp != BINARIA:
        # R² fuera de muestra con la media de entrenamiento de cada fold como referencia
        sse = float(sum(((yt - mu) ** 2).sum() for yt, mu in zip(ys, mus)))
        sst = float(sum(((yt - mt) ** 2).sum() for yt, mt in zip(ys, medias)))
        fuera["r2"] = None if sst <= 0 else 1 - sse / sst
    dentro_m = {k: float(np.mean([d[k] for d in dentro if d.get(k) is not None]))
                for k in dentro[0] if any(d.get(k) is not None for d in dentro)}
    clave = principal(tipo_resp)
    sobre = None
    if fuera.get(clave) is not None and dentro_m.get(clave):
        sobre = fuera[clave] > (1 + UMBRAL_SOBREAJUSTE) * dentro_m[clave]
    return {"tipo": v.tipo, "k": len(folds) if v.tipo == "kfold" else None, "prop_test": v.prop_test if v.tipo == "holdout" else None,
            "fuera": fuera, "dentro": dentro_m, "por_fold": por_fold, "principal": clave, "sobreajuste": sobre,
            "excluidas": excluidas, "fallos": fallos, "n_predicciones": int(len(y_all)),
            "pred_fuera": {"y": y_all, "mu": mu_all}}
