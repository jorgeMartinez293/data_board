"""Motor de series temporales (etapa 8, fase S1).

Una serie regular (`stats.t_series.serie`: fecha + valor, agregada a una rejilla si hace falta) se ajusta con
uno de estos modelos:

* `tslm`: tendencia lineal + efectos estacionales (MCO, como `forecast::tslm`).
* `ets`: suavizado exponencial (ETS / Holt-Winters), fijo («AAN», «MAM»...) o automático («ZZZ», como `ets`).
* `arima`: órdenes fijos (p,d,q)(P,D,Q)[m], como `forecast::Arima`.
* `auto_arima`: selección automática (algoritmo de Hyndman-Khandakar, como `auto.arima`). Es el modelo por defecto.
* `regresion_dinamica`: regresión con errores ARIMA automáticos (`auto.arima` con `xreg`).

Motores: "python" (statsforecast, que porta los algoritmos de `forecast`, y statsmodels para tslm) y "r"
(Rscript + `forecast`, la puerta a R; también el oráculo de los tests). Los dos devuelven el mismo `AjusteSerie`.

La validación es rolling origin con ventana creciente: en cada origen se vuelve a ajustar el modelo (también la
selección automática) solo con el pasado y se predicen h pasos.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..avance import informar

R_SCRIPT = Path(__file__).parent / "r" / "series.R"
NIVELES = (80, 95)
ORIGENES = 12
MODELOS_SERIE = ("tslm", "ets", "arima", "auto_arima", "regresion_dinamica")


class ErrorSerie(Exception):
    """El modelo no se pudo ajustar (no converge, serie demasiado corta para la estacionalidad...)."""


@dataclass
class AjusteSerie:
    descripcion: str  # «ARIMA(0,1,1)(0,1,1)[12]», «ETS(M,Ad,M)», «tslm»
    media: np.ndarray  # predicción puntual, h valores
    bandas: dict[int, tuple[np.ndarray, np.ndarray]]  # nivel -> (inferior, superior)
    ajustados: np.ndarray
    residuos: np.ndarray
    coef: dict[str, float] = field(default_factory=dict)
    se: dict[str, float] = field(default_factory=dict)
    aic: float | None = None
    aicc: float | None = None
    bic: float | None = None
    sigma2: float | None = None
    orden: tuple[int, int, int] | None = None
    estacional: tuple[int, int, int] | None = None
    motor: str = "python"
    componentes: dict[str, np.ndarray] | None = None  # ETS: nivel, pendiente, estación (en cada periodo)


# ======================================================================= motor Python
def _niveles(niveles) -> list[int]:
    return sorted(int(n) for n in niveles)


def _sf_bandas(pred: dict, niveles: list[int]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    return {n: (np.asarray(pred[f"lo-{n}"], float), np.asarray(pred[f"hi-{n}"], float)) for n in niveles}


def _arima_desc(arma, cte: dict) -> tuple[str, tuple, tuple]:
    p, q, P, Q, m, d, D = (int(a) for a in arma)
    txt = f"ARIMA({p},{d},{q})" + (f"({P},{D},{Q})[{m}]" if (P or D or Q) else "")
    if "drift" in cte:
        txt += " con deriva"
    elif "intercept" in cte:
        txt += " con media no nula"
    return txt, (p, d, q), (P, D, Q)


def _sf_arima(y, m, spec, h, niveles, xreg, xfut) -> AjusteSerie:
    from statsforecast.models import ARIMA, AutoARIMA

    mod = spec["modelo"]
    if mod in ("auto_arima", "regresion_dinamica"):
        n = len(y)
        est = AutoARIMA(season_length=m, approximation=(n > 150 or m > 12))
    else:
        orden = tuple(spec.get("orden") or (0, 0, 0))
        est_o = tuple(spec.get("estacional") or (0, 0, 0))
        cte = spec.get("constante", True)
        dd = orden[1] + est_o[1]
        est = ARIMA(order=orden, seasonal_order=est_o, season_length=m,
                    include_mean=bool(cte and dd == 0), include_drift=bool(cte and dd == 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = est.fit(np.asarray(y, float), X=xreg)
        pred = fit.predict(h, X=xfut, level=niveles)
        ajust = np.asarray(fit.predict_in_sample()["fitted"], float)
    md = fit.model_
    coef = {k: float(v) for k, v in (md.get("coef") or {}).items()}
    var = np.asarray(md.get("var_coef")) if md.get("var_coef") is not None else None
    se = {}
    if var is not None and var.ndim == 2 and var.shape[0] == len(coef):
        se = {k: float(np.sqrt(max(var[i, i], 0.0))) for i, k in enumerate(coef)}
    _se_regresion(se, coef, md, len(y), m, xreg)
    desc, orden, estacional = _arima_desc(md["arma"], coef)
    return AjusteSerie(desc, np.asarray(pred["mean"], float), _sf_bandas(pred, niveles), ajust,
                       np.asarray(y, float) - ajust, coef, se, _f(md.get("aic")), _f(md.get("aicc")),
                       _f(md.get("bic")), _f(md.get("sigma2")), orden, estacional)


def _sf_ets(y, m, spec, h, niveles) -> AjusteSerie:
    from statsforecast.models import AutoETS

    codigo = (spec.get("ets") or "ZZZ").upper()
    if m <= 1 and len(codigo) == 3 and codigo[2] in "AMZ":
        codigo = codigo[:2] + "N"          # sin estacionalidad posible
    y = np.asarray(y, float)

    def fitted(model, values):
        return AutoETS(season_length=max(m, 1), model=model, damped=spec.get("amortiguada")).fit(values)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = fitted(codigo, y)
        last = max(m, 4)
        if codigo[1:2] == "Z" and str(fit.model_.get("components") or "")[1:2] == "N" and len(y) >= 3 * last + 4:
            # The optimiser often stops early with a trend and AICc then prefers no trend on series that clearly grow:
            # the last season, left out, decides.
            error = {c: np.abs(fitted(c, y[:-last]).predict(last)["mean"] - y[-last:]).mean()
                     for c in (codigo, f"{codigo[0]}A{codigo[2:]}")}
            best = min(error, key=error.get)
            fit = fit if best == codigo else fitted(best, y)
        pred = fit.predict(h, level=niveles)
    md = fit.model_
    ajust = np.asarray(md["fitted"], float)
    nombres = ["alpha", "beta", "gamma", "phi"]
    par = list(np.asarray(md.get("par"), float))
    coef = {k: v for k, v in zip(nombres, par) if np.isfinite(v)}
    a = AjusteSerie(str(md["method"]), np.asarray(pred["mean"], float), _sf_bandas(pred, niveles), ajust,
                    np.asarray(y, float) - ajust, coef, {}, _f(md.get("aic")), _f(md.get("aicc")),
                    _f(md.get("bic")), _f(md.get("sigma2")))
    a.componentes = _componentes_ets(md)
    return a


def _componentes_ets(md: dict) -> dict[str, np.ndarray] | None:
    """Estados del ETS tras cada dato: nivel, pendiente (si hay tendencia) y estación del periodo en curso."""
    try:
        st = np.asarray(md["states"], float)[1:]
        comp = str(md.get("components") or "")
        out = {"nivel": st[:, 0]}
        i = 1
        if len(comp) > 1 and comp[1] != "N":
            out["pendiente"] = st[:, i]
            i += 1
        if len(comp) > 2 and comp[2] != "N" and st.shape[1] > i:
            out["estacion"] = st[:, i]
        return out
    except (KeyError, IndexError, TypeError, ValueError):
        return None


def diseno_tslm(idx, m: int) -> np.ndarray:
    """Matriz de tslm: constante, tendencia (1..n) y dummies de la estación 2 a la m."""
    idx = np.asarray(idx)
    cols = [np.ones(len(idx)), idx + 1.0]
    if m > 1:
        est = idx % m
        cols += [(est == k).astype(float) for k in range(1, m)]
    return np.column_stack(cols)


def _tslm(y, m, spec, h, niveles) -> AjusteSerie:
    """y ~ tendencia + estación (dummies de la 2 a la m), como forecast::tslm."""
    import statsmodels.api as sm

    y = np.asarray(y, float)
    n = len(y)

    def diseno(idx):
        return diseno_tslm(idx, m)

    X = diseno(np.arange(n))
    if n <= X.shape[1] + 1:
        raise ErrorSerie(f"Hacen falta más de {X.shape[1] + 1} puntos para tendencia + {m} estaciones.")
    fit = sm.OLS(y, X).fit()
    Xf = diseno(np.arange(n, n + h))
    pr = fit.get_prediction(Xf)
    bandas = {}
    for nv in niveles:
        sf = pr.summary_frame(alpha=1 - nv / 100)
        bandas[nv] = (sf["obs_ci_lower"].to_numpy(), sf["obs_ci_upper"].to_numpy())
    nombres = ["(Intercept)", "trend"] + [f"season{k + 1}" for k in range(1, m)] if m > 1 else ["(Intercept)", "trend"]
    k = X.shape[1] + 1
    ll = fit.llf
    return AjusteSerie("tslm", pr.predicted_mean, bandas, fit.fittedvalues, fit.resid,
                       dict(zip(nombres, map(float, fit.params))), dict(zip(nombres, map(float, fit.bse))),
                       -2 * ll + 2 * k, -2 * ll + 2 * k + 2 * k * (k + 1) / max(n - k - 1, 1),
                       -2 * ll + np.log(n) * k, float(fit.scale))


def _se_regresion(se: dict, coef: dict, md: dict, n: int, m: int, xreg) -> None:
    """statsforecast da errores estándar casi nulos para los regresores, la media y la deriva (0,02 donde R da 28).
    Se recalculan por mínimos cuadrados generalizados con los errores ARIMA ya estimados: se diferencian y se filtran
    con los polinomios AR/MA la columna de cada término y se usa σ²·(X̃'X̃)⁻¹, que es la parte de la información
    de Fisher de esos coeficientes. Coincide con forecast::Arima (comprobado: 28,04 frente a 28,13)."""
    from scipy.signal import lfilter

    nombres = [k for k in coef if k.startswith("ex_") or k in ("drift", "intercept")]
    sigma2 = _f(md.get("sigma2"))
    if not nombres or not sigma2:
        return
    p, q, P, Q, mm, d, D = (list(md["arma"]) + [0] * 7)[:7]
    mm = mm or m or 1

    def pol(pre: list, est: list, signo: float) -> np.ndarray:
        a1 = np.r_[1.0, [signo * v for v in pre]]
        a2 = np.zeros(mm * len(est) + 1)
        a2[0] = 1.0
        for i, v in enumerate(est):
            a2[(i + 1) * mm] = signo * v
        return np.convolve(a1, a2)

    orden_c = lambda pref: [coef[f"{pref}{i}"] for i in range(1, 100) if f"{pref}{i}" in coef]  # noqa: E731
    num = pol(orden_c("ar"), orden_c("sar"), -1.0)
    den = pol(orden_c("ma"), orden_c("sma"), 1.0)
    dif = np.array([1.0])
    for _ in range(int(d)):
        dif = np.convolve(dif, [1.0, -1.0])
    for _ in range(int(D)):
        sd = np.zeros(mm + 1)
        sd[0], sd[-1] = 1.0, -1.0
        dif = np.convolve(dif, sd)
    cols = []
    for k in nombres:
        if k == "drift":
            cols.append(np.arange(1, n + 1, dtype=float))
        elif k == "intercept":
            cols.append(np.ones(n))
        else:
            j = int(k[3:]) - 1
            if xreg is None or j >= np.asarray(xreg).shape[1]:
                return
            cols.append(np.asarray(xreg, float)[:n, j])
    try:
        Zt = np.column_stack([lfilter(num, den, lfilter(dif, [1.0], c)[len(dif) - 1:]) for c in cols])
        cov = sigma2 * np.linalg.inv(Zt.T @ Zt)
    except (np.linalg.LinAlgError, ValueError):
        return
    for k, v in zip(nombres, np.diag(cov)):
        if np.isfinite(v) and v > 0:
            se[k] = float(np.sqrt(v))


def _f(v) -> float | None:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _boxcox_lambda(y, m) -> float:
    """λ de Box-Cox por el método de Guerrero (como forecast::BoxCox.lambda)."""
    from coreforecast.scalers import boxcox_lambda

    return float(boxcox_lambda(np.asarray(y, float), season_length=max(m, 2), method="guerrero"))


def _bc(y, lam):
    return np.log(y) if abs(lam) < 1e-12 else (np.sign(y) * np.abs(y) ** lam - 1) / lam


def _bc_inv(z, lam):
    if abs(lam) < 1e-12:
        return np.exp(z)
    v = lam * np.asarray(z, float) + 1
    return np.sign(v) * np.abs(v) ** (1 / lam)


def ajustar_python(y, m, spec, h, niveles=NIVELES, xreg=None, xfut=None) -> AjusteSerie:
    """Con `lambda` (Box-Cox) se ajusta sobre la serie transformada y se deshace la transformación en la
    predicción, las bandas y los ajustados (sin corrección de sesgo, como forecast por defecto)."""
    spec = dict(spec)
    y = np.asarray(y, float)
    lam = spec.pop("lambda", None)
    if lam is None:
        return _ajustar_python(y, m, spec, h, niveles, xreg, xfut)
    if (y <= 0).any():
        raise ErrorSerie("La transformación de Box-Cox (o log) necesita valores positivos.")
    lam = _boxcox_lambda(y, m) if lam == "auto" else float(lam)
    a = _ajustar_python(_bc(y, lam), m, spec, h, niveles, xreg, xfut)
    a.media = _bc_inv(a.media, lam)
    a.bandas = {n: (_bc_inv(lo, lam), _bc_inv(hi, lam)) for n, (lo, hi) in a.bandas.items()}
    a.ajustados = _bc_inv(a.ajustados, lam)
    a.residuos = y - a.ajustados   # en la escala original (los del modelo están en la transformada)
    a.coef["lambda"] = lam
    return a


def _ajustar_python(y, m, spec, h, niveles=NIVELES, xreg=None, xfut=None) -> AjusteSerie:
    niveles = _niveles(niveles)
    mod = spec["modelo"]
    try:
        if mod == "tslm":
            return _tslm(y, m, spec, h, niveles)
        if mod == "ets":
            return _sf_ets(y, m, spec, h, niveles)
        if mod in ("arima", "auto_arima", "regresion_dinamica"):
            return _sf_arima(y, m, spec, h, niveles, xreg, xfut)
    except ErrorSerie:
        raise
    except Exception as e:  # noqa: BLE001 — cualquier fallo numérico es «no se pudo ajustar»
        raise ErrorSerie(f"{type(e).__name__}: {e}"[:300]) from e
    raise ErrorSerie(f"Modelo de serie desconocido: {mod}")


# ======================================================================= motor R
def r_disponible() -> bool:
    if shutil.which("Rscript") is None:
        return False
    try:
        out = subprocess.run(["Rscript", "-e", "cat(requireNamespace('forecast', quietly=TRUE))"],
                             capture_output=True, text=True, timeout=60)
        return out.stdout.strip().endswith("TRUE")
    except (OSError, subprocess.SubprocessError):
        return False


def _llamar_r(entrada: dict, timeout: float = 600) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        ent, sal = Path(tmp) / "e.json", Path(tmp) / "s.json"
        ent.write_text(json.dumps(entrada, default=_json))
        p = subprocess.run(["Rscript", str(R_SCRIPT), str(ent), str(sal)], capture_output=True, text=True,
                           timeout=timeout)
        if not sal.exists():
            raise ErrorSerie(f"R falló: {p.stderr[-400:]}")
        out = json.loads(sal.read_text())
    if not out.get("ok"):
        raise ErrorSerie(f"R: {out.get('error')}")
    return out


def _json(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def _spec_r(spec: dict) -> dict:
    return {k: v for k, v in spec.items() if v is not None}


def ajustar_r(y, m, spec, h, niveles=NIVELES, xreg=None, xfut=None) -> AjusteSerie:
    niveles = _niveles(niveles)
    out = _llamar_r({"y": np.asarray(y, float), "m": int(m), "spec": _spec_r(spec), "h": int(h),
                     "niveles": niveles, "xreg": None if xreg is None else np.asarray(xreg, float),
                     "xreg_futuro": None if xfut is None else np.asarray(xfut, float)})
    inf, sup = np.asarray(out["inf"], float).reshape(h, -1), np.asarray(out["sup"], float).reshape(h, -1)
    bandas = {n: (inf[:, i], sup[:, i]) for i, n in enumerate(niveles)}
    return AjusteSerie(out.get("descripcion", ""), np.asarray(out["media"], float), bandas,
                       np.asarray(out["ajustados"], float), np.asarray(out["residuos"], float),
                       {k: float(v) for k, v in (out.get("coef") or {}).items()},
                       {k: float(v) for k, v in (out.get("se") or {}).items()},
                       _f(out.get("aic")), _f(out.get("aicc")), _f(out.get("bic")), _f(out.get("sigma2")),
                       tuple(out["orden"]) if out.get("orden") else None,
                       tuple(out["estacional"]) if out.get("estacional") else None, motor="r")


def ajustar(y, m, spec, h, niveles=NIVELES, xreg=None, xfut=None, motor: str = "python") -> AjusteSerie:
    if motor == "r":
        return ajustar_r(y, m, spec, h, niveles, xreg, xfut)
    return ajustar_python(y, m, spec, h, niveles, xreg, xfut)


# ======================================================================= validación rolling origin
def origenes(n: int, h: int, k: int = ORIGENES, minimo: int = 0) -> list[int]:
    """Los k últimos orígenes con h pasos observados detrás: o = n-h-k+1 ... n-h (tamaño del entrenamiento)."""
    os_ = [o for o in range(n - h - k + 1, n - h + 1) if o >= max(minimo, 3)]
    return os_


def escala_mase(y_train: np.ndarray, m: int) -> float:
    """MAE en muestra del naive estacional (naive si m = 1), la base de MASE."""
    lag = m if m > 1 and len(y_train) > m else 1
    d = np.abs(y_train[lag:] - y_train[:-lag])
    return float(np.mean(d)) if len(d) else float("nan")


@dataclass
class Rolling:
    origenes: list[int]
    predicciones: list[np.ndarray | None]  # una por origen (None si falló)
    errores: np.ndarray  # origen × horizonte (NaN si falló)
    escalas: np.ndarray  # escala MASE de cada origen
    fallos: list[str]
    descripciones: list[str]

    def metricas(self, y: np.ndarray) -> dict[str, Any]:
        e = self.errores
        ok = ~np.isnan(e).all(axis=1)
        if not ok.any():
            return {"origenes": len(self.origenes), "fallos": len(self.fallos)}
        e, esc = e[ok], self.escalas[ok]
        esc = np.where(esc > 0, esc, np.nan)   # serie constante en el entrenamiento: MASE no definido
        ab = np.abs(e)
        reales = np.array([y[o:o + e.shape[1]] for o, b in zip(self.origenes, ok) if b])
        con_ceros = (np.abs(reales) < 1e-12).any()
        with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return self._metricas(e, esc, ab, reales, con_ceros)

    def _metricas(self, e, esc, ab, reales, con_ceros) -> dict[str, Any]:
        out = {
            "origenes": len(self.origenes), "fallos": len(self.fallos), "h": e.shape[1],
            "mase": _nan_none(np.nanmean(ab / esc[:, None])),
            "rmse": float(np.sqrt(np.nanmean(e ** 2))), "mae": float(np.nanmean(ab)),
            "mase_h": [_nan_none(v) for v in np.nanmean(ab / esc[:, None], axis=0)],
            "rmse_h": [float(v) for v in np.sqrt(np.nanmean(e ** 2, axis=0))],
            "mae_h": [float(v) for v in np.nanmean(ab, axis=0)],
        }
        if not con_ceros:
            ape = 100 * ab / np.abs(reales)
            out["mape"] = float(np.nanmean(ape))
            out["mape_h"] = [float(v) for v in np.nanmean(ape, axis=0)]
        return out


def _nan_none(v) -> float | None:
    v = float(v)
    return v if np.isfinite(v) else None


def rolling(y, m, spec, h, k: int = ORIGENES, xreg=None, motor: str = "python", minimo: int = 0,
            lista: list[int] | None = None, limite_s: float | None = None) -> Rolling:
    """`lista`: orígenes concretos (comparar: todos los candidatos en los mismos). `limite_s` (solo motor python):
    se para al pasar ese tiempo, quedándose con los orígenes ya hechos (de los más recientes hacia atrás; al
    menos 3)."""
    y = np.asarray(y, float)
    os_ = list(lista) if lista is not None else origenes(len(y), h, k, minimo)
    if limite_s is not None and motor != "r":
        os_ = sorted(os_, reverse=True)
    preds: list[np.ndarray | None] = []
    fallos, descs = [], []
    if motor == "r":
        informar("Validando con datos no vistos (R)")
        out = _llamar_r({"y": y, "m": int(m), "spec": _spec_r(spec), "h": int(h), "niveles": [80],
                         "xreg": None if xreg is None else np.asarray(xreg, float), "origenes": os_})
        for o, p in zip(os_, out["rolling"]):
            if p.get("ok"):
                preds.append(np.asarray(p["media"], float))
                descs.append(p.get("descripcion", ""))
            else:
                preds.append(None)
                fallos.append(f"origen {o}: {p.get('error')}")
                descs.append("")
    else:
        t0 = time.perf_counter()
        for i, o in enumerate(os_):
            if limite_s is not None and i >= 3 and time.perf_counter() - t0 > limite_s:
                os_ = os_[:i]
                break
            informar("Validando con datos no vistos", i, len(os_))
            try:
                xr = None if xreg is None else np.asarray(xreg)[:o]
                xf = None if xreg is None else np.asarray(xreg)[o:o + h]
                a = ajustar(y[:o], m, spec, h, (80,), xr, xf, motor=motor)
                preds.append(a.media)
                descs.append(a.descripcion)
            except ErrorSerie as e:
                preds.append(None)
                fallos.append(f"origen {o}: {e}")
                descs.append("")
    if os_ and os_ != sorted(os_):   # se recorrieron de los más recientes hacia atrás
        orden = np.argsort(os_)
        os_, preds, descs = [os_[i] for i in orden], [preds[i] for i in orden], [descs[i] for i in orden]
    err = np.full((len(os_), h), np.nan)
    esc = np.array([escala_mase(y[:o], m) for o in os_])
    for i, (o, p) in enumerate(zip(os_, preds)):
        if p is not None and len(p) == h and np.isfinite(p).all():
            err[i] = y[o:o + h] - p
        elif p is not None:
            fallos.append(f"origen {o}: predicción no finita")
    return Rolling(os_, preds, err, esc, fallos, descs)


def horizonte_defecto(n: int, m: int) -> int:
    """Un ciclo estacional (m, como mucho 24) o 6 pasos sin estacionalidad, sin pasar de n/5."""
    h = min(m, 24) if m > 1 else 6
    return int(max(1, min(h, n // 5)))
