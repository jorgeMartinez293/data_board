"""Ajuste de los modelos M (regresión lineal y GLM) con statsmodels, con una interfaz común.

Convenciones elegidas para coincidir con R (validado en tests/test_modelos_contra_r.py):
- AIC/BIC cuentan todos los parámetros estimados, también σ (lineal), la dispersión (Gamma) y θ (binomial
  negativa), como `AIC()` de R.
- Lineal y Gamma usan la t de Student con los gl residuales; logística, Poisson y binomial negativa, la z
  (como `summary.glm`).
- Binomial negativa: θ por máxima verosimilitud y errores típicos condicionados a θ (como `MASS::glm.nb`).
- Gamma: dispersión de Pearson para los errores típicos; dispersión devianza/n para el AIC (como R).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import statsmodels.api as sm
from scipy import stats

from ..stats.errores import NoAplica


@dataclass
class Ajuste:
    modelo: str
    nombres: list[str]
    params: np.ndarray
    cov: np.ndarray
    df_resid: float
    usa_t: bool
    llf: float
    n_par: int  # parámetros para el AIC
    n: int
    ajustados: np.ndarray  # media ajustada (escala de la respuesta)
    eta: np.ndarray  # predictor lineal
    y: np.ndarray
    X: np.ndarray
    offset: np.ndarray | None
    sigma: float | None = None  # lineal: error típico residual
    dispersion: float | None = None  # Gamma: dispersión de Pearson
    theta: float | None = None  # binomial negativa
    devianza: float | None = None
    devianza_nula: float | None = None
    llf_nulo: float | None = None
    resultado: object = None  # objeto de statsmodels (diagnósticos)
    avisos: list[str] = field(default_factory=list)

    # ---------------------------------------------------------------- inferencia
    @property
    def ee(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov))

    @property
    def estadisticos(self) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.params / self.ee

    @property
    def pvalores(self) -> np.ndarray:
        z = np.abs(self.estadisticos)
        if self.usa_t:
            return 2 * stats.t.sf(z, self.df_resid)
        return 2 * stats.norm.sf(z)

    def critico(self, nivel: float) -> float:
        a = (1 + nivel) / 2
        return float(stats.t.ppf(a, self.df_resid) if self.usa_t else stats.norm.ppf(a))

    def ic(self, nivel: float) -> np.ndarray:
        c = self.critico(nivel)
        return np.column_stack([self.params - c * self.ee, self.params + c * self.ee])

    @property
    def aic(self) -> float:
        return float(-2 * self.llf + 2 * self.n_par)

    @property
    def bic(self) -> float:
        return float(-2 * self.llf + np.log(self.n) * self.n_par)

    # ---------------------------------------------------------------- predicción
    def inversa(self, eta: np.ndarray) -> np.ndarray:
        if self.modelo in ("lineal", "lineal_robusta"):
            return eta
        with np.errstate(over="ignore"):
            if self.modelo == "logistica":
                return 1 / (1 + np.exp(-eta))
            return np.exp(eta)

    def predecir(self, X: np.ndarray, offset: np.ndarray | None = None, nivel: float = 0.95) -> dict[str, np.ndarray]:
        """Media con IC (calculado en la escala del enlace y transformado) e intervalo de predicción de una
        observación nueva cuando tiene sentido."""
        eta = X @ self.params + (0 if offset is None else offset)
        se = np.sqrt(np.einsum("ij,jk,ik->i", X, self.cov, X))
        c = self.critico(nivel)
        out = {"media": self.inversa(eta), "ic_inf": self.inversa(eta - c * se), "ic_sup": self.inversa(eta + c * se),
               "ee_enlace": se}
        a = (1 - nivel) / 2
        mu = out["media"]
        if self.modelo in ("lineal", "lineal_robusta"):
            sp = np.sqrt(se**2 + self.sigma**2)
            out["ip_inf"], out["ip_sup"] = eta - c * sp, eta + c * sp
        elif self.modelo == "poisson":
            out["ip_inf"], out["ip_sup"] = stats.poisson.ppf(a, mu), stats.poisson.ppf(1 - a, mu)
        elif self.modelo == "binomial_negativa":
            p = self.theta / (self.theta + mu)
            out["ip_inf"], out["ip_sup"] = stats.nbinom.ppf(a, self.theta, p), stats.nbinom.ppf(1 - a, self.theta, p)
        elif self.modelo == "gamma":
            k = 1 / self.dispersion
            out["ip_inf"], out["ip_sup"] = stats.gamma.ppf(a, k, scale=mu / k), stats.gamma.ppf(1 - a, k, scale=mu / k)
        return out

    def predecir_media(self, X: np.ndarray, offset: np.ndarray | None = None) -> np.ndarray:
        return self.inversa(X @ self.params + (0 if offset is None else offset))


def ajustar(modelo: str, X: np.ndarray, y: np.ndarray, nombres: list[str], offset: np.ndarray | None = None) -> Ajuste:
    n, k = X.shape
    if n <= k:
        raise NoAplica(f"Hay {n} filas útiles para {k} coeficientes; hacen falta más filas que coeficientes.")
    rango = np.linalg.matrix_rank(X)
    if rango < k:
        raise NoAplica("Hay predictores redundantes (combinación exacta de otros); quita alguno.",
                       "Revisa columnas duplicadas o categorías que siempre van juntas.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if modelo in ("lineal", "lineal_robusta"):
            return _lineal(modelo, X, y, nombres)
        if modelo == "logistica":
            return _glm(modelo, X, y, nombres, offset, sm.families.Binomial(), usa_t=False)
        if modelo == "poisson":
            _recuento(y)
            return _glm(modelo, X, y, nombres, offset, sm.families.Poisson(), usa_t=False)
        if modelo == "binomial_negativa":
            _recuento(y)
            return _negbin(X, y, nombres, offset)
        if modelo == "gamma":
            if np.any(y <= 0):
                raise NoAplica("El modelo Gamma necesita una respuesta estrictamente positiva.", "lineal")
            return _gamma(X, y, nombres)
    raise NoAplica(f"Modelo «{modelo}» no disponible.")


def _recuento(y: np.ndarray) -> None:
    if np.any(y < 0) or np.any(np.mod(y, 1) != 0):
        raise NoAplica("Poisson y binomial negativa necesitan recuentos (enteros ≥ 0).", "lineal")


def _lineal(modelo: str, X, y, nombres) -> Ajuste:
    r = sm.OLS(y, X).fit()
    cov = r.cov_params() if modelo == "lineal" else r.get_robustcov_results(cov_type="HC3", use_t=True).cov_params()
    n, k = X.shape
    a = Ajuste(modelo=modelo, nombres=nombres, params=np.asarray(r.params), cov=np.asarray(cov),
               df_resid=float(r.df_resid), usa_t=True, llf=float(r.llf), n_par=k + 1, n=n,
               ajustados=np.asarray(r.fittedvalues), eta=np.asarray(r.fittedvalues), y=y, X=X, offset=None,
               sigma=float(np.sqrt(r.scale)), resultado=r)
    a.devianza = float(r.ssr)
    a.devianza_nula = float(((y - y.mean()) ** 2).sum())
    a.llf_nulo = float(sm.OLS(y, np.ones((n, 1))).fit().llf)
    return a


def _glm(modelo, X, y, nombres, offset, familia, usa_t) -> Ajuste:
    m = sm.GLM(y, X, family=familia, offset=offset)
    try:
        r = m.fit(tol=1e-12, maxiter=200)
        if not np.all(np.isfinite(r.params)) or not np.all(np.isfinite(r.bse)):
            raise np.linalg.LinAlgError("no finito")
    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
        # separación: los coeficientes divergen. Como R, se para en 25 iteraciones y se avisa.
        try:
            r = m.fit(tol=1e-8, maxiter=25)
        except (np.linalg.LinAlgError, ValueError, FloatingPointError) as e:
            raise NoAplica("El ajuste no converge: algún predictor separa perfectamente la respuesta.",
                           "Quita ese predictor o agrupa sus valores.") from e
    n, k = X.shape
    a = Ajuste(modelo=modelo, nombres=nombres, params=np.asarray(r.params), cov=np.asarray(r.cov_params()),
               df_resid=float(r.df_resid), usa_t=usa_t, llf=float(r.llf), n_par=k, n=n,
               ajustados=np.asarray(r.fittedvalues), eta=np.asarray(X @ r.params + (0 if offset is None else offset)),
               y=y, X=X, offset=offset, devianza=float(r.deviance), devianza_nula=float(r.null_deviance), resultado=r)
    a.llf_nulo = float(sm.GLM(y, np.ones((n, 1)), family=familia, offset=offset).fit().llf)
    if modelo == "logistica":
        _separacion(a)
    if not r.converged:
        a.avisos.append("El ajuste no convergió del todo; las cifras pueden ser inestables.")
    return a


def _separacion(a: Ajuste) -> None:
    p = a.ajustados
    if np.mean((p < 1e-8) | (p > 1 - 1e-8)) > 0 or np.any(np.abs(a.params[1:]) > 15):
        a.avisos.append("Separación (casi) perfecta: algún predictor clasifica sin error y sus odds ratio no son "
                        "fiables (tienden a infinito).")


def _negbin(X, y, nombres, offset) -> Ajuste:
    n, k = X.shape
    nb = sm.NegativeBinomial(y, X, offset=offset, loglike_method="nb2")
    try:
        start = np.append(sm.GLM(y, X, family=sm.families.Poisson(), offset=offset).fit().params, 0.5)
        rn = nb.fit(start_params=start, disp=0, maxiter=500, method="bfgs")
        rn = nb.fit(start_params=rn.params, disp=0, maxiter=200, method="newton")
    except Exception as e:  # noqa: BLE001
        raise NoAplica(f"La binomial negativa no convergió ({type(e).__name__}).", "poisson") from e
    alpha = float(rn.params[-1])
    if not alpha > 1e-8:
        raise NoAplica("No hay sobredispersión: la binomial negativa degenera en Poisson.", "poisson")
    fam = sm.families.NegativeBinomial(alpha=alpha)
    r = sm.GLM(y, X, family=fam, offset=offset).fit(tol=1e-12, maxiter=200)
    a = Ajuste(modelo="binomial_negativa", nombres=nombres, params=np.asarray(r.params), cov=np.asarray(r.cov_params()),
               df_resid=float(r.df_resid), usa_t=False, llf=float(rn.llf), n_par=k + 1, n=n,
               ajustados=np.asarray(r.fittedvalues), eta=np.asarray(X @ r.params + (0 if offset is None else offset)),
               y=y, X=X, offset=offset, theta=1 / alpha, devianza=float(r.deviance),
               devianza_nula=float(r.null_deviance), resultado=r)
    try:
        nb0 = sm.NegativeBinomial(y, np.ones((n, 1)), offset=offset, loglike_method="nb2").fit(disp=0, maxiter=300)
        a.llf_nulo = float(nb0.llf)
    except Exception:  # noqa: BLE001
        a.llf_nulo = None
    return a


def _gamma_llf(y, mu, disp) -> float:
    k = 1 / disp
    return float(stats.gamma.logpdf(y, k, scale=mu / k).sum())


def _gamma(X, y, nombres) -> Ajuste:
    fam = sm.families.Gamma(link=sm.families.links.Log())
    r = sm.GLM(y, X, family=fam).fit(tol=1e-12, maxiter=200)
    n, k = X.shape
    mu = np.asarray(r.fittedvalues)
    disp_aic = float(r.deviance) / n
    a = Ajuste(modelo="gamma", nombres=nombres, params=np.asarray(r.params), cov=np.asarray(r.cov_params()),
               df_resid=float(r.df_resid), usa_t=True, llf=_gamma_llf(y, mu, disp_aic), n_par=k + 1, n=n,
               ajustados=mu, eta=np.log(mu), y=y, X=X, offset=None, dispersion=float(r.scale),
               devianza=float(r.deviance), devianza_nula=float(r.null_deviance), resultado=r)
    r0 = sm.GLM(y, np.ones((n, 1)), family=fam).fit()
    a.llf_nulo = _gamma_llf(y, np.asarray(r0.fittedvalues), float(r0.deviance) / n)
    return a


def contraste_global(a: Ajuste) -> dict | None:
    """F en lineal (Wald robusto en la robusta), F de devianzas en Gamma, razón de verosimilitudes en el resto."""
    k = a.X.shape[1] - 1
    if k == 0:
        return None
    if a.modelo == "lineal":
        r = a.resultado
        return {"nombre": "F", "valor": float(r.fvalue), "gl": [k, a.df_resid], "p": float(r.f_pvalue)}
    if a.modelo == "lineal_robusta":
        R = np.eye(k + 1)[1:]
        b = R @ a.params
        V = R @ a.cov @ R.T
        f = float(b @ np.linalg.solve(V, b) / k)
        return {"nombre": "F (robusta HC3)", "valor": f, "gl": [k, a.df_resid], "p": float(stats.f.sf(f, k, a.df_resid))}
    if a.modelo == "gamma":
        f = (a.devianza_nula - a.devianza) / k / a.dispersion
        return {"nombre": "F", "valor": float(f), "gl": [k, a.df_resid], "p": float(stats.f.sf(f, k, a.df_resid))}
    if a.llf_nulo is None:
        return None
    lr = max(0.0, 2 * (a.llf - a.llf_nulo))
    return {"nombre": "χ² (razón de verosimilitudes)", "valor": float(lr), "gl": [k], "p": float(stats.chi2.sf(lr, k))}
