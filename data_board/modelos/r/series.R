# Puerta a R para series temporales (etapa 8, fase S1).
# Uso: Rscript series.R entrada.json salida.json
# Entrada: {"y": [...], "m": 12, "spec": {...}, "h": 12, "niveles": [80, 95],
#           "xreg": [[...]] | null, "xreg_futuro": [[...]] | null, "origenes": [n1, n2, ...] | null}
# Con "origenes" hace rolling origin: para cada o ajusta con y[1:o] (y xreg[1:o, ]) y predice h pasos.
suppressPackageStartupMessages({library(forecast); library(jsonlite)})

args <- commandArgs(trailingOnly = TRUE)
ent <- fromJSON(args[1], simplifyVector = TRUE)

ajustar <- function(y, spec, xreg = NULL) {
  lam <- spec$lambda
  if (!is.null(lam) && identical(lam, "auto")) lam <- BoxCox.lambda(y)
  mod <- spec$modelo
  if (mod == "auto_arima" || mod == "regresion_dinamica") {
    auto.arima(y, xreg = xreg, lambda = lam)
  } else if (mod == "arima") {
    est <- if (is.null(spec$estacional)) c(0, 0, 0) else spec$estacional
    cte <- if (is.null(spec$constante)) TRUE else spec$constante
    d <- spec$orden[2]; D <- est[2]
    Arima(y, order = spec$orden, seasonal = est, xreg = xreg, lambda = lam,
          include.mean = cte && (d + D == 0), include.drift = cte && (d + D == 1))
  } else if (mod == "ets") {
    m <- if (is.null(spec$ets)) "ZZZ" else spec$ets
    ets(y, model = m, damped = spec$amortiguada, lambda = lam)
  } else if (mod == "tslm") {
    if (frequency(y) > 1) tslm(y ~ trend + season, lambda = lam) else tslm(y ~ trend, lambda = lam)
  } else stop(paste("modelo desconocido", mod))
}

describir <- function(fit) {
  out <- list(descripcion = paste(capture.output(print(fit))[1:2], collapse = " "))
  if (inherits(fit, "Arima")) {
    a <- fit$arma
    out$orden <- c(a[1], a[6], a[2]); out$estacional <- c(a[3], a[7], a[4]); out$m <- a[5]
    out$coef <- as.list(coef(fit))
    out$se <- as.list(sqrt(pmax(diag(fit$var.coef), 0)))
    out$aic <- fit$aic; out$aicc <- fit$aicc; out$bic <- fit$bic; out$sigma2 <- fit$sigma2
    out$descripcion <- forecast:::arima.string(fit, padding = FALSE)
  } else if (inherits(fit, "ets")) {
    out$descripcion <- fit$method
    out$coef <- as.list(fit$par)
    out$aic <- fit$aic; out$aicc <- fit$aicc; out$bic <- fit$bic; out$sigma2 <- fit$sigma2
  } else if (inherits(fit, "lm")) {
    s <- summary(fit)$coefficients
    out$coef <- as.list(s[, 1]); out$se <- as.list(s[, 2])
    out$aic <- AIC(fit); out$bic <- BIC(fit); out$sigma2 <- summary(fit)$sigma^2
    out$descripcion <- "tslm"
  }
  out
}

predecir <- function(fit, h, niveles, xf = NULL) {
  f <- if (is.null(xf)) forecast(fit, h = h, level = niveles) else forecast(fit, xreg = xf, level = niveles)
  list(media = as.numeric(f$mean), inf = unname(as.matrix(f$lower)), sup = unname(as.matrix(f$upper)))
}

tsy <- function(v) ts(v, frequency = ent$m)
res <- tryCatch({
  if (!is.null(ent$origenes)) {
    preds <- lapply(ent$origenes, function(o) {
      tryCatch({
        xr <- if (is.null(ent$xreg)) NULL else as.matrix(ent$xreg)[1:o, , drop = FALSE]
        xf <- if (is.null(ent$xreg)) NULL else as.matrix(ent$xreg)[(o + 1):(o + ent$h), , drop = FALSE]
        fit <- ajustar(tsy(ent$y[1:o]), ent$spec, xr)
        p <- predecir(fit, ent$h, ent$niveles, xf)
        list(ok = TRUE, media = p$media, descripcion = describir(fit)$descripcion)
      }, error = function(e) list(ok = FALSE, error = conditionMessage(e)))
    })
    list(ok = TRUE, rolling = preds)
  } else {
    xr <- if (is.null(ent$xreg)) NULL else as.matrix(ent$xreg)
    xf <- if (is.null(ent$xreg_futuro)) NULL else as.matrix(ent$xreg_futuro)
    fit <- ajustar(tsy(ent$y), ent$spec, xr)
    d <- describir(fit)
    p <- predecir(fit, ent$h, ent$niveles, xf)
    c(list(ok = TRUE, ajustados = as.numeric(fitted(fit)), residuos = as.numeric(residuals(fit))), d, p)
  }
}, error = function(e) list(ok = FALSE, error = conditionMessage(e)))

writeLines(toJSON(res, auto_unbox = TRUE, digits = NA, null = "null", na = "null"), args[2])
