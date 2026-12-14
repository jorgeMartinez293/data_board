# Referencias de R para tests/test_modelos_contra_r.py (R 4.3, paquetes MASS, sandwich, lmtest, car, jsonlite).
# Uso: Rscript referencia_modelos.R  (desde esta carpeta). Convergencia estricta (epsilon 1e-12) en R y en
# Python, para que la comparación mida el algoritmo y no el criterio de parada.
suppressMessages({library(MASS); library(sandwich); library(lmtest); library(car); library(jsonlite)})
d <- function(f) read.csv(file.path("datos", paste0(f, ".csv")))
co <- function(m, V = vcov(m), df = NULL) {
  b <- coef(m); se <- sqrt(diag(V)); st <- b / se
  p <- if (is.null(df)) 2 * pnorm(-abs(st)) else 2 * pt(-abs(st), df)
  list(nombres = names(b), b = unname(b), se = unname(se), est = unname(st), p = unname(p))
}
out <- list()

# --- lineal
L <- d("lineal"); L$g <- factor(L$g, levels = c("A", "B", "C"))
m <- lm(y ~ x1 + x2 + g, data = L)
s <- summary(m); f <- s$fstatistic
nd <- data.frame(x1 = c(5, 10, 15), x2 = c(1, 2, 3), g = factor(c("A", "B", "C"), levels = c("A", "B", "C")))
pc <- predict(m, nd, interval = "confidence"); pp <- predict(m, nd, interval = "prediction")
out$lineal <- c(co(m, df = m$df.residual), list(
  ic = unname(confint(m)), r2 = s$r.squared, r2a = s$adj.r.squared, sigma = s$sigma, aic = AIC(m), bic = BIC(m),
  f = unname(f[1]), f_p = unname(pf(f[1], f[2], f[3], lower.tail = FALSE)),
  hat = unname(hatvalues(m)), cook = unname(cooks.distance(m)), gvif = unname(vif(m)[, 1]),
  gvif_aj = unname(vif(m)[, 3]), bp = unname(bptest(m)$statistic), bp_p = unname(bptest(m)$p.value),
  pred = unname(pc[, 1]), ic_inf = unname(pc[, 2]), ic_sup = unname(pc[, 3]), ip_inf = unname(pp[, 2]), ip_sup = unname(pp[, 3])))
V3 <- vcovHC(m, type = "HC3")
out$robusta <- c(co(m, V3, df = m$df.residual), list(ic = unname(coefci(m, vcov. = V3)),
  wald_f = unname(waldtest(m, . ~ 1, vcov = V3, test = "F")$F[2])))

# --- logística
B <- d("logistica"); B$g <- factor(B$g, levels = c("alto", "bajo", "medio"))
m <- glm(yb ~ x1 + g, family = binomial, data = B, control = glm.control(epsilon = 1e-12, maxit = 100))
nd <- data.frame(x1 = c(-1, 0, 1), g = factor(c("alto", "bajo", "medio"), levels = levels(B$g)))
pr <- predict(m, nd, type = "link", se.fit = TRUE)
m0 <- glm(yb ~ 1, family = binomial, data = B)
out$logistica <- c(co(m), list(ic = unname(confint.default(m)), aic = AIC(m), bic = BIC(m), dev = deviance(m),
  dev0 = m$null.deviance, lr = as.numeric(2 * (logLik(m) - logLik(m0))), eta = unname(pr$fit), se_eta = unname(pr$se.fit)))

# --- Poisson con exposición
P <- d("poisson"); P$g <- factor(P$g)
m <- glm(k ~ x1 + g + offset(log(expo)), family = poisson, data = P, control = glm.control(epsilon = 1e-12, maxit = 100))
nd <- data.frame(x1 = c(0.5, 1.5), g = factor(c("A", "B"), levels = c("A", "B")), expo = c(2, 5))
pr <- predict(m, nd, type = "link", se.fit = TRUE)
m0 <- glm(k ~ 1 + offset(log(expo)), family = poisson, data = P)
out$poisson <- c(co(m), list(ic = unname(confint.default(m)), aic = AIC(m), dev = deviance(m),
  lr = as.numeric(2 * (logLik(m) - logLik(m0))), disp = sum(residuals(m, "pearson")^2) / m$df.residual,
  eta = unname(pr$fit), se_eta = unname(pr$se.fit)))

# --- binomial negativa
N <- d("negbin"); N$g <- factor(N$g)
m <- glm.nb(k ~ x1 + g, data = N, control = glm.control(epsilon = 1e-12, maxit = 100))
out$negbin <- c(co(m), list(theta = m$theta, aic = AIC(m), loglik = as.numeric(logLik(m)), dev = deviance(m)))

# --- Gamma log
G <- d("gamma")
m <- glm(y ~ x1, family = Gamma(link = "log"), data = G, control = glm.control(epsilon = 1e-12, maxit = 100))
s <- summary(m)
out$gamma <- c(co(m, df = m$df.residual), list(aic = AIC(m), disp = s$dispersion, dev = deviance(m),
  dev0 = m$null.deviance))

# --- selección hacia atrás
S <- d("seleccion"); S$g <- factor(S$g)
m <- step(lm(y ~ x1 + x2 + x3 + x4 + x5 + g, data = S), direction = "backward", trace = 0)
out$step_lm <- list(terminos = attr(terms(m), "term.labels"))
P2 <- d("poisson"); P2$g <- factor(P2$g); P2$ruido <- S$x4[seq_len(nrow(P2)) %% nrow(S) + 1]
write.csv(P2, file.path("datos", "poisson_ruido.csv"), row.names = FALSE)
m <- step(glm(k ~ x1 + g + ruido + offset(log(expo)), family = poisson, data = P2), direction = "backward", trace = 0)
out$step_poisson <- list(terminos = attr(terms(m), "term.labels"))

out$version <- R.version.string
writeLines(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE), "referencia_modelos.json")
