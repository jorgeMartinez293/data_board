# Exporta las series clásicas de R (datasets y forecast) para el banco de la fase S1.
suppressPackageStartupMessages({library(forecast); library(jsonlite)})
sel <- list(
  AirPassengers = AirPassengers, USAccDeaths = USAccDeaths, UKgas = UKgas, nottem = nottem, co2 = co2,
  ldeaths = ldeaths, mdeaths = mdeaths, fdeaths = fdeaths, UKDriverDeaths = UKDriverDeaths,
  JohnsonJohnson = JohnsonJohnson, austres = austres, Nile = Nile, lynx = lynx, LakeHuron = LakeHuron,
  WWWusage = WWWusage, BJsales = BJsales, sunspot_year = sunspot.year, airmiles = airmiles, nhtemp = nhtemp,
  discoveries = discoveries, gas = gas, wineind = wineind, woolyrnq = woolyrnq,
  DAX_500 = ts(tail(as.numeric(EuStockMarkets[, "DAX"]), 500), frequency = 1),
  taylor_4sem = ts(tail(as.numeric(taylor), 48 * 7 * 4), frequency = 48)
)
out <- lapply(sel, function(s) list(y = as.numeric(s), m = frequency(s)))
writeLines(toJSON(out, auto_unbox = TRUE, digits = NA), "datos/clasicas.json")
