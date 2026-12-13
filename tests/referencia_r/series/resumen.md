| modelo | series | MASE Python | MASE R | Python/R | media geom. de Python/R por serie | fallos Python | fallos R | s Python | s R | puerta |
|---|---|---|---|---|---|---|---|---|---|---|
| auto_arima | 32 | 1.229 | 1.227 | 1.002 | 0.998 | 0/396 | 12/396 | 346 | 1559 | Python |
| ets | 33 | 1.402 | 1.373 | 1.021 | 0.985 | 0/396 | 0/396 | 56 | 179 | Python |

### auto_arima

| serie | n | m | h | MASE Python | MASE R | Python/R | modelo Python (último) | modelo R (último) |
|---|---|---|---|---|---|---|---|---|
| AirPassengers | 144 | 12 | 12 | 0.518 | 0.532 | 0.974 | ARIMA(1,1,0)(0,1,0)[12] | ARIMA(1,1,0)(0,1,0)[12] |
| USAccDeaths | 72 | 12 | 12 | 0.444 | 0.507 | 0.876 | ARIMA(0,1,1)(0,1,1)[12] | ARIMA(0,1,1)(0,1,1)[12] |
| UKgas | 108 | 4 | 4 | 1.346 | 1.356 | 0.993 | ARIMA(2,1,1)(0,1,0)[4] | ARIMA(3,1,1)(0,1,1)[4] |
| nottem | 240 | 12 | 12 | 0.550 | 0.540 | 1.019 | ARIMA(1,0,2)(1,1,2)[12] con deriva | ARIMA(1,0,2)(1,1,2)[12] with drift |
| co2 | 468 | 12 | 12 | 0.283 | 0.277 | 1.023 | ARIMA(1,1,1)(1,1,2)[12] | ARIMA(1,1,1)(1,1,2)[12] |
| ldeaths | 72 | 12 | 12 | 0.469 | 0.437 | 1.074 | ARIMA(0,0,1)(1,1,1)[12] con deriva | ARIMA(0,0,2)(1,1,0)[12] with drift |
| mdeaths | 72 | 12 | 12 | 0.493 | 0.437 | 1.128 | ARIMA(0,0,2)(0,1,1)[12] con deriva | ARIMA(0,0,2)(1,1,0)[12] with drift |
| fdeaths | 72 | 12 | 12 | 0.404 | 0.332 | 1.215 | ARIMA(0,0,0)(1,1,1)[12] con deriva | ARIMA(0,0,0)(1,1,0)[12] |
| UKDriverDeaths | 192 | 12 | 12 | 1.224 | 1.531 | 0.799 | ARIMA(0,1,1)(0,1,1)[12] | ARIMA(1,1,2)(0,1,1)[12] |
| JohnsonJohnson | 84 | 4 | 4 | 1.363 | 1.364 | 0.999 | ARIMA(0,1,1)(1,1,0)[4] | ARIMA(0,1,1)(1,1,0)[4] |
| austres | 89 | 4 | 4 | 0.146 | 0.146 | 1.002 | ARIMA(0,2,1)(0,0,1)[4] | ARIMA(0,2,1)(0,0,1)[4] |
| Nile | 100 | 1 | 6 | 0.813 | 0.803 | 1.011 | ARIMA(1,1,1) | ARIMA(1,1,1) |
| lynx | 114 | 1 | 6 | 0.802 | 0.802 | 1.000 | ARIMA(2,0,2) con media no nula | ARIMA(2,0,2) with non-zero mean |
| LakeHuron | 98 | 1 | 6 | 2.423 | 2.411 | 1.005 | ARIMA(0,1,0) | ARIMA(0,1,0) |
| WWWusage | 100 | 1 | 6 | 3.660 | 3.515 | 1.041 | ARIMA(2,0,2) con media no nula | ARIMA(2,0,2) with non-zero mean |
| BJsales | 150 | 1 | 6 | 1.409 | 1.409 | 1.000 | ARIMA(1,1,1) | ARIMA(1,1,1) |
| sunspot_year | 289 | 1 | 6 | 1.982 | 2.012 | 0.985 | ARIMA(2,1,3) | ARIMA(2,1,3) |
| airmiles | 24 | 1 | 4 | 3.920 | 3.714 | 1.055 | ARIMA(0,2,1) | ARIMA(0,2,0) |
| nhtemp | 60 | 1 | 6 | 0.507 | 0.512 | 0.990 | ARIMA(0,1,1) | ARIMA(0,1,1) |
| discoveries | 100 | 1 | 6 | 0.757 | 0.757 | 1.000 | ARIMA(1,0,1) con media no nula | ARIMA(1,0,1) with non-zero mean |
| gas | 476 | 12 | 12 | 1.774 | 1.775 | 0.999 | ARIMA(1,1,5)(0,1,1)[12] | ARIMA(1,1,5)(0,1,1)[12] |
| wineind | 176 | 12 | 12 | 0.876 | 0.941 | 0.930 | ARIMA(0,1,1)(0,1,2)[12] | ARIMA(0,1,1)(0,1,2)[12] |
| woolyrnq | 119 | 4 | 4 | 0.651 | 0.732 | 0.890 | ARIMA(1,0,0)(0,1,1)[4] | ARIMA(1,0,0)(2,1,1)[4] with drift |
| DAX_500 | 500 | 1 | 6 | 4.789 | 4.829 | 0.992 | ARIMA(0,1,0) con deriva | ARIMA(0,1,0) with drift |
| taylor_4sem | 1344 | 48 | 24 | 0.816 | nan | nan | ARIMA(0,0,2)(0,1,1)[48] | Command '['Rscript', '/home/user/data_board/data_board/modelos/r/series.R', '/tmp/tmpqx0xn31l/e.json', '/tmp/tmpqx0xn31l/s.json']' timed out after 600 seconds |
| arma11_150 | 150 | 1 | 6 | 1.046 | 1.031 | 1.015 | ARIMA(2,0,0) con media no nula | ARIMA(2,0,0) with non-zero mean |
| ima_deriva_200 | 200 | 1 | 6 | 2.985 | 2.786 | 1.071 | ARIMA(0,1,1) con deriva | ARIMA(0,1,1) with drift |
| diaria_m7_730 | 730 | 7 | 7 | 0.688 | 0.769 | 0.894 | ARIMA(1,0,2)(2,1,2)[7] con deriva | ARIMA(2,0,2)(2,1,0)[7] with drift |
| horaria_m24_1440 | 1440 | 24 | 24 | 0.757 | 0.758 | 1.000 | ARIMA(3,0,0)(2,1,0)[24] | ARIMA(4,0,0)(2,1,0)[24] |
| semanal_m52_312 | 312 | 52 | 24 | 0.279 | 0.266 | 1.049 | ARIMA(0,0,1)(1,1,1)[52] con deriva | ARIMA(0,0,1)(1,1,0)[52] with drift |
| mensual_mult_120 | 120 | 12 | 12 | 0.434 | 0.430 | 1.009 | ARIMA(1,0,0)(1,1,0)[12] con deriva | ARIMA(1,0,0)(1,1,0)[12] with drift |
| mensual_corta_30 | 30 | 12 | 6 | 1.049 | 1.049 | 1.000 | ARIMA(1,0,0) con media no nula | ARIMA(1,0,0) with non-zero mean |
| trimestral_80 | 80 | 4 | 4 | 0.475 | 0.491 | 0.968 | ARIMA(0,0,0)(0,1,1)[4] con deriva | ARIMA(0,0,0)(2,1,0)[4] with drift |

### ets

| serie | n | m | h | MASE Python | MASE R | Python/R | modelo Python (último) | modelo R (último) |
|---|---|---|---|---|---|---|---|---|
| AirPassengers | 144 | 12 | 12 | 1.398 | 0.931 | 1.502 | ETS(M,N,M) | ETS(M,Ad,M) |
| USAccDeaths | 72 | 12 | 12 | 0.396 | 0.424 | 0.934 | ETS(M,N,M) | ETS(M,N,M) |
| UKgas | 108 | 4 | 4 | 1.439 | 1.416 | 1.016 | ETS(M,A,M) | ETS(M,A,M) |
| nottem | 240 | 12 | 12 | 0.489 | 0.491 | 0.997 | ETS(A,N,A) | ETS(A,N,A) |
| co2 | 468 | 12 | 12 | 0.231 | 0.230 | 1.004 | ETS(M,A,A) | ETS(M,Ad,M) |
| ldeaths | 72 | 12 | 12 | 0.471 | 0.473 | 0.996 | ETS(M,N,M) | ETS(M,N,M) |
| mdeaths | 72 | 12 | 12 | 0.549 | 0.556 | 0.987 | ETS(M,N,M) | ETS(M,N,M) |
| fdeaths | 72 | 12 | 12 | 0.359 | 0.369 | 0.974 | ETS(M,N,M) | ETS(M,N,M) |
| UKDriverDeaths | 192 | 12 | 12 | 0.963 | 0.946 | 1.018 | ETS(A,N,A) | ETS(M,N,A) |
| JohnsonJohnson | 84 | 4 | 4 | 1.820 | 1.569 | 1.160 | ETS(M,N,A) | ETS(M,A,A) |
| austres | 89 | 4 | 4 | 0.100 | 0.126 | 0.791 | ETS(A,Ad,N) | ETS(M,Ad,A) |
| Nile | 100 | 1 | 6 | 0.776 | 0.761 | 1.020 | ETS(M,N,N) | ETS(M,N,N) |
| lynx | 114 | 1 | 6 | 1.614 | 1.608 | 1.004 | ETS(M,A,N) | ETS(M,N,N) |
| LakeHuron | 98 | 1 | 6 | 2.358 | 2.358 | 1.000 | ETS(A,N,N) | ETS(A,N,N) |
| WWWusage | 100 | 1 | 6 | 1.570 | 2.087 | 0.752 | ETS(A,Ad,N) | ETS(A,Ad,N) |
| BJsales | 150 | 1 | 6 | 1.422 | 1.416 | 1.005 | ETS(A,Ad,N) | ETS(A,Ad,N) |
| sunspot_year | 289 | 1 | 6 | 3.856 | 4.266 | 0.904 | ETS(A,N,N) | ETS(A,Ad,N) |
| airmiles | 24 | 1 | 4 | 6.189 | 5.915 | 1.046 | ETS(M,N,N) | ETS(A,A,N) |
| nhtemp | 60 | 1 | 6 | 0.801 | 0.574 | 1.396 | ETS(A,N,N) | ETS(A,N,N) |
| discoveries | 100 | 1 | 6 | 0.649 | 0.649 | 1.000 | ETS(A,N,N) | ETS(A,N,N) |
| gas | 476 | 12 | 12 | 1.465 | 1.239 | 1.182 | ETS(M,A,M) | ETS(M,A,M) |
| wineind | 176 | 12 | 12 | 0.932 | 0.927 | 1.005 | ETS(M,N,M) | ETS(M,Ad,M) |
| woolyrnq | 119 | 4 | 4 | 0.628 | 0.683 | 0.919 | ETS(A,N,A) | ETS(M,A,A) |
| DAX_500 | 500 | 1 | 6 | 4.829 | 4.820 | 1.002 | ETS(M,A,N) | ETS(M,A,N) |
| taylor_4sem | 1344 | 48 | 24 | 2.217 | 2.184 | 1.015 | ETS(A,Ad,N) | ETS(A,Ad,N) |
| arma11_150 | 150 | 1 | 6 | 2.071 | 2.071 | 1.000 | ETS(M,N,N) | ETS(M,N,N) |
| ima_deriva_200 | 200 | 1 | 6 | 3.111 | 1.867 | 1.666 | ETS(A,A,N) | ETS(A,Ad,N) |
| diaria_m7_730 | 730 | 7 | 7 | 0.710 | 0.711 | 1.000 | ETS(A,N,A) | ETS(A,N,A) |
| horaria_m24_1440 | 1440 | 24 | 24 | 0.706 | 0.815 | 0.867 | ETS(A,N,A) | ETS(A,Ad,A) |
| semanal_m52_312 | 312 | 52 | 24 | 0.293 | 1.072 | 0.274 | ETS(A,A,A) | ETS(A,Ad,N) |
| mensual_mult_120 | 120 | 12 | 12 | 0.344 | 0.356 | 0.967 | ETS(M,A,M) | ETS(M,A,M) |
| mensual_corta_30 | 30 | 12 | 6 | 1.065 | 0.978 | 1.090 | ETS(A,N,N) | ETS(A,N,N) |
| trimestral_80 | 80 | 4 | 4 | 0.435 | 0.427 | 1.018 | ETS(M,A,A) | ETS(A,A,A) |
