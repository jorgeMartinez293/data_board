#!/usr/bin/env python3
"""Calcula los valores esperados de los 70 casos del lote 7 y escribe casos.json.
Solo biblioteca estandar. Lee los CSV del mismo directorio."""
import csv
import json
import os
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP

DIR = os.path.dirname(os.path.abspath(__file__))
REF = date(2026, 12, 10)
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
         "septiembre", "octubre", "noviembre", "diciembre"]
DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
AVISOS = []


def leer(nombre):
    with open(os.path.join(DIR, nombre), encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def n(s):
    s = (s or "").strip()
    return None if s == "" else float(s)


def d(s):
    s = (s or "").strip()
    return None if s == "" else date.fromisoformat(s)


def minutos(hhmm):
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def r(x, dec):
    """Redondeo mitad hacia arriba; avisa si el valor esta cerca de la mitad."""
    if x is None:
        return None
    frac = abs(x) * 10 ** dec % 1
    if abs(frac - 0.5) < 0.01:
        AVISOS.append(f"valor cerca de la mitad: {x} a {dec} decimales")
    q = Decimal(1).scaleb(-dec)
    v = float(Decimal(repr(x)).quantize(q, rounding=ROUND_HALF_UP))
    return int(v) if dec == 0 else v


def limpio(x):
    """Convierte floats enteros en int y quita ruido de coma flotante."""
    if isinstance(x, float):
        x = round(x, 10)
        if x == int(x):
            return int(x)
    return x


def div(a, b):
    if a is None or b is None or b == 0:
        return None
    return a / b


def edad(nac, ref=REF):
    return ref.year - nac.year - ((ref.month, ref.day) < (nac.month, nac.day))


def meses_cumplidos(nac, ref=REF):
    m = (ref.year - nac.year) * 12 + (ref.month - nac.month)
    if ref.day < nac.day:
        m -= 1
    return m


CASOS = []


def caso(csvn, tipo, peticion, nota, fn=None):
    filas = leer(csvn)
    esperado = None
    if fn is not None:
        vals = [limpio(v) for v in fn(filas)]
        assert len(vals) == len(filas), (csvn, peticion)
        esperado = {"valores": vals, "tolerancia_relativa": 0.001}
    CASOS.append({"id": f"c{len(CASOS) + 1:02d}", "csv": csvn, "peticion": peticion, "tipo": tipo,
                  "esperado": esperado, "nota": nota})


def acumulado(vals):
    out, s = [], 0.0
    for v in vals:
        s += v
        out.append(s)
    return out


# ---------------- luthier_encargos.csv ----------------
L = "luthier_encargos.csv"
caso(L, "directa",
     "Añade una columna con el coste total de materiales de cada encargo, o sea madera + herrajes. Si no hay herrajes apuntados cuéntalos como 0",
     "Coste madera (€) + coste_herrajes (vacío = 0)",
     lambda F: [n(f["Coste madera (€)"]) + (n(f["coste_herrajes"]) or 0) for f in F])
caso(L, "directa",
     "necesito el beneficio de cada encargo: precio final menos madera, menos herrajes y menos la mano de obra (horas x tarifa). redondea a 2 decimales y si falta algun dato deja la celda vacia",
     "precio_final − madera − herrajes − horas taller × tarifa €/h; null si falta herrajes; 2 decimales",
     lambda F: [None if n(f["coste_herrajes"]) is None else
                r(n(f["precio_final"]) - n(f["Coste madera (€)"]) - n(f["coste_herrajes"])
                  - n(f["horas taller"]) * n(f["tarifa €/h"]), 2) for f in F])
caso(L, "indirecta",
     "¿Qué encargos hemos tardado más en entregar? Hazme un ranking del más lento al más rápido según los días que pasan desde que nos lo encargan hasta la entrega",
     "Medida por fila: días entre fecha_encargo y fecha_entrega; null sin fecha de entrega",
     lambda F: [None if d(f["fecha_entrega"]) is None else (d(f["fecha_entrega"]) - d(f["fecha_encargo"])).days
                for f in F])
caso(L, "innecesaria",
     "cuánto hemos facturado en total con las guitarras? (la clásica y la flamenca)",
     "Suma de precio_final filtrando instrumento en {guitarra clásica, guitarra flamenca}")
caso(L, "imposible",
     "Calcúlame cuánto nos ha costado el barniz de cada instrumento",
     "No hay ningún dato de barniz ni de su coste")

# ---------------- esgrima_tiradores.csv ----------------
E = "esgrima_tiradores.csv"
caso(E, "directa",
     "pon una columna con el % de victorias de cada tirador (asaltos ganados sobre el total de asaltos disputados), en escala 0-100 y con 1 decimal",
     "asaltos_ganados / (ganados + perdidos) × 100, 1 decimal; null si no ha disputado asaltos",
     lambda F: [r(None if div(n(f["asaltos_ganados"]), n(f["asaltos_ganados"]) + n(f["asaltos_perdidos"])) is None
                  else n(f["asaltos_ganados"]) / (n(f["asaltos_ganados"]) + n(f["asaltos_perdidos"])) * 100, 1)
                for f in F])
caso(E, "directa",
     "Quiero clasificar a los tiradores por categoría según la edad que tienen a día 2026-12-10: 'infantil' si tienen menos de 15, 'junior' de 15 a 19, 'senior' de 20 a 39 y 'veterano' con 40 o más",
     "Edad en años cumplidos a 2026-12-10 desde fecha_nac y tramos <15, 15-19, 20-39, >=40",
     lambda F: [(lambda a: "infantil" if a < 15 else "junior" if a < 20 else "senior" if a < 40 else "veterano")(
         edad(d(f["fecha_nac"]))) for f in F])
caso(E, "indirecta",
     "hazme una grafica de barras con el saldo de tocados de cada tirador (los que da menos los que recibe)",
     "Medida por fila: touches_given − touches_received",
     lambda F: [n(f["touches_given"]) - n(f["touches_received"]) for f in F])
caso(E, "indirecta",
     "¿Qué arma tiene a la gente más mayor? Compárame la edad media por arma, contando la edad en años cumplidos a 10/12/2026",
     "Medida por fila: edad en años cumplidos a 2026-12-10 desde fecha_nac",
     lambda F: [edad(d(f["fecha_nac"])) for f in F])
caso(E, "innecesaria",
     "cuota mensual media por arma porfa",
     "Media de cuota_mensual agrupando por arma")
caso(E, "imposible",
     "¿Qué tirador tiene mejor puesto en el ranking nacional de la federación?",
     "No hay datos de ranking nacional")

# ---------------- caracoles_lotes.csv ----------------
C = "caracoles_lotes.csv"
caso(C, "directa",
     "Añade el índice de conversión de cada lote: kilos de pienso por cada kilo que han engordado los caracoles. Con 2 decimales",
     "pienso_kg / (peso_fin_kg − peso_ini_kg), 2 decimales; null si falta peso final",
     lambda F: [r(div(n(f["pienso_kg"]), None if n(f["peso_fin_kg"]) is None else n(f["peso_fin_kg"]) - n(f["peso_ini_kg"])), 2)
                for f in F])
caso(C, "directa",
     "cuantos dias ha estado cada lote en cria? columna nueva con los dias entre entrada y salida",
     "fecha_salida − fecha_entrada en días; null si no ha salido",
     lambda F: [None if d(f["fecha_salida"]) is None else (d(f["fecha_salida"]) - d(f["fecha_entrada"])).days
                for f in F])
caso(C, "indirecta",
     "¿Qué lote nos ha dado más dinero? Ordénalos por lo que vale la cosecha (kilos finales al precio del kilo)",
     "Medida por fila: peso_fin_kg × precio_€/kg; null si falta peso final",
     lambda F: [None if n(f["peso_fin_kg"]) is None else n(f["peso_fin_kg"]) * n(f["precio_€/kg"]) for f in F])
caso(C, "innecesaria",
     "Qué lote tuvo la mortalidad más alta?",
     "Máximo de la columna mortalidad_% (C2)")
caso(C, "imposible",
     "Calcula cuánto nos ha costado el pienso en euros en cada lote",
     "No hay precio del pienso")

# ---------------- refugio_ocupacion.csv ----------------
R = "refugio_ocupacion.csv"
caso(R, "directa",
     "porcentaje de ocupación de cada noche (huéspedes entre plazas), en % con 1 decimal",
     "huéspedes / plazas × 100, 1 decimal",
     lambda F: [r(n(f["huéspedes"]) / n(f["plazas"]) * 100, 1) for f in F])
caso(R, "directa",
     "Necesito una columna con los ingresos acumulados de la semana, día a día",
     "Suma acumulada de ingresos_totales en orden de fecha",
     lambda F: acumulado([n(f["ingresos_totales"]) for f in F]))
caso(R, "indirecta",
     "Hazme un gráfico de cómo cambian los ingresos de un día para otro (cuánto suben o bajan respecto al día anterior)",
     "Medida por fila: ingresos_totales − ingresos del día anterior; null en el primer día",
     lambda F: [None if i == 0 else n(f["ingresos_totales"]) - n(F[i - 1]["ingresos_totales"]) for i, f in enumerate(F)])
caso(R, "indirecta",
     "compara los dias que tuvimos mas del 90% de ocupacion con el resto: ingreso medio de cada grupo",
     "Medida por fila: huéspedes / plazas × 100 > 90 (true/false)",
     lambda F: [n(f["huéspedes"]) / n(f["plazas"]) * 100 > 90 for f in F])
caso(R, "innecesaria",
     "¿Cuánto ingresamos en total esa semana?",
     "Suma de la columna ingresos_totales, que ya existe")

# ---------------- tatuajes_citas.csv ----------------
T = "tatuajes_citas.csv"
caso(T, "directa",
     "Cuánto ha durado cada sesión? Ponlo en minutos en una columna",
     "hora_fin − hora_inicio en minutos",
     lambda F: [minutos(f["hora_fin"]) - minutos(f["hora_inicio"]) for f in F])
caso(T, "directa",
     "saca lo que falta por cobrar a cada cliente: lo que cuesta la sesión (horas trabajadas x tarifa por hora) menos el depósito que ya pagó, sin contar la propina. 2 decimales",
     "(hora_fin − hora_inicio) en horas × tarifa_hora − depósito, 2 decimales",
     lambda F: [r((minutos(f["hora_fin"]) - minutos(f["hora_inicio"])) / 60 * n(f["tarifa_hora"]) - n(f["depósito"]), 2)
                for f in F])
caso(T, "indirecta",
     "Ordena los diseños de más caro a más barato según el precio por cm² (importe de la sesión, horas x tarifa, dividido entre el área)",
     "Medida por fila: horas de sesión × tarifa_hora / Área (cm²)",
     lambda F: [(minutos(f["hora_fin"]) - minutos(f["hora_inicio"])) / 60 * n(f["tarifa_hora"]) / n(f["Área (cm²)"])
                for f in F])
caso(T, "innecesaria",
     "total de propinas por dia",
     "Suma de propina agrupando por fecha")
caso(T, "imposible",
     "¿Qué tatuador hizo cada sesión y cuánto se lleva cada uno de comisión?",
     "No hay columna de tatuador ni porcentaje de comisión")

# ---------------- globos_vuelos.csv ----------------
G = "globos_vuelos.csv"
caso(G, "directa",
     "Añade el tiempo de vuelo de cada salida en formato HH:MM (ej. 01:05)",
     "landing − takeoff formateado HH:MM",
     lambda F: [(lambda m: f"{m // 60:02d}:{m % 60:02d}")(minutos(f["landing"]) - minutos(f["takeoff"])) for f in F])
caso(G, "directa",
     "los precios del billete ya llevan el IVA del 10%. Quiero una columna con la base imponible de cada vuelo (pasajeros x billete, sin IVA), 2 decimales",
     "pax × ticket_eur / 1.10, 2 decimales",
     lambda F: [r(n(f["pax"]) * n(f["ticket_eur"]) / 1.10, 2) for f in F])
caso(G, "indirecta",
     "¿qué piloto gasta menos propano por kilómetro? compara la media de cada uno",
     "Medida por fila: propane_l / distance_km",
     lambda F: [n(f["propane_l"]) / n(f["distance_km"]) for f in F])
caso(G, "indirecta",
     "Quién vuela más rápido? Compara la velocidad media (km/h) de cada piloto",
     "Medida por fila: distance_km / horas de vuelo (landing − takeoff)",
     lambda F: [n(f["distance_km"]) / ((minutos(f["landing"]) - minutos(f["takeoff"])) / 60) for f in F])
caso(G, "imposible",
     "dime la velocidad del viento que hubo en cada vuelo",
     "No hay datos de viento")

# ---------------- filatelia_subasta.csv ----------------
FI = "filatelia_subasta.csv"
caso(FI, "directa",
     "Añade la comisión de la casa en euros para cada lote (puja final por el % de comisión), con 2 decimales",
     "Puja final × % comisión / 100, 2 decimales; null si no hubo puja",
     lambda F: [None if n(f["Puja final"]) is None else r(n(f["Puja final"]) * n(f["% comisión"]) / 100, 2) for f in F])
caso(FI, "directa",
     "Para el seguro quiero un valor de referencia por lote: el mayor entre el valor de catálogo y la puja final (si no hubo puja, el de catálogo)",
     "max(Valor catálogo, Puja final) ignorando vacíos",
     lambda F: [max(x for x in (n(f["Valor catálogo"]), n(f["Puja final"])) if x is not None) for f in F])
caso(FI, "indirecta",
     "compara la puja media de los sellos del siglo XIX con los del XX",
     "Medida por fila: siglo de Año emisión como 'XIX' (1801-1900) o 'XX' (1901-2000)",
     lambda F: ["XIX" if 1801 <= n(f["Año emisión"]) <= 1900 else "XX" for f in F])
caso(FI, "innecesaria",
     "¿Cuántos lotes se retiraron?",
     "Contar filas con estado = retirado")

# ---------------- alpacas_rebano.csv ----------------
A = "alpacas_rebano.csv"
caso(A, "directa",
     "edad de cada alpaca en meses cumplidos a fecha 2026-12-10",
     "Meses completos entre f_nacim y 2026-12-10",
     lambda F: [meses_cumplidos(d(f["f_nacim"])) for f in F])
caso(A, "directa",
     "Ponme en una columna el mes y el año de nacimiento juntos, con el mes en letra y minúscula, tipo 'abril 2019'",
     "Nombre del mes en español en minúscula + espacio + año de f_nacim",
     lambda F: [f"{MESES[d(f['f_nacim']).month - 1]} {d(f['f_nacim']).year}" for f in F])
caso(A, "indirecta",
     "Qué color de alpaca nos da más dinero por vellón? El vellón vale los gramos pasados a kilos por el precio de la fibra; saca la media por color",
     "Medida por fila: vellon_g / 1000 × precio_fibra_eur_kg; null sin vellón",
     lambda F: [None if n(f["vellon_g"]) is None else n(f["vellon_g"]) / 1000 * n(f["precio_fibra_eur_kg"]) for f in F])
caso(A, "innecesaria",
     "peso medio de machos y hembras",
     "Media de peso_kg agrupando por sexo")
caso(A, "imposible",
     "Calcula el índice de masa corporal de cada alpaca",
     "Falta la altura de los animales")

# ---------------- escape_room_partidas.csv ----------------
ES = "escape_room_partidas.csv"
caso(ES, "directa",
     "Añade una columna con el día de la semana de cada partida, en español y en minúscula (lunes, martes...)",
     "Nombre del día de la semana de fecha",
     lambda F: [DIAS[d(f["fecha"]).weekday()] for f in F])
caso(ES, "directa",
     "Quiero una puntuación para cada grupo: 100 menos 10 por cada pista usada y menos 1 por cada minuto que tardaron. Pero si no escaparon, 0 directamente",
     "si escapado = sí: 100 − 10 × pistas − min_usados; si no: 0",
     lambda F: [100 - 10 * n(f["pistas"]) - n(f["min_usados"]) if f["escapado"] == "sí" else 0 for f in F])
caso(ES, "indirecta",
     "¿Qué sala es más difícil? Compara por sala el % del tiempo límite que gastan los grupos de media",
     "Medida por fila: min_usados / limite_min × 100",
     lambda F: [n(f["min_usados"]) / n(f["limite_min"]) * 100 for f in F])
caso(ES, "innecesaria",
     "cuantas partidas se jugaron en La Cripta",
     "Contar filas con sala = La Cripta")
caso(ES, "imposible",
     "Saca la edad media de los jugadores de cada grupo",
     "No hay edades de los jugadores")

# ---------------- ascensores_revisiones.csv ----------------
AS = "ascensores_revisiones.csv"
caso(AS, "directa",
     "Calcula la fecha de la próxima revisión de cada ascensor (última revisión + los días de periodicidad)",
     "ult_revision + periodicidad_dias, fecha AAAA-MM-DD",
     lambda F: [(d(f["ult_revision"]) + timedelta(days=int(n(f["periodicidad_dias"])))).isoformat() for f in F])
caso(AS, "indirecta",
     "¿Qué ascensores tienen la revisión caducada a día 2026-12-10? Sácame la lista",
     "Medida por fila: ult_revision + periodicidad_dias < 2026-12-10 (true/false)",
     lambda F: [d(f["ult_revision"]) + timedelta(days=int(n(f["periodicidad_dias"]))) < REF for f in F])
caso(AS, "indirecta",
     "cual es el ascensor menos fiable? ordenalos por averías por cada 10.000 viajes (los viajes al año son los del mes x 12)",
     "Medida por fila: averias_año / (viajes_mes × 12) × 10000; null si viajes_mes = 0",
     lambda F: [None if n(f["viajes_mes"]) == 0 else n(f["averias_año"]) / (n(f["viajes_mes"]) * 12) * 10000 for f in F])
caso(AS, "innecesaria",
     "Suma de viajes al mes de todos los edificios",
     "Suma de viajes_mes")
caso(AS, "imposible",
     "Cuánto nos cobra la empresa de mantenimiento por cada revisión?",
     "No hay datos de precios del mantenimiento")

# ---------------- salinas_produccion.csv ----------------
S = "salinas_produccion.csv"
caso(S, "directa",
     "pasa la temperatura media a grados Fahrenheit, con 1 decimal",
     "Temp media (°C) × 9/5 + 32, 1 decimal",
     lambda F: [r(n(f["Temp media (°C)"]) * 9 / 5 + 32, 1) for f in F])
caso(S, "directa",
     "Añade cuánto se separó la temperatura media de los 25 °C cada semana, en valor absoluto (sin signo), 1 decimal",
     "|Temp media (°C) − 25|, 1 decimal",
     lambda F: [r(abs(n(f["Temp media (°C)"]) - 25), 1) for f in F])
caso(S, "indirecta",
     "Hazme un gráfico con la sal recogida acumulada semana a semana (la semana que no se pesó cuenta como 0)",
     "Medida por fila: suma acumulada de sal_t, vacío = 0",
     lambda F: acumulado([n(f["sal_t"]) or 0 for f in F]))
caso(S, "indirecta",
     "las semanas en que la salinidad estuvo por encima de la media del periodo, ¿sacaron más sal que las otras? compáralas",
     "Medida por fila: salinidad_g_l > media de salinidad_g_l (true/false)",
     lambda F: (lambda m: [n(f["salinidad_g_l"]) > m for f in F])(
         sum(n(f["salinidad_g_l"]) for f in F) / len(F)))
caso(S, "innecesaria",
     "¿Cuánta lluvia cayó en total en todo el periodo?",
     "Suma de lluvia_mm")

# ---------------- peluqueria_canina.csv ----------------
P = "peluqueria_canina.csv"
caso(P, "directa",
     "precio final de cada perro con el descuento aplicado (si no tiene descuento, el precio base tal cual), 2 decimales",
     "precio_base × (1 − dto %/100), vacío = sin descuento, 2 decimales",
     lambda F: [r(n(f["precio_base"]) * (1 - (n(f["dto %"]) or 0) / 100), 2) for f in F])
caso(P, "directa",
     "Crea una columna que junte el nombre del perro y el del dueño entre paréntesis, así: 'Toby (Elena Martín)'",
     "perro + ' (' + dueño + ')'",
     lambda F: [f"{f['perro']} ({f['dueño']})" for f in F])
caso(P, "indirecta",
     "¿Con qué servicio están los perros más tiempo aquí? Compara la estancia media por servicio, en minutos",
     "Medida por fila: hora_recogida − hora_llegada en minutos",
     lambda F: [minutos(f["hora_recogida"]) - minutos(f["hora_llegada"]) for f in F])
caso(P, "indirecta",
     "compara entre servicios cuánto cobramos por kilo de perro (precio base dividido por el peso)",
     "Medida por fila: precio_base / peso (kg)",
     lambda F: [n(f["precio_base"]) / n(f["peso (kg)"]) for f in F])
caso(P, "imposible",
     "Cuánto champú hemos gastado con cada perro?",
     "No hay datos de consumo de champú")

# ---------------- veleros_alquiler.csv ----------------
V = "veleros_alquiler.csv"
caso(V, "directa",
     "Calcula el importe de cada alquiler: días de alquiler (regreso menos salida) por la tarifa diaria, y si lleva patrón súmale 150 € por día",
     "(regreso − salida) × (tarifa_dia + 150 si con_patron = sí)",
     lambda F: [(d(f["regreso"]) - d(f["salida"])).days * (n(f["tarifa_dia"]) + (150 if f["con_patron"] == "sí" else 0))
                for f in F])
caso(V, "directa",
     "pon la eslora en metros con 2 decimales (1 pie = 0,3048 m)",
     "LOA_ft × 0.3048, 2 decimales",
     lambda F: [r(n(f["LOA_ft"]) * 0.3048, 2) for f in F])
caso(V, "indirecta",
     "¿Qué barco gasta más gasoil por milla navegada? hazme un ranking",
     "Medida por fila: gasoil_l / millas; null si millas = 0",
     lambda F: [div(n(f["gasoil_l"]), n(f["millas"])) for f in F])
caso(V, "innecesaria",
     "Fianza media de los barcos de más de 40 pies",
     "Media de fianza filtrando LOA_ft > 40")

# ---------------- velas_artesanas.csv ----------------
VE = "velas_artesanas.csv"
caso(VE, "directa",
     "Añade el margen que nos queda por vela: PVP menos el coste unitario, 2 decimales",
     "PVP − coste_unitario, 2 decimales",
     lambda F: [r(n(f["PVP"]) - n(f["coste_unitario"]), 2) for f in F])
caso(VE, "directa",
     "que % de lo fabricado hemos vendido de cada referencia? escala 0-100 con 1 decimal",
     "uds_vendidas / uds_fabricadas × 100, 1 decimal; null si no se fabricó nada",
     lambda F: [r(None if div(n(f["uds_vendidas"]), n(f["uds_fabricadas"])) is None
                  else n(f["uds_vendidas"]) / n(f["uds_fabricadas"]) * 100, 1) for f in F])
caso(VE, "indirecta",
     "Quiero un gráfico de tarta con el % que representa cada referencia sobre la facturación total (unidades vendidas por PVP), con 1 decimal",
     "Medida por fila: uds_vendidas × PVP / suma total × 100, 1 decimal",
     lambda F: (lambda tot: [r(n(f["uds_vendidas"]) * n(f["PVP"]) / tot * 100, 1) for f in F])(
         sum(n(f["uds_vendidas"]) * n(f["PVP"]) for f in F)))
caso(VE, "innecesaria",
     "ordéname las velas de la más cara de fabricar a la más barata",
     "Ordenar por la columna coste_unitario, que ya existe")
caso(VE, "imposible",
     "¿Cuántas velas vendimos en la tienda online y cuántas en los mercadillos?",
     "No hay canal de venta")

# ---------------- casos extra para cuadrar el reparto ----------------
caso(A, "directa",
     "Clasifica la fibra por micras: 'royal' si es menos de 19, 'baby' de 19 a menos de 22.5, 'superfina' de 22.5 a menos de 25.5 y 'adulta' si es 25.5 o más",
     "Tramos de micras con esas etiquetas exactas",
     lambda F: [(lambda m: "royal" if m < 19 else "baby" if m < 22.5 else "superfina" if m < 25.5 else "adulta")(
         n(f["micras"])) for f in F])


def main():
    # Reordenar por CSV para que queden agrupados y renumerar
    orden = [L, E, C, R, T, G, FI, A, ES, AS, S, P, V, VE]
    casos = sorted(CASOS, key=lambda c: orden.index(c["csv"]))
    for i, c in enumerate(casos, 1):
        c["id"] = f"c{i:02d}"
    # Comprobaciones
    for c in casos:
        filas = leer(c["csv"])
        if c["tipo"] in ("innecesaria", "imposible"):
            assert c["esperado"] is None, c["id"]
        else:
            assert len(c["esperado"]["valores"]) == len(filas), c["id"]
    from collections import Counter
    print("Total:", len(casos), dict(Counter(c["tipo"] for c in casos)))
    for a in AVISOS:
        print("AVISO:", a)
    with open(os.path.join(DIR, "casos.json"), "w", encoding="utf-8") as fh:
        json.dump(casos, fh, ensure_ascii=False, indent=1)
        fh.write("\n")


if __name__ == "__main__":
    main()
