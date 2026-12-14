"""Calcula los esperados del banco mix2 a partir de los CSV y escribe casos.json.

Uso: python3 generar_esperados.py   (solo biblioteca estándar)
"""
import csv
import json
import math
import os
from datetime import date, datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP

DIR = os.path.dirname(os.path.abspath(__file__))
TOL = 0.001
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
         "agosto", "septiembre", "octubre", "noviembre", "diciembre"]


def leer(nombre):
    with open(os.path.join(DIR, nombre), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def num(s):
    s = (s or "").strip()
    return None if s == "" else float(s)


def fecha(s):
    s = (s or "").strip()
    return None if s == "" else date.fromisoformat(s)


def minutos(hhmm):
    s = (hhmm or "").strip()
    if not s:
        return None
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def red(x, d):
    """Redondeo mitad hacia arriba; falla si el valor está en una mitad exacta."""
    if x is None:
        return None
    esc = x * 10 ** d
    if abs(abs(esc - math.floor(esc)) - 0.5) < 1e-7:
        raise ValueError(f"mitad exacta al redondear {x} a {d} decimales")
    q = Decimal(1).scaleb(-d)
    return float(Decimal(repr(x)).quantize(q, rounding=ROUND_HALF_UP))


def div(a, b):
    if a is None or b is None or b == 0:
        return None
    return a / b


def edad(nac, ref):
    return ref.year - nac.year - ((ref.month, ref.day) < (nac.month, nac.day))


def media(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs)


def limpia(v):
    if isinstance(v, float):
        if v == int(v) and abs(v) < 1e15:
            return int(v) if float(int(v)) == v else v
        return round(v, 10)
    return v


# ---------------------------------------------------------------- datos
MT = leer("mantenimiento_maquinas.csv")
AJ = leer("club_ajedrez.csv")
CO = leer("comedor_escolar.csv")
ONG = leer("ong_donaciones.csv")
TR = leer("carrera_trail.csv")
LAB = leer("laboratorio_muestras.csv")
LIC = leer("ayuntamiento_licencias.csv")
GR = leer("granja_gallinas.csv")
CE = leer("taller_ceramica.csv")
TRA = leer("alquiler_trasteros.csv")
BUS = leer("bus_lineas.csv")
API = leer("apicultura_colmenas.csv")


def coste_total(r):
    a, b = num(r["coste_piezas_eur"]), num(r["coste_mano_obra_eur"])
    return None if a is None or b is None else a + b


def tiempo_carrera(r):
    s, l = minutos(r["hora_salida"]), minutos(r["hora_llegada"])
    return None if s is None or l is None else l - s


def etiqueta_temp(t):
    if t < 0:
        return "Congelada"
    if t <= 8:
        return "Refrigerada"
    return "Ambiente"


def acumulado(vals):
    out, s = [], 0.0
    for v in vals:
        s += v or 0.0
        out.append(s)
    return out


def var_anterior(vals):
    out = [None]
    for prev, cur in zip(vals, vals[1:]):
        out.append(None if prev is None or cur is None else cur - prev)
    return out


ingreso_huevos = lambda r: (None if num(r["huevos_rotos"]) is None else
                            (num(r["huevos_semana"]) - num(r["huevos_rotos"])) / 12 * num(r["precio_docena_eur"]))

# ---------------------------------------------------------------- casos
casos = []


def caso(id_, csv_, tipo, peticion, nota, valores=None, valor=None):
    c = {"id": id_, "csv": csv_, "peticion": peticion, "tipo": tipo}
    if tipo in ("directa", "indirecta"):
        c["esperado"] = {"valores": [limpia(v) for v in valores], "tolerancia_relativa": TOL}
    elif tipo == "calculo":
        c["esperado"] = {"valor": limpia(valor), "tolerancia_relativa": TOL}
    else:
        c["esperado"] = None
    c["nota"] = nota
    casos.append(c)


# ===== DIRECTA (16)
caso("m01", "mantenimiento_maquinas.csv", "directa",
     "añademe una columna con lo que costó en total cada orden, piezas mas mano de obra. Si falta alguno de los dos costes deja la celda vacía",
     "coste_piezas_eur + coste_mano_obra_eur; null si falta alguno",
     [coste_total(r) for r in MT])
caso("m02", "mantenimiento_maquinas.csv", "directa",
     "Necesito saber cuántos días estuvo abierta cada avería, desde que se avisó hasta que se cerró. Ponlo en una columna nueva",
     "fecha_cierre - fecha_aviso en días; null si no hay cierre",
     [None if fecha(r["fecha_cierre"]) is None else (fecha(r["fecha_cierre"]) - fecha(r["fecha_aviso"])).days for r in MT])
caso("m03", "club_ajedrez.csv", "directa",
     "mete una columna con el porcentaje de partidas ganadas de cada socio (de 0 a 100, con un decimal)",
     "partidas ganadas / partidas jugadas * 100 redondeado a 1 decimal; null si 0 jugadas",
     [red(div(num(r["partidas ganadas"]), num(r["partidas jugadas"])) * 100, 1)
      if div(num(r["partidas ganadas"]), num(r["partidas jugadas"])) is not None else None for r in AJ])
caso("m04", "club_ajedrez.csv", "directa",
     "Para las categorías del torneo necesito la edad de cada uno a 31 de diciembre de 2025, en años cumplidos. Añádela como columna",
     "años cumplidos entre fecha_nacimiento y 2025-12-31",
     [edad(fecha(r["fecha_nacimiento"]), date(2025, 12, 31)) for r in AJ])
caso("m05", "comedor_escolar.csv", "directa",
     "q % de cada clase se queda a comer? ponlo en una columna nueva, sobre los alumnos matriculados (0-100, sin redondear)",
     "alumnos_comedor / alumnos_matriculados * 100; null si alumnos_comedor vacío",
     [None if num(r["alumnos_comedor"]) is None else num(r["alumnos_comedor"]) / num(r["alumnos_matriculados"]) * 100 for r in CO])
caso("m06", "ong_donaciones.csv", "directa",
     "Añade una columna con los euros que se puede desgravar cada donante (el importe por su porcentaje de desgravación)",
     "Importe (€) * Desgravación % / 100; null si no hay importe",
     [None if num(r["Importe (€)"]) is None else num(r["Importe (€)"]) * num(r["Desgravación %"]) / 100 for r in ONG])
caso("m07", "carrera_trail.csv", "directa",
     "ponme el tiempo de carrera de cada corredor en minutos, en una columna aparte",
     "hora_llegada - hora_salida en minutos; null si no llegó",
     [tiempo_carrera(r) for r in TR])
caso("m08", "laboratorio_muestras.csv", "directa",
     "Clasifica las muestras según cómo se conservaron: 'Congelada' si la temperatura es bajo cero, 'Refrigerada' de 0 a 8 grados (ambos incluidos) y 'Ambiente' si es más de 8. Nueva columna con esa etiqueta",
     "tramos sobre temp_C: <0 Congelada, 0-8 Refrigerada, >8 Ambiente",
     [etiqueta_temp(num(r["temp_C"])) for r in LAB])
caso("m09", "ayuntamiento_licencias.csv", "directa",
     "añade la fecha tope en la que tendríamos que haber resuelto cada expediente: fecha de solicitud mas los días de plazo",
     "fecha_solicitud + plazo_resolucion_dias, formato AAAA-MM-DD",
     [(fecha(r["fecha_solicitud"]) + timedelta(days=int(num(r["plazo_resolucion_dias"])))).isoformat() for r in LIC])
caso("m10", "granja_gallinas.csv", "directa",
     "Quiero una columna con la puesta por gallina: huevos a la semana dividido entre gallinas de la nave",
     "huevos_semana / gallinas; null si gallinas = 0",
     [div(num(r["huevos_semana"]), num(r["gallinas"])) for r in GR])
caso("m11", "taller_ceramica.csv", "directa",
     "el PVP lleva IVA del 21%. Añade el precio sin IVA de cada pieza, redondeado a céntimos",
     "PVP € / 1.21 redondeado a 2 decimales",
     [red(num(r["PVP €"]) / 1.21, 2) for r in CE])
caso("m12", "alquiler_trasteros.csv", "directa",
     "Añade una columna con el mes en que empezó cada contrato, escrito con letras en minúscula (enero, febrero...)",
     "nombre del mes de fecha_inicio en español, minúsculas",
     [MESES[fecha(r["fecha_inicio"]).month - 1] for r in TRA])
caso("m13", "bus_lineas.csv", "directa",
     "añade una columna verdadero/falso que diga si la linea es deficitaria, o sea si le cuesta mas operarla de lo que ingresa",
     "operating_cost_eur > revenue_eur",
     [num(r["operating_cost_eur"]) > num(r["revenue_eur"]) for r in BUS])
caso("m14", "apicultura_colmenas.csv", "directa",
     "Calcula para cada colmena cuánto ha cambiado la cosecha de miel de 2024 a 2025 en %, con un decimal, y añádelo",
     "(kg 2025 - kg 2024) / kg 2024 * 100 redondeado a 1 decimal; null si 2024=0 o falta dato",
     [None if div(1, num(r["kg miel 2024"])) is None or num(r["kg miel 2025"]) is None
      else red((num(r["kg miel 2025"]) - num(r["kg miel 2024"])) / num(r["kg miel 2024"]) * 100, 1) for r in API])
caso("m15", "alquiler_trasteros.csv", "directa",
     "Hazme una columna para las etiquetas de los buzones que junte el trastero y el inquilino así: T-01 - Sergio M.",
     "trastero + ' - ' + inquilino",
     [f'{r["trastero"]} - {r["inquilino"]}' for r in TRA])
caso("m16", "ong_donaciones.csv", "directa",
     "añade el acumulado de lo donado hasta cada fecha (las filas ya van en orden). La donación que no tiene importe cuéntala como 0",
     "suma acumulada de Importe (€), vacío = 0",
     acumulado([num(r["Importe (€)"]) for r in ONG]))

# ===== INDIRECTA (10)
caso("m17", "mantenimiento_maquinas.csv", "indirecta",
     "Hazme un gráfico de barras con lo que nos cuesta cada hora de parada en cada orden de trabajo",
     "(coste_piezas_eur + coste_mano_obra_eur) / horas_parada; null si falta un coste",
     [div(coste_total(r), num(r["horas_parada"])) for r in MT])
caso("m18", "club_ajedrez.csv", "indirecta",
     "quiero un ranking de los socios que más han mejorado su elo desde que entraron",
     "ELO actual - ELO inicial",
     [num(r["ELO actual"]) - num(r["ELO inicial"]) for r in AJ])
caso("m19", "carrera_trail.csv", "indirecta",
     "Compara los ritmos de los corredores en minutos por km en un gráfico, que no es lo mismo la larga que la corta",
     "(hora_llegada - hora_salida en minutos) / distancia_km; null si no llegó",
     [div(tiempo_carrera(r), num(r["distancia_km"])) for r in TR])
caso("m20", "granja_gallinas.csv", "indirecta",
     "Que nave rinde mas? ordénalas por lo que sacamos a la semana vendiendo los huevos que no se rompen",
     "(huevos_semana - huevos_rotos) / 12 * precio_docena_eur; null si huevos_rotos vacío",
     [ingreso_huevos(r) for r in GR])
caso("m21", "taller_ceramica.csv", "indirecta",
     "Saca un gráfico con el beneficio que nos ha dejado cada pieza en total, quitando el material",
     "(PVP € - Coste material €) * Unidades vendidas",
     [(num(r["PVP €"]) - num(r["Coste material €"])) * num(r["Unidades vendidas"]) for r in CE])
caso("m22", "alquiler_trasteros.csv", "indirecta",
     "ranking de trasteros de más caro a más barato pero por metro cuadrado, que si no no tiene sentido",
     "renta_mes_eur / superficie_m2",
     [num(r["renta_mes_eur"]) / num(r["superficie_m2"]) for r in TRA])
caso("m23", "bus_lineas.csv", "indirecta",
     "Compárame las líneas por cuánta gente lleva de media cada viaje del bus",
     "daily_riders / trips_per_day; null si trips_per_day = 0",
     [div(num(r["daily_riders"]), num(r["trips_per_day"])) for r in BUS])
caso("m24", "apicultura_colmenas.csv", "indirecta",
     "Gráfico de qué colmenas sacan más miel este año para lo que tienen de cría (kilos de 2025 por cuadro)",
     "kg miel 2025 / cuadros_cria; null si falta 2025",
     [div(num(r["kg miel 2025"]), num(r["cuadros_cria"])) for r in API])
caso("m25", "ong_donaciones.csv", "indirecta",
     "haz un gráfico de líneas de cuánto sube o baja cada donación respecto a la anterior",
     "Importe (€) - Importe de la fila anterior; null en la primera fila y si falta alguno",
     var_anterior([num(r["Importe (€)"]) for r in ONG]))
caso("m26", "ayuntamiento_licencias.csv", "indirecta",
     "Ordename los expedientes por lo que se tardó en dar la licencia, del mas lento al mas rápido",
     "fecha_concesion - fecha_solicitud en días; null si no concedida",
     [None if fecha(r["fecha_concesion"]) is None else (fecha(r["fecha_concesion"]) - fecha(r["fecha_solicitud"])).days for r in LIC])

# ===== CALCULO (16)
caso("m27", "mantenimiento_maquinas.csv", "calculo",
     "¿Cuántas horas en total ha estado parada la prensa hidráulica este mes?",
     "suma horas_parada donde máquina = Prensa hidráulica",
     valor=sum(num(r["horas_parada"]) for r in MT if r["máquina"] == "Prensa hidráulica"))
caso("m28", "club_ajedrez.csv", "calculo",
     "cuantos socios eran menores de edad el 1 de enero de 2026?",
     "número de socios con edad < 18 a 2026-01-01",
     valor=sum(1 for r in AJ if edad(fecha(r["fecha_nacimiento"]), date(2026, 1, 1)) < 18))
caso("m29", "comedor_escolar.csv", "calculo",
     "Cuánto se ha facturado en total por el comedor? menús por precio, sumando todos los cursos",
     "suma de menus_servidos * precio_menu",
     valor=sum(num(r["menus_servidos"]) * num(r["precio_menu"]) for r in CO))
caso("m30", "ong_donaciones.csv", "calculo",
     "Qué porcentaje de todo lo donado ha ido al proyecto de becas? (0-100)",
     "suma Importe de Proyecto=Becas / suma Importe total * 100 (vacío ignorado)",
     valor=sum(num(r["Importe (€)"]) or 0 for r in ONG if r["Proyecto"] == "Becas")
     / sum(num(r["Importe (€)"]) or 0 for r in ONG) * 100)
caso("m31", "carrera_trail.csv", "calculo",
     "tiempo medio en minutos de los veteranos?",
     "media de (hora_llegada - hora_salida) en minutos para categoria = Veterano",
     valor=media([tiempo_carrera(r) for r in TR if r["categoria"] == "Veterano"]))
caso("m32", "laboratorio_muestras.csv", "calculo",
     "De media cuántos gramos pierde una muestra al secarla?",
     "media de peso_inicial_g - peso_seco_g",
     valor=media([num(r["peso_inicial_g"]) - num(r["peso_seco_g"]) for r in LAB]))
caso("m33", "ayuntamiento_licencias.csv", "calculo",
     "¿Cuánto hemos recaudado de ICIO con las licencias que ya están concedidas? El impuesto es el presupuesto por el % de tasa",
     "suma presupuesto_ejecucion * tasa_icio_pct / 100 donde fecha_concesion no vacía",
     valor=sum(num(r["presupuesto_ejecucion"]) * num(r["tasa_icio_pct"]) / 100 for r in LIC if fecha(r["fecha_concesion"])))
caso("m34", "granja_gallinas.csv", "calculo",
     "Qué % de los huevos se rompen en la granja? deja fuera la N6 que no tiene apuntados los rotos (0-100)",
     "suma huevos_rotos / suma huevos_semana * 100 excluyendo N6",
     valor=sum(num(r["huevos_rotos"]) for r in GR if r["nave"] != "N6")
     / sum(num(r["huevos_semana"]) for r in GR if r["nave"] != "N6") * 100)
caso("m35", "taller_ceramica.csv", "calculo",
     "cuanto hemos ingresado en total con las piezas de menaje?",
     "suma PVP € * Unidades vendidas donde Tipo = Menaje",
     valor=sum(num(r["PVP €"]) * num(r["Unidades vendidas"]) for r in CE if r["Tipo"] == "Menaje"))
caso("m36", "alquiler_trasteros.csv", "calculo",
     "¿Cuál es el alquiler medio de los trasteros del segundo sótano (planta -2)?",
     "media renta_mes_eur donde planta = -2",
     valor=media([num(r["renta_mes_eur"]) for r in TRA if r["planta"] == "-2"]))
caso("m37", "bus_lineas.csv", "calculo",
     "Qué porcentaje del coste total de la red se cubre con lo que se recauda? (0-100)",
     "suma revenue_eur / suma operating_cost_eur * 100",
     valor=sum(num(r["revenue_eur"]) for r in BUS) / sum(num(r["operating_cost_eur"]) for r in BUS) * 100)
caso("m38", "apicultura_colmenas.csv", "calculo",
     "Cuántos kilos más da de media una colmena de la Ribera que una del Monte en 2025?",
     "media kg miel 2025 Ribera - media kg miel 2025 Monte (vacíos ignorados)",
     valor=media([num(r["kg miel 2025"]) for r in API if r["apiario"] == "Ribera"])
     - media([num(r["kg miel 2025"]) for r in API if r["apiario"] == "Monte"]))
caso("m39", "mantenimiento_maquinas.csv", "calculo",
     "cuántas órdenes de Marta o de Luis tuvieron más de 300 € en piezas?",
     "conteo tecnico in (Marta, Luis) y coste_piezas_eur > 300",
     valor=sum(1 for r in MT if r["tecnico"] in ("Marta", "Luis") and num(r["coste_piezas_eur"]) > 300))
caso("m40", "laboratorio_muestras.csv", "calculo",
     "¿Cuántos días pasan de media desde que llega una muestra hasta que se analiza? Las que no se han analizado no las cuentes",
     "media de fecha_analisis - fecha_recepcion en días, ignorando vacíos",
     valor=media([(fecha(r["fecha_analisis"]) - fecha(r["fecha_recepcion"])).days for r in LAB if fecha(r["fecha_analisis"])]))
caso("m41", "comedor_escolar.csv", "calculo",
     "Entre 5º y 6º juntos, cuántos menús se sirven de media por día lectivo?",
     "(menus 5º + menus 6º) / (dias_lectivos 5º + dias_lectivos 6º)",
     valor=sum(num(r["menus_servidos"]) for r in CO if r["curso"][0] in "56")
     / sum(num(r["dias_lectivos"]) for r in CO if r["curso"][0] in "56"))
caso("m42", "club_ajedrez.csv", "calculo",
     "que porcentaje de socios tiene ahora mismo más de 1500 de elo? (0 a 100)",
     "conteo ELO actual > 1500 / total socios * 100",
     valor=sum(1 for r in AJ if num(r["ELO actual"]) > 1500) / len(AJ) * 100)

# ===== INNECESARIA (8)
caso("m43", "mantenimiento_maquinas.csv", "innecesaria",
     "gráfico con las horas de parada de cada máquina, sumando si una sale varias veces",
     "agrupar por máquina y sumar horas_parada (columnas existentes)")
caso("m44", "comedor_escolar.csv", "innecesaria",
     "Hazme unas barras con los menús servidos por curso",
     "barras de menus_servidos por curso (columna existente)")
caso("m45", "ong_donaciones.csv", "innecesaria",
     "Compárame cuánto se ha donado para cada país",
     "agrupar por País y sumar Importe (€)")
caso("m46", "carrera_trail.csv", "innecesaria",
     "cuantos corredores hay en cada categoría? en un gráfico de tarta",
     "contar filas por categoria")
caso("m47", "laboratorio_muestras.csv", "innecesaria",
     "Ordena las muestras de más húmeda a más seca",
     "ordenar por humedad_% (ya existe, es derivada)")
caso("m48", "alquiler_trasteros.csv", "innecesaria",
     "ranking de los trasteros por tamaño, de mayor a menor",
     "ordenar por superficie_m2 (ya existe)")
caso("m49", "bus_lineas.csv", "innecesaria",
     "compárame los retrasos de las líneas en un gráfico",
     "barras de avg_delay_min por line (columna existente)")
caso("m50", "apicultura_colmenas.csv", "innecesaria",
     "media de miel de 2025 por apiario, en un gráfico de barras porfa",
     "agrupar por apiario y promediar kg miel 2025")

# ===== IMPOSIBLE (10)
caso("m51", "mantenimiento_maquinas.csv", "imposible",
     "calcula cuántos años tiene cada máquina desde que la compramos y dime si las más viejas son las que más se averían",
     "no hay fecha de compra ni antigüedad de las máquinas")
caso("m52", "club_ajedrez.csv", "imposible",
     "Qué porcentaje de partidas gana cada socio jugando con blancas?",
     "no hay desglose por color de piezas")
caso("m53", "comedor_escolar.csv", "imposible",
     "cuántos menús sin gluten se han servido en cada curso?",
     "no hay datos de menús especiales/alergias")
caso("m54", "ong_donaciones.csv", "imposible",
     "Saca la edad media de los donantes particulares",
     "no hay fecha de nacimiento ni edad de los donantes")
caso("m55", "carrera_trail.csv", "imposible",
     "compara el tiempo de cada corredor con el que hizo en la edición del año pasado",
     "no hay tiempos de ediciones anteriores")
caso("m56", "laboratorio_muestras.csv", "imposible",
     "haz un ranking de los analistas por cuántas muestras han procesado",
     "no hay columna de analista")
caso("m57", "ayuntamiento_licencias.csv", "imposible",
     "Calcula el presupuesto por metro cuadrado construido de cada licencia",
     "no hay superficie de la obra")
caso("m58", "granja_gallinas.csv", "imposible",
     "Cuál es el beneficio neto de cada nave descontando lo que cuesta el pienso?",
     "no hay precio del pienso (solo kg)")
caso("m59", "taller_ceramica.csv", "imposible",
     "que pieza gasta mas luz en el horno? quiero el consumo en kWh de cada una",
     "no hay datos de horno ni consumo eléctrico")
caso("m60", "bus_lineas.csv", "imposible",
     "Ingresos por conductor en cada línea, para ver dónde hacen falta más",
     "no hay número de conductores")

# ---------------------------------------------------------------- checks
FILAS = {n: len(leer(n)) for n in {c["csv"] for c in casos}}
assert len(casos) == 60, len(casos)
assert len({c["id"] for c in casos}) == 60
for c in casos:
    if c["tipo"] in ("directa", "indirecta"):
        n = len(c["esperado"]["valores"])
        assert n == FILAS[c["csv"]], (c["id"], n, FILAS[c["csv"]])
from collections import Counter
print(Counter(c["tipo"] for c in casos))

with open(os.path.join(DIR, "casos.json"), "w", encoding="utf-8") as f:
    f.write("[\n" + ",\n".join("  " + json.dumps(c, ensure_ascii=False) for c in casos) + "\n]\n")
print("casos.json escrito")
