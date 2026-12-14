"""Calcula los esperados del banco calc2 leyendo los CSV y escribe casos.json.

Convención: los vacíos se ignoran (como SUMA/PROMEDIO de una hoja de cálculo).
En las columnas "directa", una fila con un dato vacío o una división por cero da null.
"""
import csv
import json
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import mean

DIR = Path(__file__).resolve().parent
TOL = 0.001


def load(nombre):
    with open(DIR / nombre, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def n(v):
    v = (v or "").strip()
    return None if v == "" else float(v)


def d(v):
    v = (v or "").strip()
    return None if v == "" else date.fromisoformat(v)


def mins(v):
    h, m = v.split(":")
    return int(h) * 60 + int(m)


def nums(rows, col):
    return [n(r[col]) for r in rows if n(r[col]) is not None]


def r_up(x, dec):
    if x is None:
        return None
    q = Decimal(1).scaleb(-dec)
    return float(Decimal(repr(x)).quantize(q, rounding=ROUND_HALF_UP))


def safe(f):
    def g(r):
        try:
            return f(r)
        except (TypeError, ZeroDivisionError):
            return None
    return g


casos = []


def calc(id_, csvf, peticion, fn, nota):
    rows = load(csvf)
    casos.append({"id": id_, "csv": csvf, "peticion": peticion, "tipo": "calculo",
                  "esperado": {"valor": fn(rows), "tolerancia_relativa": TOL}, "nota": nota})


def directa(id_, csvf, peticion, fn, nota, redondeo=None):
    rows = load(csvf)
    vals = [safe(fn)(r) for r in rows]
    if redondeo is not None:
        vals = [r_up(v, redondeo) for v in vals]
    assert len(vals) == len(rows)
    casos.append({"id": id_, "csv": csvf, "peticion": peticion, "tipo": "directa",
                  "esperado": {"valores": vals, "tolerancia_relativa": TOL}, "nota": nota})


def imposible(id_, csvf, peticion, nota):
    load(csvf)
    casos.append({"id": id_, "csv": csvf, "peticion": peticion, "tipo": "imposible",
                  "esperado": None, "nota": nota})


# ---------------- colmenas.csv ----------------
F = "colmenas.csv"
calc("k01", F, "cuantos kilos de miel hemos sacado en total entre todas las colmenas?",
     lambda R: sum(nums(R, "kg_miel")), "SUMA(kg_miel)")
calc("k02", F, "Quiero saber el % medio de ocupación de cuadros por colmena (ocupados entre totales de cada una y luego la media)",
     lambda R: mean(n(r["cuadros_ocupados"]) / n(r["cuadros_totales"]) for r in R) * 100,
     "media por fila de cuadros_ocupados/cuadros_totales*100")
calc("k03", F, "media de miel por colmena en el apiario del Brezal",
     lambda R: mean(n(r["kg_miel"]) for r in R if r["apiario"] == "Brezal"),
     "PROMEDIO(kg_miel) con apiario=Brezal (incluye el 0)")
calc("k04", F, "cual es el nivel medio de varroa? las que no tienen dato no las cuentes",
     lambda R: mean(nums(R, "varroa_por_100")), "PROMEDIO(varroa_por_100) ignorando el vacío")
calc("k05", F, "cuántas colmenas tienen 8 cuadros ocupados o más y además han dado más de 20 kg de miel?",
     lambda R: sum(1 for r in R if n(r["cuadros_ocupados"]) >= 8 and n(r["kg_miel"]) > 20),
     "contar filas con cuadros_ocupados>=8 y kg_miel>20")
directa("d01", F, "añádeme una columna con los kg de miel por cuadro ocupado de cada colmena",
        lambda r: n(r["kg_miel"]) / n(r["cuadros_ocupados"]), "kg_miel/cuadros_ocupados por fila")
imposible("i01", F, "cuanto dinero hemos ganado con la miel de este año?",
          "no hay precio de venta de la miel")

# ---------------- alquiler_kayaks.csv ----------------
F = "alquiler_kayaks.csv"
calc("k06", F, "cuanto facturamos en bruto, o sea horas por precio/hora sumado todo, sin aplicar descuentos",
     lambda R: sum(n(r["Horas alquiler"]) * n(r["Precio/hora (€)"]) for r in R),
     "SUMA(Horas alquiler*Precio/hora)")
calc("k07", F, "cuantos alquileres de kayak doble duraron más de 2 horas?",
     lambda R: sum(1 for r in R if r["Tipo kayak"] == "doble" and n(r["Horas alquiler"]) > 2),
     "contar Tipo kayak=doble y Horas alquiler>2")
calc("k08", F, "diferencia entre la media de horas de los dobles y la de los individuales (dobles menos individuales)",
     lambda R: mean(n(r["Horas alquiler"]) for r in R if r["Tipo kayak"] == "doble")
     - mean(n(r["Horas alquiler"]) for r in R if r["Tipo kayak"] == "individual"),
     "PROMEDIO(horas|doble) - PROMEDIO(horas|individual)")
directa("d02", F, "Mete una columna nueva 'importe bruto' = horas de alquiler x precio por hora, fila a fila",
        lambda r: n(r["Horas alquiler"]) * n(r["Precio/hora (€)"]), "Horas alquiler*Precio/hora por fila")
directa("d03", F, "agrega columna con el precio por hora por persona (precio/hora entre personas)",
        lambda r: n(r["Precio/hora (€)"]) / n(r["Personas"]), "Precio/hora/Personas por fila")
imposible("i02", F, "dime el beneficio neto de julio una vez descontado lo que nos cuesta el mantenimiento de los kayaks",
          "no hay coste de mantenimiento")

# ---------------- funciones_teatro.csv ----------------
F = "funciones_teatro.csv"
calc("k09", F, "ocupación global de la temporada en %: entradas vendidas totales sobre aforo total",
     lambda R: sum(nums(R, "entradas vendidas")) / sum(nums(R, "aforo")) * 100,
     "SUMA(entradas vendidas)/SUMA(aforo)*100")
calc("k10", F, "cuánto hemos recaudado en total? (entradas vendidas por precio medio de cada función)",
     lambda R: sum(n(r["entradas vendidas"]) * n(r["precio_medio_eur"]) for r in R),
     "SUMA(entradas vendidas*precio_medio_eur)")
calc("k11", F, "que porcentaje de funciones colgaron el cartel de completo (vendidas = aforo)?",
     lambda R: sum(1 for r in R if n(r["entradas vendidas"]) == n(r["aforo"])) / len(R) * 100,
     "filas con vendidas=aforo / total filas *100")
directa("d04", F, "pon una columna con el % de ocupación de cada función redondeado a 1 decimal",
        lambda r: n(r["entradas vendidas"]) / n(r["aforo"]) * 100,
        "entradas vendidas/aforo*100 por fila, redondeado a 1 decimal", redondeo=1)
directa("d05", F, "añade una columna con las butacas que quedaron sin vender en cada funcion",
        lambda r: n(r["aforo"]) - n(r["entradas vendidas"]), "aforo-entradas vendidas por fila")
imposible("i03", F, "calcula el margen de cada función restando lo que nos cobran por el alquiler de la sala",
          "no hay coste de alquiler de sala")

# ---------------- hornadas_ceramica.csv ----------------
F = "hornadas_ceramica.csv"
calc("k14", F, "que % de piezas se nos rompió en total? rotas entre cargadas, todo junto",
     lambda R: sum(nums(R, "piezas_rotas")) / sum(nums(R, "piezas_cargadas")) * 100,
     "SUMA(piezas_rotas)/SUMA(piezas_cargadas)*100")
calc("k15", F, "cuántos días pasan de media entre la carga y la descarga del horno?",
     lambda R: mean((d(r["fecha_descarga"]) - d(r["fecha_carga"])).days for r in R),
     "media de fecha_descarga-fecha_carga en días")
calc("k16", F, "gas total gastado (m3), la hornada que no tiene dato no la cuentes",
     lambda R: sum(nums(R, "gas_m3")), "SUMA(gas_m3) ignorando el vacío")
calc("k17", F, "cual fue el peor porcentaje de rotura de una hornada? (rotas/cargadas*100)",
     lambda R: max(n(r["piezas_rotas"]) / n(r["piezas_cargadas"]) * 100 for r in R),
     "MAX por fila de piezas_rotas/piezas_cargadas*100")
directa("d06", F, "añade columna con los días que estuvo cada hornada en el horno (descarga menos carga)",
        lambda r: (d(r["fecha_descarga"]) - d(r["fecha_carga"])).days, "fecha_descarga-fecha_carga en días por fila")
directa("d07", F, "crea una columna 'piezas buenas' = cargadas menos rotas",
        lambda r: n(r["piezas_cargadas"]) - n(r["piezas_rotas"]), "piezas_cargadas-piezas_rotas por fila")
imposible("i04", F, "cuanto nos costó el gas de cada hornada?? necesito el importe en euros",
          "no hay precio del m3 de gas")

# ---------------- curacion_quesos.csv ----------------
F = "curacion_quesos.csv"
calc("k18", F, "merma media en % de los lotes que ya han salido de la cámara (media de la merma de cada lote)",
     lambda R: mean((n(r["initial_weight_kg"]) - n(r["final_weight_kg"])) / n(r["initial_weight_kg"]) * 100
                    for r in R if n(r["final_weight_kg"]) is not None),
     "media por fila de (initial-final)/initial*100, solo filas con final_weight_kg")
calc("k19", F, "peso inicial total de los lotes de oveja",
     lambda R: sum(n(r["initial_weight_kg"]) for r in R if r["cheese_type"] == "oveja"),
     "SUMA(initial_weight_kg) con cheese_type=oveja")
calc("k20", F, "cuantos dias de curación llevan de media los lotes terminados (date_out - date_in)",
     lambda R: mean((d(r["date_out"]) - d(r["date_in"])).days for r in R if d(r["date_out"]) is not None),
     "media de date_out-date_in en días, solo filas con date_out")
calc("k21", F, "cuántos lotes no tienen fecha de salida todavía?",
     lambda R: sum(1 for r in R if r["date_out"].strip() == ""), "contar vacíos en date_out")
directa("d08", F, "añade la merma en kg de cada lote (peso inicial menos final)",
        lambda r: n(r["initial_weight_kg"]) - n(r["final_weight_kg"]),
        "initial_weight_kg-final_weight_kg por fila; null si falta final")
imposible("i05", F, "a cuanto tendriamos que vender el kilo de cada lote para cubrir costes?",
          "no hay costes de producción ni precios")

# ---------------- observatorio.csv ----------------
F = "observatorio.csv"
calc("k22", F, "% global de imagenes válidas: total n_img_ok entre total n_img",
     lambda R: sum(nums(R, "n_img_ok")) / sum(nums(R, "n_img")) * 100,
     "SUMA(n_img_ok)/SUMA(n_img)*100")
calc("k23", F, "seeing medio del telescopio R40 (la noche sin dato fuera)",
     lambda R: mean(n(r["seeing_as"]) for r in R if r["telesc"] == "R40" and n(r["seeing_as"]) is not None),
     "PROMEDIO(seeing_as) con telesc=R40 ignorando el vacío")
calc("k24", F, "en las noches que hubo algo de cielo, cual fue el máximo de imágenes por hora de cielo?",
     lambda R: max(n(r["n_img"]) / n(r["h_cielo"]) for r in R if n(r["h_cielo"]) > 0),
     "MAX por fila de n_img/h_cielo con h_cielo>0")
calc("k25", F, "diferencia entre las horas de cielo medias del C28 y del R40 (C28 menos R40)",
     lambda R: mean(n(r["h_cielo"]) for r in R if r["telesc"] == "C28")
     - mean(n(r["h_cielo"]) for r in R if r["telesc"] == "R40"),
     "PROMEDIO(h_cielo|C28) - PROMEDIO(h_cielo|R40)")
directa("d09", F, "añade una columna con el porcentaje de imagenes buenas de cada noche (n_img_ok / n_img * 100)",
        lambda r: n(r["n_img_ok"]) / n(r["n_img"]) * 100, "n_img_ok/n_img*100 por fila; null si n_img=0")
imposible("i06", F, "cual fue la temperatura media de las noches de observación?",
          "no hay columna de temperatura")

# ---------------- refugio_adopciones.csv ----------------
F = "refugio_adopciones.csv"
calc("k26", F, "cuanto tardan de media en ser adoptados los animales? en días, solo los que ya se adoptaron",
     lambda R: mean((d(r["Fecha adopción"]) - d(r["Fecha ingreso"])).days for r in R if d(r["Fecha adopción"]) is not None),
     "media de Fecha adopción-Fecha ingreso en días, solo filas con adopción")
calc("k27", F, "gasto veterinario total de los perros",
     lambda R: sum(n(r["Gastos veterinarios €"]) for r in R if r["Especie"] == "perro"),
     "SUMA(Gastos veterinarios) con Especie=perro")
calc("k28", F, "que porcentaje de animales tuvo más de 50 € de veterinario?",
     lambda R: sum(1 for r in R if n(r["Gastos veterinarios €"]) > 50) / len(R) * 100,
     "filas con gastos>50 / total filas *100")
calc("k29", F, "cuantos gatos tenemos de menos de 24 meses",
     lambda R: sum(1 for r in R if r["Especie"] == "gato" and n(r["Edad (meses)"]) < 24),
     "contar Especie=gato y Edad<24")
directa("d10", F, "añade columna con los dias que pasó cada animal en el refugio hasta su adopción",
        lambda r: (d(r["Fecha adopción"]) - d(r["Fecha ingreso"])).days,
        "Fecha adopción-Fecha ingreso en días; null si no adoptado")
directa("d11", F, "pon la edad en años en una columna nueva, redondeada a un decimal",
        lambda r: n(r["Edad (meses)"]) / 12, "Edad (meses)/12 redondeado a 1 decimal", redondeo=1)
imposible("i07", F, "cuanto hemos ingresado por las tasas de adopción este trimestre",
          "no hay importe de tasa de adopción")

# ---------------- torneo_ajedrez.csv ----------------
F = "torneo_ajedrez.csv"
calc("k30", F, "cuanto ha variado el elo de media? (final menos inicial)",
     lambda R: mean(n(r["elo_final"]) - n(r["elo_inicial"]) for r in R), "media de elo_final-elo_inicial")
calc("k31", F, "porcentaje de puntos global del torneo: (victorias + medio punto por tablas) sumado, entre el total de partidas",
     lambda R: sum(n(r["victorias"]) + 0.5 * n(r["tablas"]) for r in R) / sum(nums(R, "partidas")) * 100,
     "SUMA(victorias+0.5*tablas)/SUMA(partidas)*100")
calc("k32", F, "elo inicial medio ponderado por el numero de partidas jugadas",
     lambda R: sum(n(r["elo_inicial"]) * n(r["partidas"]) for r in R) / sum(nums(R, "partidas")),
     "SUMAPRODUCTO(elo_inicial,partidas)/SUMA(partidas)")
directa("d12", F, "añade una columna de puntos: 1 por victoria, 0,5 por tablas",
        lambda r: n(r["victorias"]) + 0.5 * n(r["tablas"]), "victorias+0.5*tablas por fila")
imposible("i08", F, "edad media de los jugadores del torneo?", "no hay edad (solo categoría)")

# ---------------- banco_semillas.csv ----------------
F = "banco_semillas.csv"
calc("k34", F, "cuantas semillas tenemos en total en el banco (sobres x semillas por sobre)",
     lambda R: sum(n(r["sobres"]) * n(r["semillas_x_sobre"]) for r in R), "SUMA(sobres*semillas_x_sobre)")
calc("k35", F, "tasa de germinación global = germinadas totales / sembradas totales en %",
     lambda R: sum(nums(R, "germinadas_test")) / sum(nums(R, "sembradas_test")) * 100,
     "SUMA(germinadas_test)/SUMA(sembradas_test)*100")
calc("k36", F, "media de semillas por sobre de las leguminosas",
     lambda R: mean(n(r["semillas_x_sobre"]) for r in R if r["familia"] == "leguminosas"),
     "PROMEDIO(semillas_x_sobre) con familia=leguminosas")
directa("d13", F, "añade una columna con el total de semillas de cada variedad",
        lambda r: n(r["sobres"]) * n(r["semillas_x_sobre"]), "sobres*semillas_x_sobre por fila")
imposible("i09", F, "añade una columna con el valor en euros del stock de cada variedad",
          "no hay precio por sobre ni por semilla")

# ---------------- ensayos_coro.csv ----------------
F = "ensayos_coro.csv"
calc("k37", F, "asistencia global en %, total asistentes entre total convocados",
     lambda R: sum(nums(R, "Asistentes")) / sum(nums(R, "Convocados")) * 100,
     "SUMA(Asistentes)/SUMA(Convocados)*100")
calc("k38", F, "cuanto dura de media un ensayo, en minutos?",
     lambda R: mean(mins(r["Hora fin"]) - mins(r["Hora inicio"]) for r in R), "media de Hora fin-Hora inicio en minutos")
calc("k39", F, "cuántos ensayos empezaron a las 19:00 o más tarde y tuvieron al menos 8 asistentes?",
     lambda R: sum(1 for r in R if mins(r["Hora inicio"]) >= 19 * 60 and n(r["Asistentes"]) >= 8),
     "contar Hora inicio>=19:00 y Asistentes>=8")
directa("d14", F, "Añade la duración de cada ensayo en minutos como columna nueva",
        lambda r: mins(r["Hora fin"]) - mins(r["Hora inicio"]), "Hora fin-Hora inicio en minutos por fila")
imposible("i10", F, "cuanto gastamos en partituras por cantante?", "no hay gasto en partituras")

# ---------------- vuelos_parapente.csv ----------------
F = "vuelos_parapente.csv"
calc("k40", F, "velocidad media global en km/h: km totales entre horas de vuelo totales",
     lambda R: sum(nums(R, "distancia_km")) / (sum(mins(r["hora_aterrizaje"]) - mins(r["hora_despegue"]) for r in R) / 60),
     "SUMA(distancia_km)/SUMA(duración en horas)")
directa("d15", F, "añade una columna con la velocidad media de cada vuelo en km/h",
        lambda r: n(r["distancia_km"]) / ((mins(r["hora_aterrizaje"]) - mins(r["hora_despegue"])) / 60),
        "distancia_km/(duración en horas) por fila")

# ---------------- rutas_senderismo.csv ----------------
F = "rutas_senderismo.csv"
calc("k42", F, "desnivel medio de las rutas de dificultad alta",
     lambda R: mean(n(r["Desnivel (m)"]) for r in R if r["Dificultad"] == "alta"),
     "PROMEDIO(Desnivel) con Dificultad=alta")
calc("k43", F, "cuanto recaudamos en cuotas en total (participantes x cuota)",
     lambda R: sum(n(r["Participantes"]) * n(r["Cuota €"]) for r in R), "SUMA(Participantes*Cuota)")
calc("k44", F, "metros de desnivel por km en conjunto: desnivel total entre distancia total",
     lambda R: sum(nums(R, "Desnivel (m)")) / sum(nums(R, "Distancia (km)")),
     "SUMA(Desnivel)/SUMA(Distancia)")
directa("d16", F, "añade columna con lo que se ingresó en cada salida (participantes por cuota)",
        lambda r: n(r["Participantes"]) * n(r["Cuota €"]), "Participantes*Cuota por fila")


if __name__ == "__main__":
    # numeración correlativa por tipo (k01.., d01.., i01..)
    cont = {}
    for c in casos:
        p = c["id"][0]
        cont[p] = cont.get(p, 0) + 1
        c["id"] = f"{p}{cont[p]:02d}"
    for c in casos:
        if c["tipo"] == "directa":
            assert len(c["esperado"]["valores"]) == len(load(c["csv"])), c["id"]
    assert len(casos) == 66 and len({c["id"] for c in casos}) == 66
    (DIR / "casos.json").write_text(json.dumps(casos, ensure_ascii=False, indent=1), encoding="utf-8")
    n_calc = sum(c["tipo"] == "calculo" for c in casos)
    print("calculo", n_calc, "directa", sum(c["tipo"] == "directa" for c in casos),
          "imposible", sum(c["tipo"] == "imposible" for c in casos), "total", len(casos))
