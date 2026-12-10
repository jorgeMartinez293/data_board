"""Calcula los valores esperados de casos.json a partir de los CSV (biblioteca estándar).

Uso: python3 generar_esperados.py   (antes: python3 generar_csv.py)
"""
import csv
import json
import os
import sys
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP

DIR = os.path.dirname(os.path.abspath(__file__))
AVISOS = []
_CTX = {"id": None}


def leer(nombre):
    with open(os.path.join(DIR, nombre), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def num(s):
    s = (s or "").strip()
    return None if s == "" else float(s)


def fecha(s):
    s = (s or "").strip()
    return None if s == "" else date.fromisoformat(s)


def red(x, d):
    """Redondeo mitad hacia arriba; avisa si el valor cae (casi) en la mitad."""
    if x is None:
        return None
    escala = x * 10 ** d
    frac = abs(escala) - int(abs(escala))
    if abs(frac - 0.5) < 1e-6:
        AVISOS.append(f"{_CTX['id']}: valor {x!r} justo en la mitad al redondear a {d} decimales")
    q = Decimal(1).scaleb(-d)
    r = float(Decimal(repr(x)).quantize(q, rounding=ROUND_HALF_UP))
    return int(r) if d == 0 else r


def div(a, b):
    if a is None or b is None or b == 0:
        return None
    return a / b


def limpio(x):
    """Quita ruido de coma flotante en valores sin redondear."""
    if isinstance(x, float):
        return round(x, 10)
    return x


def edad(nac, ref):
    return ref.year - nac.year - ((ref.month, ref.day) < (nac.month, nac.day))


def hhmm(s):
    h, m = s.split(":")
    return int(h) * 60 + int(m)


DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]

CASOS = []


def caso(id_, csv_, tipo, peticion, nota, fn=None):
    CASOS.append({"id": id_, "csv": csv_, "tipo": tipo, "peticion": peticion, "nota": nota, "fn": fn})


# ---------------------------------------------------------------- colmenas.csv
F = "colmenas.csv"


def _margen(r):
    ing, cos = num(r["ingreso_total_€"]), num(r["coste_tratamiento"])
    if cos is None:
        return None
    m = div(ing - cos, ing)
    return None if m is None else m * 100


caso("c01", F, "directa",
     "añade una columna beneficio que sea el ingreso total menos lo que costó el tratamiento de cada colmena",
     "ingreso_total_€ - coste_tratamiento; C-06 sin coste -> null",
     lambda R: [None if num(r["coste_tratamiento"]) is None else num(r["ingreso_total_€"]) - num(r["coste_tratamiento"]) for r in R])
caso("c02", F, "indirecta",
     "Hazme un gráfico de barras con el margen de cada colmena, o sea qué parte del ingreso se queda después de pagar el tratamiento, en % (0-100) y con 1 decimal",
     "(ingreso_total_€ - coste_tratamiento) / ingreso_total_€ * 100, 1 decimal; C-03 ingreso 0 y C-06 sin coste -> null",
     lambda R: [red(_margen(r), 1) for r in R])
caso("c03", F, "directa",
     "quiero una columna con el porcentaje que aporta cada colmena al total de miel recogida (en %, de 0 a 100, redondeado a 1 decimal)",
     "kg_miel / suma(kg_miel) * 100, 1 decimal",
     lambda R: [red(num(r["kg_miel"]) / sum(num(x["kg_miel"]) for x in R) * 100, 1) for r in R])
caso("c04", F, "innecesaria",
     "cuánto dinero sacamos en total en cada apiario?",
     "suma de ingreso_total_€ agrupando por apiario (columnas existentes)")
caso("c05", F, "imposible",
     "calcula cuántas abejas hay por cuadro en cada colmena y dime cuál está más poblada",
     "no hay ningún dato de número de abejas")

# ---------------------------------------------------------------- observatorio_sesiones.csv
F = "observatorio_sesiones.csv"
caso("c06", F, "directa",
     "Necesito una columna con lo que duró cada sesión, en minutos",
     "minutos entre hora_inicio y hora_fin (ninguna cruza medianoche)",
     lambda R: [hhmm(r["hora_fin"]) - hhmm(r["hora_inicio"]) for r in R])
caso("c07", F, "indirecta",
     "q dia de la semana viene mas gente a las observaciones? sácame un gráfico de asistentes por día de la semana (los días en español y en minúsculas)",
     "nombre del día de la semana de fecha, en español y minúsculas",
     lambda R: [DIAS[fecha(r["fecha"]).weekday()] for r in R])
caso("c08", F, "directa",
     "clasifica el cielo de cada noche en una columna nueva: 'despejado' si la nubosidad es menor de 25, 'parcial' si está entre 25 y 50 (ambos incluidos) y 'cubierto' si pasa de 50",
     "tramos de nubosidad_pct: <25 despejado, 25-50 parcial, >50 cubierto",
     lambda R: [("despejado" if n < 25 else "parcial" if n <= 50 else "cubierto") for n in (num(r["nubosidad_pct"]) for r in R)])
caso("c09", F, "innecesaria",
     "cuántos asistentes tuvimos en total en las sesiones con el Dobson?",
     "suma de asistentes filtrando telescopio = Dobson")
caso("c10", F, "indirecta",
     "ordena las sesiones de la que más dinero recaudó en entradas a la que menos",
     "recaudación = asistentes * precio_entrada",
     lambda R: [num(r["asistentes"]) * num(r["precio_entrada"]) for r in R])

# ---------------------------------------------------------------- taller_bicis.csv
F = "taller_bicis.csv"


def _importe_base(r):
    return num(r["horas_mano_obra"]) * num(r["tarifa_hora"]) + num(r["coste_piezas"])


caso("c11", F, "directa",
     "Mete una columna con el importe final a cobrar: mano de obra (horas x tarifa) más piezas, le aplicas el descuento y después le sumas el 21% de IVA. Redondea a 2 decimales",
     "(horas_mano_obra*tarifa_hora + coste_piezas) * (1 - descuento_pct/100) * 1.21, 2 decimales",
     lambda R: [red(_importe_base(r) * (1 - num(r["descuento_pct"]) / 100) * 1.21, 2) for r in R])
caso("c12", F, "directa",
     "cuantos dias tardamos en devolver cada bici? ponlo en una columna",
     "días entre fecha_entrada y fecha_entrega; OT-103 sin entrega -> null",
     lambda R: [None if fecha(r["fecha_entrega"]) is None else (fecha(r["fecha_entrega"]) - fecha(r["fecha_entrada"])).days for r in R])
caso("c13", F, "innecesaria",
     "¿Cuántas órdenes llevan algún descuento?",
     "contar filas con descuento_pct > 0")
caso("c14", F, "indirecta",
     "Quiero ver en qué reparaciones se nos fue más dinero en piezas que en mano de obra (horas por tarifa). Márcalas con sí/no",
     "coste_piezas > horas_mano_obra*tarifa_hora",
     lambda R: [num(r["coste_piezas"]) > num(r["horas_mano_obra"]) * num(r["tarifa_hora"]) for r in R])
caso("c15", F, "imposible",
     "qué mecánico del taller es el más rápido arreglando?",
     "no hay columna de mecánico")

# ---------------------------------------------------------------- ajedrez_torneo.csv
F = "ajedrez_torneo.csv"
caso("c16", F, "indirecta",
     "Saca la clasificación del torneo de mayor a menor puntuación, contando 1 punto por victoria y medio por tablas",
     "puntos = Victorias + 0.5*Tablas",
     lambda R: [num(r["Victorias"]) + 0.5 * num(r["Tablas"]) for r in R])
caso("c17", F, "indirecta",
     "haz un grafico con el porcentaje de partidas ganadas de cada jugador (0-100, un decimal)",
     "Victorias / Partidas * 100, 1 decimal; Hugo con 0 partidas -> null",
     lambda R: [red(div(num(r["Victorias"]), num(r["Partidas"])) * 100 if num(r["Partidas"]) else None, 1) for r in R])
caso("c18", F, "directa",
     "añade la edad de cada jugador en años cumplidos a fecha 2026-12-01",
     "años cumplidos entre Fecha nacimiento y 2026-12-01",
     lambda R: [edad(fecha(r["Fecha nacimiento"]), date(2026, 12, 1)) for r in R])
caso("c19", F, "directa",
     "Ponme una columna categoría según el ELO final: 'Aficionado' por debajo de 1600, 'Club' de 1600 a 1999 y 'Experto' de 2000 para arriba",
     "tramos de ELO final: <1600 Aficionado, 1600-1999 Club, >=2000 Experto",
     lambda R: [("Aficionado" if e < 1600 else "Club" if e < 2000 else "Experto") for e in (num(r["ELO final"]) for r in R)])
caso("c20", F, "indirecta",
     "quién ha tocado el elo más alto? hazme un ranking con el máximo que tuvo cada uno, sea el de antes o el de después del torneo",
     "max(ELO inicial, ELO final)",
     lambda R: [max(num(r["ELO inicial"]), num(r["ELO final"])) for r in R])

# ---------------------------------------------------------------- filatelia_subasta.csv
F = "filatelia_subasta.csv"
caso("c21", F, "directa",
     "nueva columna con lo que paga de verdad el comprador: el remate más su comisión (el % de comisión se aplica sobre el remate), con 2 decimales",
     "precio_remate * (1 + comision_comprador_pct/100), 2 decimales; L02 sin remate -> null",
     lambda R: [red(None if num(r["precio_remate"]) is None else num(r["precio_remate"]) * (1 + num(r["comision_comprador_pct"]) / 100), 2) for r in R])
caso("c22", F, "indirecta",
     "Cuáles se revalorizaron más? Ordena los lotes por cuánto subió el remate respecto al precio de salida, en % (0-100) con un decimal",
     "(precio_remate - precio_salida) / precio_salida * 100, 1 decimal; L02 sin remate -> null",
     lambda R: [red(None if num(r["precio_remate"]) is None else (num(r["precio_remate"]) - num(r["precio_salida"])) / num(r["precio_salida"]) * 100, 1) for r in R])
caso("c23", F, "innecesaria",
     "cuál es el sello más antiguo de la subasta?",
     "mínimo de año_emisión (L03, 1840)")
caso("c24", F, "innecesaria",
     "cuantos lotes de España hay y cuantas pujas recibieron entre todos?",
     "filtrar país = España: contar filas y sumar pujas")
caso("c25", F, "imposible",
     "Compara el precio medio de remate según el estado de conservación del sello",
     "no hay columna de estado de conservación")

# ---------------------------------------------------------------- buceo_inmersiones.csv
F = "buceo_inmersiones.csv"
caso("c26", F, "directa",
     "calcula los litros de aire que gasté en cada inmersión: (presión inicial - presión final) por el volumen de la botella",
     "(Presión inicial - Presión final) * Volumen botella",
     lambda R: [(num(r["Presión inicial (bar)"]) - num(r["Presión final (bar)"])) * num(r["Volumen botella (L)"]) for r in R])
caso("c27", F, "imposible",
     "cuánto me ha costado cada inmersión? quiero el coste por minuto bajo el agua",
     "no hay ninguna columna de precio o coste")
caso("c28", F, "directa",
     "Pásame la profundidad máxima a pies (1 m = 3,28084 ft), sin decimales",
     "Profundidad máx (m) * 3.28084, 0 decimales",
     lambda R: [red(num(r["Profundidad máx (m)"]) * 3.28084, 0) for r in R])
caso("c29", F, "indirecta",
     "en qué inmersiones tragué más aire por minuto? quiero un gráfico de barras con los litros por minuto (1 decimal)",
     "(Presión inicial - Presión final) * Volumen botella / Duración, 1 decimal",
     lambda R: [red((num(r["Presión inicial (bar)"]) - num(r["Presión final (bar)"])) * num(r["Volumen botella (L)"]) / num(r["Duración (min)"]), 1) for r in R])
caso("c30", F, "imposible",
     "cuantos peces distintos vimos de media en cada inmersion?",
     "no hay datos de avistamientos")

# ---------------------------------------------------------------- compostaje_mensual.csv
F = "compostaje_mensual.csv"
caso("c31", F, "directa",
     "Añade el rendimiento de cada mes: kilos de compost que salen por cada kilo que entra, expresado en % (0-100) y redondeado a 1 decimal",
     "kg_compost / kg_entrada * 100, 1 decimal",
     lambda R: [red(num(r["kg_compost"]) / num(r["kg_entrada"]) * 100, 1) for r in R])


def _dif_anterior(R, col):
    out = [None]
    for a, b in zip(R, R[1:]):
        out.append(limpio(num(b[col]) - num(a[col])))
    return out


caso("c32", F, "indirecta",
     "quiero ver en un gráfico cuánto sube o baja la entrada de residuos de un mes a otro (en kg, respecto al mes anterior)",
     "kg_entrada - kg_entrada del mes anterior; primer mes -> null",
     lambda R: _dif_anterior(R, "kg_entrada"))


def _acum(vals):
    out, s = [], 0.0
    for v in vals:
        s += v
        out.append(limpio(s))
    return out


caso("c33", F, "directa",
     "ponme una columna con el compost acumulado desde enero",
     "suma acumulada de kg_compost en orden de mes",
     lambda R: _acum(num(r["kg_compost"]) for r in R))
caso("c34", F, "innecesaria",
     "cuantas horas de volteo hicimos en el primer trimestre?",
     "suma de horas_volteo de enero a marzo de 2026")
caso("c35", F, "innecesaria",
     "¿Qué mes entró más residuo?",
     "máximo de kg_entrada (mayo)")

# ---------------------------------------------------------------- refugio_montana.csv
F = "refugio_montana.csv"
caso("c36", F, "innecesaria",
     "dime qué porcentaje de ocupación tuvimos cada mes",
     "ya existe la columna Ocupación (%)")
caso("c37", F, "directa",
     "crea la columna resultado = ingresos menos gastos",
     "Ingresos (€) - Gastos (€)",
     lambda R: [limpio(num(r["Ingresos (€)"]) - num(r["Gastos (€)"])) for r in R])
caso("c38", F, "indirecta",
     "en qué mes sacamos más por cada pernoctación? hazme un ranking con los euros por pernoctación (2 decimales)",
     "Ingresos (€) / Pernoctaciones, 2 decimales; noviembre con 0 pernoctaciones -> null",
     lambda R: [red(div(num(r["Ingresos (€)"]), num(r["Pernoctaciones"])), 2) for r in R])


def _var_pct(R, col, d):
    out = [None]
    for a, b in zip(R, R[1:]):
        v = div(num(b[col]) - num(a[col]), num(a[col]))
        out.append(red(None if v is None else v * 100, d))
    return out


caso("c39", F, "directa",
     "Añade la variación de ingresos en % respecto al mes anterior (escala 0-100, puede salir negativa), con un decimal",
     "(Ingresos - Ingresos mes anterior) / Ingresos mes anterior * 100, 1 decimal; primer mes -> null",
     lambda R: _var_pct(R, "Ingresos (€)", 1))
caso("c40", F, "imposible",
     "de qué país vienen la mayoría de montañeros que se alojan?",
     "no hay datos de procedencia de los huéspedes")

# ---------------------------------------------------------------- luthier_encargos.csv
F = "luthier_encargos.csv"
caso("c41", F, "directa",
     "junta el apellido y el nombre del cliente en una sola columna con el formato 'Apellido, Nombre' (ej. 'Soto, Elena')",
     "apellido_cliente + ', ' + nombre_cliente",
     lambda R: [f"{r['apellido_cliente']}, {r['nombre_cliente']}" for r in R])
caso("c42", F, "indirecta",
     "a qué clientes les queda más por pagarme? ordénamelos de más a menos",
     "pendiente = precio_acordado_eur - anticipo_eur",
     lambda R: [num(r["precio_acordado_eur"]) - num(r["anticipo_eur"]) for r in R])
caso("c43", F, "imposible",
     "cuántos días de retraso llevo en cada encargo respecto a la fecha real en que lo entregué?",
     "solo hay fecha de entrega prevista, no la real")
caso("c44", F, "indirecta",
     "Qué encargo me sale más rentable por hora? (precio acordado menos materiales, dividido entre las horas). Muéstralo ordenado, 2 decimales",
     "(precio_acordado_eur - coste_materiales_eur) / horas_trabajo, 2 decimales",
     lambda R: [red((num(r["precio_acordado_eur"]) - num(r["coste_materiales_eur"])) / num(r["horas_trabajo"]), 2) for r in R])
caso("c45", F, "imposible",
     "qué madera me sale más cara por kilo?",
     "no hay ni peso ni precio por madera")

# ---------------------------------------------------------------- piscifactoria.csv
F = "piscifactoria.csv"
caso("c46", F, "innecesaria",
     "cuantos kilos de pescado tenemos en total entre todos los tanques?",
     "suma de biomasa_kg (ya existe)")
caso("c47", F, "directa",
     "añade la densidad de cultivo de cada tanque en kg por m3, con 2 decimales",
     "biomasa_kg / volumen_m3, 2 decimales",
     lambda R: [red(num(r["biomasa_kg"]) / num(r["volumen_m3"]), 2) for r in R])
caso("c48", F, "directa",
     "Columna nueva con la mortalidad del mes en %: bajas entre número de peces actuales, escala 0-100, 2 decimales",
     "bajas_mes / n_peces * 100, 2 decimales; T3 con 0 peces -> null",
     lambda R: [red(None if not num(r["n_peces"]) else num(r["bajas_mes"]) / num(r["n_peces"]) * 100, 2) for r in R])
caso("c49", F, "imposible",
     "calcula cuánto vale el pescado de cada tanque al precio de venta actual",
     "no hay precio de venta")
caso("c50", F, "indirecta",
     "qué tanques se alejan más de la temperatura media? ordénalos por cuánto se separan de la media, en valor absoluto y con 2 decimales",
     "|temp_C - media(temp_C)|, 2 decimales",
     lambda R: [red(abs(num(r["temp_C"]) - sum(num(x["temp_C"]) for x in R) / len(R)), 2) for r in R])

# ---------------------------------------------------------------- traducciones.csv
F = "traducciones.csv"
caso("c51", F, "directa",
     "ponme la fecha limite de cada proyecto: fecha de recepción más los días de plazo",
     "fecha_recepcion + plazo_dias días",
     lambda R: [(fecha(r["fecha_recepcion"]) + timedelta(days=int(num(r["plazo_dias"])))).isoformat() for r in R])
caso("c52", F, "directa",
     "Añade una columna sí/no que diga si entregué a tiempo (entrega en la fecha límite o antes; la fecha límite es recepción + plazo)",
     "fecha_entrega <= fecha_recepcion + plazo_dias; sin entrega -> null",
     lambda R: [None if fecha(r["fecha_entrega"]) is None else fecha(r["fecha_entrega"]) <= fecha(r["fecha_recepcion"]) + timedelta(days=int(num(r["plazo_dias"]))) for r in R])
caso("c53", F, "directa",
     "necesito el total de cada factura: base = palabras x tarifa, le sumo 21% de IVA y le resto la retención del 15% de IRPF, las dos sobre la base. 2 decimales",
     "palabras*tarifa_palabra_eur * (1 + 0.21 - 0.15), 2 decimales",
     lambda R: [red(num(r["palabras"]) * num(r["tarifa_palabra_eur"]) * 1.06, 2) for r in R])
caso("c54", F, "indirecta",
     "Haz un ranking de mis proyectos por velocidad: palabras traducidas por día (días entre recepción y entrega), con 1 decimal",
     "palabras / (fecha_entrega - fecha_recepcion en días), 1 decimal; sin entrega o 0 días -> null",
     lambda R: [red(None if fecha(r["fecha_entrega"]) is None else div(num(r["palabras"]), (fecha(r["fecha_entrega"]) - fecha(r["fecha_recepcion"])).days), 1) for r in R])
caso("c55", F, "innecesaria",
     "cuantas palabras he traducido de inglés a español en total?",
     "suma de palabras con par_idiomas = EN>ES")

# ---------------------------------------------------------------- regatas_remo.csv
F = "regatas_remo.csv"
caso("c56", F, "directa",
     "calcula la velocidad media de cada barco en km/h, redondeada a 2 decimales",
     "Distancia (m) / Tiempo (s) * 3.6, 2 decimales",
     lambda R: [red(num(r["Distancia (m)"]) / num(r["Tiempo (s)"]) * 3.6, 2) for r in R])
caso("c57", F, "directa",
     "Pon el tiempo en formato mm:ss (minutos y segundos con dos cifras cada uno, ej. 06:12)",
     "Tiempo (s) -> minutos:segundos con 2 dígitos",
     lambda R: [f"{int(num(r['Tiempo (s)'])) // 60:02d}:{int(num(r['Tiempo (s)'])) % 60:02d}" for r in R])
caso("c58", F, "indirecta",
     "ordena las tripulaciones por su ritmo por cada 500 m (segundos por 500 m, 1 decimal), que las distancias no son iguales",
     "Tiempo (s) / Distancia (m) * 500, 1 decimal",
     lambda R: [red(num(r["Tiempo (s)"]) / num(r["Distancia (m)"]) * 500, 1) for r in R])
caso("c59", F, "indirecta",
     "hazme un gráfico que compare cuánto pesan de media los remeros de cada tripulación (kg, 1 decimal)",
     "Peso total (kg) / Remeros, 1 decimal",
     lambda R: [red(num(r["Peso total (kg)"]) / num(r["Remeros"]), 1) for r in R])
caso("c60", F, "imposible",
     "qué remero genera más vatios de potencia en cada barco?",
     "no hay datos individuales de remeros ni de potencia")

# ---------------------------------------------------------------- meteo_diaria.csv
F = "meteo_diaria.csv"
caso("c61", F, "directa",
     "añade la amplitud térmica de cada día (máxima menos mínima)",
     "T_max - T_min",
     lambda R: [limpio(num(r["T_max (°C)"]) - num(r["T_min (°C)"])) for r in R])
caso("c62", F, "indirecta",
     "Quiero una gráfica de la lluvia acumulada día a día. Los días sin dato cuéntalos como 0",
     "suma acumulada de Precip (mm), vacío = 0",
     lambda R: _acum((num(r["Precip (mm)"]) or 0.0) for r in R))
caso("c63", F, "indirecta",
     "como evoluciona la maxima de un dia para otro? quiero ver cuanto sube o baja respecto al dia anterior",
     "T_max - T_max del día anterior; primer día -> null",
     lambda R: _dif_anterior(R, "T_max (°C)"))
caso("c64", F, "directa",
     "Marca con sí/no los días de riesgo de incendio: máxima por encima de 32 °C y además humedad por debajo del 30%",
     "T_max > 32 y Humedad < 30",
     lambda R: [num(r["T_max (°C)"]) > 32 and num(r["Humedad (%)"]) < 30 for r in R])
caso("c65", F, "innecesaria",
     "cuantos dias llovio mas de 5 mm?",
     "contar filas con Precip (mm) > 5")

# ---------------------------------------------------------------- protectora_adopciones.csv
F = "protectora_adopciones.csv"
caso("c66", F, "directa",
     "Quiero saber qué edad tenía cada animal cuando entró en la protectora, en años cumplidos",
     "años cumplidos entre fecha_nacimiento y fecha_ingreso",
     lambda R: [edad(fecha(r["fecha_nacimiento"]), fecha(r["fecha_ingreso"])) for r in R])
caso("c67", F, "directa",
     "columna con los días que pasó cada animal en el refugio hasta que lo adoptaron; los que aún no tienen adopción, cuéntalos hasta el 2026-12-01",
     "fecha_adopcion (o 2026-12-01 si vacía) - fecha_ingreso, en días",
     lambda R: [((fecha(r["fecha_adopcion"]) or date(2026, 12, 1)) - fecha(r["fecha_ingreso"])).days for r in R])
caso("c68", F, "indirecta",
     "qué animales nos han costado más en el veterinario de lo que pagaron por adoptarlos? sácame una lista ordenada por el saldo (cuota menos gastos)",
     "cuota_adopcion_eur - gastos_vet_eur",
     lambda R: [limpio(num(r["cuota_adopcion_eur"]) - num(r["gastos_vet_eur"])) for r in R])
caso("c69", F, "innecesaria",
     "cuántos perros y cuántos gatos tenemos registrados?",
     "contar filas por especie")
caso("c70", F, "directa",
     "añade el trimestre en que ingresó cada animal, escrito como T1, T2, T3 o T4",
     "'T' + trimestre del mes de fecha_ingreso",
     lambda R: [f"T{(fecha(r['fecha_ingreso']).month - 1) // 3 + 1}" for r in R])


# ---------------------------------------------------------------- ejecución
def main():
    cache = {}
    salida = []
    errores = []
    for c in CASOS:
        _CTX["id"] = c["id"]
        R = cache.setdefault(c["csv"], leer(c["csv"]))
        if c["tipo"] in ("innecesaria", "imposible"):
            esperado = None
        else:
            vals = [limpio(v) for v in c["fn"](R)]
            if len(vals) != len(R):
                errores.append(f"{c['id']}: {len(vals)} valores para {len(R)} filas")
            esperado = {"valores": vals, "tolerancia_relativa": 0.001}
        salida.append({"id": c["id"], "csv": c["csv"], "peticion": c["peticion"], "tipo": c["tipo"],
                       "esperado": esperado, "nota": c["nota"]})

    ids = [c["id"] for c in salida]
    if len(set(ids)) != len(ids):
        errores.append("ids duplicados")
    for c in salida:
        if not os.path.exists(os.path.join(DIR, c["csv"])):
            errores.append(f"{c['id']}: no existe {c['csv']}")

    with open(os.path.join(DIR, "casos.json"), "w", encoding="utf-8") as f:
        json.dump(salida, f, ensure_ascii=False, indent=1)
        f.write("\n")

    from collections import Counter
    print("casos:", len(salida), dict(Counter(c["tipo"] for c in salida)))
    for a in AVISOS:
        print("AVISO", a)
    for e in errores:
        print("ERROR", e)
    if errores:
        sys.exit(1)


if __name__ == "__main__":
    main()
