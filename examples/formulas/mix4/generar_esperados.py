"""Calcula los esperados del banco mix4 a partir de los CSV y escribe casos.json."""
import csv
import json
import os
from datetime import date
from decimal import Decimal, ROUND_HALF_UP

DIR = os.path.dirname(os.path.abspath(__file__))
TOL = 0.001
AVISOS = []


def leer(nombre):
    with open(os.path.join(DIR, nombre), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def num(s):
    return None if s is None or s.strip() == "" else float(s)


def fecha(s):
    return None if not s else date.fromisoformat(s)


def minutos(s):
    if not s:
        return None
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def red(x, nd):
    """Redondeo mitad hacia arriba; avisa si el valor está demasiado cerca de una mitad."""
    if x is None:
        return None
    d = Decimal(repr(x))
    q = Decimal(1).scaleb(-nd)
    escalado = abs(d) * (Decimal(10) ** nd)
    frac = escalado - escalado.to_integral_value(rounding="ROUND_FLOOR")
    if abs(frac - Decimal("0.5")) < Decimal("0.001"):
        AVISOS.append(f"valor {x} cerca de mitad al redondear a {nd}")
    v = float(d.quantize(q, rounding=ROUND_HALF_UP))
    return int(v) if nd == 0 else v


def div(a, b):
    if a is None or b is None or b == 0:
        return None
    return a / b


def media(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs)


DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
         "septiembre", "octubre", "noviembre", "diciembre"]

casos = []


def add(id_, csv_, tipo, peticion, esperado, nota):
    if tipo in ("directa", "indirecta"):
        n = len(leer(csv_))
        assert len(esperado) == n, (id_, len(esperado), n)
        esperado = {"valores": esperado, "tolerancia_relativa": TOL}
    elif tipo == "calculo":
        esperado = {"valor": esperado, "tolerancia_relativa": TOL}
    else:
        assert esperado is None
    casos.append({"id": id_, "csv": csv_, "peticion": peticion, "tipo": tipo,
                  "esperado": esperado, "nota": nota})


# ---------- lavanderia_industrial.csv ----------
C = "lavanderia_industrial.csv"
L = leer(C)
add("m01", C, "directa",
    "Añádeme una columna con el % de prendas que nos han salido dañadas en cada albarán, sobre el total de prendas (de 0 a 100 y con 2 decimales porfa)",
    [red(div(num(f["Prendas dañadas"]), num(f["Prendas"])) * 100, 2)
     if div(num(f["Prendas dañadas"]), num(f["Prendas"])) is not None else None for f in L],
    "Prendas dañadas / Prendas * 100, redondeado a 2; null si dañadas vacío o prendas = 0")
add("m02", C, "calculo",
    "cuanto le hemos facturado en total al Hotel Mirador este mes, ya con el IVA del 21% metido?",
    sum(num(f["Importe (€)"]) for f in L if f["Cliente"] == "Hotel Mirador") * 1.21,
    "suma de Importe (€) de Hotel Mirador * 1.21")
add("m03", C, "indirecta",
    "Quiero un gráfico de barras con lo que nos sale cada prenda en cada albarán, o sea el importe repartido entre las prendas",
    [div(num(f["Importe (€)"]), num(f["Prendas"])) for f in L],
    "por fila Importe (€) / Prendas; null si Prendas = 0")
add("m04", C, "imposible",
    "Qué repartidor ha hecho más entregas en marzo?", None,
    "no hay columna de repartidor")
add("m05", C, "innecesaria",
    "hazme un grafico con los kilos de ropa totales de cada cliente", None,
    "suma de Kg ropa agrupada por Cliente")

# ---------- taller_bicis.csv ----------
C = "taller_bicis.csv"
T = leer(C)


def total_taller(f):
    return (num(f["horas_mano_obra"]) * num(f["tarifa_hora"]) + num(f["coste_piezas"])) * (1 - num(f["descuento_pct"]) / 100)


add("m06", C, "directa",
    "Pon una columna con el total a cobrar de cada reparación: la mano de obra (horas por lo que cobramos la hora) más las piezas, y al total le aplicas el descuento que tenga. Redondea a 2 decimales",
    [red(total_taller(f), 2) for f in T],
    "(horas_mano_obra*tarifa_hora + coste_piezas) * (1 - descuento_pct/100), redondeado a 2")
add("m07", C, "innecesaria",
    "compárame en un gráfico el gasto medio en piezas según el tipo de bici", None,
    "media de coste_piezas agrupada por tipo_bici")
dias_t = [(fecha(f["fecha_salida"]) - fecha(f["fecha_entrada"])).days if f["fecha_salida"] else None for f in T]
add("m08", C, "calculo",
    "De las bicis que no son eléctricas y que ya han salido del taller, cuántos días de media se han tirado aquí?",
    media([d for d, f in zip(dias_t, T) if f["tipo_bici"] != "eléctrica" and d is not None]),
    "media de (fecha_salida - fecha_entrada) en días, tipo_bici != eléctrica y fecha_salida no vacía")
add("m09", C, "imposible",
    "qué mecánico tiene mejores valoraciones de los clientes?", None,
    "no hay mecánico ni valoraciones")
add("m10", C, "indirecta",
    "Ordéname las reparaciones de mayor a menor según lo que pesan las piezas en la factura: piezas entre (piezas + mano de obra), sin contar descuentos, en %",
    [num(f["coste_piezas"]) / (num(f["coste_piezas"]) + num(f["horas_mano_obra"]) * num(f["tarifa_hora"])) * 100 for f in T],
    "por fila coste_piezas / (coste_piezas + horas_mano_obra*tarifa_hora) * 100")

# ---------- registro_civil_citas.csv ----------
C = "registro_civil_citas.csv"
R = leer(C)
retraso = [minutos(f["hora atención"]) - minutos(f["hora citación"]) if f["hora atención"] else None for f in R]
add("m11", C, "directa",
    "añade el retraso en minutos de cada cita, lo que tardamos en atender desde la hora a la que estaba citado. Si se le atendió antes de hora que salga en negativo",
    retraso,
    "minutos(hora atención) - minutos(hora citación); null si no hay hora de atención")
add("m12", C, "calculo",
    "Cuánto dura de media la atención en ventanilla (desde que se le atiende hasta que sale), en minutos? solo las citas atendidas",
    media([minutos(f["hora salida"]) - minutos(f["hora atención"]) for f in R if f["hora atención"]]),
    "media de hora salida - hora atención en minutos, filas con hora atención")
add("m13", C, "directa",
    "Necesito una columna de estado: 'puntual' si se le atendió como mucho 10 min tarde (o antes), 'retraso' si fueron más de 10 min y 'no presentado' si no hay hora de atención",
    ["no presentado" if x is None else ("puntual" if x <= 10 else "retraso") for x in retraso],
    "retraso = atención - citación; <=10 puntual, >10 retraso, vacío no presentado")
add("m14", C, "imposible",
    "cuál es la edad media de la gente que hemos atendido?", None,
    "no hay edad ni fecha de nacimiento de los ciudadanos")
add("m15", C, "innecesaria",
    "Hazme un gráfico con cuántas citas ha tenido cada ventanilla", None,
    "recuento de filas por ventanilla")
add("m16", C, "indirecta",
    "compara cuantas citas tenemos según el día de la semana (lunes, martes...)",
    [DIAS[fecha(f["fecha"]).weekday()] for f in R],
    "por fila nombre del día de la semana de fecha, en minúscula y en español")

# ---------- dog_daycare.csv ----------
C = "dog_daycare.csv"
D = leer(C)
noches = [(fecha(f["check_out"]) - fecha(f["check_in"])).days for f in D]
add("m17", C, "directa",
    "Añade lo que paga cada perro por la estancia: noches por la tarifa diaria más los extras (si extras está vacío cuenta como 0). Ojo que cobramos un mínimo de 50 € por estancia",
    [max(n * num(f["daily_rate"]) + (num(f["extras_eur"]) or 0), 50) for n, f in zip(noches, D)],
    "max((check_out - check_in en días)*daily_rate + extras_eur (vacío=0), 50)")
add("m18", C, "calculo",
    "qué porcentaje de los perros pesa más de 15 kilos?",
    sum(1 for f in D if num(f["weight_kg"]) > 15) / len(D) * 100,
    "filas con weight_kg > 15 / total filas * 100")
add("m19", C, "indirecta",
    "Saca un gráfico de barras con las noches que se ha quedado cada perro",
    noches,
    "por fila check_out - check_in en días")
add("m20", C, "calculo",
    "cuantas noches en total han reservado los perros grandes, o sea los L y los XL?",
    sum(n for n, f in zip(noches, D) if f["size"] in ("L", "XL")),
    "suma de check_out - check_in en días para size L o XL")
add("m21", C, "imposible",
    "Qué perros tienen la vacuna de la rabia al día?", None,
    "no hay datos de vacunación")

# ---------- vivero.csv ----------
C = "vivero.csv"
V = leer(C)
add("m22", C, "directa",
    "Créame una columna 'etiqueta' que junte la referencia y el nombre de la planta así: V01 - Olivo joven",
    [f"{f['Ref']} - {f['Planta']}" for f in V],
    "Ref + ' - ' + Planta")
add("m23", C, "calculo",
    "cuántos productos tenemos ya por debajo del stock mínimo?",
    sum(1 for f in V if num(f["Uds"]) < num(f["Stock mín."])),
    "recuento de filas con Uds < Stock mín.")
add("m24", C, "calculo",
    "Cuánto vale todo lo que tenemos en stock a precio de coste?",
    sum(num(f["Uds"]) * num(f["P. coste"]) for f in V),
    "suma de Uds * P. coste")
add("m25", C, "directa",
    "pon el precio de venta con el IVA incluido de cada producto, redondeado a céntimos",
    [red(num(f["P. venta"]) * (1 + num(f["IVA %"]) / 100), 2) if num(f["P. venta"]) is not None else None for f in V],
    "P. venta * (1 + IVA %/100), redondeado a 2; null si P. venta vacío")
add("m26", C, "innecesaria",
    "Gráfico de las unidades que hay en stock por categoría porfa", None,
    "suma de Uds agrupada por Categ.")

# ---------- recogida_voluminosos.csv ----------
C = "recogida_voluminosos.csv"
RV = leer(C)
media_peso = media([num(f["peso_kg"]) for f in RV])
add("m27", C, "directa",
    "Añade una columna con la diferencia entre el peso de cada recogida y el peso medio de las recogidas (las que tienen peso apuntado). Positivo si está por encima de la media",
    [num(f["peso_kg"]) - media_peso if num(f["peso_kg"]) is not None else None for f in RV],
    "peso_kg - media(peso_kg no vacíos); null si peso vacío")
hechas = [f for f in RV if f["fecha_recogida"]]
add("m28", C, "calculo",
    "En total cuántos kilos recogemos por cada km recorrido? kilos totales entre km totales, solo de las que tienen fecha de recogida",
    sum(num(f["peso_kg"]) for f in hechas) / sum(num(f["distancia_km"]) for f in hechas),
    "suma peso_kg / suma distancia_km, filas con fecha_recogida")
add("m29", C, "indirecta",
    "quiero comparar por barrio cuántos días de media esperan los vecinos desde que piden la recogida hasta que se hace",
    [(fecha(f["fecha_recogida"]) - fecha(f["fecha_solicitud"])).days if f["fecha_recogida"] else None for f in RV],
    "por fila fecha_recogida - fecha_solicitud en días; null si sin recogida")
add("m30", C, "imposible",
    "Qué barrio pide más recogidas por cada mil habitantes?", None,
    "no hay población de los barrios")
add("m31", C, "directa",
    "La ordenanza dice que hay que recoger en 5 días naturales desde la solicitud. Ponme la fecha límite de cada una",
    [(date.fromordinal(fecha(f["fecha_solicitud"]).toordinal() + 5)).isoformat() for f in RV],
    "fecha_solicitud + 5 días")

# ---------- piano_tuning.csv ----------
C = "piano_tuning.csv"
P = leer(C)
add("m32", C, "directa",
    "añade los km de cada desplazamiento, pasando las millas a km (1 milla = 1.609344 km), con 1 decimal",
    [red(num(f["Travel Miles"]) * 1.609344, 1) for f in P],
    "Travel Miles * 1.609344, redondeado a 1")
dur = [minutos(f["End"]) - minutos(f["Start"]) for f in P]
add("m33", C, "indirecta",
    "Hazme un ranking de las visitas de la que más duró a la que menos, en minutos",
    dur,
    "por fila End - Start en minutos")
add("m34", C, "calculo",
    "cuanto cobramos de media por hora de trabajo? Todo lo cobrado entre todas las horas trabajadas",
    sum(num(f["Fee USD"]) for f in P) / (sum(dur) / 60),
    "suma Fee USD / (suma de End - Start en horas)")
tot_millas = sum(num(f["Travel Miles"]) for f in P)
add("m35", C, "indirecta",
    "Quiero un gráfico de tarta con qué parte del total de millas recorridas supone cada visita (en %)",
    [num(f["Travel Miles"]) / tot_millas * 100 for f in P],
    "por fila Travel Miles / suma Travel Miles * 100")
add("m36", C, "imposible",
    "De qué marca son los pianos que más afinamos? Yamaha, Steinway...", None,
    "no hay marca del piano")

# ---------- prestamo_interbibliotecario.csv ----------
C = "prestamo_interbibliotecario.csv"
B = leer(C)
tarda = [(fecha(f["fecha_llegada"]) - fecha(f["fecha_petición"])).days if f["fecha_llegada"] else None for f in B]
add("m37", C, "directa",
    "Añade cuantos días tardó en llegar cada libro desde que lo pedimos",
    tarda,
    "fecha_llegada - fecha_petición en días; null si no ha llegado")
add("m38", C, "calculo",
    "Cuántos días tardan de media en llegar los libros que pedimos a la Bib. Regional Huesca?",
    media([t for t, f in zip(tarda, B) if f["biblioteca_origen"] == "Bib. Regional Huesca"]),
    "media de fecha_llegada - fecha_petición para biblioteca_origen = Bib. Regional Huesca")
add("m39", C, "calculo",
    "cuantos libros nos llegaron en enero?",
    sum(1 for f in B if f["fecha_llegada"] and fecha(f["fecha_llegada"]).month == 1),
    "recuento de fecha_llegada con mes = 1")
add("m40", C, "innecesaria",
    "Gráfico con lo que nos hemos gastado en envíos con cada biblioteca de origen", None,
    "suma de coste_envío agrupada por biblioteca_origen")
add("m41", C, "imposible",
    "cuántas veces se ha prestado cada libro a nuestros socios una vez llegó?", None,
    "no hay préstamos a socios")

# ---------- food_truck.csv ----------
C = "food_truck.csv"
F = leer(C)
add("m42", C, "innecesaria",
    "Compara en un gráfico los comensales totales que hemos tenido en cada sitio", None,
    "suma de covers agrupada por location")
add("m43", C, "calculo",
    "En total, cuánto facturamos por cada hora de personal?",
    sum(num(f["revenue"]) for f in F) / sum(num(f["staff_hours"]) for f in F),
    "suma revenue / suma staff_hours")
acum, s = [], 0.0
for f in F:
    s += num(f["revenue"])
    acum.append(s)
add("m44", C, "indirecta",
    "quiero un gráfico de línea con la facturación acumulada día a día",
    acum,
    "suma acumulada de revenue en el orden del fichero")
add("m45", C, "indirecta",
    "Saca un gráfico de cómo varían los comensales respecto al día anterior (sube/baja cuántos)",
    [None] + [num(F[i]["covers"]) - num(F[i - 1]["covers"]) for i in range(1, len(F))],
    "covers - covers fila anterior; null en la primera")
def media_loc(loc):
    return media([num(f["revenue"]) for f in F if f["location"] == loc])
add("m46", C, "calculo",
    "cuanto más facturamos de media en la Feria Agro que en el Polígono Norte?",
    media_loc("Feria Agro") - media_loc("Polígono Norte"),
    "media revenue Feria Agro - media revenue Polígono Norte")
add("m47", C, "innecesaria",
    "Compárame el margen % medio de cada ubicación en un gráfico", None,
    "media de margin_pct agrupada por location")

# ---------- piscina_cursos.csv ----------
C = "piscina_cursos.csv"
Pi = leer(C)
add("m48", C, "directa",
    "Necesito el % de ocupación de cada curso (inscritos sobre plazas), de 0 a 100 con 1 decimal",
    [red(div(num(f["Inscritos"]), num(f["Plazas"])) * 100, 1) if div(num(f["Inscritos"]), num(f["Plazas"])) is not None else None for f in Pi],
    "Inscritos / Plazas * 100, redondeado a 1; null si Plazas = 0")
add("m49", C, "calculo",
    "Cuánto se ingresa al mes entre todos los cursos? inscritos por la cuota",
    sum(num(f["Inscritos"]) * num(f["Cuota mensual (€)"]) for f in Pi),
    "suma de Inscritos * Cuota mensual (€)")
def tramo(e):
    return "infantil" if e < 13 else ("juvenil" if e <= 17 else "adulto")
add("m50", C, "directa",
    "pon a cada curso su tramo según la edad mínima: 'infantil' si es menos de 13, 'juvenil' de 13 a 17 y 'adulto' de 18 en adelante",
    [tramo(num(f["Edad mín."])) for f in Pi],
    "Edad mín. <13 infantil, 13-17 juvenil, >=18 adulto")
add("m51", C, "imposible",
    "Qué curso tiene más bajas a mitad de trimestre?", None,
    "no hay datos de bajas")
add("m52", C, "innecesaria",
    "grafico de inscritos totales por monitor", None,
    "suma de Inscritos agrupada por Monitor/a")

# ---------- print_shop.csv ----------
C = "print_shop.csv"
PS = leer(C)
add("m53", C, "directa",
    "Calcula el importe de cada trabajo en una columna nueva: copias × páginas × coste por página + los gastos de preparación",
    [num(f["Copies"]) * num(f["Pages/copy"]) * num(f["Cost per page (EUR)"]) + num(f["Setup fee (EUR)"]) for f in PS],
    "Copies * Pages/copy * Cost per page + Setup fee")
add("m54", C, "directa",
    "añade una columna que diga si se entregó tarde (true/false) comparando la entrega con la fecha límite. Si todavía no se ha entregado déjalo vacío",
    [fecha(f["Delivered"]) > fecha(f["Due date"]) if f["Delivered"] else None for f in PS],
    "Delivered > Due date; null si Delivered vacío")
add("m55", C, "calculo",
    "Cuántas hojas imprimimos en total en A4 (da igual el gramaje)? copias por páginas",
    sum(num(f["Copies"]) * num(f["Pages/copy"]) for f in PS if f["Paper"].startswith("A4")),
    "suma Copies * Pages/copy con Paper que empieza por A4")
add("m56", C, "imposible",
    "Qué trabajos se pagaron con tarjeta y cuáles en efectivo?", None,
    "no hay forma de pago")

# ---------- huertos_urbanos.csv ----------
C = "huertos_urbanos.csv"
H = leer(C)
ref = date(2026, 1, 1)
def edad(s):
    if not s:
        return None
    n = fecha(s)
    return ref.year - n.year - ((ref.month, ref.day) < (n.month, n.day))
add("m57", C, "directa",
    "Pon la edad de cada titular a 1 de enero de 2026",
    [edad(f["fecha_nacimiento"]) for f in H],
    "años cumplidos entre fecha_nacimiento y 2026-01-01; null si vacía")
pagan = [f for f in H if num(f["cuota_anual"]) > 0]
add("m58", C, "calculo",
    "a cuánto sale de media el m2 en las parcelas que pagan cuota? (cuota total entre superficie total, sin las que no pagan)",
    sum(num(f["cuota_anual"]) for f in pagan) / sum(num(f["superficie_m2"]) for f in pagan),
    "suma cuota_anual / suma superficie_m2 con cuota_anual > 0")
add("m59", C, "indirecta",
    "Hazme un ranking de las parcelas por agua gastada por metro cuadrado",
    [div(num(f["consumo_agua_m3"]), num(f["superficie_m2"])) for f in H],
    "por fila consumo_agua_m3 / superficie_m2; null si consumo vacío")
add("m60", C, "imposible",
    "qué hortalizas se dan mejor en los huertos de la zona Norte?", None,
    "no hay datos de cultivos ni producción")

# ---------- salida ----------
from collections import Counter
print(Counter(c["tipo"] for c in casos), len(casos))
print("CSV usados:", len({c["csv"] for c in casos}))
for a in AVISOS:
    print("AVISO", a)
with open(os.path.join(DIR, "casos.json"), "w", encoding="utf-8") as f:
    json.dump(casos, f, ensure_ascii=False, indent=1)
print("casos.json escrito")
