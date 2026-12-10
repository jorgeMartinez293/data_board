# Calcula los valores esperados de cada caso a partir de los CSV y escribe casos.json.
import csv
import json
import math
from datetime import date, datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP

D = "/mnt/project-files/formulas/bancos/lote3/"
TOL = 0.001
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
         "septiembre", "octubre", "noviembre", "diciembre"]
DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]


def leer(nombre):
    with open(D + nombre, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def n(v):
    return None if v is None or v == "" else float(v)


def n0(v):
    x = n(v)
    return 0.0 if x is None else x


def f(v):
    return None if v == "" else date.fromisoformat(v)


def r(x, d):
    """Redondeo mitad hacia arriba; falla si el valor está justo en la mitad."""
    if x is None:
        return None
    s = abs(x) * 10 ** d
    frac = s - math.floor(s)
    assert abs(frac - 0.5) > 1e-6, f"valor en la mitad: {x} a {d} decimales"
    q = Decimal(repr(x)).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)
    return int(q) if d == 0 else float(q)


def edad(nac, ref):
    return ref.year - nac.year - ((ref.month, ref.day) < (nac.month, nac.day))


def div(a, b):
    if a is None or b is None or b == 0:
        return None
    return a / b


REF = date(2026, 12, 1)

# ---------- funciones por caso: reciben (fila, todas_las_filas) ----------

def coste_real_evento(x):
    return n(x["asistentes"]) * n(x["catering_pp"]) + n(x["alquiler_sala"]) + n(x["decoración"])


def coste_mudanza(x):
    return (n(x["Operarios"]) * n(x["Horas"]) * n(x["Tarifa €/h operario"])
            + n(x["Combustible €"]) + n(x["Peajes €"]))


def media(rows, col):
    vals = [n(x[col]) for x in rows if n(x[col]) is not None]
    return sum(vals) / len(vals)


def total(rows, col):
    return sum(n0(x[col]) for x in rows)


def etiqueta_barrica(m):
    if m == 0:
        return "Joven"
    if m <= 12:
        return "Crianza"
    return "Larga crianza"


def tramo_volumen(v):
    if v < 10:
        return "pequeña"
    if v <= 25:
        return "mediana"
    return "grande"


def hora_fin(x):
    t = datetime.strptime(x["hora_inicio"], "%H:%M") + timedelta(minutes=int(x["dur_min"]))
    return t.strftime("%H:%M")


def importe_lav(x):
    base = n(x["kg ropa"]) * n(x["tarifa €/kg"]) + n(x["planchado (uds)"]) * n(x["precio planchado/ud"])
    if x["express"] == "sí":
        base *= 1.2
    return r(base, 2)


def dias_recogida(x):
    if x["fecha recogida"] == "":
        return None
    return (f(x["fecha recogida"]) - f(x["fecha entrega"])).days


def retraso_lav(x):
    d = dias_recogida(x)
    return d is None or d > 3


def amortizacion(x):
    coste = n(x["coste instalación (€)"]) - n0(x["subvención (€)"])
    ahorro = min(n(x["producción anual (kWh)"]), n(x["consumo anual (kWh)"])) * 0.18
    return r(div(coste, ahorro), 1)


def comision_evento(x):
    c = coste_real_evento(x)
    p = 0.08 if n(x["asistentes"]) > 100 else 0.05
    return r(c * p, 2)


CASOS = [
    # ---------------- vivero.csv ----------------
    ("vivero.csv", "directa",
     "Oye, añádeme una columna con lo que gano en cada planta, o sea el precio de venta menos lo que me costó comprarla.",
     lambda x, R: n(x["precio_venta"]) - n(x["precio_compra"]),
     "precio_venta − precio_compra"),
    ("vivero.csv", "directa",
     "necesito una col nueva con los dias q pasan entre la siembra y la venta de cada planta. las q no se han vendido dejalas en blanco",
     lambda x, R: None if x["fecha_venta"] == "" else (f(x["fecha_venta"]) - f(x["fecha_siembra"])).days,
     "días entre fecha_siembra y fecha_venta; vacío si no hay fecha_venta"),
    ("vivero.csv", "indirecta",
     "¿Qué plantas me han dejado más pasta en total? Hazme un ranking por beneficio total (lo que gano por unidad multiplicado por las unidades vendidas).",
     lambda x, R: (n(x["precio_venta"]) - n(x["precio_compra"])) * n(x["uds_vendidas"]),
     "(precio_venta − precio_compra) × uds_vendidas; se ordena de mayor a menor"),
    ("vivero.csv", "innecesaria",
     "cuántas plantas hemos vendido en total sumando todas las variedades?",
     None, "suma de uds_vendidas (columna existente)"),
    ("vivero.csv", "imposible",
     "Quiero saber qué especie me da más beneficio por metro cuadrado de invernadero que ocupa.",
     None, "no hay columna de superficie ocupada"),

    # ---------------- bodega.csv ----------------
    ("bodega.csv", "directa",
     "Calcula qué porcentaje de lo embotellado se ha vendido de cada vino (de 0 a 100, con un decimal). Si no hay dato de ventas, déjalo vacío.",
     lambda x, R: r(div(n(x["Botellas vendidas"]), n(x["Botellas producidas"])) * 100, 1) if n(x["Botellas vendidas"]) is not None else None,
     "Botellas vendidas / Botellas producidas × 100, 1 decimal; vacío si no hay vendidas"),
    ("bodega.csv", "directa",
     "Los PVP llevan el 21% de IVA incluido. Ponme en una columna nueva el precio sin IVA, redondeado a 2 decimales.",
     lambda x, R: r(n(x["PVP (€)"]) / 1.21, 2),
     "PVP (€) / 1.21, 2 decimales"),
    ("bodega.csv", "indirecta",
     "Quiero un gráfico de barras con el beneficio bruto de cada vino: lo ingresado por las botellas vendidas a PVP menos el coste de TODAS las botellas producidas. Si falta el dato de vendidas, ese vino sin valor.",
     lambda x, R: None if n(x["Botellas vendidas"]) is None else
     n(x["Botellas vendidas"]) * n(x["PVP (€)"]) - n(x["Botellas producidas"]) * n(x["Coste por botella (€)"]),
     "Botellas vendidas × PVP − Botellas producidas × Coste por botella; vacío si falta vendidas"),
    ("bodega.csv", "indirecta",
     "¿Cuántos vinos tengo de cada tipo de crianza? Clasifícalos como 'Joven' (0 meses en barrica), 'Crianza' (de 1 a 12 meses) y 'Larga crianza' (más de 12 meses) y cuéntalos.",
     lambda x, R: etiqueta_barrica(n(x["Barrica (meses)"])),
     "etiqueta por Barrica (meses): 0 → Joven, 1-12 → Crianza, >12 → Larga crianza"),
    ("bodega.csv", "innecesaria",
     "¿cuál es la graduación media de mis vinos?",
     None, "media de Grado (% vol)"),
    ("bodega.csv", "imposible",
     "Ordena los vinos por la nota que les han puesto los críticos, de mejor a peor.",
     None, "no hay columna de puntuación de críticos"),

    # ---------------- autoescuela.csv ----------------
    ("autoescuela.csv", "innecesaria",
     "Pásame una tabla con cuánto ha pagado cada alumno en total, porfa.",
     None, "imp_total ya existe"),
    ("autoescuela.csv", "directa",
     "Crea una columna con los días que han pasado desde que cada alumno se matriculó hasta el examen práctico. Si aún no se ha examinado, la dejas vacía.",
     lambda x, R: None if x["fecha_examen"] == "" else (f(x["fecha_examen"]) - f(x["fecha_alta"])).days,
     "fecha_examen − fecha_alta en días; vacío si no hay fecha_examen"),
    ("autoescuela.csv", "directa",
     "añade el mes en que se dio de alta cada alumno, escrito con letras y en minúsculas (enero, febrero...)",
     lambda x, R: MESES[f(x["fecha_alta"]).month - 1],
     "nombre del mes de fecha_alta en español, minúsculas"),
    ("autoescuela.csv", "indirecta",
     "Quiero comparar alumnos: ¿a quién le ha salido más cara cada clase práctica contando todo lo pagado (matrícula y tasas incluidas)? Gráfico con el total pagado entre el número de clases, a 2 decimales.",
     lambda x, R: r(n(x["imp_total"]) / n(x["clases_pract"]), 2),
     "imp_total / clases_pract, 2 decimales"),
    ("autoescuela.csv", "indirecta",
     "¿Qué % de alumnos aprueba a la primera? Cuenta como 'a la primera' a quien tiene exactamente 1 intento.",
     lambda x, R: n(x["intentos"]) == 1,
     "true si intentos == 1 (luego se calcula el % de true)"),
    ("autoescuela.csv", "imposible",
     "qué profesor tiene mejor tasa de aprobados??",
     None, "no hay columna de profesor"),

    # ---------------- veterinaria.csv ----------------
    ("veterinaria.csv", "directa",
     "Necesito el importe final de cada visita: consulta más medicación, aplicándole el descuento (dto_% es un porcentaje, 10 = 10%). Si el descuento está en blanco, sin descuento. Redondea a 2 decimales.",
     lambda x, R: r((n(x["imp_consulta"]) + n(x["imp_medicacion"])) * (1 - n0(x["dto_%"]) / 100), 2),
     "(imp_consulta + imp_medicacion) × (1 − dto_%/100), dto vacío = 0, 2 decimales"),
    ("veterinaria.csv", "directa",
     "Añade la edad de cada animal en años cumplidos el día de su consulta.",
     lambda x, R: edad(f(x["fecha_nacimiento"]), f(x["fecha_consulta"])),
     "años cumplidos entre fecha_nacimiento y fecha_consulta"),
    ("veterinaria.csv", "indirecta",
     "Hazme un gráfico de tarta con lo que pesa cada paciente en el gasto total de medicación: el porcentaje de su medicación sobre la suma de toda la medicación, de 0 a 100 con 1 decimal.",
     lambda x, R: r(n(x["imp_medicacion"]) / total(R, "imp_medicacion") * 100, 1),
     "imp_medicacion / suma(imp_medicacion) × 100, 1 decimal"),
    ("veterinaria.csv", "innecesaria",
     "¿cuántos perros han pasado por consulta?",
     None, "contar filas con especie = perro"),
    ("veterinaria.csv", "imposible",
     "¿Qué veterinario ha atendido más consultas este mes?",
     None, "no hay columna de veterinario"),

    # ---------------- coworking.csv ----------------
    ("coworking.csv", "directa",
     "Quiero ver cuánto le sale a cada miembro cada día que viene: la cuota mensual entre los días usados, a 2 decimales. Si no ha venido ningún día, vacío.",
     lambda x, R: r(div(n(x["monthly_fee"]), n(x["days_used"])), 2),
     "monthly_fee / days_used, 2 decimales; vacío si days_used = 0"),
    ("coworking.csv", "directa",
     "Añade una columna 'activo' (sí/no): sí si no tiene fecha de baja o si su baja es posterior al 2026-12-01.",
     lambda x, R: x["end_date"] == "" or f(x["end_date"]) > REF,
     "true si end_date vacío o end_date > 2026-12-01"),
    ("coworking.csv", "indirecta",
     "¿Quién exprime más el puesto? Ordena a los socios por horas reservadas por día de uso, con 1 decimal; los que no han venido, sin valor.",
     lambda x, R: r(div(n(x["hours_booked"]), n(x["days_used"])), 1),
     "hours_booked / days_used, 1 decimal; vacío si days_used = 0"),
    ("coworking.csv", "innecesaria",
     "dime la cuota media según el tipo de plan",
     None, "media de monthly_fee agrupando por plan"),

    # ---------------- mudanzas.csv ----------------
    ("mudanzas.csv", "directa",
     "columna nueva: euros facturados por km recorrido, con 2 decimales. Las mudanzas dentro de la misma ciudad (0 km) déjalas vacías.",
     lambda x, R: r(div(n(x["Importe facturado"]), n(x["Distancia (km)"])), 2),
     "Importe facturado / Distancia (km), 2 decimales; vacío si 0 km"),
    ("mudanzas.csv", "directa",
     "Pasa la distancia a millas con 1 decimal (1 milla = 1,609344 km).",
     lambda x, R: r(n(x["Distancia (km)"]) / 1.609344, 1),
     "Distancia (km) / 1.609344, 1 decimal"),
    ("mudanzas.csv", "indirecta",
     "Hazme un ranking de servicios por margen: lo facturado menos el coste (operarios × horas × tarifa por hora, más combustible y peajes).",
     lambda x, R: n(x["Importe facturado"]) - coste_mudanza(x),
     "Importe facturado − (Operarios × Horas × Tarifa + Combustible + Peajes)"),
    ("mudanzas.csv", "indirecta",
     "¿Cuántas mudanzas pequeñas, medianas y grandes hemos hecho? Pequeña: menos de 10 m3; mediana: de 10 a 25 m3 ambos incluidos; grande: más de 25 m3. Usa esas etiquetas tal cual: 'pequeña', 'mediana', 'grande'.",
     lambda x, R: tramo_volumen(n(x["Volumen m3"])),
     "tramo de Volumen m3: <10 pequeña, 10-25 mediana, >25 grande"),
    ("mudanzas.csv", "innecesaria",
     "¿cuál es la distancia media que recorremos por servicio?",
     None, "media de Distancia (km)"),
    ("mudanzas.csv", "imposible",
     "¿Cuántos días pasan de media desde que nos piden presupuesto hasta que hacemos la mudanza?",
     None, "no hay fechas en el CSV"),

    # ---------------- apicultura.csv ----------------
    ("apicultura.csv", "directa",
     "Saca una columna con los kilos de miel por cada kilo de cera de cada colmena, a 2 decimales. Si la cera falta o es 0, déjalo vacío.",
     lambda x, R: r(div(n(x["kg_miel"]), n(x["kg_cera"])), 2),
     "kg_miel / kg_cera, 2 decimales; vacío si kg_cera vacío o 0"),
    ("apicultura.csv", "directa",
     "Necesito una columna 'estado' que ponga 'alerta' si el % de abejas muertas es 8 o más y 'ok' en otro caso. Si no hay dato de mortalidad, cuéntalo como 0.",
     lambda x, R: "alerta" if n0(x["abejas_muertas_pct"]) >= 8 else "ok",
     "'alerta' si abejas_muertas_pct (vacío = 0) >= 8, si no 'ok'"),
    ("apicultura.csv", "indirecta",
     "¿Qué colmenas están por encima o por debajo de la media de producción de miel? Quiero ver para cada una la diferencia en kg entre su miel y la media de todas las colmenas.",
     lambda x, R: n(x["kg_miel"]) - media(R, "kg_miel"),
     "kg_miel − media(kg_miel) de todas las colmenas"),
    ("apicultura.csv", "innecesaria",
     "kilos de miel totales por apiario",
     None, "suma de kg_miel agrupando por apiario"),

    # ---------------- cine.csv ----------------
    ("cine.csv", "directa",
     "¿a qué hora acaba cada sesión? ponlo en una columna en formato HH:MM de 24 h (si pasa de medianoche, la hora del día siguiente)",
     lambda x, R: hora_fin(x),
     "hora_inicio + dur_min, formato HH:MM módulo 24 h"),
    ("cine.csv", "directa",
     "Añade el día de la semana de cada pase, en español y en minúsculas (lunes, martes...).",
     lambda x, R: DIAS[f(x["fecha"]).weekday()],
     "día de la semana de fecha, en español y minúsculas"),
    ("cine.csv", "indirecta",
     "Compara cada sesión con lo normal: las entradas vendidas de la sesión divididas entre la media de entradas vendidas de todas las sesiones, con 2 decimales.",
     lambda x, R: r(n(x["entradas vendidas"]) / media(R, "entradas vendidas"), 2),
     "entradas vendidas / media(entradas vendidas), 2 decimales"),
    ("cine.csv", "innecesaria",
     "Cuánto ha recaudado cada peli en total?",
     None, "suma de recaudación agrupando por película"),
    ("cine.csv", "imposible",
     "¿Qué porcentaje de espectadores compró palomitas en cada sesión?",
     None, "no hay datos de ventas de bar"),

    # ---------------- lavanderia.csv ----------------
    ("lavanderia.csv", "directa",
     "Calcula el importe de cada pedido: kilos por tarifa más prendas planchadas por precio de planchado; si es express súmale un 20% al total. Redondea a 2 decimales.",
     lambda x, R: importe_lav(x),
     "(kg ropa × tarifa €/kg + planchado (uds) × precio planchado/ud) × 1.2 si express = sí; 2 decimales"),
    ("lavanderia.csv", "directa",
     "cuántos días tardó cada cliente en venir a recoger su ropa? columna nueva, y si no ha recogido aún, vacía",
     lambda x, R: dias_recogida(x),
     "fecha recogida − fecha entrega en días; vacío si no hay recogida"),
    ("lavanderia.csv", "indirecta",
     "¿Qué clientes traen la ropa más pesada? Ordénalos por el peso medio por prenda en gramos, sin decimales.",
     lambda x, R: r(n(x["kg ropa"]) / n(x["prendas"]) * 1000, 0),
     "kg ropa / prendas × 1000, 0 decimales"),
    ("lavanderia.csv", "indirecta",
     "¿cuántos pedidos van con retraso? Para mí hay retraso si tardaron más de 3 días en recogerlo o si todavía no lo han recogido.",
     lambda x, R: retraso_lav(x),
     "true si (fecha recogida − fecha entrega) > 3 días o fecha recogida vacía"),
    ("lavanderia.csv", "innecesaria",
     "¿cuántos pedidos express hemos tenido?",
     None, "contar filas con express = sí"),

    # ---------------- eventos.csv ----------------
    ("eventos.csv", "directa",
     "Pon en una columna el trimestre de cada evento como T1, T2, T3 o T4.",
     lambda x, R: f"T{(f(x['fecha']).month - 1) // 3 + 1}",
     "trimestre de fecha con formato 'T1'..'T4'"),
    ("eventos.csv", "directa",
     "Calcula mi comisión por evento: el coste real es asistentes × catering por persona + alquiler de sala + decoración, y me llevo un 8% de ese coste si hubo más de 100 asistentes y un 5% si no. Redondeado a 2 decimales.",
     lambda x, R: comision_evento(x),
     "coste real × 0.08 si asistentes > 100, si no × 0.05; 2 decimales"),
    ("eventos.csv", "indirecta",
     "¿Qué eventos se salieron del presupuesto y por cuánto? Quiero la desviación en %: (coste real − presupuesto) / presupuesto × 100, siendo el coste real asistentes × catering pp + alquiler + decoración. Con 1 decimal.",
     lambda x, R: r((coste_real_evento(x) - n(x["presupuesto"])) / n(x["presupuesto"]) * 100, 1),
     "(coste real − presupuesto) / presupuesto × 100, 1 decimal"),
    ("eventos.csv", "indirecta",
     "Saca un gráfico del coste por asistente de cada evento (coste real, o sea asistentes × catering pp + alquiler + decoración, entre asistentes), 2 decimales; si no fue nadie, sin valor.",
     lambda x, R: r(div(coste_real_evento(x), n(x["asistentes"])), 2),
     "coste real / asistentes, 2 decimales; vacío si asistentes = 0"),
    ("eventos.csv", "innecesaria",
     "Media de satisfacción por tipo de evento",
     None, "media de satisfaccion agrupando por tipo"),
    ("eventos.csv", "imposible",
     "¿cuántas horas duró cada evento?",
     None, "no hay horas de inicio ni de fin"),

    # ---------------- placas_solares.csv ----------------
    ("placas_solares.csv", "directa",
     "Calcula lo que le costó de verdad a cada cliente: coste de instalación menos la subvención. Si la subvención está vacía, cuenta 0.",
     lambda x, R: n(x["coste instalación (€)"]) - n0(x["subvención (€)"]),
     "coste instalación (€) − subvención (€), subvención vacía = 0"),
    ("placas_solares.csv", "directa",
     "Ponme el % de autoabastecimiento: producción anual entre consumo anual × 100, con tope 100 (si produce más de lo que consume, 100). Con 1 decimal.",
     lambda x, R: r(min(n(x["producción anual (kWh)"]) / n(x["consumo anual (kWh)"]) * 100, 100.0), 1),
     "min(producción / consumo × 100, 100), 1 decimal"),
    ("placas_solares.csv", "indirecta",
     "¿Qué instalación se amortiza antes? Calcula los años de amortización = (coste − subvención, vacía = 0) / ahorro anual, con ahorro anual = el menor entre producción y consumo × 0,18 €/kWh. 1 decimal; si el ahorro es 0, vacío.",
     lambda x, R: amortizacion(x),
     "(coste − subvención) / (min(producción, consumo) × 0.18), 1 decimal; vacío si ahorro 0"),

    # ---------------- residencia.csv ----------------
    ("residencia.csv", "directa",
     "añade la edad de cada residente en años cumplidos a fecha 2026-12-01",
     lambda x, R: edad(f(x["Fecha nacimiento"]), REF),
     "años cumplidos entre Fecha nacimiento y 2026-12-01"),
    ("residencia.csv", "directa",
     "Columna con lo que queda pendiente de cubrir de la cuota: cuota mensual menos pensión, menos aportación familiar, menos ayuda a la dependencia. Lo que esté vacío cuéntalo como 0.",
     lambda x, R: n(x["Cuota mensual"]) - n0(x["Pensión"]) - n0(x["Aportación familia"]) - n0(x["Ayuda dependencia"]),
     "Cuota mensual − Pensión − Aportación familia − Ayuda dependencia (vacíos = 0)"),
    ("residencia.csv", "indirecta",
     "¿Quién lleva más tiempo con nosotros? Ranking por años de estancia desde la fecha de ingreso hasta el 2026-12-01, calculados como días / 365.25, con 1 decimal.",
     lambda x, R: r((REF - f(x["Fecha ingreso"])).days / 365.25, 1),
     "(2026-12-01 − Fecha ingreso) en días / 365.25, 1 decimal"),
    ("residencia.csv", "indirecta",
     "Compara qué parte de la cuota pone la familia: aportación familiar / cuota × 100 (escala 0-100), 1 decimal. Si la aportación está vacía, sin valor.",
     lambda x, R: r(div(n(x["Aportación familia"]), n(x["Cuota mensual"])) * 100, 1) if n(x["Aportación familia"]) is not None else None,
     "Aportación familia / Cuota mensual × 100, 1 decimal; vacío si aportación vacía"),
    ("residencia.csv", "imposible",
     "¿qué residente toma más medicamentos al día?",
     None, "no hay datos de medicación"),
]


def main():
    cache = {}
    salida = []
    for i, (csvn, tipo, pet, fn, nota) in enumerate(CASOS, 1):
        rows = cache.setdefault(csvn, leer(csvn))
        if fn is None:
            esperado = None
        else:
            vals = [fn(x, rows) for x in rows]
            vals = [round(v, 10) if isinstance(v, float) else v for v in vals]
            assert len(vals) == len(rows), (i, csvn)
            esperado = {"valores": vals, "tolerancia_relativa": TOL}
        salida.append({"id": f"c{i:02d}", "csv": csvn, "peticion": pet, "tipo": tipo,
                       "esperado": esperado, "nota": nota})

    # comprobaciones
    assert len(salida) == 60
    from collections import Counter
    print(Counter(c["tipo"] for c in salida))
    for c in salida:
        nfil = len(cache[c["csv"]])
        assert 5 <= nfil <= 9
        if c["tipo"] in ("innecesaria", "imposible"):
            assert c["esperado"] is None
        else:
            assert len(c["esperado"]["valores"]) == nfil, c["id"]
    with open(D + "casos.json", "w", encoding="utf-8") as fh:
        json.dump(salida, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print("casos.json escrito:", len(salida), "casos")


if __name__ == "__main__":
    main()
