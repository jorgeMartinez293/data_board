# Calcula los esperados de los 60 casos del banco mix3 a partir de los CSV y escribe casos.json.
# Solo biblioteca estándar.
import csv
import json
import os
import sys
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP

DIR = os.path.dirname(os.path.abspath(__file__))
AVISOS = []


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
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def red(x, n, cid):
    """Redondeo mitad hacia arriba; avisa si cae en una mitad exacta."""
    if x is None:
        return None
    esc = x * 10 ** n
    if abs(abs(esc - int(esc)) - 0.5) < 1e-9:
        AVISOS.append(f"{cid}: mitad exacta {x}")
    q = Decimal(1).scaleb(-n)
    v = float(Decimal(repr(x)).quantize(q, rounding=ROUND_HALF_UP))
    return v


def media(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs)


def suma(xs):
    return sum(x for x in xs if x is not None)


def edad(nac, ref):
    return ref.year - nac.year - ((ref.month, ref.day) < (nac.month, nac.day))


MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio",
         "agosto", "septiembre", "octubre", "noviembre", "diciembre"]

CASOS = []


def caso(cid, csvn, peticion, tipo, nota, calc=None):
    CASOS.append({"id": cid, "csv": csvn, "peticion": peticion, "tipo": tipo,
                  "nota": nota, "_calc": calc})


# ---------------------------------------------------------------- quesería
Q = "queseria_curacion.csv"
caso("m01", Q, "Añádeme una columna con la merma de cada lote en %, o sea lo que ha perdido de peso respecto al inicial. Con 1 decimal porfa", "directa",
     "(peso_inicial_kg - peso_final_kg) / peso_inicial_kg * 100, redondeado a 1 decimal; null si falta peso final",
     lambda r: [red((num(x["peso_inicial_kg"]) - num(x["peso_final_kg"])) / num(x["peso_inicial_kg"]) * 100, 1, "m01")
                if num(x["peso_final_kg"]) is not None else None for x in r])
caso("m02", Q, "hazme un grafico de barras con lo que se ha sacado por cada lote vendido (kilos que quedaron x precio el kilo)", "indirecta",
     "peso_final_kg * precio_eur_kg por fila; null si faltan datos",
     lambda r: [num(x["peso_final_kg"]) * num(x["precio_eur_kg"]) if num(x["peso_final_kg"]) is not None and num(x["precio_eur_kg"]) is not None else None for x in r])
caso("m03", Q, "De media, cuántos días pasan los quesos curando desde que se hacen hasta que se venden?", "calculo",
     "media de (fecha_venta - fecha_elaboracion) en días, ignorando lotes sin fecha de venta",
     lambda r: media([(fecha(x["fecha_venta"]) - fecha(x["fecha_elaboracion"])).days for x in r if fecha(x["fecha_venta"])]))
caso("m04", Q, "¿Qué lote necesitó más litros de leche para elaborarse?", "imposible",
     "no hay columna de litros de leche")
caso("m05", Q, "Quiero ver en un gráfico el peso inicial medio según el tipo de queso", "innecesaria",
     "agrupar por tipo_queso y promediar peso_inicial_kg")

# ---------------------------------------------------------------- buceo
B = "inmersiones_buceo.csv"
caso("m06", B, "pon una columna nueva con cuánto duró cada inmersión, en minutos", "directa",
     "Hora salida - Hora entrada en minutos",
     lambda r: [minutos(x["Hora salida"]) - minutos(x["Hora entrada"]) for x in r])
caso("m07", B, "Haz un ranking de las inmersiones según el gasto de aire por minuto (bares que bajó la botella entre lo que duró la inmersión)", "indirecta",
     "(Bar inicio - Bar fin) / (Hora salida - Hora entrada en minutos); null si falta Bar fin",
     lambda r: [(num(x["Bar inicio"]) - num(x["Bar fin"])) / (minutos(x["Hora salida"]) - minutos(x["Hora entrada"]))
                if num(x["Bar fin"]) is not None else None for x in r])
caso("m08", B, "Gráfico con la profundidad máxima de cada inmersión pero en pies, que el instructor es americano (1 m = 3.28084 ft)", "indirecta",
     "Prof. máx (m) * 3.28084",
     lambda r: [num(x["Prof. máx (m)"]) * 3.28084 for x in r])
caso("m09", B, "a qué profundidad baja Lucía de media??", "calculo",
     "media de Prof. máx (m) en las filas de Lucía",
     lambda r: media([num(x["Prof. máx (m)"]) for x in r if x["Buceador"] == "Lucía"]))
caso("m10", B, "¿Quién de los buceadores avistó más especies distintas en junio?", "imposible",
     "no hay datos de avistamientos ni especies")

# ---------------------------------------------------------------- lavandería
L = "lavanderia_pedidos.csv"
caso("m11", L, "Necesito una columna con el importe de cada pedido: kilos por precio del kilo, y a los urgentes se les cobra un 15% más. Redondea a 2 decimales", "directa",
     "kg ropa * precio kg * (1.15 si urgente == si), redondeado a 2 decimales",
     lambda r: [red(num(x["kg ropa"]) * num(x["precio kg"]) * (1.15 if x["urgente"] == "si" else 1), 2, "m11") for x in r])
caso("m12", L, "añade cuantos dias tarda la gente en venir a por la ropa desde que se la tenemos lista (entrega -> recogida)", "directa",
     "fecha_recogida - fecha_entrega en días; null si no hay recogida",
     lambda r: [(fecha(x["fecha_recogida"]) - fecha(x["fecha_entrega"])).days if fecha(x["fecha_recogida"]) else None for x in r])
caso("m13", L, "Cuánto se ha facturado en total sin contar el recargo de urgencia?", "calculo",
     "suma de kg ropa * precio kg",
     lambda r: suma([num(x["kg ropa"]) * num(x["precio kg"]) for x in r]))
caso("m14", L, "qué % de los pedidos van con urgencia?", "calculo",
     "filas con urgente == si / total filas * 100",
     lambda r: sum(1 for x in r if x["urgente"] == "si") / len(r) * 100)
caso("m15", L, "sácame un gráfico con los kilos de ropa totales de cada cliente", "innecesaria",
     "agrupar por cliente y sumar kg ropa")

# ---------------------------------------------------------------- perrera
P = "perrera_adopciones.csv"
caso("m16", P, "Añade la edad que tenía cada perro cuando entró en la protectora, en años cumplidos", "directa",
     "años cumplidos entre fecha_nacimiento y fecha_ingreso",
     lambda r: [edad(fecha(x["fecha_nacimiento"]), fecha(x["fecha_ingreso"])) for x in r])
caso("m17", P, "Me pones una columna con el nombre del mes en que ingresó cada uno? en minúsculas, tipo 'enero'", "directa",
     "nombre del mes de fecha_ingreso en español y minúsculas",
     lambda r: [MESES[fecha(x["fecha_ingreso"]).month - 1] for x in r])
caso("m18", P, "Quiero un gráfico de barras de cuántos días estuvo cada perro esperando hasta que lo adoptaron", "indirecta",
     "fecha_adopcion - fecha_ingreso en días; null si no adoptado",
     lambda r: [(fecha(x["fecha_adopcion"]) - fecha(x["fecha_ingreso"])).days if fecha(x["fecha_adopcion"]) else None for x in r])
caso("m19", P, "Del total que suma la columna de cuotas, ¿qué porcentaje corresponde a los galgos?", "calculo",
     "suma cuota_adopcion de raza galgo / suma total cuota_adopcion * 100",
     lambda r: suma([num(x["cuota_adopcion"]) for x in r if x["raza"] == "galgo"]) / suma([num(x["cuota_adopcion"]) for x in r]) * 100)
caso("m20", P, "q familia adoptante se ha llevado más perros?", "imposible",
     "no hay datos de adoptantes")

# ---------------------------------------------------------------- imprenta
I = "imprenta_pedidos.csv"
caso("m21", I, "Añade el total con IVA (21%) al lado del Total", "directa",
     "Total * 1.21",
     lambda r: [num(x["Total"]) * 1.21 for x in r])
caso("m22", I, "¿Cuántas páginas hemos impreso en total entre todos los pedidos? (copias por páginas de cada uno)", "calculo",
     "suma de Copies * Pages",
     lambda r: suma([num(x["Copies"]) * num(x["Pages"]) for x in r]))
caso("m23", I, "cuanto dinero de descuento hacemos de media en cada pedido? en euros, no en %", "calculo",
     "media de Copies * Unit Cost * Discount % / 100",
     lambda r: media([num(x["Copies"]) * num(x["Unit Cost"]) * num(x["Discount %"]) / 100 for x in r]))
caso("m24", I, "Gráfico del importe total facturado a cada cliente", "innecesaria",
     "agrupar por Client y sumar Total")
caso("m25", I, "Qué margen de beneficio le sacamos a cada pedido?", "imposible",
     "no hay coste de producción, solo precio de venta")

# ---------------------------------------------------------------- huerto
H = "huerto_cosechas.csv"
caso("m26", H, "añadir columna rendimiento: kilos recogidos por metro cuadrado de cada parcela", "directa",
     "kg_cosechados / superficie_m2; null si falta kg",
     lambda r: [num(x["kg_cosechados"]) / num(x["superficie_m2"]) if num(x["kg_cosechados"]) is not None else None for x in r])
caso("m27", H, "Mete otra columna con los kilos que salen por cada 100 litros de agua de riego, con 2 decimales", "directa",
     "kg_cosechados / agua_litros * 100, redondeado a 2; null si falta kg o agua es 0",
     lambda r: [red(num(x["kg_cosechados"]) / num(x["agua_litros"]) * 100, 2, "m27")
                if num(x["kg_cosechados"]) is not None and num(x["agua_litros"]) else None for x in r])
caso("m28", H, "Hazme un gráfico de línea de cómo van subiendo los kilos acumulados de cosecha según la fecha (la parcela sin dato cuenta como 0)", "indirecta",
     "suma acumulada de kg_cosechados en orden de fecha, vacío = 0",
     lambda r: (lambda acc: [acc.__setitem__(0, acc[0] + (num(x["kg_cosechados"]) or 0)) or acc[0] for x in r])([0.0]))
caso("m29", H, "¿Cuántas parcelas gastaron más agua que la media de todas?", "calculo",
     "número de filas con agua_litros > media de agua_litros (el 0 cuenta)",
     lambda r: (lambda m: sum(1 for x in r if num(x["agua_litros"]) > m))(media([num(x["agua_litros"]) for x in r])))
caso("m30", H, "Qué parcela ha tenido más problemas de plagas este verano?", "imposible",
     "no hay datos de plagas")

# ---------------------------------------------------------------- coro
C = "coro_ensayos.csv"
caso("m31", C, "Añade el % de asistencia de cada ensayo: los que vinieron (sumando las cuatro cuerdas) entre los convocados. 1 decimal", "directa",
     "(sopranos+altos+tenores+bajos) / convocados * 100, redondeado a 1 decimal",
     lambda r: [red((num(x["sopranos"]) + num(x["altos"]) + num(x["tenores"]) + num(x["bajos"])) / num(x["convocados"]) * 100, 1, "m31") for x in r])
caso("m32", C, "Quiero un gráfico con lo que duró cada ensayo pero expresado en horas:minutos, en formato h:mm (p.ej. 1:05)", "indirecta",
     "duración (min) convertida a texto h:mm",
     lambda r: [f"{int(num(x['duración (min)'])) // 60}:{int(num(x['duración (min)'])) % 60:02d}" for x in r])
caso("m33", C, "cuantos tenores vienen de media a los ensayos", "calculo",
     "media de tenores",
     lambda r: media([num(x["tenores"]) for x in r]))
caso("m34", C, "Ponme en un gráfico cuántas sopranos vinieron en cada fecha", "innecesaria",
     "graficar sopranos frente a fecha")

# ---------------------------------------------------------------- vinoteca
V = "vinoteca_catas.csv"
caso("m35", V, "Agrega una columna con la mejor nota que sacó cada vino, la más alta entre vista, nariz y boca", "directa",
     "máximo de nota_vista, nota_nariz, nota_boca",
     lambda r: [max(num(x["nota_vista"]), num(x["nota_nariz"]), num(x["nota_boca"])) for x in r])
caso("m36", V, "Haz un ranking de los vinos por relación calidad-precio: la nota media de las tres fases dividida entre lo que cuesta la botella", "indirecta",
     "media(nota_vista, nota_nariz, nota_boca) / precio botella",
     lambda r: [(num(x["nota_vista"]) + num(x["nota_nariz"]) + num(x["nota_boca"])) / 3 / num(x["precio botella"]) for x in r])
caso("m37", V, "Precio medio de la botella de los de Ribera?", "calculo",
     "media de precio botella donde región == Ribera",
     lambda r: media([num(x["precio botella"]) for x in r if x["región"] == "Ribera"]))
caso("m38", V, "En qué vino nos hemos gastado más dinero en total este año comprando para la tienda?", "imposible",
     "no hay unidades compradas, solo precio por botella")

# ---------------------------------------------------------------- mudanzas
M = "mudanzas_servicios.csv"


def tramo_km(k):
    return "corta" if k < 50 else ("media" if k <= 150 else "larga")


caso("m39", M, "Clasifica cada mudanza por distancia en una columna nueva: 'corta' si son menos de 50 km, 'media' de 50 a 150 km (incluidos) y 'larga' si pasa de 150", "directa",
     "tramos sobre km: <50 corta, 50-150 media, >150 larga",
     lambda r: [tramo_km(num(x["km"])) for x in r])
caso("m40", M, "añade una columna ruta que junte origen y destino así: Valencia - Castellón", "directa",
     "origen + ' - ' + destino",
     lambda r: [f"{x['origen']} - {x['destino']}" for x in r])
caso("m41", M, "Si cobrásemos 1,10 € por km más la mano de obra (operarios x horas x tarifa), ¿cuánto sumarían todas las mudanzas?", "calculo",
     "suma de km*1.10 + operarios*horas*tarifa",
     lambda r: suma([num(x["km"]) * 1.10 + num(x["operarios"]) * num(x["horas"]) * num(x["tarifa €/h·operario"]) for x in r]))
caso("m42", M, "Si juntamos todo, cuantos km hacemos por cada hora de trabajo? (km totales entre horas totales)", "calculo",
     "suma km / suma horas",
     lambda r: suma([num(x["km"]) for x in r]) / suma([num(x["horas"]) for x in r]))
caso("m43", M, "Un gráfico de barras con los km de cada servicio, porfa", "innecesaria",
     "graficar km por servicio")
caso("m44", M, "En cuál de las mudanzas se rompieron más cajas?", "imposible",
     "no hay datos de incidencias ni cajas")

# ---------------------------------------------------------------- relojería
R = "relojeria_reparaciones.csv"
caso("m45", R, "Pon una columna con la fecha en que se acaba la garantía: 180 días desde que el reloj sale del taller", "directa",
     "fecha_salida + 180 días (AAAA-MM-DD); null si no ha salido",
     lambda r: [(fecha(x["fecha_salida"]) + timedelta(days=180)).isoformat() if fecha(x["fecha_salida"]) else None for x in r])
caso("m46", R, "quiero comparar en un gráfico cuántos días estuvo cada reloj en el taller", "indirecta",
     "fecha_salida - fecha_entrada en días; null si no ha salido",
     lambda r: [(fecha(x["fecha_salida"]) - fecha(x["fecha_entrada"])).days if fecha(x["fecha_salida"]) else None for x in r])
caso("m47", R, "¿Cuánto nos cuestan de media las piezas en las revisiones completas?", "calculo",
     "media de coste_piezas donde tipo_reparación == revisión completa",
     lambda r: media([num(x["coste_piezas"]) for x in r if x["tipo_reparación"] == "revisión completa"]))
caso("m48", R, "Cuánto hemos cobrado en total por mano de obra?", "imposible",
     "hay horas de mano de obra pero no la tarifa por hora")
caso("m49", R, "Saca un gráfico con cuántas reparaciones hay de cada tipo", "innecesaria",
     "contar filas por tipo_reparación")

# ---------------------------------------------------------------- banco de alimentos
BA = "banco_alimentos.csv"
caso("m50", BA, "Añade los kilos que realmente se pueden aprovechar de cada donación (lo donado menos lo que llegó caducado)", "directa",
     "Kg donados - Kg caducados",
     lambda r: [num(x["Kg donados"]) - num(x["Kg caducados"]) for x in r])
caso("m51", BA, "Hazme una gráfica de líneas con cuánto sube o baja lo donado respecto a la donación anterior", "indirecta",
     "Kg donados - Kg donados de la fila anterior; null en la primera",
     lambda r: [None] + [num(r[i]["Kg donados"]) - num(r[i - 1]["Kg donados"]) for i in range(1, len(r))])
caso("m52", BA, "Del total de kilos que nos han donado, qué porcentaje ha llegado caducado?", "calculo",
     "suma Kg caducados / suma Kg donados * 100",
     lambda r: suma([num(x["Kg caducados"]) for x in r]) / suma([num(x["Kg donados"]) for x in r]) * 100)
caso("m53", BA, "cuántos kilos más dona de media Super Norte que los Particulares, por donación?", "calculo",
     "media Kg donados de Super Norte - media Kg donados de Particulares",
     lambda r: media([num(x["Kg donados"]) for x in r if x["Donante"] == "Super Norte"]) - media([num(x["Kg donados"]) for x in r if x["Donante"] == "Particulares"]))
caso("m54", BA, "Gráfico con los kilos donados en total de cada categoría de alimento", "innecesaria",
     "agrupar por Categoría y sumar Kg donados")
caso("m55", BA, "Cuántos voluntarios ayudaron a repartir en noviembre?", "imposible",
     "no hay datos de voluntarios")

# ---------------------------------------------------------------- cetrería
CE = "cetreria_vuelos.csv"
caso("m56", CE, "Calcúlame la velocidad de cada ave en km/h en una columna nueva, redondeada a 1 decimal", "directa",
     "distancia_m / tiempo_s * 3.6, redondeado a 1; null si tiempo_s es 0",
     lambda r: [red(num(x["distancia_m"]) / num(x["tiempo_s"]) * 3.6, 1, "m56") if num(x["tiempo_s"]) else None for x in r])
caso("m57", CE, "Quiero ver en un gráfico cuánto se aleja el peso de cada pájaro del peso medio de todos (en gramos, positivo si pesa más)", "indirecta",
     "peso_g - media(peso_g)",
     lambda r: (lambda m: [num(x["peso_g"]) - m for x in r])(media([num(x["peso_g"]) for x in r])))
caso("m58", CE, "Cuántas aves pesan más de 700 g y además volaron más de 400 metros?", "calculo",
     "contar filas con peso_g > 700 y distancia_m > 400",
     lambda r: sum(1 for x in r if num(x["peso_g"]) > 700 and num(x["distancia_m"]) > 400))
caso("m59", CE, "Cuál es la edad media de las aves?", "imposible",
     "no hay fecha de nacimiento ni edad")
caso("m60", CE, "Ponme el peso medio por especie en un gráfico de barras", "innecesaria",
     "agrupar por especie y promediar peso_g")


def main():
    cache = {}
    salida = []
    for c in CASOS:
        filas = cache.setdefault(c["csv"], leer(c["csv"]))
        calc = c.pop("_calc")
        t = c["tipo"]
        if t in ("directa", "indirecta"):
            vals = calc(filas)
            if len(vals) != len(filas):
                sys.exit(f"{c['id']}: {len(vals)} valores para {len(filas)} filas")
            vals = [int(v) if isinstance(v, float) and v.is_integer() else v for v in vals]
            esperado = {"valores": vals, "tolerancia_relativa": 0.001}
        elif t == "calculo":
            v = calc(filas)
            esperado = {"valor": int(v) if isinstance(v, float) and v.is_integer() else v, "tolerancia_relativa": 0.001}
        else:
            esperado = None
        salida.append({"id": c["id"], "csv": c["csv"], "peticion": c["peticion"], "tipo": t,
                       "esperado": esperado, "nota": c["nota"]})
    with open(os.path.join(DIR, "casos.json"), "w", encoding="utf-8") as f:
        json.dump(salida, f, ensure_ascii=False, indent=2)
        f.write("\n")
    from collections import Counter
    print(len(salida), Counter(c["tipo"] for c in salida))
    for a in AVISOS:
        print("AVISO", a)


if __name__ == "__main__":
    main()
