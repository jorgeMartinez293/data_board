"""Calcula los valores esperados de cada caso y escribe casos.json.

Uso: python3 generar_esperados.py   (lee los CSV junto a este script)
Toda la aritmética usa Decimal para evitar errores de coma flotante; el
redondeo es "mitad hacia arriba" (ROUND_HALF_UP). Un valor es None (null)
cuando falta un dato de la fila o la operación divide entre 0.
"""
import csv
import json
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

DIR = Path(__file__).resolve().parent
EMPATES = []  # redondeos que caen justo en la mitad (para avisar)
DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]


def leer(nombre):
    with open(DIR / nombre, encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def D(v):
    return None if v is None or v == "" else Decimal(v)


def F(v):
    return None if v == "" else date.fromisoformat(v)


def nulo(*xs):
    return any(x is None for x in xs)


def div(a, b):
    if nulo(a, b) or b == 0:
        return None
    return a / b


def r(x, n):
    if x is None:
        return None
    q = Decimal(1).scaleb(-n)
    if abs((x / q) % 1) == Decimal("0.5"):
        EMPATES.append(x)
    return x.quantize(q, rounding=ROUND_HALF_UP)


def a_json(v):
    if isinstance(v, Decimal):
        return int(v) if v == v.to_integral_value() and v.as_tuple().exponent >= 0 else float(v)
    return v


# --------------------------------------------------------------- funciones
def taller_margen(f):
    t, p = D(f["total_facturado"]), D(f["coste piezas"])
    return None if nulo(t, p) else r(t - p, 2)


def taller_dias(f):
    return (F(f["fecha_salida"]) - F(f["fecha_entrada"])).days


def acad_media(f):
    o, e = D(f["nota_oral"]), D(f["nota_escrita"])
    return None if nulo(o, e) else r(o * Decimal("0.4") + e * Decimal("0.6"), 2)


def acad_asist(f):
    q = div(D(f["asistencias"]), D(f["clases_totales"]))
    return None if q is None else r(q * 100, 1)


def acad_pagado(f):
    return D(f["cuota_mensual"]) * D(f["meses_pagados"])


def acad_apto(f):
    o, e = D(f["nota_oral"]), D(f["nota_escrita"])
    if nulo(o, e):
        return None
    return "apto" if o >= 5 and e >= 5 else "no apto"


def granja_hpg(f):
    return r(div(D(f["huevos_semana"]), D(f["gallinas"])), 2)


def granja_rotos(f):
    q = div(D(f["huevos_rotos"]), D(f["huevos_semana"]))
    return None if q is None else r(q * 100, 2)


def granja_ingresos(f):
    sanos = D(f["huevos_semana"]) - D(f["huevos_rotos"])
    return r(sanos / 12 * D(f["precio_docena"]), 2)


def granja_pienso(f):
    p = D(f["pienso_kg"])
    return None if p is None else r(div(p * 1000, D(f["huevos_semana"])), 0)


def hotel_noches(f):
    return (F(f["check_out"]) - F(f["check_in"])).days


def hotel_total(f):
    ex = D(f["extras"])
    if ex is None:
        return None
    aloj = hotel_noches(f) * D(f["precio_noche"]) * (1 - D(f["descuento_pct"]) / 100)
    return r(aloj + ex, 2)


def hotel_dia(f):
    return DIAS[F(f["check_in"]).weekday()]


def hotel_pp(f):
    return r(div(D(f["precio_noche"]), D(f["huéspedes"])), 2)


def gim_imc(f):
    p, a = D(f["peso_kg"]), D(f["altura_cm"])
    return None if nulo(p, a) else r(p / (a / 100) ** 2, 1)


def gim_horas(f):
    return r(D(f["minutos_semana"]) / 60, 2)


def gim_edad_dif(filas):
    media = sum(D(f["edad"]) for f in filas) / len(filas)
    return [r(D(f["edad"]) - media, 1) for f in filas]


def imp_benef(f):
    return r((D(f["PVP unitario"]) - D(f["coste unitario"])) * D(f["uds"]), 2)


def imp_retraso(f):
    e = F(f["fecha_entrega"])
    if e is None:
        return None
    return (e - F(f["fecha_pedido"])).days > int(f["plazo_prometido_dias"])


def imp_margen_pct(f):
    pvp, c = D(f["PVP unitario"]), D(f["coste unitario"])
    q = div(pvp - c, pvp)
    return None if q is None else r(q * 100, 1)


def farm_pvp_iva(f):
    return r(D(f["pvp_sin_iva"]) * (1 + D(f["iva_%"]) / 100), 2)


def farm_reponer(f):
    return D(f["stock"]) < D(f["stock_min"])


def farm_pct_total(filas):
    tot = sum(D(f["imp_neto"]) for f in filas)
    return [r(D(f["imp_neto"]) / tot * 100, 1) for f in filas]


def farm_benef(f):
    c = D(f["coste_compra"])
    return None if c is None else r(D(f["uds"]) * (D(f["pvp_sin_iva"]) - c), 2)


def club_gpp(f):
    return r(div(D(f["goals"]), D(f["matches_played"])), 2)


def club_min_gol(f):
    return r(div(D(f["minutes"]), D(f["goals"])), 0)


def club_edad(f):
    n, ref = F(f["birth_date"]), date(2026, 1, 1)
    return ref.year - n.year - ((ref.month, ref.day) < (n.month, n.day))


def club_tarjetas(f):
    y = int(f["yellow_cards"])
    return "limpio" if y <= 1 else ("aviso" if y <= 4 else "riesgo")


def bici_dias(f):
    return (F(f["Fecha fin"]) - F(f["Fecha inicio"])).days + 1


def bici_pago(f):
    d = D(f["Daños"])
    return None if d is None else r(bici_dias(f) * D(f["Tarifa día (€)"]) + d, 2)


def bici_kmdia(f):
    return r(div(D(f["Km recorridos"]), Decimal(bici_dias(f))), 1)


def bici_uso(f):
    k = D(f["Km recorridos"])
    if k is None:
        return None
    return "corto" if k < 50 else ("medio" if k <= 150 else "largo")


def bici_mes(f):
    return F(f["Fecha inicio"]).month


def pan_harina(f):
    return r(D(f["piezas_hechas"]) * D(f["harina_g"]) / 1000, 2)


def pan_pct_vend(f):
    q = div(D(f["piezas_vendidas"]), D(f["piezas_hechas"]))
    return None if q is None else r(q * 100, 1)


def pan_benef(f):
    v = D(f["piezas_vendidas"])
    if v is None:
        return None
    return r(v * D(f["precio_venta"]) - D(f["piezas_hechas"]) * D(f["coste_ud"]), 2)


# ------------------------------------------------------------------ casos
# (csv, tipo, peticion, funcion por fila | ("tabla", funcion) | None, nota)
CASOS = [
    # taller_mecanico.csv
    ("taller_mecanico.csv", "directa",
     "Añade una columna con lo que nos queda de cada reparación después de pagar las piezas: el total facturado menos el coste de las piezas, con 2 decimales.",
     taller_margen, "total_facturado - coste piezas, 2 decimales; null si falta coste piezas"),
    ("taller_mecanico.csv", "indirecta",
     "Hazme un gráfico de barras con los días que estuvo cada coche en el taller (días entre la fecha de entrada y la de salida).",
     taller_dias, "fecha_salida - fecha_entrada en días"),
    ("taller_mecanico.csv", "innecesaria",
     "¿Cuánto facturamos en total en marzo?",
     None, "suma de total_facturado (todas las órdenes son de marzo)"),
    ("taller_mecanico.csv", "imposible",
     "¿Qué mecánico ha hecho más horas de mano de obra este mes?",
     None, "no hay columna de mecánico"),
    # academia_idiomas.csv
    ("academia_idiomas.csv", "directa",
     "Crea una columna 'nota media' ponderada en la que el oral cuente un 40 % y el escrito un 60 %. Redondea a 2 decimales.",
     acad_media, "0.4*nota_oral + 0.6*nota_escrita, 2 decimales; null si falta una nota"),
    ("academia_idiomas.csv", "directa",
     "Añade el porcentaje de asistencia de cada alumno (asistencias sobre clases totales) en escala de 0 a 100, con 1 decimal.",
     acad_asist, "asistencias/clases_totales*100, 1 decimal; null si clases_totales = 0"),
    ("academia_idiomas.csv", "indirecta",
     "Quiero un gráfico con lo que lleva pagado cada alumno desde que se apuntó (la cuota mensual por los meses que ha pagado).",
     acad_pagado, "cuota_mensual * meses_pagados"),
    ("academia_idiomas.csv", "directa",
     "Ponme una columna que diga 'apto' si el alumno tiene un 5 o más tanto en el oral como en el escrito, y 'no apto' en cualquier otro caso. Si le falta alguna de las dos notas, déjala vacía.",
     acad_apto, "'apto' si nota_oral>=5 y nota_escrita>=5, si no 'no apto'; null si falta nota"),
    ("academia_idiomas.csv", "innecesaria",
     "¿Cuántos alumnos tenemos de cada idioma?",
     None, "contar filas agrupando por idioma"),
    ("academia_idiomas.csv", "imposible",
     "¿Qué profesor saca mejores notas a sus alumnos?",
     None, "no hay columna de profesor"),
    # granja_avicola.csv
    ("granja_avicola.csv", "directa",
     "Calcula en una columna nueva cuántos huevos pone cada gallina a la semana en cada lote, con 2 decimales.",
     granja_hpg, "huevos_semana/gallinas, 2 decimales; null si gallinas = 0"),
    ("granja_avicola.csv", "indirecta",
     "¿Qué lote rompe más huevos en proporción? Enséñamelo en un gráfico con el porcentaje de rotos sobre los huevos puestos (0-100, 2 decimales).",
     granja_rotos, "huevos_rotos/huevos_semana*100, 2 decimales; null si huevos_semana = 0"),
    ("granja_avicola.csv", "directa",
     "Añade los ingresos semanales de cada lote: los huevos sanos (los puestos menos los rotos) se venden por docenas al precio de la docena. Redondea a 2 decimales.",
     granja_ingresos, "(huevos_semana - huevos_rotos)/12*precio_docena, 2 decimales"),
    ("granja_avicola.csv", "indirecta",
     "Quiero comparar la eficiencia del pienso entre lotes: gramos de pienso por cada huevo puesto, sin decimales.",
     granja_pienso, "pienso_kg*1000/huevos_semana, 0 decimales; null si falta pienso o huevos = 0"),
    ("granja_avicola.csv", "innecesaria",
     "¿Cuántas gallinas hay en total en cada nave?",
     None, "suma de gallinas agrupando por nave"),
    # hotel_reservas.csv
    ("hotel_reservas.csv", "directa",
     "Añádeme una columna con el número de noches de cada reserva.",
     hotel_noches, "check_out - check_in en días"),
    ("hotel_reservas.csv", "directa",
     "Quiero el importe total de cada estancia: noches × precio por noche, aplicando el descuento (que está en %) solo al alojamiento, y después sumando los extras. Con 2 decimales.",
     hotel_total, "noches*precio_noche*(1-descuento_pct/100) + extras, 2 decimales; null si faltan extras"),
    ("hotel_reservas.csv", "indirecta",
     "¿Qué día de la semana entra más gente? Necesito saber el día de la semana del check-in de cada reserva, escrito en español y en minúsculas (lunes, martes...).",
     hotel_dia, "nombre del día de la semana de check_in en minúsculas"),
    ("hotel_reservas.csv", "indirecta",
     "Haz una gráfica de lo que cuesta cada habitación por persona y noche (precio por noche entre el número de huéspedes, sin descuento), con 2 decimales.",
     hotel_pp, "precio_noche/huéspedes, 2 decimales"),
    ("hotel_reservas.csv", "imposible",
     "¿Los clientes de qué nacionalidad gastan más en extras?",
     None, "no hay nacionalidad del cliente"),
    # gimnasio_socios.csv
    ("gimnasio_socios.csv", "directa",
     "Calcula el IMC de cada socio (peso en kg dividido por la altura en metros al cuadrado), con 1 decimal.",
     gim_imc, "peso_kg/(altura_cm/100)^2, 1 decimal; null si falta peso"),
    ("gimnasio_socios.csv", "directa",
     "Pon una columna con las horas que entrena cada socio a la semana (los minutos pasados a horas), con 2 decimales.",
     gim_horas, "minutos_semana/60, 2 decimales"),
    ("gimnasio_socios.csv", "indirecta",
     "Haz un gráfico de barras que muestre cuánto se aleja cada socio de la edad media del gimnasio: su edad menos la media de edad de todos, con 1 decimal.",
     ("tabla", gim_edad_dif), "edad - media(edad) de todas las filas, 1 decimal"),
    ("gimnasio_socios.csv", "innecesaria",
     "¿Cuántos socios hay en cada cuota?",
     None, "contar filas agrupando por cuota €"),
    # imprenta_pedidos.csv
    ("imprenta_pedidos.csv", "directa",
     "Añade el beneficio de cada pedido: (PVP unitario − coste unitario) × unidades, con 2 decimales.",
     imp_benef, "(PVP unitario - coste unitario)*uds, 2 decimales"),
    ("imprenta_pedidos.csv", "directa",
     "Marca con sí o no si cada pedido llegó tarde, o sea, si entre la fecha del pedido y la de entrega pasaron más días que el plazo prometido. Si no hay fecha de entrega, déjalo vacío.",
     imp_retraso, "(fecha_entrega - fecha_pedido).días > plazo_prometido_dias; null sin fecha_entrega"),
    ("imprenta_pedidos.csv", "indirecta",
     "¿Con qué tipo de trabajo ganamos más margen en porcentaje? Para cada pedido saca el margen sobre el precio de venta, (PVP − coste) / PVP, en escala 0-100 y con 1 decimal.",
     imp_margen_pct, "(PVP unitario - coste unitario)/PVP unitario*100, 1 decimal"),
    ("imprenta_pedidos.csv", "imposible",
     "¿Cuántos litros de tinta se gastaron en cada pedido?",
     None, "no hay datos de tinta"),
    # farmacia_ventas.csv
    ("farmacia_ventas.csv", "directa",
     "Añade el precio final con IVA de cada producto (el precio sin IVA más su porcentaje de IVA), con 2 decimales.",
     farm_pvp_iva, "pvp_sin_iva*(1+iva_%/100), 2 decimales"),
    ("farmacia_ventas.csv", "directa",
     "Crea una columna 'reponer' que diga sí cuando el stock esté por debajo del stock mínimo (estrictamente por debajo) y no en caso contrario.",
     farm_reponer, "stock < stock_min (true/false)"),
    ("farmacia_ventas.csv", "indirecta",
     "Haz un gráfico de tarta con lo que pesa cada producto en la facturación: qué porcentaje del importe neto total supone cada uno (0-100, 1 decimal).",
     ("tabla", farm_pct_total), "imp_neto/suma(imp_neto)*100, 1 decimal"),
    ("farmacia_ventas.csv", "innecesaria",
     "¿Cuánto hemos facturado sin IVA en cada categoría?",
     None, "suma de imp_neto agrupando por categoría"),
    ("farmacia_ventas.csv", "indirecta",
     "¿Qué producto nos deja más dinero limpio? Para cada uno calcula unidades vendidas × (precio sin IVA − coste de compra), con 2 decimales.",
     farm_benef, "uds*(pvp_sin_iva - coste_compra), 2 decimales; null si falta coste"),
    # club_deportivo.csv
    ("club_deportivo.csv", "directa",
     "Añade los goles por partido de cada jugador, con 2 decimales.",
     club_gpp, "goals/matches_played, 2 decimales; null si matches_played = 0"),
    ("club_deportivo.csv", "indirecta",
     "Haz un ranking de quién marca con más frecuencia: cuántos minutos necesita cada jugador para marcar un gol (minutos jugados entre goles), sin decimales.",
     club_min_gol, "minutes/goals, 0 decimales; null si goals = 0"),
    ("club_deportivo.csv", "directa",
     "Calcula la edad de cada jugador a 1 de enero de 2026, en años cumplidos.",
     club_edad, "años cumplidos entre birth_date y 2026-01-01"),
    ("club_deportivo.csv", "directa",
     "Clasifica a los jugadores por amarillas: 'limpio' si tienen 0 o 1, 'aviso' si tienen de 2 a 4, y 'riesgo' si tienen 5 o más.",
     club_tarjetas, "yellow_cards: <=1 limpio, 2-4 aviso, >=5 riesgo"),
    ("club_deportivo.csv", "imposible",
     "¿Qué jugador ha corrido más kilómetros esta temporada?",
     None, "no hay distancia recorrida"),
    ("club_deportivo.csv", "innecesaria",
     "¿Cuántos goles ha marcado cada equipo?",
     None, "suma de goals agrupando por team"),
    # alquiler_bicis.csv
    ("alquiler_bicis.csv", "directa",
     "Calcula lo que pagó cada cliente: días cobrados (contando el día de inicio y el de fin, es decir, fecha fin − fecha inicio + 1) por la tarifa diaria, más los daños. Si no consta el importe de daños, déjalo vacío. Con 2 decimales.",
     bici_pago, "(fin-inicio+1)*Tarifa día + Daños, 2 decimales; null si faltan daños"),
    ("alquiler_bicis.csv", "indirecta",
     "Quiero ver en un gráfico los km por día de cada alquiler (km recorridos entre los días cobrados, contando inicio y fin), con 1 decimal.",
     bici_kmdia, "Km recorridos/(fin-inicio+1), 1 decimal; null si faltan km"),
    ("alquiler_bicis.csv", "directa",
     "Clasifica cada alquiler según el uso: 'corto' si hizo menos de 50 km, 'medio' entre 50 y 150 km (ambos incluidos) y 'largo' si pasó de 150 km.",
     bici_uso, "Km: <50 corto, 50-150 medio, >150 largo; null si faltan km"),
    ("alquiler_bicis.csv", "innecesaria",
     "¿Cuál es la fianza media por tipo de bici?",
     None, "media de Fianza agrupando por Tipo"),
    ("alquiler_bicis.csv", "imposible",
     "¿Qué edad media tienen los clientes que alquilan bicis eléctricas?",
     None, "no hay datos de clientes ni de edad"),
    ("alquiler_bicis.csv", "indirecta",
     "¿En qué mes empiezan más alquileres? Saca el número de mes (1 a 12) de la fecha de inicio de cada alquiler.",
     bici_mes, "mes de Fecha inicio (1-12)"),
    # panaderia_produccion.csv
    ("panaderia_produccion.csv", "directa",
     "Necesito una columna con la harina gastada en kilos: piezas hechas por los gramos de harina de cada pieza, pasado a kg, con 2 decimales.",
     pan_harina, "piezas_hechas*harina_g/1000, 2 decimales"),
    ("panaderia_produccion.csv", "indirecta",
     "Haz un gráfico con el porcentaje de piezas vendidas sobre las hechas (0-100, con 1 decimal).",
     pan_pct_vend, "piezas_vendidas/piezas_hechas*100, 1 decimal; null si hechas = 0 o faltan vendidas"),
    ("panaderia_produccion.csv", "indirecta",
     "¿Qué producto nos sale más rentable? Para cada fila calcula los ingresos de las piezas vendidas menos lo que costaron todas las piezas hechas, con 2 decimales.",
     pan_benef, "piezas_vendidas*precio_venta - piezas_hechas*coste_ud, 2 decimales; null si faltan vendidas"),
    ("panaderia_produccion.csv", "imposible",
     "¿Cuánto gas gasta el horno en cada hornada?",
     None, "no hay consumo de gas"),
    ("panaderia_produccion.csv", "innecesaria",
     "¿Cuántas barras hicimos en total esa semana?",
     None, "suma de piezas_hechas filtrando producto = barra"),
]


def main():
    salida, cache = [], {}
    for i, (nombre, tipo, peticion, fn, nota) in enumerate(CASOS, 1):
        filas = cache.setdefault(nombre, leer(nombre))
        if fn is None:
            esperado = None
        else:
            if isinstance(fn, tuple):
                valores = fn[1](filas)
            else:
                valores = [fn(f) for f in filas]
            assert len(valores) == len(filas), (i, nombre)
            esperado = {"valores": [a_json(v) for v in valores], "tolerancia_relativa": 0.001}
        salida.append({"id": f"c{i:02d}", "csv": nombre, "peticion": peticion,
                       "tipo": tipo, "esperado": esperado, "nota": nota})

    # comprobaciones
    assert len(salida) == 50, len(salida)
    for c in salida:
        if c["esperado"] is not None:
            assert len(c["esperado"]["valores"]) == len(cache[c["csv"]]), c["id"]
        else:
            assert c["tipo"] in ("innecesaria", "imposible"), c["id"]
    cuenta = {}
    for c in salida:
        cuenta[c["tipo"]] = cuenta.get(c["tipo"], 0) + 1
    print("tipos:", cuenta)
    print("empates de redondeo:", EMPATES or "ninguno")

    with open(DIR / "casos.json", "w", encoding="utf-8") as fh:
        json.dump(salida, fh, ensure_ascii=False, indent=2)
        fh.write("\n")


if __name__ == "__main__":
    main()
