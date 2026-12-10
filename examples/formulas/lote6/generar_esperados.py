"""Calcula los valores esperados de los casos del lote 6 a partir de los CSV y escribe casos.json.

Uso: python generar_esperados.py   (ejecutar antes generar_csv.py)
Solo biblioteca estándar.
"""
import csv
import json
from datetime import date
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

DIR = Path(__file__).resolve().parent
HOY = date(2026, 12, 10)
DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]


def leer(nombre):
    with open(DIR / nombre, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def n(s):
    return None if s is None or s.strip() == "" else float(s)


def d(s):
    return None if s is None or s.strip() == "" else date.fromisoformat(s)


def hm(s):
    if s is None or s.strip() == "":
        return None
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def r(x, dec):
    """Redondeo mitad hacia arriba; falla si el valor está justo en la mitad."""
    if x is None:
        return None
    escala = x * 10 ** dec
    frac = abs(escala) - int(abs(escala))
    if abs(frac - 0.5) < 1e-6:
        raise ValueError(f"valor en la mitad al redondear: {x} a {dec} decimales")
    q = Decimal(repr(x)).quantize(Decimal(1).scaleb(-dec), rounding=ROUND_HALF_UP)
    return int(q) if dec == 0 else float(q)


def div(a, b):
    if a is None or b is None or b == 0:
        return None
    return a / b


def edad(nac, ref):
    return ref.year - nac.year - ((ref.month, ref.day) < (nac.month, nac.day))


def limpio(v):
    """Quita ruido de coma flotante sin redondear de verdad."""
    if isinstance(v, float):
        return float(f"{v:.10g}") if abs(v) < 1e6 else round(v, 6)
    return v


CASOS = []


def caso(csv_, tipo, peticion, nota, f=None):
    CASOS.append({"csv": csv_, "tipo": tipo, "peticion": peticion, "nota": nota, "f": f})


# ---------------------------------------------------------------- vivero
V = "vivero_plantas.csv"
caso(V, "directa",
     "añade una columna con el margen por maceta, o sea lo que la vendo menos lo que me cuesta cada una",
     "Precio venta (€) - coste_unitario_eur; null si falta el precio",
     lambda R: [None if n(x["Precio venta (€)"]) is None else n(x["Precio venta (€)"]) - n(x["coste_unitario_eur"]) for x in R])
caso(V, "directa",
     "Necesito saber qué porcentaje de las macetas que compré he vendido ya, en escala 0-100 y redondeado a 1 decimal. Mételo como columna nueva",
     "round(macetas vendidas / macetas_compradas * 100, 1)",
     lambda R: [r(n(x["macetas vendidas"]) / n(x["macetas_compradas"]) * 100, 1) for x in R])
caso(V, "indirecta",
     "hazme un gráfico de barras con lo que he ganado con cada especie: lo que ingresé por las macetas vendidas menos lo que me costaron esas mismas macetas vendidas",
     "macetas vendidas * (Precio venta - coste_unitario_eur); null si falta el precio",
     lambda R: [None if n(x["Precio venta (€)"]) is None else n(x["macetas vendidas"]) * (n(x["Precio venta (€)"]) - n(x["coste_unitario_eur"])) for x in R])
caso(V, "indirecta",
     "q planta me ha rotado peor?? ordename las especies por cuantas macetas me quedan todavía sin vender",
     "macetas_compradas - macetas vendidas",
     lambda R: [n(x["macetas_compradas"]) - n(x["macetas vendidas"]) for x in R])
caso(V, "innecesaria",
     "¿Cuántas macetas compré en total entre todas las especies?",
     "Suma de macetas_compradas; no hace falta columna nueva")

# ---------------------------------------------------------------- taller
T = "taller_bicis.csv"
caso(T, "directa",
     "pon una columna con los días que estuvo cada bici en el taller (desde que entró hasta que se entregó)",
     "fecha_entrega - fecha_entrada en días; null si no hay fecha de entrega",
     lambda R: [None if d(x["fecha_entrega"]) is None else (d(x["fecha_entrega"]) - d(x["fecha_entrada"])).days for x in R])
caso(T, "directa",
     "necesito el total de cada factura con el IVA del 21% incluido, redondeado a 2 decimales",
     "round(total_factura * 1.21, 2)",
     lambda R: [r(n(x["total_factura"]) * 1.21, 2) for x in R])
caso(T, "indirecta",
     "Quiero un ranking de reparaciones según lo que pesan las piezas en la factura (porcentaje de piezas sobre el total facturado, de 0 a 100)",
     "piezas_eur / total_factura * 100",
     lambda R: [n(x["piezas_eur"]) / n(x["total_factura"]) * 100 for x in R])
caso(T, "innecesaria",
     "¿cuánto hemos facturado en total este mes de marzo?",
     "Suma de total_factura (todas las filas son de marzo); la columna ya existe")
caso(T, "imposible",
     "calcúlame el beneficio real de cada reparación descontando lo que nos costaron las piezas al proveedor",
     "No hay coste de compra de las piezas al proveedor, solo el importe cobrado (piezas_eur)")

# ---------------------------------------------------------------- rocódromo
RC = "rocodromo_sesiones.csv"
caso(RC, "directa",
     "añade cuánto duró cada sesión en minutos",
     "check_out - check_in en minutos",
     lambda R: [hm(x["check_out"]) - hm(x["check_in"]) for x in R])
caso(RC, "directa",
     "Columna con el % de éxito de cada sesión (vías encadenadas entre vías intentadas), de 0 a 100 y sin decimales",
     "round(routes_sent / routes_tried * 100, 0); null si routes_tried = 0",
     lambda R: [r(div(n(x["routes_sent"]), n(x["routes_tried"])) * 100, 0) if n(x["routes_tried"]) else None for x in R])
caso(RC, "indirecta",
     "quiero ver en una gráfica qué día de la semana viene más gente; usa el nombre del día en español y en minúsculas (lunes, martes...)",
     "Nombre del día de la semana de date, en español y minúsculas",
     lambda R: [DIAS[d(x["date"]).weekday()] for x in R])
caso(RC, "indirecta",
     "compara las sesiones de mañana con las de tarde: cuenta como 'mañana' si entraron antes de las 14:00 y 'tarde' si no, y dime cuál tiene más vías encadenadas",
     "'mañana' si check_in < 14:00, si no 'tarde'",
     lambda R: ["mañana" if hm(x["check_in"]) < 14 * 60 else "tarde" for x in R])
caso(RC, "innecesaria",
     "cuantas vías encadenó Tomás sumando todas sus sesiones?",
     "Filtrar member = Tomás y sumar routes_sent")

# ---------------------------------------------------------------- cerámica
C = "hornadas_ceramica.csv"
caso(C, "directa",
     "Calcula la merma de peso en la cocción en porcentaje (0-100) con 1 decimal: lo que se pierde respecto al peso en crudo",
     "round((Peso crudo - Peso cocido) / Peso crudo * 100, 1); null si falta el peso cocido",
     lambda R: [None if n(x["Peso cocido (g)"]) is None else r((n(x["Peso crudo (g)"]) - n(x["Peso cocido (g)"])) / n(x["Peso crudo (g)"]) * 100, 1) for x in R])
caso(C, "directa",
     "pásame la temperatura del horno a grados Fahrenheit en una columna nueva",
     "temp_horno_C * 9/5 + 32",
     lambda R: [n(x["temp_horno_C"]) * 9 / 5 + 32 for x in R])
caso(C, "indirecta",
     "en qué lote se rompieron proporcionalmente más piezas? hazme un ranking con el porcentaje de rotas sobre horneadas (0-100)",
     "piezas_rotas / piezas_horneadas * 100",
     lambda R: [n(x["piezas_rotas"]) / n(x["piezas_horneadas"]) * 100 for x in R])
caso(C, "innecesaria",
     "Dame la media de horas de cocción de los lotes que se hicieron a 1280 grados",
     "Filtrar temp_horno_C = 1280 y promediar h_coccion")
caso(C, "imposible",
     "¿Cuánto gas consumió cada hornada, en m³?",
     "No hay ningún dato de consumo de gas")

# ---------------------------------------------------------------- huerto
H = "huerto_parcelas.csv"
caso(H, "directa",
     "Añade una columna con la mejor cosecha de cada parcela, o sea el mayor de los kilos de 2025 y 2026. Si un año está vacío, usa el otro",
     "max(kg_2025, kg_2026) ignorando vacíos",
     lambda R: [max(v for v in (n(x["kg_2025"]), n(x["kg_2026"])) if v is not None) for x in R])
caso(H, "directa",
     "márcame con sí/no las parcelas que son de Zaragoza y que han sacado más de 200 kg en 2026",
     "ciudad == Zaragoza y kg_2026 > 200 (vacío cuenta como no)",
     lambda R: [x["ciudad"] == "Zaragoza" and (n(x["kg_2026"]) or 0) > 200 for x in R])
caso(H, "indirecta",
     "cuál es la parcela más productiva? compáralas por kilos cosechados en 2026 por metro cuadrado de parcela",
     "kg_2026 / (largo_m * ancho_m); null si kg_2026 vacío",
     lambda R: [div(n(x["kg_2026"]), n(x["largo_m"]) * n(x["ancho_m"])) for x in R])
caso(H, "indirecta",
     "Haz un histograma de la antigüedad de los hortelanos: años completos que lleva cada uno desde su alta, contando a fecha 2026-12-10",
     "Años cumplidos entre fecha_alta y 2026-12-10",
     lambda R: [edad(d(x["fecha_alta"]), HOY) for x in R])
caso(H, "imposible",
     "¿Cuánto ha subido la cuota de cada parcela respecto al año pasado?",
     "Solo hay una cuota anual; no hay cuota del año anterior")

# ---------------------------------------------------------------- conciertos
K = "conciertos_banda.csv"
caso(K, "directa",
     "añade la ocupación de cada concierto contando entradas vendidas más invitaciones, en % del aforo (0-100) con 2 decimales",
     "round((entradas vendidas + invitaciones) / aforo * 100, 2)",
     lambda R: [r((n(x["entradas vendidas"]) + n(x["invitaciones"])) / n(x["aforo"]) * 100, 2) for x in R])
caso(K, "directa",
     "Quiero una columna con la recaudación acumulada de la temporada, sumando cada concierto a los anteriores",
     "Suma acumulada de recaudacion_eur en el orden del fichero",
     lambda R: [sum(n(y["recaudacion_eur"]) for y in R[: i + 1]) for i in range(len(R))])
caso(K, "indirecta",
     "saca un gráfico de cuánto sube o baja la venta de entradas de un concierto al siguiente (diferencia con el concierto anterior)",
     "entradas vendidas - entradas vendidas de la fila anterior; null en la primera",
     lambda R: [None] + [n(R[i]["entradas vendidas"]) - n(R[i - 1]["entradas vendidas"]) for i in range(1, len(R))])
caso(K, "innecesaria",
     "en qué conciertos tocaron más de 40 músicos?",
     "Filtrar nº músicos > 40")
caso(K, "imposible",
     "¿cuánto nos gastamos en el autobús para cada concierto?",
     "Hay km desde sede pero no precio por km ni coste de transporte")

# ---------------------------------------------------------------- refugio
RF = "refugio_animales.csv"
caso(RF, "directa",
     "añade la edad de cada animal en años cumplidos a día de hoy (2026-12-10)",
     "Años cumplidos entre fecha_nac y 2026-12-10",
     lambda R: [edad(d(x["fecha_nac"]), HOY) for x in R])
caso(RF, "directa",
     "pon una columna 'saldo' que sea el donativo menos lo que gastamos en el veterinario",
     "donativo - coste_vet_eur",
     lambda R: [n(x["donativo"]) - n(x["coste_vet_eur"]) for x in R])
caso(RF, "indirecta",
     "¿qué animales estuvieron más tiempo esperando a ser adoptados? ordénalos por los días que pasaron desde que entraron hasta la adopción",
     "fecha adopción - fecha ingreso en días; null si no hay adopción",
     lambda R: [None if d(x["fecha adopción"]) is None else (d(x["fecha adopción"]) - d(x["fecha ingreso"])).days for x in R])
caso(RF, "indirecta",
     "Los que pesan más que la media del refugio, ¿gastan más en veterinario? Señala con sí/no cuáles están por encima del peso medio y compáralo",
     "peso_kg > media de peso_kg de todas las filas",
     lambda R: [n(x["peso_kg"]) > sum(n(y["peso_kg"]) for y in R) / len(R) for x in R])
caso(RF, "innecesaria",
     "cuántos perros y cuántos gatos han pasado por el refugio?",
     "Contar filas por especie")

# ---------------------------------------------------------------- trail
TR = "trail_carreras.csv"
caso(TR, "directa",
     "Añade mi tiempo de carrera en minutos (de la hora de salida a la de llegada). Ojo que la nocturna acabó pasada la medianoche",
     "(hora_llegada - hora_salida) en minutos, sumando 24 h si cruza medianoche; null si no hay llegada",
     lambda R: [None if hm(x["hora_llegada"]) is None else (hm(x["hora_llegada"]) - hm(x["hora_salida"])) % 1440 for x in R])
caso(TR, "directa",
     "columna con el ritmo medio en minutos por km, con 2 decimales",
     "round(minutos de carrera / Dist (km), 2); null si no hay llegada",
     lambda R: [None if hm(x["hora_llegada"]) is None else r(((hm(x["hora_llegada"]) - hm(x["hora_salida"])) % 1440) / n(x["Dist (km)"]), 2) for x in R])
caso(TR, "indirecta",
     "en qué carrera quedé mejor en términos relativos?? comparalas por posición dividida entre participantes en %, 0-100, con 1 decimal",
     "round(Posición / Participantes * 100, 1); null si no hay posición",
     lambda R: [r(div(n(x["Posición"]), n(x["Participantes"])) * 100, 1) if n(x["Posición"]) is not None else None for x in R])
caso(TR, "innecesaria",
     "¿Cuánto me he gastado en inscripciones este año?",
     "Suma de inscripcion_eur")
caso(TR, "imposible",
     "calcula lo que me gasté en gasolina para ir a cada carrera",
     "No hay distancias de viaje, consumo ni precio de combustible")

# ---------------------------------------------------------------- imprenta
I = "imprenta_pedidos.csv"


def importe(x):
    dto = n(x["dto_%"]) or 0
    return n(x["ejemplares"]) * n(x["precio_ud"]) * (1 - dto / 100)


caso(I, "directa",
     "pon el importe final de cada pedido con el descuento aplicado (ejemplares × precio por unidad, menos el % de dto). Si el descuento está vacío, tómalo como 0",
     "ejemplares * precio_ud * (1 - dto_%/100), dto vacío = 0",
     lambda R: [importe(x) for x in R])
caso(I, "directa",
     "Añade la fecha prevista de entrega: fecha del pedido más los días de plazo",
     "fecha_pedido + plazo_dias días (AAAA-MM-DD)",
     lambda R: [date.fromordinal(d(x["fecha_pedido"]).toordinal() + int(n(x["plazo_dias"]))).isoformat() for x in R])
caso(I, "indirecta",
     "que pedidos gastan más papel? ordenalos por el total de páginas impresas de cada pedido",
     "ejemplares * págs",
     lambda R: [n(x["ejemplares"]) * n(x["págs"]) for x in R])
caso(I, "innecesaria",
     "¿Cuántos pedidos nos ha hecho Editorial Brisa y cuántos ejemplares suman entre todos?",
     "Filtrar cliente = Editorial Brisa, contar filas y sumar ejemplares")
caso(I, "imposible",
     "calcula cuánto nos cuesta el papel de cada pedido",
     "No hay coste del papel ni gramaje/precio por hoja")

# ---------------------------------------------------------------- quesería
Q = "queseria_lotes.csv"
caso(Q, "directa",
     "añade el rendimiento quesero: kilos de queso por cada 100 litros de leche, con 2 decimales",
     "round(kg_queso / litros leche * 100, 2); null si falta kg_queso",
     lambda R: [r(div(n(x["kg_queso"]), n(x["litros leche"])) * 100, 2) if n(x["kg_queso"]) is not None else None for x in R])
caso(Q, "directa",
     "Haz una columna 'curación' con tramos: 'tierno' si tiene menos de 60 días, 'semicurado' de 60 a 89 días y 'curado' a partir de 90",
     "tramos de dias_curacion: <60 tierno, 60-89 semicurado, >=90 curado",
     lambda R: ["tierno" if n(x["dias_curacion"]) < 60 else "semicurado" if n(x["dias_curacion"]) < 90 else "curado" for x in R])
caso(Q, "indirecta",
     "gráfico circular de qué parte de la producción es cada lote: % de kilos de queso de cada lote sobre el total de kilos (0-100, 1 decimal). Los lotes sin kilos déjalos fuera",
     "round(kg_queso / suma de kg_queso no vacíos * 100, 1); null si vacío",
     lambda R: [None if n(x["kg_queso"]) is None else r(n(x["kg_queso"]) / sum(n(y["kg_queso"]) for y in R if n(y["kg_queso"]) is not None) * 100, 1) for x in R])
caso(Q, "innecesaria",
     "dime la humedad media de los quesos de cabra",
     "Filtrar tipo_leche = cabra y promediar humedad_%")
caso(Q, "imposible",
     "¿Qué lote tiene más materia grasa? Ponme el % de grasa de cada uno",
     "No hay dato de grasa (solo humedad)")

# ---------------------------------------------------------------- kayaks
KY = "kayaks_alquiler.csv"
caso(KY, "directa",
     "calcula lo que hay que cobrar en cada alquiler: horas de uso (de inicio a fin) por la tarifa por hora",
     "(hora_fin - hora_inicio) en horas * tarifa_hora_eur",
     lambda R: [(hm(x["hora_fin"]) - hm(x["hora_inicio"])) / 60 * n(x["tarifa_hora_eur"]) for x in R])
caso(KY, "directa",
     "añade una columna que diga si la embarcación iba completa (personas igual a plazas): sí o no",
     "personas == plazas",
     lambda R: [n(x["personas"]) == n(x["plazas"]) for x in R])
caso(KY, "indirecta",
     "ranking de qué alquiler salió más barato por persona y hora de tarifa (tarifa por hora entre personas)",
     "tarifa_hora_eur / personas",
     lambda R: [n(x["tarifa_hora_eur"]) / n(x["personas"]) for x in R])
caso(KY, "indirecta",
     "a qué hora del día empiezan más alquileres? agrúpalos por la hora en punto de inicio (solo el número de la hora: 9, 10, 11...)",
     "Parte de horas de hora_inicio como entero",
     lambda R: [int(x["hora_inicio"].split(":")[0]) for x in R])
caso(KY, "innecesaria",
     "cuántas veces se ha alquilado la canoa?",
     "Contar filas con embarcación = Canoa")

# ---------------------------------------------------------------- lonja
L = "lonja_capturas.csv"
caso(L, "directa",
     "Quiero el neto que cobra el barco por cada captura: kg por precio menos la comisión de la lonja (que está en %), redondeado a 2 decimales",
     "round(kg * precio_kg * (1 - comision_%/100), 2)",
     lambda R: [r(n(x["kg"]) * n(x["precio_kg"]) * (1 - n(x["comision_%"]) / 100), 2) for x in R])
caso(L, "directa",
     "pon los kilos medios que van en cada caja",
     "kg / cajas; null si cajas = 0",
     lambda R: [div(n(x["kg"]), n(x["cajas"])) for x in R])
caso(L, "indirecta",
     "compara el precio por kilo de cada captura con la media de todas las filas: quiero ver cuánto se separa cada una de la media, en valor absoluto",
     "abs(precio_kg - media de precio_kg de todas las filas)",
     lambda R: [abs(n(x["precio_kg"]) - sum(n(y["precio_kg"]) for y in R) / len(R)) for x in R])
caso(L, "indirecta",
     "qué día se movió más dinero en la lonja?? quiero el importe bruto (kg x precio) de las capturas sumado por fecha",
     "kg * precio_kg por fila (luego se agrupa por fecha)",
     lambda R: [n(x["kg"]) * n(x["precio_kg"]) for x in R])
caso(L, "imposible",
     "pásame el importe de cada captura a dólares",
     "No hay tipo de cambio euro-dólar en los datos")

# ---------------------------------------------------------------- biblioteca
B = "biblioteca_prestamos.csv"
caso(B, "directa",
     "añade una columna 'autor' con el apellido, una coma y el nombre, así: Allende, Isabel",
     "autor_apellido + ', ' + autor_nombre",
     lambda R: [f'{x["autor_apellido"]}, {x["autor_nombre"]}' for x in R])
caso(B, "directa",
     "necesito los días de retraso de cada préstamo: días entre préstamo y devolución menos los días permitidos; si lo devolvió a tiempo pon 0",
     "max(0, (f_devolucion - f_prestamo) - dias_permitidos); null si no hay devolución",
     lambda R: [None if d(x["f_devolucion"]) is None else max(0, (d(x["f_devolucion"]) - d(x["f_prestamo"])).days - int(n(x["dias_permitidos"]))) for x in R])
caso(B, "indirecta",
     "quién lee más rápido? compara los préstamos por páginas leídas por día (páginas entre los días que tuvo el libro, de préstamo a devolución)",
     "paginas / (f_devolucion - f_prestamo en días); null si no hay devolución",
     lambda R: [None if d(x["f_devolucion"]) is None else n(x["paginas"]) / (d(x["f_devolucion"]) - d(x["f_prestamo"])).days for x in R])
caso(B, "innecesaria",
     "¿cuántos libros se ha llevado el socio S-022?",
     "Contar filas con socio = S-022")
caso(B, "imposible",
     "cuánto tiene que pagar cada socio de multa por los retrasos?",
     "No hay importe de multa por día de retraso")

# ---------------------------------------------------------------- drones
DR = "drones_vuelos.csv"
caso(DR, "directa",
     "pasa la altitud máxima a metros (1 pie = 0,3048 m), con 1 decimal",
     "round(alt_max_ft * 0.3048, 1)",
     lambda R: [r(n(x["alt_max_ft"]) * 0.3048, 1) for x in R])
caso(DR, "directa",
     "añade el consumo de batería por minuto de vuelo: puntos de % de batería gastados dividido entre los minutos",
     "(bat_ini_% - bat_fin_%) / duracion_min; null si duracion_min = 0",
     lambda R: [div(n(x["bat_ini_%"]) - n(x["bat_fin_%"]), n(x["duracion_min"])) for x in R])
caso(DR, "indirecta",
     "qué vuelo nos salió mejor pagado por minuto? ordénalos por euros por minuto volado",
     "tarifa_cliente_eur / duracion_min; null si duracion_min = 0",
     lambda R: [div(n(x["tarifa_cliente_eur"]), n(x["duracion_min"])) for x in R])
caso(DR, "innecesaria",
     "cuánto le hemos cobrado en total a Inmobiliaria Duna?",
     "Filtrar cliente = Inmobiliaria Duna y sumar tarifa_cliente_eur")
caso(DR, "imposible",
     "calcula la distancia que recorrió el dron en cada vuelo, en km",
     "No hay velocidad, coordenadas ni distancia")


def main():
    salida = []
    filas_por_csv = {}
    for i, c in enumerate(CASOS, 1):
        R = filas_por_csv.setdefault(c["csv"], leer(c["csv"]))
        esperado = None
        if c["f"] is not None:
            valores = [limpio(v) for v in c["f"](R)]
            assert len(valores) == len(R), (c["csv"], c["peticion"])
            esperado = {"valores": valores, "tolerancia_relativa": 0.001}
        else:
            assert c["tipo"] in ("innecesaria", "imposible")
        salida.append({"id": f"c{i:02d}", "csv": c["csv"], "peticion": c["peticion"], "tipo": c["tipo"],
                       "esperado": esperado, "nota": c["nota"]})
    with open(DIR / "casos.json", "w", encoding="utf-8") as f:
        json.dump(salida, f, ensure_ascii=False, indent=1)
        f.write("\n")
    tipos = {}
    for s in salida:
        tipos[s["tipo"]] = tipos.get(s["tipo"], 0) + 1
    print(len(salida), "casos", tipos)


if __name__ == "__main__":
    main()
