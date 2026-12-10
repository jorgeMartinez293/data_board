"""Calcula los valores esperados de cada caso a partir de los CSV y escribe casos.json.

Uso: python3 generar_esperados.py  (ejecutar antes generar_csvs.py)
"""
import csv
import json
import math
import os
from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP

DIR = os.path.dirname(os.path.abspath(__file__))
AVISOS = []

DIAS = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
         "septiembre", "octubre", "noviembre", "diciembre"]


def leer(nombre):
    with open(os.path.join(DIR, nombre), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def n(s):
    s = s.strip()
    return None if s == "" else float(s)


def d(s):
    s = s.strip()
    return None if s == "" else date.fromisoformat(s)


def hm(s):
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def r(x, dec):
    """Redondeo mitad hacia arriba; avisa si el valor cae (casi) en la mitad."""
    if x is None:
        return None
    esc = x * 10 ** dec
    frac = abs(esc) - math.floor(abs(esc))
    if abs(frac - 0.5) < 1e-6:
        AVISOS.append(f"valor en la mitad: {x} a {dec} decimales")
    q = Decimal(1).scaleb(-dec)
    v = float(Decimal(repr(x)).quantize(q, rounding=ROUND_HALF_UP))
    return int(v) if dec == 0 else v


def limpio(x):
    """Quita ruido de coma flotante en valores sin redondeo pedido."""
    if isinstance(x, float):
        y = round(x, 10)
        return int(y) if y == int(y) and abs(y) < 1e15 else y
    return x


def div(a, b):
    if a is None or b is None or b == 0:
        return None
    return a / b


def edad_anios(nac, ref):
    return ref.year - nac.year - ((ref.month, ref.day) < (nac.month, nac.day))


def edad_meses(nac, ref):
    return (ref.year - nac.year) * 12 + ref.month - nac.month - (1 if ref.day < nac.day else 0)


# ---------------------------------------------------------------- casos
# (csv, tipo, peticion, funcion(filas)->lista | None, nota, decimales_tolerancia)
CASOS = []


def caso(csv_, tipo, peticion, nota, fn=None):
    CASOS.append((csv_, tipo, peticion, fn, nota))


# ---- guarderia.csv
G = "guarderia.csv"


def g_semana(f):
    out = []
    for x in f:
        h, t, ds = n(x["horas_semana"]), n(x["tarifa_hora"]), n(x["descuento_pct"])
        out.append(None if ds is None else h * t * (1 - ds / 100))
    return out


caso(G, "directa",
     "necesito una columna nueva con lo que paga cada familia a la semana: las horas por la tarifa por hora "
     "y aplicando el descuento (es un %). Si el descuento está en blanco deja esa celda vacía",
     "horas_semana * tarifa_hora * (1 - descuento_pct/100); descuento vacío -> null", g_semana)
caso(G, "directa",
     "Añade la edad de cada crío en meses cumplidos a fecha 1 de junio de 2025",
     "meses completos entre fecha_nacimiento y 2025-06-01",
     lambda f: [edad_meses(d(x["fecha_nacimiento"]), date(2025, 6, 1)) for x in f])
caso(G, "indirecta",
     "hazme un grafico de barras con cuantos niños empezaron cada dia de la semana (lunes, martes...)",
     "nombre del día de la semana de fecha_ingreso, en español y minúsculas",
     lambda f: [DIAS[d(x["fecha_ingreso"]).weekday()] for x in f])
caso(G, "indirecta",
     "¿Qué peque entró más mayor? Ordénamelos según los días de vida que tenían el día que entraron a la guarde",
     "días entre fecha_nacimiento y fecha_ingreso",
     lambda f: [(d(x["fecha_ingreso"]) - d(x["fecha_nacimiento"])).days for x in f])
caso(G, "innecesaria", "cuantos niños hay en cada aula?",
     "conteo de filas agrupando por aula; no hace falta columna nueva")
caso(G, "imposible", "Dime el peso medio de los niños de cada aula, porfa",
     "no hay ninguna columna de peso")

# ---- astillero.csv
A = "astillero.csv"


def a_benef(x):
    return n(x["Precio contrato €"]) - n(x["Coste material €"]) - n(x["Horas mano de obra"]) * n(x["Tarifa hora €"])


caso(A, "directa",
     "Saca el beneficio de cada barco: lo que paga el cliente menos el material y menos la mano de obra (horas x tarifa)",
     "Precio contrato € - Coste material € - Horas mano de obra * Tarifa hora €",
     lambda f: [a_benef(x) for x in f])
caso(A, "directa",
     "quiero una col. con el margen en % sobre el precio de contrato (0 a 100, con 1 decimal). "
     "El margen es precio menos material menos horas por tarifa",
     "(Precio - material - horas*tarifa) / Precio * 100, redondeado a 1 decimal",
     lambda f: [r(a_benef(x) / n(x["Precio contrato €"]) * 100, 1) for x in f])
caso(A, "indirecta",
     "¿que casco tardamos mas en construir? ordenalos de mas a menos dias de obra",
     "días entre Fecha inicio y Fecha entrega",
     lambda f: [(d(x["Fecha entrega"]) - d(x["Fecha inicio"])).days for x in f])
caso(A, "indirecta",
     "Compara los barcos por lo que nos pagan por cada metro de eslora, a ver cuál sale mejor",
     "Precio contrato € / Eslora (m)",
     lambda f: [n(x["Precio contrato €"]) / n(x["Eslora (m)"]) for x in f])
caso(A, "imposible",
     "¿Cuál es el barco más pesado? Quiero el desplazamiento en toneladas de cada uno",
     "no hay peso ni desplazamiento en el CSV")

# ---- estudio_grabacion.csv
E = "estudio_grabacion.csv"


def e_fact(x):
    mins = hm(x["end_time"]) - hm(x["start_time"])
    return mins / 60 * n(x["rate_per_hour"]) + n(x["engineer_fee"])


caso(E, "directa",
     "Necesito lo que hay que facturar en cada sesión: las horas de estudio (de inicio a fin) por la tarifa "
     "por hora, más lo del técnico",
     "(end_time - start_time en horas) * rate_per_hour + engineer_fee",
     lambda f: [e_fact(x) for x in f])
caso(E, "directa",
     "añade el coste por pista grabada: lo facturado (horas x tarifa + técnico) dividido entre las pistas. "
     "Si no se grabó ninguna pista deja vacío",
     "((end-start)/60*rate_per_hour + engineer_fee) / tracks_recorded; tracks 0 -> null",
     lambda f: [div(e_fact(x), n(x["tracks_recorded"])) for x in f])
caso(E, "indirecta",
     "Compara cuántas sesiones son de mañana y cuántas de tarde. De mañana = empieza antes de las 14:00, "
     "de tarde = a las 14:00 o más tarde. Usa las etiquetas 'mañana' y 'tarde'",
     "'mañana' si start_time < 14:00, si no 'tarde'",
     lambda f: ["mañana" if hm(x["start_time"]) < 14 * 60 else "tarde" for x in f])
caso(E, "innecesaria", "cuanto se ha llevado el tecnico en total por cada artista?",
     "suma de engineer_fee agrupando por artist")

# ---- centro_buceo.csv
B = "centro_buceo.csv"


def b_sac(x):
    bar = n(x["presion_ini_bar"]) - n(x["presion_fin_bar"])
    dur = n(x["duracion_min"])
    if dur == 0:
        return None
    return r(bar * n(x["volumen_botella_l"]) / dur / (n(x["prof_max_m"]) / 10 + 1), 1)


caso(B, "directa",
     "Calcúlame el SAC (consumo de aire en superficie) de cada inmersión en litros/min: bares gastados x volumen "
     "de la botella / minutos / (profundidad máx/10 + 1). Redondea a 1 decimal",
     "(presion_ini - presion_fin) * volumen / duracion / (prof_max/10 + 1), 1 decimal; duración 0 -> null",
     lambda f: [b_sac(x) for x in f])
caso(B, "indirecta", "un grafico de barras con los bares que gastó cada buceador",
     "presion_ini_bar - presion_fin_bar",
     lambda f: [n(x["presion_ini_bar"]) - n(x["presion_fin_bar"]) for x in f])
caso(B, "directa", "pasa la temperatura del agua a grados Fahrenheit (F = C·9/5 + 32)",
     "temp_agua_c * 9/5 + 32; vacío -> null",
     lambda f: [None if n(x["temp_agua_c"]) is None else n(x["temp_agua_c"]) * 9 / 5 + 32 for x in f])
caso(B, "innecesaria", "profundidad media por nivel de certificación",
     "media de prof_max_m agrupando por certificacion")
caso(B, "imposible",
     "Quiero saber si los buceadores más mayores consumen más aire, ¿cuántos años tiene cada uno?",
     "no hay edad ni fecha de nacimiento")

# ---- queseria.csv
Q = "queseria.csv"
caso(Q, "directa",
     "añade la fecha en que cada lote acaba de curarse (fecha de elaboración + días de curación), formato AAAA-MM-DD",
     "fecha_elaboracion + dias_curacion días, como texto ISO",
     lambda f: [(d(x["fecha_elaboracion"]) + timedelta(days=int(n(x["dias_curacion"])))).isoformat() for x in f])
caso(Q, "indirecta",
     "¿Qué lote nos va a dar más dinero? Ordénalos por ingreso previsto = kilos que quedan tras la merma × precio/kg",
     "kg_obtenidos * (1 - merma_pct/100) * precio_kg",
     lambda f: [n(x["kg_obtenidos"]) * (1 - n(x["merma_pct"]) / 100) * n(x["precio_kg"]) for x in f])
caso(Q, "indirecta",
     "grafico de cuantos lotes elaboramos cada mes, con el nombre del mes en español y en minúsculas",
     "nombre del mes de fecha_elaboracion en español, minúsculas",
     lambda f: [MESES[d(x["fecha_elaboracion"]).month - 1] for x in f])
caso(Q, "innecesaria", "dime cuantos litros de leche hacen falta por kilo de queso en cada lote",
     "ya existe la columna rendimiento_l_kg")
caso(Q, "imposible", "Calcula el beneficio neto de cada lote",
     "no hay costes (ni de leche ni de producción)")

# ---- catering_aereo.csv
K = "catering_aereo.csv"
caso(K, "directa",
     "porcentaje de pasajeros que comieron en cada vuelo (comidas servidas / pasajeros), de 0 a 100 redondeado "
     "a 1 decimal. Si no hubo pasajeros, vacío",
     "Comidas servidas / Pasajeros * 100, 1 decimal; Pasajeros 0 -> null",
     lambda f: [r(div(n(x["Comidas servidas"]), n(x["Pasajeros"])) * 100, 1)
                if n(x["Pasajeros"]) else None for x in f])
caso(K, "indirecta",
     "Ranking de vuelos por lo que le facturamos a la aerolínea con el IVA incluido. Se cobra por comida CARGADA, "
     "al precio unitario aerolínea, más el IVA de su columna. Con 2 decimales",
     "Comidas cargadas * Precio unitario aerolínea * (1 + IVA %/100), 2 decimales",
     lambda f: [r(n(x["Comidas cargadas"]) * n(x["Precio unitario aerolínea"]) * (1 + n(x["IVA %"]) / 100), 2)
                for x in f])
caso(K, "directa",
     "Mete una columna 'revisar' que sea sí cuando sobraron más de 10 comidas (cargadas menos servidas) y además "
     "el coste unitario es mayor de 4 €; si no, no",
     "(Comidas cargadas - Comidas servidas > 10) and (Coste unitario > 4) -> true/false",
     lambda f: [(n(x["Comidas cargadas"]) - n(x["Comidas servidas"]) > 10) and n(x["Coste unitario"]) > 4
                for x in f])
caso(K, "innecesaria", "total de pasajeros por dia",
     "suma de Pasajeros agrupando por Fecha")
caso(K, "imposible", "¿Cuántos minutos de retraso tuvo cada vuelo?",
     "no hay horas programadas ni reales de vuelo")

# ---- parque_bomberos.csv
F = "parque_bomberos.csv"


def f_pct_agua(f):
    tot = sum(n(x["litros_agua"]) for x in f)
    return [r(n(x["litros_agua"]) / tot * 100, 2) for x in f]


caso(F, "directa",
     "qué porcentaje del agua total gastó cada salida? ponlo en una columna de 0 a 100 con 2 decimales",
     "litros_agua / suma(litros_agua) * 100, 2 decimales", f_pct_agua)
caso(F, "indirecta",
     "¿Qué salidas tardaron más de 10 minutos en llegar desde el aviso? márcalas con sí/no",
     "(hora_llegada - hora_aviso en minutos) > 10 -> true/false",
     lambda f: [hm(x["hora_llegada"]) - hm(x["hora_aviso"]) > 10 for x in f])
caso(F, "directa",
     "duración total de cada intervención en horas, desde el aviso hasta que se acabó, con 2 decimales",
     "(hora_fin - hora_aviso) en minutos / 60, 2 decimales",
     lambda f: [r((hm(x["hora_fin"]) - hm(x["hora_aviso"])) / 60, 2) for x in f])
caso(F, "indirecta",
     "comparativa de litros de agua por bombero en cada salida",
     "litros_agua / dotacion",
     lambda f: [n(x["litros_agua"]) / n(x["dotacion"]) for x in f])

# ---- perrera.csv
P = "perrera.csv"
caso(P, "directa",
     "dias que pasó cada perro con nosotros hasta que lo adoptaron; los que siguen aqui dejalos en blanco",
     "fecha_adopcion - fecha_entrada en días; sin adopción -> null",
     lambda f: [None if d(x["fecha_adopcion"]) is None else (d(x["fecha_adopcion"]) - d(x["fecha_entrada"])).days
                for x in f])
caso(P, "indirecta",
     "¿Qué perro nos sale más caro de pienso al mes? Cuenta meses de 30 días (la ración está en gramos al día)",
     "racion_g_dia / 1000 * 30 * coste_pienso_eur_kg",
     lambda f: [n(x["racion_g_dia"]) / 1000 * 30 * n(x["coste_pienso_eur_kg"]) for x in f])
caso(P, "directa",
     "Clasificalos por tamaño: 'pequeño' si pesa menos de 10 kg, 'mediano' de 10 a menos de 25 kg y 'grande' "
     "si pesa 25 o más",
     "peso_kg < 10 -> pequeño; 10 <= peso < 25 -> mediano; >= 25 -> grande",
     lambda f: ["pequeño" if n(x["peso_kg"]) < 10 else "mediano" if n(x["peso_kg"]) < 25 else "grande" for x in f])
caso(P, "innecesaria", "cuántos perros tenemos sin vacunar?",
     "contar filas con vacunado = no")
caso(P, "imposible", "Haz un ranking de cuántas veces se ha sacado a pasear a cada perro este mes",
     "no hay registro de paseos")

# ---- invernadero.csv
I = "invernadero.csv"
caso(I, "indirecta",
     "Que sector rinde mas? comparalos por kilos producidos por metro cuadrado",
     "Producción kg / Superficie m²; producción vacía -> null",
     lambda f: [div(n(x["Producción kg"]), n(x["Superficie m²"])) for x in f])
caso(I, "directa",
     "Añade la facturación de cada sector: producción por precio por kilo. Si no hay producción apuntada pon 0",
     "Producción kg * Precio €/kg; producción vacía -> 0",
     lambda f: [(n(x["Producción kg"]) or 0) * n(x["Precio €/kg"]) for x in f])
caso(I, "innecesaria", "kilos totales por cultivo",
     "suma de Producción kg agrupando por Cultivo")

# ---- torneo_ajedrez.csv
T = "torneo_ajedrez.csv"


def t_var(x):
    return n(x["elo_final"]) - n(x["elo_inicial"])


def t_mejora(f):
    vs = [t_var(x) for x in f]
    m = sum(vs) / len(vs)
    return [v > m for v in vs]


caso(T, "directa",
     "porcentaje de puntos sacados sobre partidas jugadas, de 0 a 100 con 1 decimal. si alguien no jugó, vacío",
     "puntos / partidas * 100, 1 decimal; partidas 0 -> null",
     lambda f: [None if n(x["partidas"]) == 0 else r(n(x["puntos"]) / n(x["partidas"]) * 100, 1) for x in f])
caso(T, "innecesaria", "Pásame la clasificación final del torneo ordenada por puntos",
     "ordenar por la columna puntos, que ya existe")
caso(T, "indirecta",
     "¿Quiénes subieron de elo más que la media del torneo? (media de la diferencia final - inicial de todos los "
     "jugadores, incluido el que se retiró). Sí/no por jugador",
     "(elo_final - elo_inicial) > media de esa diferencia en las 8 filas -> true/false", t_mejora)
caso(T, "directa",
     "Pon una categoría según el elo final: 'aficionado' por debajo de 1800, 'experto' de 1800 a 2199 y "
     "'maestro' de 2200 en adelante",
     "elo_final < 1800 aficionado; 1800-2199 experto; >= 2200 maestro",
     lambda f: ["aficionado" if n(x["elo_final"]) < 1800 else "experto" if n(x["elo_final"]) < 2200 else "maestro"
                for x in f])
caso(T, "directa",
     "columna con el mejor elo de cada jugador en el torneo, o sea el mayor entre el inicial y el final",
     "max(elo_inicial, elo_final)",
     lambda f: [max(n(x["elo_inicial"]), n(x["elo_final"])) for x in f])
caso(T, "imposible", "Que porcentaje de victorias tiene cada uno jugando con blancas?",
     "no se registra el color con el que juega cada partida")
caso(T, "indirecta",
     "grafico de dispersion de la edad de cada jugador (años cumplidos a 1 de mayo de 2025) contra sus puntos",
     "años cumplidos entre fecha_nacimiento y 2025-05-01",
     lambda f: [edad_anios(d(x["fecha_nacimiento"]), date(2025, 5, 1)) for x in f])

# ---- agencia_traduccion.csv
R = "agencia_traduccion.csv"
caso(R, "directa",
     "precio final de cada encargo: palabras x tarifa, y si es urgente súmale un 25 %. Redondea a 2 decimales",
     "palabras * tarifa €/palabra * (1.25 si urgente = si, 1 si no), 2 decimales",
     lambda f: [r(n(x["palabras"]) * n(x["tarifa €/palabra"]) * (1.25 if x["urgente"] == "si" else 1), 2)
                for x in f])
caso(R, "directa",
     "Necesito la comision del agente en euros, calculada sobre el importe sin recargo de urgencia "
     "(palabras por tarifa)",
     "palabras * tarifa €/palabra * comisión agente %/100",
     lambda f: [n(x["palabras"]) * n(x["tarifa €/palabra"]) * n(x["comisión agente %"]) / 100 for x in f])
caso(R, "indirecta",
     "¿Qué encargos fueron más productivos? Compáralos por palabras por día entre la fecha de encargo y la de "
     "entrega; si se entregó el mismo día déjalo vacío",
     "palabras / (fecha entrega - fecha encargo en días); 0 días -> null",
     lambda f: [div(n(x["palabras"]), (d(x["fecha entrega"]) - d(x["fecha encargo"])).days) for x in f])
caso(R, "directa",
     "añade el trimestre de la fecha de entrega, con formato T1, T2, T3 o T4",
     "'T' + trimestre (1-4) de fecha entrega",
     lambda f: [f"T{(d(x['fecha entrega']).month - 1) // 3 + 1}" for x in f])
caso(R, "innecesaria", "cuantas palabras hemos traducido en total a cada idioma de destino?",
     "suma de palabras agrupando por idioma destino")

# ---- observatorio.csv
O = "observatorio.csv"


def o_brillo(f):
    ms = [n(x["magnitud_aparente"]) for x in f]
    m = sum(ms) / len(ms)
    return [v < m for v in ms]


caso(O, "innecesaria", "¿cuánto tiempo total de exposición, en segundos, tiene cada objeto?",
     "ya existe tiempo_total_s")
caso(O, "directa",
     "Pon la distancia en parsecs (1 pc = 3,26156 años luz) con 2 decimales",
     "distancia_al / 3.26156, 2 decimales",
     lambda f: [r(n(x["distancia_al"]) / 3.26156, 2) for x in f])
caso(O, "indirecta",
     "ordena las sesiones por lo que duraron en minutos. ojo: si la hora de fin es menor que la de inicio es "
     "que pasó la medianoche",
     "(hora_fin - hora_inicio) en minutos, sumando 1440 si es negativo",
     lambda f: [(hm(x["hora_fin"]) - hm(x["hora_inicio"])) % 1440 for x in f])
caso(O, "directa",
     "dia de la semana en que se observó cada objeto (en español y en minúsculas)",
     "nombre del día de la semana de fecha_obs",
     lambda f: [DIAS[d(x["fecha_obs"]).weekday()] for x in f])
caso(O, "indirecta",
     "¿Qué objetos son más brillantes que la media? Ojo, más brillante = magnitud aparente más baja. Sí/no",
     "magnitud_aparente < media de magnitud_aparente -> true/false", o_brillo)
caso(O, "imposible", "Calcula la masa de cada objeto en masas solares",
     "no hay datos de masa ni con qué estimarla")


# ---------------------------------------------------------------- salida
def main():
    datos = {}
    salida = []
    for i, (csv_, tipo, pet, fn, nota) in enumerate(CASOS, 1):
        if csv_ not in datos:
            datos[csv_] = leer(csv_)
        filas = datos[csv_]
        esperado = None
        if tipo in ("directa", "indirecta"):
            vals = [limpio(v) for v in fn(filas)]
            assert len(vals) == len(filas), (i, csv_)
            esperado = {"valores": vals, "tolerancia_relativa": 0.001}
        else:
            assert fn is None
        salida.append({"id": f"c{i:02d}", "csv": csv_, "peticion": pet, "tipo": tipo,
                       "esperado": esperado, "nota": nota})
    with open(os.path.join(DIR, "casos.json"), "w", encoding="utf-8") as f:
        json.dump(salida, f, ensure_ascii=False, indent=2)
        f.write("\n")
    from collections import Counter
    print("casos:", len(salida), dict(Counter(c["tipo"] for c in salida)))
    print("por csv:", dict(Counter(c["csv"] for c in salida)))
    for a in AVISOS:
        print("AVISO", a)


if __name__ == "__main__":
    main()
