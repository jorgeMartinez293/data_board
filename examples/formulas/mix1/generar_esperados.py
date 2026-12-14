"""Calcula los esperados de todos los casos del banco mix1 leyendo los CSV y escribe casos.json.

Uso: python3 generar_esperados.py   (después de generar_csv.py)
"""
import csv
import json
import os
from datetime import date, timedelta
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


def minutos(hhmm):
    if not hhmm:
        return None
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def red(x, n, ctx=""):
    """Redondeo mitad hacia arriba; avisa si cae en una mitad exacta."""
    if x is None:
        return None
    d = Decimal(repr(x))
    q = Decimal(1).scaleb(-n)
    resto = (d / q) - (d / q).to_integral_value(rounding="ROUND_FLOOR")
    if resto == Decimal("0.5"):
        AVISOS.append(f"mitad exacta en {ctx}: {x}")
    v = float(d.quantize(q, rounding=ROUND_HALF_UP))
    return int(v) if n == 0 else v


def media(vals):
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals)


MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
         "septiembre", "octubre", "noviembre", "diciembre"]


def edad(nac, ref):
    return ref.year - nac.year - ((ref.month, ref.day) < (nac.month, nac.day))


# ---------------------------------------------------------------- cálculos
def apic_ingresos(R):
    return [num(r["kg_miel"]) * num(r["precio_kg (€)"]) for r in R]


def apic_kg_cuadro(R):
    out = []
    for r in R:
        c = num(r["cuadros"])
        out.append(None if not c else red(num(r["kg_miel"]) / c, 2, "apic_kg_cuadro"))
    return out


def apic_miel_cera(R):
    out = []
    for r in R:
        a, b = num(r["kg_miel"]), num(r["kg_cera"])
        out.append(None if a is None or b is None else a + b)
    return out


def herr_lejos(R):
    return ["lejos" if num(r["Km desplazamiento"]) > 30 else "cerca" for r in R]


def herr_iva(R):
    return [red(num(r["Total factura"]) * 1.21, 2, "herr_iva") for r in R]


def herr_herraduras(R):
    return [num(r["Nº herraduras"]) * num(r["Precio/herradura"]) for r in R]


def esc_metros(R):
    return [num(r["longitud_m"]) * num(r["intentos"]) for r in R]


def esc_vs_media(R):
    m = media([num(r["longitud_m"]) for r in R])
    return ["por encima" if num(r["longitud_m"]) > m else "por debajo" for r in R]


def obs_minutos(R):
    return [minutos(r["hora_fin"]) - minutos(r["hora_inicio"]) for r in R]


def reg_dias(R):
    out = []
    for r in R:
        a, b = fecha(r["fecha_entrada"]), fecha(r["fecha_resolucion"])
        out.append(None if b is None else (b - a).days)
    return out


def reg_mes(R):
    return [MESES[fecha(r["fecha_entrada"]).month - 1] for r in R]


def pet_pct_ganados(R):
    return [num(r["PG"]) / num(r["PJ"]) * 100 for r in R]


def vend_kg_ha(R):
    out = []
    for r in R:
        kg, ha = num(r["kg uva"]), num(r["superficie (ha)"])
        out.append(None if kg is None or not ha else kg / ha)
    return out


def vend_ingresos(R):
    out = []
    for r in R:
        kg = num(r["kg uva"])
        out.append(None if kg is None else kg * num(r["€/kg"]))
    return out


def vend_pago(R):
    return [(fecha(r["fecha_vendimia"]) + timedelta(days=30)).isoformat() for r in R]


def tel_pct_total(R):
    tot = sum(num(r["passengers"]) for r in R)
    return [red(num(r["passengers"]) / tot * 100, 1, "tel_pct_total") for r in R]


def tel_variacion(R):
    out = [None]
    for i in range(1, len(R)):
        out.append(num(R[i]["passengers"]) - num(R[i - 1]["passengers"]))
    return out


def tel_acumulado(R):
    out, s = [], 0.0
    for r in R:
        s += num(r["revenue_eur"])
        out.append(s)
    return out


def rest_m2(R):
    return [num(r["Ancho cm"]) * num(r["Alto cm"]) / 10000 for r in R]


def rest_lado_mayor(R):
    return [max(num(r["Ancho cm"]), num(r["Alto cm"])) for r in R]


def rest_coste(R):
    return [num(r["Horas trabajo"]) * num(r["Tarifa €/h"]) for r in R]


def suelo_humedad(R):
    out = []
    for r in R:
        h, s = num(r["Peso húmedo (g)"]), num(r["Peso seco (g)"])
        out.append(None if not s else (h - s) / s * 100)
    return out


def suelo_tramo(R):
    out = []
    for r in R:
        p = num(r["pH"])
        out.append("ácido" if p < 6.5 else ("básico" if p > 7.5 else "neutro"))
    return out


def esc_room_por_jugador(R):
    return [red(num(r["precio_total"]) / num(r["jugadores"]), 2, "por_jugador") for r in R]


def esc_room_descuento(R):
    return [num(r["precio_total"]) * 0.9 if num(r["jugadores"]) >= 6 else num(r["precio_total"]) for r in R]


def esc_room_duracion(R):
    return [minutos(r["hora_salida"]) - minutos(r["hora_entrada"]) for r in R]


CARRERA = date(2026, 10, 18)


def trail_edad(R):
    return [edad(fecha(r["fecha_nac"]), CARRERA) for r in R]


def trail_nombre(R):
    return [f'{r["apellido"]}, {r["nombre"]}' for r in R]


def trail_ritmo(R):
    out = []
    for r in R:
        t = minutos(r["tiempo"])
        out.append(None if t is None else t / num(r["distancia_km"]))
    return out


# ------------------------------------------------------------ escalares
def c_apic_total_dinero(R):
    return sum(apic_ingresos(R))


def c_herr_pct_4(R):
    return sum(1 for r in R if num(r["Nº herraduras"]) == 4) / len(R) * 100


def c_esc_pct_encadenadas(R):
    return sum(1 for r in R if r["encadenada"] == "si") / len(R) * 100


def c_esc_media_norte(R):
    return media([num(r["intentos"]) for r in R if r["sector"] == "Cara Norte"])


def c_obs_total_min(R):
    return sum(obs_minutos(R))


def c_reg_tasas_centro(R):
    return sum(num(r["tasa_eur"]) for r in R if r["oficina"] == "Centro")


def c_reg_febrero(R):
    return sum(1 for r in R if fecha(r["fecha_entrada"]).month == 2)


def c_reg_media_dias(R):
    return media(reg_dias(R))


def c_pet_dif(R):
    d = {r["Equipo"]: num(r["Puntos a favor"]) for r in R}
    return d["Los Boliches"] - d["La Bocha"]


def c_vend_garnacha(R):
    g = [r for r in R if r["variedad"] == "Garnacha"]
    return sum(num(r["kg uva"]) for r in g) / sum(num(r["superficie (ha)"]) for r in g)


def c_tel_dias_incid(R):
    return sum(1 for r in R if num(r["incidents"]) >= 1 and num(r["downtime_min"]) > 10)


def c_tel_eur_pasajero(R):
    return sum(num(r["revenue_eur"]) for r in R) / sum(num(r["passengers"]) for r in R)


def c_rest_horas_pre1700(R):
    return media([num(r["Horas trabajo"]) for r in R if num(r["Año obra"]) < 1700])


def c_suelo_mo(R):
    return media([num(r["MO %"]) for r in R])


def c_escroom_pct(R):
    return sum(1 for r in R if r["escapó"] == "sí") / len(R) * 100


def c_trail_media_42(R):
    return media([minutos(r["tiempo"]) for r in R if num(r["distancia_km"]) == 42])


# ------------------------------------------------------------------ casos
# (csv, peticion, tipo, funcion o None, nota)
CASOS = [
    ("teleferico.csv", "necesito saber cuantos dias hubo alguna incidencia Y ademas mas de 10 minutos parado", "calculo", c_tel_dias_incid,
     "contar filas con incidents >= 1 y downtime_min > 10"),
    ("escape_room.csv", "Hazme un gráfico con cuántos grupos han pasado por cada sala", "innecesaria", None,
     "conteo de filas por sala, columna existente"),
    ("trail.csv", "Ponme una columna con la edad que tenía cada corredor el día de la carrera, que fue el 18 de octubre de 2026", "directa", trail_edad,
     "años cumplidos entre fecha_nac y 2026-10-18"),
    ("herrador.csv", "¿Qué herrador del equipo hizo más trabajos este trimestre?", "imposible", None,
     "no hay columna de herrador/empleado"),
    ("vendimia.csv", "quiero un grafico con el dinero que me da cada parcela (kilos x precio)", "indirecta", vend_ingresos,
     "kg uva * €/kg; P4 sin kilos -> null"),
    ("registro_civil.csv", "añademe una columna con los dias que tardo en resolverse cada expediente", "directa", reg_dias,
     "fecha_resolucion - fecha_entrada en días; sin resolución -> null"),
    ("liga_petanca.csv", "¿Cuántos puntos a favor más lleva Los Boliches que La Bocha?", "calculo", c_pet_dif,
     "Puntos a favor de Los Boliches - Puntos a favor de La Bocha"),
    ("observatorio.csv", "Agrega una columna con los minutos que estuvimos observando cada objeto", "directa", obs_minutos,
     "hora_fin - hora_inicio en minutos"),
    ("muestras_suelo.csv", "Saca la media de materia orgánica de todas las muestras", "calculo", c_suelo_mo,
     "media de MO % ignorando el vacío de S-104"),
    ("apicultura.csv", "¿Cuántas abejas tiene de media cada colmena?", "imposible", None,
     "no hay dato de número de abejas"),
    ("escalada.csv", "Haz un gráfico de barras con los metros que he subido en cada vía sumando todos los intentos (largo de la vía por nº de intentos)", "indirecta", esc_metros,
     "longitud_m * intentos"),
    ("restauracion.csv", "Pon una columna con la superficie de cada cuadro en metros cuadrados", "directa", rest_m2,
     "Ancho cm * Alto cm / 10000"),
    ("vendimia.csv", "compara los kilos de uva que tengo de cada variedad en un grafico de barras", "innecesaria", None,
     "suma de kg uva por variedad, columnas existentes"),
    ("escape_room.csv", "¿Qué porcentaje de grupos consiguió escapar?", "calculo", c_escroom_pct,
     "filas con escapó = sí / total * 100"),
    ("herrador.csv", "Añade una columna que ponga \"lejos\" si el desplazamiento es de más de 30 km y \"cerca\" si no", "directa", herr_lejos,
     "Km desplazamiento > 30 -> lejos, si no cerca"),
    ("teleferico.csv", "Quiero ver en un gráfico cómo va subiendo la recaudación acumulada día a día durante la semana", "indirecta", tel_acumulado,
     "suma acumulada de revenue_eur"),
    ("restauracion.csv", "¿Cuánto vale cada cuadro según la tasación después de restaurarlo?", "imposible", None,
     "no hay datos de tasación"),
    ("muestras_suelo.csv", "Calcula en una columna nueva el % de humedad de cada muestra sobre peso seco: (húmedo - seco) / seco x 100", "directa", suelo_humedad,
     "(Peso húmedo - Peso seco) / Peso seco * 100; seco = 0 -> null"),
    ("liga_petanca.csv", "Ordena los equipos por porcentaje de partidas ganadas, de mayor a menor", "indirecta", pet_pct_ganados,
     "PG / PJ * 100 por equipo"),
    ("observatorio.csv", "cuantos minutos de observacion llevamos en total entre todos los objetos?", "calculo", c_obs_total_min,
     "suma de (hora_fin - hora_inicio) en minutos"),
    ("registro_civil.csv", "Grafico con la tasa total recaudada en cada oficina porfa", "innecesaria", None,
     "suma de tasa_eur por oficina"),
    ("trail.csv", "¿En qué posición quedó cada corredor en la edición del año pasado?", "imposible", None,
     "no hay datos de otras ediciones"),
    ("apicultura.csv", "Mete una columna con los kilos de miel por cuadro, redondeado a 2 decimales", "directa", apic_kg_cuadro,
     "kg_miel / cuadros redondeado a 2; cuadros = 0 -> null"),
    ("escalada.csv", "Qué % de las vías tengo encadenadas?", "calculo", c_esc_pct_encadenadas,
     "filas con encadenada = si / total * 100"),
    ("escape_room.csv", "Haz una comparativa en gráfico de lo que duró cada partida en minutos", "indirecta", esc_room_duracion,
     "hora_salida - hora_entrada en minutos"),
    ("registro_civil.csv", "¿Cuál es la edad media de los solicitantes?", "imposible", None,
     "no hay edades ni fechas de nacimiento"),
    ("herrador.csv", "Necesito el total de cada factura con IVA del 21%, con dos decimales", "directa", herr_iva,
     "Total factura * 1.21 redondeado a 2"),
    ("vendimia.csv", "¿cuántos kilos por hectárea sacamos de garnacha en conjunto? (kilos totales entre hectáreas totales)", "calculo", c_vend_garnacha,
     "suma kg uva Garnacha / suma superficie Garnacha"),
    ("teleferico.csv", "añade el % que representa cada día sobre el total de pasajeros de la semana, con 1 decimal", "directa", tel_pct_total,
     "passengers / suma(passengers) * 100 redondeado a 1"),
    ("liga_petanca.csv", "Gráfico de barras con los puntos de clasificación de cada equipo", "innecesaria", None,
     "columna Pts existente"),
    ("muestras_suelo.csv", "Haz un gráfico que cuente cuántas muestras salen ácidas (pH menor de 6.5), neutras (de 6.5 a 7.5) o básicas (más de 7.5); etiquétalas como ácido, neutro o básico", "indirecta", suelo_tramo,
     "pH < 6.5 ácido, 6.5-7.5 neutro, > 7.5 básico"),
    ("restauracion.csv", "Media de horas de trabajo en las obras anteriores a 1700", "calculo", c_rest_horas_pre1700,
     "media de Horas trabajo con Año obra < 1700"),
    ("escalada.csv", "¿Quién es el escalador del grupo que más vías ha encadenado?", "imposible", None,
     "no hay columna de escalador"),
    ("trail.csv", "Añade una columna con el nombre completo en formato \"Apellido, Nombre\" (ej. Ferrer, Lucía)", "directa", trail_nombre,
     "apellido + ', ' + nombre"),
    ("apicultura.csv", "Hazme un ranking de colmenas según la producción total, sumando miel y cera", "indirecta", apic_miel_cera,
     "kg_miel + kg_cera; C-04 sin cera -> null"),
    ("registro_civil.csv", "Cuánto se ha recaudado en tasas en la oficina Centro?", "calculo", c_reg_tasas_centro,
     "suma tasa_eur con oficina = Centro"),
    ("observatorio.csv", "Gráfico con la magnitud de cada objeto pero solo las nebulosas", "innecesaria", None,
     "filtrar tipo = nebulosa y mostrar magnitud"),
    ("vendimia.csv", "Pon una columna con la fecha límite de pago, que son 30 días después de la vendimia de cada parcela", "directa", vend_pago,
     "fecha_vendimia + 30 días"),
    ("teleferico.csv", "¿Cuánto beneficio neto hicimos la semana restando lo que se gastó de luz?", "imposible", None,
     "no hay datos de gasto eléctrico ni costes"),
    ("herrador.csv", "compara por cliente cuanto se cobro solo de herraduras, sin contar el desplazamiento", "indirecta", herr_herraduras,
     "Nº herraduras * Precio/herradura por fila"),
    ("trail.csv", "tiempo medio en minutos de los que corrieron la de 42 km (sin contar los que no tienen tiempo)", "calculo", c_trail_media_42,
     "media de tiempo (HH:MM -> minutos) con distancia_km = 42"),
    ("liga_petanca.csv", "¿Qué jugador ha metido más puntos en toda la liga?", "imposible", None,
     "no hay datos por jugador"),
    ("restauracion.csv", "Añade una columna con el lado mayor de cada cuadro en cm (el ancho o el alto, el que sea más grande)", "directa", rest_lado_mayor,
     "max(Ancho cm, Alto cm)"),
    ("muestras_suelo.csv", "compárame el pH medio de cada finca", "innecesaria", None,
     "media de pH por Finca"),
    ("teleferico.csv", "Pon una columna con la diferencia de viajeros respecto al día anterior", "directa", tel_variacion,
     "passengers - passengers del día anterior; primera fila null"),
    ("escalada.csv", "media de intentos en las vías de la Cara Norte", "calculo", c_esc_media_norte,
     "media de intentos con sector = Cara Norte"),
    ("observatorio.csv", "¿Qué temperatura media hubo las noches que observamos?", "imposible", None,
     "no hay temperaturas"),
    ("restauracion.csv", "Quiero un ranking de las obras por lo que cuesta restaurarlas (horas x tarifa)", "indirecta", rest_coste,
     "Horas trabajo * Tarifa €/h"),
    ("registro_civil.csv", "Añade el mes de entrada de cada expediente escrito en letras, en minúscula (enero, febrero...)", "directa", reg_mes,
     "nombre del mes de fecha_entrada en minúsculas"),
    ("apicultura.csv", "¿Cuánto dinero suma toda la miel si vendo cada colmena a su precio?", "calculo", c_apic_total_dinero,
     "suma de kg_miel * precio_kg (€)"),
    ("trail.csv", "barras con el número de corredores en cada distancia", "innecesaria", None,
     "conteo de filas por distancia_km"),
    ("escape_room.csv", "Ponme el precio final con un 10% de descuento para los grupos de 6 o más personas; los demás pagan lo mismo", "directa", esc_room_descuento,
     "precio_total * 0.9 si jugadores >= 6, si no precio_total"),
    ("herrador.csv", "Qué porcentaje de los trabajos fueron de 4 herraduras?", "calculo", c_herr_pct_4,
     "filas con Nº herraduras = 4 / total * 100"),
    ("escalada.csv", "marca en una columna si cada vía es más larga que la media de todas: \"por encima\" o \"por debajo\"", "directa", esc_vs_media,
     "longitud_m > media(longitud_m) -> por encima, si no por debajo"),
    ("trail.csv", "Gráfico con el ritmo de cada corredor en minutos por km", "indirecta", trail_ritmo,
     "minutos de tiempo / distancia_km; sin tiempo -> null"),
    ("apicultura.csv", "kilos de miel por apiario en un gráfico", "innecesaria", None,
     "suma de kg_miel por apiario"),
    ("registro_civil.csv", "cuantos expedientes entraron en febrero?", "calculo", c_reg_febrero,
     "contar filas con mes de fecha_entrada = 2"),
    ("teleferico.csv", "¿Cuántos euros se recaudan de media por pasajero en toda la semana? (recaudación total entre pasajeros totales)", "calculo", c_tel_eur_pasajero,
     "suma revenue_eur / suma passengers"),
    ("registro_civil.csv", "media de dias que tardan en resolverse los expedientes ya resueltos", "calculo", c_reg_media_dias,
     "media de (fecha_resolucion - fecha_entrada) ignorando sin resolver"),
    ("escape_room.csv", "¿Cuál es la puntuación media de satisfacción que nos dieron los clientes?", "imposible", None,
     "no hay puntuaciones de satisfacción"),
]


def limpiar(v):
    if isinstance(v, float):
        return round(v, 10)
    if isinstance(v, list):
        return [limpiar(x) for x in v]
    return v


def main():
    salida = []
    for i, (nom, pet, tipo, fn, nota) in enumerate(CASOS, 1):
        R = leer(nom)
        if tipo in ("directa", "indirecta"):
            vals = fn(R)
            assert len(vals) == len(R), (i, nom, len(vals), len(R))
            esp = {"valores": limpiar(vals), "tolerancia_relativa": TOL}
        elif tipo == "calculo":
            esp = {"valor": limpiar(fn(R)), "tolerancia_relativa": TOL}
        else:
            assert fn is None
            esp = None
        salida.append({"id": f"m{i:02d}", "csv": nom, "peticion": pet, "tipo": tipo,
                       "esperado": esp, "nota": nota})
    with open(os.path.join(DIR, "casos.json"), "w", encoding="utf-8") as f:
        json.dump(salida, f, ensure_ascii=False, indent=2)
        f.write("\n")
    from collections import Counter
    print(len(salida), Counter(c["tipo"] for c in salida))
    for a in AVISOS:
        print("AVISO", a)


if __name__ == "__main__":
    main()
