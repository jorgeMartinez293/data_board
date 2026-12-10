"""Calcula los valores esperados de cada caso a partir de los CSV y escribe casos.json.
Uso: python3 generar_esperados.py   (solo biblioteca estándar)"""
import csv, json, os, datetime as dt
from decimal import Decimal, ROUND_HALF_UP

D = os.path.dirname(os.path.abspath(__file__))

def leer(nombre):
    with open(os.path.join(D, nombre), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def num(v):
    return None if v is None or v.strip() == "" else float(v)

def fecha(v):
    return None if v is None or v.strip() == "" else dt.date.fromisoformat(v)

def r(x, n):
    """Redondeo 'escolar' (mitad hacia arriba), no el bancario de round()."""
    if x is None:
        return None
    return float(Decimal(repr(x)).quantize(Decimal(1).scaleb(-n), rounding=ROUND_HALF_UP))

def div(a, b):
    if a is None or b is None or b == 0:
        return None
    return a / b

def pct(a, b, n):
    """a / b * 100 redondeado a n decimales; null si no se puede dividir."""
    q = div(a, b)
    return None if q is None else r(q * 100, n)

def col(nombre, f):
    return [f(fila) for fila in leer(nombre)]

def media(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs)

def anos_completos(desde, hasta):
    return hasta.year - desde.year - ((hasta.month, hasta.day) < (desde.month, desde.day))

# ---------- columnas auxiliares ----------
fab, tie, res, cos, ene, rh, log, sal = ("fabrica_produccion.csv", "tienda_ventas.csv", "restaurante_mesas.csv",
    "cosechas.csv", "building_energy.csv", "rrhh_empleados.csv", "logistica_envios.csv", "salud_pacientes.csv")

total_unid_tienda = sum(num(f["unidades"]) for f in leer(tie))
rend_cos = col(cos, lambda f: div(num(f["kilos_cosechados"]), num(f["hectáreas"])))
media_rend = media(rend_cos)

def etiqueta_defectos(f):
    u, d = num(f["unidades_producidas"]), num(f["unidades_defectuosas"])
    if u == 0:
        return "sin producción"
    return "alerta" if d > 0.05 * u else "ok"

def nivel(f):
    e = num(f["evaluación"])
    return "alto" if e >= 4 else ("medio" if e == 3 else "bajo")

def trimestre(f):
    return f"T{(fecha(f['date']).month - 1) // 3 + 1}"

def factura(f):
    c, s, p = num(f["kwh_consumed"]), num(f["solar_kwh"]), num(f["price_per_kwh"])
    return None if s is None else r((c - s) * p, 2)

def beneficio_con_desc(f):
    p, c, u, d = num(f["Precio venta"]), num(f["Coste unitario"]), num(f["unidades"]), num(f["descuento_pct"])
    return None if c is None else (p * (1 - d / 100) - c) * u

def dias_entrega(f):
    a, b = fecha(f["fecha_salida"]), fecha(f["fecha_entrega"])
    return None if b is None else (b - a).days

def imc(f):
    p, a = num(f["peso_kg"]), num(f["altura_cm"])
    return None if a is None else r(p / (a / 100) ** 2, 1)

# ---------- casos ----------
# (csv, peticion, tipo, funcion_por_fila | None, nota)
CASOS = [
 # --- fábrica ---
 (fab, "Añade una columna con el porcentaje de piezas defectuosas sobre las producidas, en escala 0-100 y con 2 decimales.",
  "directa", lambda f: pct(num(f["unidades_defectuosas"]), num(f["unidades_producidas"]), 2),
  "unidades_defectuosas / unidades_producidas * 100, redondeado a 2; null si producidas = 0"),
 (fab, "necesito saber cuanto nos cuesta cada pieza buena: el coste de produccion dividido entre las unidades que NO salieron defectuosas. ponlo en una columna nueva con 2 decimales",
  "directa", lambda f: r(div(num(f["coste_produccion"]), num(f["unidades_producidas"]) - num(f["unidades_defectuosas"])), 2),
  "coste_produccion / (unidades_producidas - unidades_defectuosas), 2 decimales; null si el divisor es 0"),
 (fab, "¿Qué turno tiene más coste por hora de máquina? Hazme un gráfico de barras con la media de cada turno.",
  "indirecta", lambda f: div(num(f["coste_produccion"]), num(f["horas_maquina"])),
  "por fila coste_produccion / horas_maquina (luego media por turno); null si horas vacía o 0"),
 (fab, "Grafícame las unidades producidas por línea.", "innecesaria", None,
  "suma de unidades_producidas agrupada por linea; no hace falta columna nueva"),
 (fab, "Calcula el beneficio que nos ha dejado cada lote de producción.", "imposible", None,
  "no hay precios de venta ni ingresos: falta información para el beneficio"),
 (fab, "Clasifica cada registro en una columna 'estado': 'alerta' si las defectuosas superan el 5 % de las unidades producidas, 'ok' si no, y 'sin producción' si ese día no se produjo nada.",
  "directa", etiqueta_defectos,
  "'sin producción' si unidades_producidas = 0; 'alerta' si defectuosas > 0.05*producidas; si no 'ok'"),
 # --- tienda ---
 (tie, "Añade una columna con el beneficio de cada venta: precio de venta menos coste, multiplicado por las unidades. No tengas en cuenta el descuento.",
  "directa", lambda f: None if num(f["Coste unitario"]) is None else (num(f["Precio venta"]) - num(f["Coste unitario"])) * num(f["unidades"]),
  "(Precio venta - Coste unitario) * unidades; null si falta el coste"),
 (tie, "calcula el margen en % sobre el precio de venta (de 0 a 100, con 1 decimal)",
  "directa", lambda f: None if num(f["Coste unitario"]) is None else r((num(f["Precio venta"]) - num(f["Coste unitario"])) / num(f["Precio venta"]) * 100, 1),
  "(Precio venta - Coste unitario) / Precio venta * 100, 1 decimal; null si falta el coste"),
 (tie, "Grafícame el beneficio por producto en los dos últimos meses (octubre y noviembre de 2026), teniendo en cuenta el descuento: el precio cobrado es el precio de venta con el descuento aplicado.",
  "indirecta", beneficio_con_desc,
  "por fila (Precio venta*(1-descuento_pct/100) - Coste unitario) * unidades; luego filtrar oct-nov y sumar por producto; null si falta coste"),
 (tie, "Añade una columna 'mes' con el mes de cada venta en formato AAAA-MM (por ejemplo 2026-08).",
  "directa", lambda f: f["fecha"][:7], "texto AAAA-MM extraído de fecha"),
 (tie, "¿Cuántas unidades se vendieron de cada categoría? Ponlo en un gráfico de barras.", "innecesaria", None,
  "suma de unidades por categoria; no hace falta columna nueva"),
 (tie, "Pon una columna con el porcentaje que representa cada venta sobre el total de unidades vendidas (0-100, 2 decimales).",
  "directa", lambda f: r(num(f["unidades"]) / total_unid_tienda * 100, 2),
  "unidades / suma(unidades de todo el CSV) * 100, 2 decimales"),
 (tie, "¿Qué producto tiene más stock disponible ahora mismo? Calcula el stock que queda de cada uno.", "imposible", None,
  "no hay columna de stock ni de entradas de mercancía: falta información"),
 # --- restaurante ---
 (res, "Añade el gasto medio por comensal en cada mesa (importe entre número de comensales), redondeado a 2 decimales.",
  "directa", lambda f: r(div(num(f["importe total"]), num(f["comensales"])), 2),
  "importe total / comensales, 2 decimales; null si comensales = 0"),
 (res, "¿Qué camarero recibe más propina en proporción a lo que factura? Compáralos usando la propina como porcentaje del importe (0-100).",
  "indirecta", lambda f: None if num(f["propina"]) is None else num(f["propina"]) / num(f["importe total"]) * 100,
  "por fila propina / importe total * 100 (luego media por camarero); null si propina vacía"),
 (res, "Haz un gráfico del importe total facturado en cada turno.", "innecesaria", None,
  "suma de 'importe total' por turno; no hace falta columna nueva"),
 (res, "Los importes no llevan IVA. Compárame lo facturado con IVA incluido (10 %) en comidas frente a cenas.",
  "indirecta", lambda f: num(f["importe total"]) * 1.10,
  "por fila importe total * 1.10 (luego suma por turno)"),
 # --- cosechas ---
 (cos, "Calcula el rendimiento de cada parcela en kilos por hectarea.",
  "directa", lambda f: div(num(f["kilos_cosechados"]), num(f["hectáreas"])),
  "kilos_cosechados / hectáreas"),
 (cos, "¿Qué cultivo gasta menos agua por kilo producido? Hazme un ranking (el agua en m³ por kg, tal como viene en los datos).",
  "indirecta", lambda f: div(num(f["agua_m3"]), num(f["kilos_cosechados"])),
  "por fila agua_m3 / kilos_cosechados (luego media por cultivo); null si agua vacía o kilos = 0"),
 (cos, "Añade una columna con la diferencia entre el rendimiento (kg/ha) de cada fila y el rendimiento medio de todas las filas del fichero.",
  "directa", lambda f: div(num(f["kilos_cosechados"]), num(f["hectáreas"])) - media_rend,
  "kilos_cosechados/hectáreas - media de (kilos_cosechados/hectáreas) sobre las 18 filas"),
 (cos, "Calcula el beneficio por hectárea de cada parcela.", "imposible", None,
  "no hay costes de cultivo: solo se pueden calcular ingresos, no beneficio"),
 (cos, "¿Cuántos kilos se cosecharon en total cada año?", "innecesaria", None,
  "suma de kilos_cosechados por año; no hace falta columna nueva"),
 # --- energía ---
 (ene, "Añade una columna con la factura de la luz de cada mes: lo que se consume de la red (consumo menos lo que produce la placa solar) por el precio del kWh. Con 2 decimales.",
  "directa", factura,
  "(kwh_consumed - solar_kwh) * price_per_kwh, 2 decimales; null si solar_kwh vacío"),
 (ene, "Grafica el porcentaje de autoconsumo solar mes a mes de cada edificio (solar sobre consumo, 0-100).",
  "indirecta", lambda f: None if num(f["solar_kwh"]) is None else num(f["solar_kwh"]) / num(f["kwh_consumed"]) * 100,
  "solar_kwh / kwh_consumed * 100; null si solar_kwh vacío"),
 (ene, "Añade una columna con el trimestre de cada fecha, escrito como T1, T2, T3 o T4.",
  "directa", trimestre, "T + ((mes-1)//3 + 1) a partir de date"),
 (ene, "Haz un gráfico de líneas del consumo de cada edificio a lo largo del año.", "innecesaria", None,
  "kwh_consumed por date y building; no hace falta columna nueva"),
 (ene, "Calcula el consumo por empleado de cada edificio.", "imposible", None,
  "no hay número de empleados ni ocupación en el CSV"),
 # --- RR. HH. ---
 (rh, "Haz un gráfico con la antigüedad media de cada departamento, en años completos a 31 de diciembre de 2026.",
  "indirecta", lambda f: anos_completos(fecha(f["fecha_alta"]), dt.date(2026, 12, 31)),
  "años completos entre fecha_alta y 2026-12-31 (luego media por departamento)"),
 (rh, "¿Qué departamento paga mejor por hora trabajada? Usa 52 semanas al año: salario bruto anual entre (horas semanales × 52).",
  "indirecta", lambda f: div(num(f["salario_bruto_anual"]), num(f["horas_semanales"]) * 52),
  "salario_bruto_anual / (horas_semanales*52); null si horas_semanales = 0"),
 (rh, "Añade una columna 'nivel' según la evaluacion: 'alto' si es 4 o más, 'medio' si es 3 y 'bajo' si es menor que 3.",
  "directa", nivel, "evaluación >= 4 -> alto; == 3 -> medio; < 3 -> bajo"),
 (rh, "Grafica cuántas personas se incorporaron a la empresa cada año.",
  "indirecta", lambda f: fecha(f["fecha_alta"]).year,
  "año (entero) de fecha_alta; luego contar por año"),
 (rh, "¿Cuánto cobra cada empleado neto al mes?", "imposible", None,
  "faltan retenciones de IRPF y cotizaciones: no se puede pasar de bruto a neto"),
 # --- logística ---
 (log, "Añade una columna con los días que tardó cada envío en entregarse.",
  "directa", dias_entrega, "fecha_entrega - fecha_salida en días; null si fecha_entrega vacía"),
 (log, "¿Qué ruta (origen-destino) sale más cara por kilo transportado? Haz un gráfico de barras.",
  "indirecta", lambda f: div(num(f["coste_transporte"]), num(f["peso_kg"])),
  "por fila coste_transporte / peso_kg (luego media por origen-destino)"),
 (log, "Compara qué rutas gastan más gasoil cada 100 km (litros por cada 100 km, con 1 decimal).",
  "indirecta", lambda f: pct(num(f["Litros combustible"]), num(f["km"]), 1),
  "Litros combustible / km * 100, 1 decimal; null si km = 0"),
 (log, "¿Cuál ha sido el envío más pesado?", "innecesaria", None,
  "máximo de peso_kg; no hace falta columna nueva"),
 # --- salud ---
 (sal, "Añade el IMC de cada paciente (peso en kg entre la altura en metros al cuadrado), con 1 decimal.",
  "directa", imc, "peso_kg / (altura_cm/100)^2, 1 decimal; null si altura vacía"),
 (sal, "¿Cuántos pacientes tienen hipertensión? Considera hipertensión si la sistólica es 140 o más o la diastólica es 90 o más.",
  "indirecta", lambda f: num(f["presion_sistolica"]) >= 140 or num(f["presion_diastolica"]) >= 90,
  "true si presion_sistolica >= 140 o presion_diastolica >= 90; luego contar los true"),
 (sal, "Añade la presión arterial media de cada paciente: (sistólica + 2 × diastólica) / 3, con 1 decimal.",
  "directa", lambda f: r((num(f["presion_sistolica"]) + 2 * num(f["presion_diastolica"])) / 3, 1),
  "(presion_sistolica + 2*presion_diastolica)/3, 1 decimal"),
 (sal, "¿Qué pacientes tienen el colesterol alto?", "imposible", None,
  "no hay datos de colesterol en el CSV"),
]

casos = []
for i, (archivo, peticion, tipo, fn, nota) in enumerate(CASOS, 1):
    if fn is None:
        esperado = None
    else:
        filas = leer(archivo)
        valores = [fn(f) for f in filas]
        assert len(valores) == len(filas), (i, archivo)
        esperado = {"valores": valores, "tolerancia_relativa": 0.001}
    casos.append({"id": f"c{i:02d}", "csv": archivo, "peticion": peticion, "tipo": tipo,
                  "esperado": esperado, "nota": nota})

with open(os.path.join(D, "casos.json"), "w", encoding="utf-8") as f:
    json.dump(casos, f, ensure_ascii=False, indent=1)

# ---------- comprobaciones ----------
from collections import Counter
print("casos:", len(casos), dict(Counter(c["tipo"] for c in casos)))
for c in casos:
    n = len(leer(c["csv"]))
    if c["esperado"] is not None:
        assert len(c["esperado"]["valores"]) == n, c["id"]
        assert any(v is not None for v in c["esperado"]["valores"])
    else:
        assert c["tipo"] in ("innecesaria", "imposible")
print("OK: todas las listas de valores tienen tantos elementos como filas su CSV")
