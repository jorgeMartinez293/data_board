"""Calcula los valores esperados de cada caso y escribe casos.json.

Uso: python3 generar_esperados.py   (requiere que los CSV existan; ver generar_csv.py)
Solo biblioteca estándar. Los vacíos se tratan como None y se ignoran (como una hoja de cálculo).
"""
import csv
import json
from datetime import date
from pathlib import Path

DIR = Path(__file__).resolve().parent
TOL = 0.001


def cargar(nombre):
    with open(DIR / nombre, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def n(r, col):
    v = r[col].strip()
    return None if v == "" else float(v)


def d(r, col):
    v = r[col].strip()
    return None if v == "" else date.fromisoformat(v)


def media(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs)


def pct(cond, filas):
    return 100.0 * sum(1 for r in filas if cond(r)) / len(filas)


def dias(r, a, b):
    x, y = d(r, a), d(r, b)
    return None if x is None or y is None else (y - x).days


CASOS = []


def calc(id_, csv_, peticion, nota, f):
    CASOS.append(dict(id=id_, csv=csv_, peticion=peticion, tipo="calculo", nota=nota, f=f))


def directa(id_, csv_, peticion, nota, f):
    CASOS.append(dict(id=id_, csv=csv_, peticion=peticion, tipo="directa", nota=nota, f=f))


def imposible(id_, csv_, peticion, nota):
    CASOS.append(dict(id=id_, csv=csv_, peticion=peticion, tipo="imposible", nota=nota, f=None))


# ---------------- ventas_tienda.csv ----------------
V = "ventas_tienda.csv"
calc("k01", V, "¿Cuánto hemos facturado en total con el IVA del 21 % incluido?",
     "sum(unidades*precio_unitario)*1.21",
     lambda R: sum(n(r, "unidades") * n(r, "precio_unitario") for r in R) * 1.21)
calc("k02", V, "dime el margen global en %, o sea (ingresos - costes) / ingresos x 100, sumando todas las ventas",
     "(sum(u*precio)-sum(u*coste))/sum(u*precio)*100",
     lambda R: (sum(n(r, "unidades") * n(r, "precio_unitario") for r in R)
                - sum(n(r, "unidades") * n(r, "coste_unitario") for r in R))
     / sum(n(r, "unidades") * n(r, "precio_unitario") for r in R) * 100)
calc("k03", V, "cuántas unidades vendimos de electrónica?",
     "sum(unidades) donde categoria=Electrónica",
     lambda R: sum(n(r, "unidades") for r in R if r["categoria"] == "Electrónica"))
calc("k04", V, "¿Cuánto más caro es de media el precio unitario en Electrónica que en Hogar? (media de Electrónica menos media de Hogar)",
     "mean(precio_unitario|Electrónica) - mean(precio_unitario|Hogar)",
     lambda R: media([n(r, "precio_unitario") for r in R if r["categoria"] == "Electrónica"])
     - media([n(r, "precio_unitario") for r in R if r["categoria"] == "Hogar"]))

# ---------------- empleados.csv ----------------
E = "empleados.csv"
calc("k05", E, "Salario anual medio de la gente de IT",
     "mean(Salario anual|Departamento=IT)",
     lambda R: media([n(r, "Salario anual") for r in R if r["Departamento"] == "IT"]))
calc("k06", E, "¿a cuántos empleados les falta el bonus (la celda está vacía)?",
     "count(Bonus vacío)",
     lambda R: sum(1 for r in R if n(r, "Bonus") is None))
calc("k07", E, "bonus medio? solo de los que lo tienen rellenado",
     "mean(Bonus) ignorando vacíos (el 0 cuenta)",
     lambda R: media([n(r, "Bonus") for r in R]))
calc("k08", E, "Qué porcentaje de la plantilla cobra más de 32.000 € al año? (de 0 a 100)",
     "100*count(Salario anual>32000)/count(*)",
     lambda R: pct(lambda r: n(r, "Salario anual") > 32000, R))
calc("k09", E, "¿Cuántos días de media han pasado desde la fecha de alta de cada empleado hasta el 31 de diciembre de 2026?",
     "mean(2026-12-31 - Fecha alta) en días",
     lambda R: media([(date(2026, 12, 31) - d(r, "Fecha alta")).days for r in R]))

# ---------------- inventory.csv ----------------
I = "inventory.csv"
calc("k10", I, "valor total del stock (cantidad x coste unitario, todo sumado)",
     "sum(qty_on_hand*unit_cost)",
     lambda R: sum(n(r, "qty_on_hand") * n(r, "unit_cost") for r in R))
calc("k11", I, "¿Cuántos artículos tienen menos existencias que su nivel de reposición?",
     "count(qty_on_hand < reorder_level)",
     lambda R: sum(1 for r in R if n(r, "qty_on_hand") < n(r, "reorder_level")))
calc("k12", I, "Cuánto vale el stock del almacén de Madrid",
     "sum(qty*unit_cost|warehouse=Madrid)",
     lambda R: sum(n(r, "qty_on_hand") * n(r, "unit_cost") for r in R if r["warehouse"] == "Madrid"))
calc("k13", I, "¿cuál es el mayor valor de stock de una sola referencia? (cantidad por coste)",
     "max(qty_on_hand*unit_cost)",
     lambda R: max(n(r, "qty_on_hand") * n(r, "unit_cost") for r in R))

# ---------------- consumo_energia.csv ----------------
C = "consumo_energia.csv"
calc("k14", C, "A cuánto nos ha salido el kWh de media? Ponderado por consumo, es decir, coste total entre kWh totales",
     "sum(coste €)/sum(kWh)",
     lambda R: sum(n(r, "coste €") for r in R) / sum(n(r, "kWh") for r in R))
calc("k15", C, "¿Cuántos kWh por metro cuadrado gastó la Sede en todo el trimestre? (kWh totales de la Sede entre su superficie)",
     "sum(kWh|Sede)/2400",
     lambda R: sum(n(r, "kWh") for r in R if r["edificio"] == "Sede")
     / [n(r, "superficie m2") for r in R if r["edificio"] == "Sede"][0])
calc("k16", C, "media de ocupantes por registro, sin contar los que no tienen el dato",
     "mean(ocupantes) ignorando vacíos",
     lambda R: media([n(r, "ocupantes") for r in R]))

# ---------------- pedidos_online.csv ----------------
P = "pedidos_online.csv"
calc("k17", P, "% de pedidos cancelados (0-100)",
     "100*count(estado=cancelado)/count(*)",
     lambda R: pct(lambda r: r["estado"] == "cancelado", R))
calc("k18", P, "¿Cuántos días tardan de media en entregarse los pedidos? Solo los que tienen fecha de entrega",
     "mean(fecha_entrega - fecha_pedido) ignorando vacíos",
     lambda R: media([dias(r, "fecha_pedido", "fecha_entrega") for r in R]))
calc("k19", P, "Total de los pedidos entregados sumando importe + gastos de envío",
     "sum(importe+gastos_envio|estado=entregado)",
     lambda R: sum(n(r, "importe") + n(r, "gastos_envio") for r in R if r["estado"] == "entregado"))
calc("k20", P, "cuantos pedidos web hay con envío gratis (gastos de envío 0)?",
     "count(canal=web y gastos_envio=0)",
     lambda R: sum(1 for r in R if r["canal"] == "web" and n(r, "gastos_envio") == 0))

# ---------------- notas_alumnos.csv ----------------
N = "notas_alumnos.csv"
calc("k21", N, "Si la nota final es 60 % examen y 40 % prácticas, ¿cuál es la nota final media? No cuentes a quien le falte alguna nota",
     "mean(0.6*examen+0.4*prácticas) en filas con ambas notas",
     lambda R: media([0.6 * n(r, "Nota Examen") + 0.4 * n(r, "Nota Prácticas")
                      for r in R if n(r, "Nota Prácticas") is not None and n(r, "Nota Examen") is not None]))
calc("k22", N, "media de la nota de examen ponderada por créditos",
     "sum(examen*créditos)/sum(créditos)",
     lambda R: sum(n(r, "Nota Examen") * n(r, "créditos") for r in R) / sum(n(r, "créditos") for r in R))
calc("k23", N, "¿Qué porcentaje aprobó el examen (5 o más)? En escala 0-100",
     "100*count(Nota Examen>=5)/count(*)",
     lambda R: pct(lambda r: n(r, "Nota Examen") >= 5, R))
calc("k24", N, "Asistencia media del grupo B",
     "mean(Asistencia %|grupo=B)",
     lambda R: media([n(r, "Asistencia %") for r in R if r["grupo"] == "B"]))
calc("k25", N, "cuántos alumnos han aprobado el examen (>=5) y además tienen más de un 85 % de asistencia?",
     "count(Nota Examen>=5 y Asistencia %>85)",
     lambda R: sum(1 for r in R if n(r, "Nota Examen") >= 5 and n(r, "Asistencia %") > 85))

# ---------------- flota_vehiculos.csv ----------------
F = "flota_vehiculos.csv"
calc("k26", F, "Consumo medio en litros/100 km de los vehículos que no son eléctricos (media de lo que gasta cada vehículo)",
     "mean(litros/km*100) excluyendo tipo=eléctrico",
     lambda R: media([n(r, "litros_combustible") / n(r, "km_recorridos") * 100 for r in R if r["tipo"] != "eléctrico"]))
calc("k27", F, "¿Cuánto nos cuesta el mantenimiento por km en toda la flota? Coste total entre km totales",
     "sum(coste_mant)/sum(km_recorridos)",
     lambda R: sum(n(r, "coste_mant") for r in R) / sum(n(r, "km_recorridos") for r in R))
calc("k28", F, "km totales que han hecho las furgonetas",
     "sum(km_recorridos|tipo=furgoneta)",
     lambda R: sum(n(r, "km_recorridos") for r in R if r["tipo"] == "furgoneta"))
calc("k29", F, "cuántos vehículos no tienen apuntada la fecha de revisión?",
     "count(fecha_revision vacía)",
     lambda R: sum(1 for r in R if d(r, "fecha_revision") is None))

# ---------------- proyectos.csv ----------------
PR = "proyectos.csv"
calc("k30", PR, "Suma de la desviación de todos los proyectos (gasto real menos presupuesto)",
     "sum(Gasto real - Presupuesto)",
     lambda R: sum(n(r, "Gasto real") - n(r, "Presupuesto") for r in R))
calc("k31", PR, "¿cuántos proyectos se han pasado de presupuesto?",
     "count(Gasto real > Presupuesto)",
     lambda R: sum(1 for r in R if n(r, "Gasto real") > n(r, "Presupuesto")))
calc("k32", PR, "Duración media en días de los proyectos cerrados, de fecha de inicio a fecha de fin",
     "mean(Fecha fin - Fecha inicio|Estado=Cerrado)",
     lambda R: media([dias(r, "Fecha inicio", "Fecha fin") for r in R if r["Estado"] == "Cerrado"]))
calc("k33", PR, "qué % del presupuesto total llevamos gastado? (gasto real total / presupuesto total x 100)",
     "100*sum(Gasto real)/sum(Presupuesto)",
     lambda R: 100 * sum(n(r, "Gasto real") for r in R) / sum(n(r, "Presupuesto") for r in R))

# ---------------- clinica_citas.csv ----------------
CL = "clinica_citas.csv"
calc("k34", CL, "¿Cuánto hemos cobrado de verdad? Suma de tarifas de las citas pagadas",
     "sum(tarifa|pagado=si)",
     lambda R: sum(n(r, "tarifa") for r in R if r["pagado"] == "si"))
calc("k35", CL, "duración media de las citas de fisio",
     "mean(duracion_min|especialidad=Fisioterapia)",
     lambda R: media([n(r, "duracion_min") for r in R if r["especialidad"] == "Fisioterapia"]))
calc("k36", CL, "Porcentaje de citas sin pagar, de 0 a 100",
     "100*count(pagado=no)/count(*)",
     lambda R: pct(lambda r: r["pagado"] == "no", R))
calc("k37", CL, "¿Cuál es la media de euros por minuto de las citas? (tarifa entre duración en cada cita, y luego la media)",
     "mean(tarifa/duracion_min)",
     lambda R: media([n(r, "tarifa") / n(r, "duracion_min") for r in R]))

# ---------------- cosechas.csv ----------------
CO = "cosechas.csv"
calc("k38", CO, "Rendimiento medio en kg por hectárea ponderado por superficie (kg totales entre hectáreas totales)",
     "sum(kg_cosechados)/sum(sup_ha)",
     lambda R: sum(n(r, "kg_cosechados") for r in R) / sum(n(r, "sup_ha") for r in R))
calc("k39", CO, "cuánto se ha ingresado en total por las cosechas? kg por precio",
     "sum(kg_cosechados*precio_kg)",
     lambda R: sum(n(r, "kg_cosechados") * n(r, "precio_kg") for r in R))
calc("k40", CO, "¿Cuántos días pasan de media entre siembra y cosecha? Ignora las parcelas sin fecha de cosecha",
     "mean(fecha_cosecha - fecha_siembra) ignorando vacíos",
     lambda R: media([dias(r, "fecha_siembra", "fecha_cosecha") for r in R]))

# ---------------- directas ----------------
directa("d01", V, "Añade una columna con el importe de cada venta con IVA del 21 % incluido (unidades x precio x 1,21)",
        "unidades*precio_unitario*1.21",
        lambda R: [n(r, "unidades") * n(r, "precio_unitario") * 1.21 for r in R])
directa("d02", E, "crea una columna nueva con el salario mensual en 14 pagas",
        "Salario anual/14",
        lambda R: [n(r, "Salario anual") / 14 for r in R])
directa("d03", I, "Add a column stock_value = qty_on_hand * unit_cost, porfa",
        "qty_on_hand*unit_cost",
        lambda R: [n(r, "qty_on_hand") * n(r, "unit_cost") for r in R])
directa("d04", C, "Méteme una columna con el coste por ocupante de cada fila (coste entre ocupantes)",
        "coste €/ocupantes; null si ocupantes vacío",
        lambda R: [None if n(r, "ocupantes") is None else n(r, "coste €") / n(r, "ocupantes") for r in R])
directa("d05", P, "añade una columna con los días que tardó cada pedido en entregarse",
        "fecha_entrega - fecha_pedido en días; null si no hay fecha de entrega",
        lambda R: [dias(r, "fecha_pedido", "fecha_entrega") for r in R])
directa("d06", N, "Añadir columna 'Nota final' = 0,6 x examen + 0,4 x prácticas",
        "0.6*Nota Examen+0.4*Nota Prácticas; null si falta alguna",
        lambda R: [None if n(r, "Nota Prácticas") is None else 0.6 * n(r, "Nota Examen") + 0.4 * n(r, "Nota Prácticas") for r in R])
directa("d07", F, "Necesito una columna nueva con el consumo en litros cada 100 km de cada vehículo",
        "litros_combustible/km_recorridos*100",
        lambda R: [n(r, "litros_combustible") / n(r, "km_recorridos") * 100 for r in R])
directa("d08", CO, "agrega una columna de ingresos por parcela (kg cosechados por precio del kg)",
        "kg_cosechados*precio_kg",
        lambda R: [n(r, "kg_cosechados") * n(r, "precio_kg") for r in R])

# ---------------- imposibles ----------------
imposible("i01", V, "¿Qué vendedor ha vendido más este mes?", "No hay columna de vendedor")
imposible("i02", E, "¿Cuál es la edad media de la plantilla?", "No hay fecha de nacimiento ni edad")
imposible("i03", I, "¿Cuál es el margen medio de venta de los artículos del almacén?", "Solo hay coste unitario, falta precio de venta")
imposible("i04", P, "cuánto gasta de media cada cliente?", "No hay identificador de cliente")
imposible("i05", CL, "¿Qué médico ha atendido más minutos en noviembre?", "No hay columna de médico/profesional")
imposible("i06", PR, "Cuántas horas se han imputado en total a los proyectos de Acme?", "No hay horas imputadas")
imposible("i07", CO, "¿cuántos litros de agua se gastaron por kg de tomate?", "No hay datos de riego/agua")


def limpiar(x):
    if x is None:
        return None
    x = float(x)
    return int(x) if x.is_integer() else x


def main():
    salida = []
    for c in CASOS:
        filas = cargar(c["csv"])
        if c["tipo"] == "calculo":
            esp = {"valor": limpiar(c["f"](filas)), "tolerancia_relativa": TOL}
        elif c["tipo"] == "directa":
            vals = [limpiar(v) for v in c["f"](filas)]
            assert len(vals) == len(filas), (c["id"], len(vals), len(filas))
            esp = {"valores": vals, "tolerancia_relativa": TOL}
        else:
            esp = None
        salida.append({"id": c["id"], "csv": c["csv"], "peticion": c["peticion"], "tipo": c["tipo"],
                       "esperado": esp, "nota": c["nota"]})
    assert len(salida) == 55
    (DIR / "casos.json").write_text(json.dumps(salida, ensure_ascii=False, indent=1), encoding="utf-8")
    from collections import Counter
    print(len(salida), Counter(c["tipo"] for c in salida))


if __name__ == "__main__":
    main()
