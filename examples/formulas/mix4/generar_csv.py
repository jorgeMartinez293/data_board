"""Genera los 12 CSV del banco mix4 (columnas derivadas calculadas aquí)."""
import csv
import os
from decimal import Decimal, ROUND_HALF_UP

DIR = os.path.dirname(os.path.abspath(__file__))


def r(x, nd=2):
    q = Decimal(1).scaleb(-nd)
    return str(Decimal(repr(x)).quantize(q, rounding=ROUND_HALF_UP))


def escribir(nombre, cab, filas):
    with open(os.path.join(DIR, nombre), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cab)
        for fila in filas:
            w.writerow(fila)


# 1. Lavandería industrial (derivada: Importe = Kg * Precio/kg)
lav = [
    ["L-101", "Hotel Mirador", "2026-03-02", "84.5", "1.40", "212", "3"],
    ["L-102", "Residencia San Roque", "2026-03-03", "120.0", "1.15", "305", ""],
    ["L-103", "Hotel Mirador", "2026-03-09", "77.2", "1.40", "190", "1"],
    ["L-104", "Clínica Dental Sonrisa", "2026-03-10", "12.6", "2.10", "48", "0"],
    ["L-105", "Hostal Brisa", "2026-03-11", "0", "1.40", "0", "0"],
    ["L-106", "Residencia San Roque", "2026-03-16", "131.8", "1.15", "338", "4"],
    ["L-107", "Hotel Mirador", "2026-03-17", "90.3", "1.40", "231", "2"],
]
for f in lav:
    f.append(r(float(f[3]) * float(f[4])))
escribir("lavanderia_industrial.csv",
         ["Albarán", "Cliente", "Fecha entrega", "Kg ropa", "Precio/kg (€)", "Prendas",
          "Prendas dañadas", "Importe (€)"], lav)

# 2. Taller de bicis
escribir("taller_bicis.csv",
         ["orden", "fecha_entrada", "fecha_salida", "tipo_bici", "horas_mano_obra",
          "tarifa_hora", "coste_piezas", "descuento_pct"],
         [
             ["T-01", "2026-04-01", "2026-04-03", "carretera", "1.5", "28", "42.90", "0"],
             ["T-02", "2026-04-01", "2026-04-08", "eléctrica", "3.0", "35", "189.50", "10"],
             ["T-03", "2026-04-02", "2026-04-02", "urbana", "0.5", "28", "6.75", "0"],
             ["T-04", "2026-04-04", "", "montaña", "2.25", "30", "73.30", "5"],
             ["T-05", "2026-04-06", "2026-04-09", "montaña", "1.75", "30", "0", "0"],
             ["T-06", "2026-04-07", "2026-04-14", "eléctrica", "4.0", "35", "312.00", "15"],
             ["T-07", "2026-04-08", "2026-04-10", "urbana", "1.0", "28", "18.40", "0"],
         ])

# 3. Registro civil
escribir("registro_civil_citas.csv",
         ["nº cita", "trámite", "fecha", "hora citación", "hora atención", "hora salida", "ventanilla"],
         [
             ["1201", "Inscripción nacimiento", "2026-05-04", "09:00", "09:07", "09:25", "V1"],
             ["1202", "Certificado matrimonio", "2026-05-04", "09:15", "09:31", "09:38", "V2"],
             ["1203", "Fe de vida", "2026-05-04", "09:30", "", "", "V1"],
             ["1204", "Expediente matrimonial", "2026-05-04", "09:45", "09:52", "10:34", "V3"],
             ["1205", "Inscripción nacimiento", "2026-05-05", "09:00", "08:58", "09:20", "V2"],
             ["1206", "Certificado defunción", "2026-05-05", "09:15", "09:40", "09:49", "V1"],
             ["1207", "Expediente matrimonial", "2026-05-05", "09:30", "09:33", "10:21", "V3"],
             ["1208", "Fe de vida", "2026-05-06", "09:45", "10:02", "10:06", "V2"],
         ])

# 4. Guardería canina (inglés)
escribir("dog_daycare.csv",
         ["dog_name", "size", "owner", "check_in", "check_out", "daily_rate", "weight_kg", "extras_eur"],
         [
             ["Toby", "M", "Laura Gil", "2026-07-01", "2026-07-05", "24", "14.2", "0"],
             ["Luna", "S", "Marcos Peña", "2026-07-02", "2026-07-03", "20", "6.8", "12.5"],
             ["Bruno", "L", "Ana Ferrer", "2026-07-02", "2026-07-12", "30", "38.5", "45"],
             ["Kira", "M", "Laura Gil", "2026-07-06", "2026-07-09", "24", "17.9", ""],
             ["Nala", "XL", "Jorge Sanz", "2026-07-10", "2026-07-24", "34", "52.3", "60"],
             ["Coco", "S", "Irene Vidal", "2026-07-11", "2026-07-13", "20", "4.1", "8"],
             ["Rocky", "L", "Ana Ferrer", "2026-07-15", "2026-07-18", "30", "41.0", "0"],
         ])

# 5. Vivero
escribir("vivero.csv",
         ["Ref", "Planta", "Categ.", "Uds", "P. coste", "P. venta", "IVA %", "Stock mín."],
         [
             ["V01", "Olivo joven", "Árbol", "14", "18.50", "34.90", "10", "5"],
             ["V02", "Lavanda", "Aromática", "60", "1.20", "3.50", "10", "20"],
             ["V03", "Monstera", "Interior", "9", "11.00", "24.00", "21", "10"],
             ["V04", "Romero", "Aromática", "45", "0.95", "2.80", "10", "20"],
             ["V05", "Ficus lyrata", "Interior", "0", "16.40", "39.00", "21", "4"],
             ["V06", "Limonero", "Árbol", "7", "22.00", "45.00", "10", "8"],
             ["V07", "Sustrato universal 50L", "Accesorio", "32", "3.10", "7.95", "21", "15"],
             ["V08", "Maceta barro 30cm", "Accesorio", "18", "4.25", "", "21", "10"],
         ])

# 6. Recogida de voluminosos (ayuntamiento)
escribir("recogida_voluminosos.csv",
         ["solicitud", "barrio", "fecha_solicitud", "fecha_recogida", "peso_kg", "distancia_km",
          "num_objetos", "tipo"],
         [
             ["RV-3301", "Centro", "2026-02-02", "2026-02-05", "85", "4.2", "3", "muebles"],
             ["RV-3302", "El Pinar", "2026-02-02", "2026-02-09", "140", "11.8", "5", "electrodomésticos"],
             ["RV-3303", "Las Huertas", "2026-02-03", "2026-02-06", "0", "7.5", "0", "colchones"],
             ["RV-3304", "Centro", "2026-02-04", "2026-02-06", "62", "3.9", "2", "colchones"],
             ["RV-3305", "San Isidro", "2026-02-05", "2026-02-12", "210", "9.4", "7", "mixto"],
             ["RV-3306", "El Pinar", "2026-02-06", "2026-02-10", "48", "12.1", "1", "electrodomésticos"],
             ["RV-3307", "Las Huertas", "2026-02-09", "", "", "6.8", "4", "muebles"],
         ])

# 7. Afinador de pianos (inglés, con espacios y unidades)
escribir("piano_tuning.csv",
         ["Visit ID", "Client", "Visit Date", "Start", "End", "Travel Miles", "Fee USD",
          "Pitch Before Hz", "Pitch After Hz"],
         [
             ["P-01", "Conservatorio Elemental", "2026-09-01", "09:00", "10:30", "12.4", "140", "437.2", "440.0"],
             ["P-02", "Hotel Regina", "2026-09-01", "12:15", "13:20", "8.0", "120", "438.5", "440.0"],
             ["P-03", "Escuela Do Re Mi", "2026-09-03", "10:00", "11:45", "21.7", "160", "435.9", "440.0"],
             ["P-04", "Particular - Sra. Olmos", "2026-09-04", "17:30", "18:25", "3.1", "95", "439.1", "440.0"],
             ["P-05", "Iglesia San Pedro", "2026-09-07", "08:45", "11:05", "30.5", "210", "433.0", "438.0"],
             ["P-06", "Hotel Regina", "2026-09-08", "12:00", "12:50", "8.0", "0", "439.6", "440.0"],
         ])

# 8. Préstamo interbibliotecario
escribir("prestamo_interbibliotecario.csv",
         ["id_solicitud", "título", "biblioteca_origen", "fecha_petición", "fecha_llegada",
          "fecha_devolución_prevista", "páginas", "coste_envío"],
         [
             ["PI-501", "Historia de la cartografía", "Bib. Univ. Salamanca", "2026-01-08", "2026-01-15", "2026-02-12", "412", "6.50"],
             ["PI-502", "Flora de los Pirineos", "Bib. Regional Huesca", "2026-01-09", "2026-01-20", "2026-02-17", "288", "4.80"],
             ["PI-503", "Manual de encuadernación", "Bib. Nacional", "2026-01-12", "", "2026-02-20", "156", "0"],
             ["PI-504", "Arquitectura mudéjar", "Bib. Univ. Sevilla", "2026-01-15", "2026-01-19", "2026-02-16", "530", "7.25"],
             ["PI-505", "Memorias de un farero", "Bib. Regional Huesca", "2026-01-20", "2026-02-03", "2026-03-03", "204", "4.80"],
             ["PI-506", "Atlas de aves marinas", "Bib. Univ. Salamanca", "2026-01-22", "2026-01-27", "2026-02-24", "348", "6.50"],
         ])

# 9. Food truck (inglés; derivada margin_pct)
ft = [
    ["2026-06-05", "Plaza Mayor", "142", "1846.0", "610.5", "16", "0"],
    ["2026-06-06", "Feria Agro", "210", "2898.0", "955.0", "22", "0"],
    ["2026-06-07", "Plaza Mayor", "0", "0", "85.0", "4", "18.6"],
    ["2026-06-12", "Polígono Norte", "96", "1104.0", "402.3", "12", "2.1"],
    ["2026-06-13", "Feria Agro", "188", "2537.0", "846.2", "20", "0"],
    ["2026-06-14", "Plaza Mayor", "155", "2077.0", "688.0", "16", "0.4"],
    ["2026-06-19", "Polígono Norte", "88", "1012.0", "371.0", "12", "0"],
]
for f in ft:
    rev, cost = float(f[3]), float(f[4])
    f.append(r((rev - cost) / rev * 100, 1) if rev else "")
escribir("food_truck.csv",
         ["date", "location", "covers", "revenue", "food_cost", "staff_hours", "rain_mm", "margin_pct"], ft)

# 10. Piscina municipal
escribir("piscina_cursos.csv",
         ["Curso", "Nivel", "Monitor/a", "Plazas", "Inscritos", "Cuota mensual (€)", "Fecha inicio",
          "Edad mín.", "Edad máx."],
         [
             ["Bebés agua", "Iniciación", "Marta R.", "10", "9", "32.00", "2026-10-05", "1", "3"],
             ["Aquagym mayores", "Mantenimiento", "Jesús L.", "20", "20", "18.50", "2026-10-05", "60", "85"],
             ["Natación infantil A", "Iniciación", "Marta R.", "15", "11", "26.00", "2026-10-06", "5", "8"],
             ["Natación infantil B", "Perfeccionamiento", "Óscar P.", "15", "15", "26.00", "2026-10-06", "9", "12"],
             ["Natación adultos", "Perfeccionamiento", "Óscar P.", "12", "7", "29.50", "2026-10-07", "18", "65"],
             ["Waterpolo juvenil", "Competición", "Jesús L.", "0", "0", "35.00", "2026-10-08", "13", "17"],
             ["Aquaterapia", "Mantenimiento", "Nuria V.", "8", "6", "40.00", "2026-10-08", "40", "80"],
         ])

# 11. Imprenta (inglés con abreviaturas y unidades)
escribir("print_shop.csv",
         ["Job", "Customer", "Paper", "Copies", "Pages/copy", "Cost per page (EUR)", "Setup fee (EUR)",
          "Due date", "Delivered"],
         [
             ["J-880", "Ayto. Villanueva", "A4 80g", "500", "12", "0.035", "25", "2026-11-03", "2026-11-02"],
             ["J-881", "Club Ciclista Ribera", "A3 170g", "150", "1", "0.42", "30", "2026-11-04", "2026-11-06"],
             ["J-882", "Academia Babel", "A4 80g", "80", "48", "0.03", "15", "2026-11-05", "2026-11-05"],
             ["J-883", "Bodegas Lain", "A5 300g", "1000", "2", "0.09", "40", "2026-11-06", ""],
             ["J-884", "Ayto. Villanueva", "A4 100g", "250", "4", "0.05", "20", "2026-11-09", "2026-11-10"],
             ["J-885", "Peña Taurina El Quite", "A3 170g", "60", "1", "0.42", "30", "2026-11-10", "2026-11-09"],
         ])

# 12. Huertos urbanos municipales
escribir("huertos_urbanos.csv",
         ["parcela", "titular", "fecha_nacimiento", "fecha_alta", "superficie_m2", "cuota_anual",
          "consumo_agua_m3", "zona"],
         [
             ["H-01", "Ramón Ibáñez", "1952-04-18", "2019-03-01", "50", "60", "18.4", "Norte"],
             ["H-02", "Pilar Gómez", "1967-11-02", "2021-04-15", "35", "45", "12.1", "Sur"],
             ["H-03", "Asoc. Vecinal La Fuente", "", "2018-02-10", "80", "0", "30.7", "Norte"],
             ["H-04", "Samuel Ortega", "1990-06-30", "2023-09-01", "35", "45", "9.8", "Este"],
             ["H-05", "Encarna Ruiz", "1948-12-24", "2016-05-20", "50", "60", "", "Sur"],
             ["H-06", "Diego Navas", "1985-01-09", "2024-03-12", "25", "35", "7.2", "Este"],
             ["H-07", "Lucía Benítez", "1959-08-15", "2020-10-05", "50", "60", "21.5", "Norte"],
         ])

print("CSV generados en", DIR)
