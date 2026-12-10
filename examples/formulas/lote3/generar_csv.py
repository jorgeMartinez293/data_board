# Genera los 12 CSV del lote 3 (UTF-8, coma, punto decimal, fechas ISO).
import csv

D = "/mnt/project-files/formulas/bancos/lote3/"


def w(name, header, rows):
    with open(D + name, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f, lineterminator="\n")
        wr.writerow(header)
        wr.writerows(rows)


w("vivero.csv",
  ["planta", "especie", "precio_compra", "precio_venta", "uds_vendidas", "altura_cm", "fecha_siembra", "fecha_venta"],
  [
      ["Olivo enano", "Olea europaea", "12.50", "29.90", "14", "85", "2025-03-10", "2026-04-02"],
      ["Lavanda", "Lavandula angustifolia", "1.80", "4.95", "120", "30", "2026-01-15", "2026-05-20"],
      ["Bonsái ficus", "Ficus retusa", "18.00", "45.00", "0", "40", "2024-09-01", ""],
      ["Hortensia", "Hydrangea macrophylla", "3.40", "9.50", "65", "45", "2025-11-20", "2026-06-10"],
      ["Limonero", "Citrus limon", "15.75", "39.00", "22", "120", "2024-02-14", "2026-03-28"],
      ["Romero", "Salvia rosmarinus", "1.20", "3.50", "210", "25", "2026-02-01", "2026-04-15"],
      ["Buganvilla", "Bougainvillea glabra", "7.90", "19.95", "31", "150", "2025-05-05", "2026-07-01"],
      ["Chumbera", "Opuntia ficus-indica", "2.10", "6.00", "48", "", "2025-08-12", "2026-02-27"],
  ])

w("bodega.csv",
  ["Vino", "Añada", "Botellas producidas", "Botellas vendidas", "Coste por botella (€)", "PVP (€)", "Grado (% vol)", "Barrica (meses)"],
  [
      ["Tinto Roble Sierra", "2022", "12000", "9800", "3.20", "8.50", "13.5", "6"],
      ["Crianza Los Altos", "2020", "8000", "7650", "4.75", "14.00", "14.0", "14"],
      ["Blanco Verdejo Luna", "2024", "15000", "14200", "2.10", "6.90", "12.5", "0"],
      ["Rosado Garnacha", "2024", "6000", "0", "2.40", "7.20", "12.0", "0"],
      ["Reserva Familia", "2018", "3000", "2100", "9.80", "28.00", "14.5", "24"],
      ["Espumoso Brut", "2023", "4500", "3900", "5.30", "15.50", "11.5", "0"],
      ["Dulce Moscatel", "2021", "1200", "", "6.00", "18.00", "15.0", "12"],
  ])

auto_rows = [
    ["Lucía Fernández", "2026-01-12", "2026-03-20", 18, 32.00, 150, 94.05, 1],
    ["Marcos Gil", "2025-11-03", "2026-02-14", 25, 32.00, 150, 94.05, 2],
    ["Ainhoa Ruiz", "2026-02-01", "", 12, 30.00, 120, 94.05, 0],
    ["Tomás Vidal", "2025-09-22", "2026-01-30", 29, 30.00, 120, 94.05, 3],
    ["Sara Molina", "2026-03-15", "2026-06-05", 15, 35.00, 180, 94.05, 1],
    ["Iván Castro", "2026-04-02", "2026-07-10", 22, 35.00, 180, 94.05, 1],
    ["Nerea Prieto", "2026-05-18", "", 8, 35.00, 180, 94.05, 0],
]
w("autoescuela.csv",
  ["alumno", "fecha_alta", "fecha_examen", "clases_pract", "precio_clase", "matricula", "tasas_dgt", "imp_total", "intentos"],
  [[a, fa, fe, str(c), f"{p:.2f}", str(m), f"{t:.2f}", f"{c * p + m + t:.2f}", str(i)]
   for a, fa, fe, c, p, m, t, i in auto_rows])

w("veterinaria.csv",
  ["paciente", "especie", "peso (kg)", "fecha_nacimiento", "fecha_consulta", "dosis (mg/kg)", "imp_consulta", "imp_medicacion", "dto_%"],
  [
      ["Luna", "perro", "23.4", "2019-05-10", "2026-10-03", "2.5", "45.00", "18.60", "10"],
      ["Michi", "gato", "4.2", "2021-08-22", "2026-10-05", "5", "40.00", "12.30", "0"],
      ["Rocky", "perro", "31.0", "2015-02-28", "2026-10-07", "2.5", "45.00", "32.90", ""],
      ["Kiwi", "ave", "0.35", "2023-04-01", "2026-10-09", "10", "35.00", "6.75", "5"],
      ["Thor", "perro", "38.7", "2020-12-15", "2026-10-12", "1.5", "45.00", "27.40", "15"],
      ["Nala", "gato", "5.8", "2017-07-07", "2026-10-14", "5", "40.00", "0.00", "0"],
      ["Coco", "conejo", "1.9", "2022-03-30", "2026-10-16", "8", "38.00", "9.80", ""],
      ["Bimba", "perro", "12.6", "2024-01-20", "2026-10-20", "2.5", "45.00", "14.30", "10"],
  ])

w("coworking.csv",
  ["member", "plan", "monthly_fee", "days_used", "hours_booked", "meeting_room_h", "room_rate", "start_date", "end_date"],
  [
      ["Ana López", "full-time", "220", "21", "168", "6", "15", "2025-02-01", ""],
      ["Bruno Sáez", "part-time", "140", "10", "60", "2", "15", "2025-09-15", "2027-03-14"],
      ["Carla Ortiz", "flex", "90", "0", "0", "0", "15", "2026-06-01", "2026-11-30"],
      ["David Ramos", "full-time", "220", "19", "150", "12", "15", "2024-11-01", ""],
      ["Elena Pardo", "part-time", "140", "12", "84", "0", "15", "2026-01-10", "2026-07-09"],
      ["Fran Núñez", "flex", "90", "4", "22", "3", "15", "2026-03-01", ""],
      ["Gema Torres", "full-time", "200", "22", "176", "8", "12", "2023-05-20", "2026-12-01"],
  ])

w("mudanzas.csv",
  ["Servicio", "Origen", "Destino", "Distancia (km)", "Volumen m3", "Operarios", "Horas", "Tarifa €/h operario", "Combustible €", "Peajes €", "Importe facturado"],
  [
      ["M-101", "Madrid", "Toledo", "72", "18", "3", "6", "22", "45.30", "8.20", "980"],
      ["M-102", "Valencia", "Valencia", "0", "9", "2", "4", "22", "6.10", "0", "390"],
      ["M-103", "Sevilla", "Málaga", "206", "32", "4", "9", "24", "128.75", "0", "2150"],
      ["M-104", "Bilbao", "Santander", "100", "14", "2", "5", "22", "61.20", "11.40", "640"],
      ["M-105", "Zaragoza", "Barcelona", "306", "40", "5", "11", "25", "190.00", "34.85", "3400"],
      ["M-106", "Murcia", "Alicante", "83", "6", "2", "3", "22", "48.90", "0", "310"],
      ["M-107", "Granada", "Granada", "0", "25", "3", "7", "24", "7.50", "0", "1050"],
  ])

w("apicultura.csv",
  ["colmena", "apiario", "kg_miel", "kg_cera", "n_cuadros", "fecha_instalacion", "ult_revision", "precio_kg", "abejas_muertas_pct"],
  [
      ["C01", "Monte Alto", "28.5", "1.2", "10", "2022-04-10", "2026-09-15", "9.50", "4"],
      ["C02", "Monte Alto", "31.0", "1.5", "10", "2021-03-22", "2026-09-15", "9.50", ""],
      ["C03", "Monte Alto", "0", "0", "8", "2026-05-01", "2026-09-16", "9.50", "12"],
      ["C04", "Ribera", "22.4", "0.9", "10", "2023-04-05", "2026-09-20", "11.00", "6"],
      ["C05", "Ribera", "19.8", "", "10", "2023-04-05", "2026-09-20", "11.00", "8"],
      ["C06", "Ribera", "35.2", "1.8", "12", "2020-03-30", "2026-09-21", "11.00", ""],
      ["C07", "Pinar", "14.6", "0.7", "8", "2025-04-12", "2026-09-25", "10.25", "9"],
  ])

cine_rows = [
    ["S1", "La isla quieta", 1, 180, 152, 7.50, "2026-11-06", "17:30", 104],
    ["S2", "La isla quieta", 1, 180, 176, 9.00, "2026-11-06", "20:15", 104],
    ["S3", "Rayo de cobre", 2, 120, 64, 7.50, "2026-11-07", "16:00", 131],
    ["S4", "Rayo de cobre", 2, 120, 0, 7.50, "2026-11-07", "23:10", 131],
    ["S5", "Los zorros del norte", 3, 90, 88, 6.00, "2026-11-08", "12:00", 92],
    ["S6", "Los zorros del norte", 3, 90, 41, 9.00, "2026-11-08", "19:45", 92],
    ["S7", "Medianoche en Lisboa", 1, 180, 97, 9.00, "2026-11-09", "22:00", 118],
    ["S8", "Medianoche en Lisboa", 2, 120, 120, 7.50, "2026-11-10", "18:30", 118],
]
w("cine.csv",
  ["sesión", "película", "sala", "aforo", "entradas vendidas", "precio entrada", "fecha", "hora_inicio", "dur_min", "recaudación"],
  [[s, p, str(sa), str(af), str(e), f"{pr:.2f}", f, h, str(d), f"{e * pr:.2f}"]
   for s, p, sa, af, e, pr, f, h, d in cine_rows])

w("lavanderia.csv",
  ["pedido", "cliente", "kg ropa", "prendas", "tarifa €/kg", "planchado (uds)", "precio planchado/ud", "fecha entrega", "fecha recogida", "express"],
  [
      ["L-01", "Hotel Brisa", "42.5", "130", "2.40", "60", "0.90", "2026-11-02", "2026-11-04", "no"],
      ["L-02", "Marta Gil", "6.2", "18", "3.10", "0", "0.90", "2026-11-02", "2026-11-03", "sí"],
      ["L-03", "Restaurante Olmo", "15.8", "47", "2.80", "25", "0.90", "2026-11-03", "2026-11-06", "no"],
      ["L-04", "Pedro Arias", "4.0", "11", "3.10", "11", "1.10", "2026-11-04", "", "no"],
      ["L-05", "Gimnasio Fit", "28.3", "95", "2.60", "0", "0.90", "2026-11-05", "2026-11-07", "sí"],
      ["L-06", "Clínica Sol", "19.6", "70", "2.60", "40", "0.90", "2026-11-05", "2026-11-06", "no"],
      ["L-07", "Ana Bravo", "3.5", "9", "3.10", "9", "1.10", "2026-11-06", "2026-11-13", "no"],
  ])

w("eventos.csv",
  ["evento", "tipo", "fecha", "invitados_prev", "asistentes", "catering_pp", "alquiler_sala", "decoración", "presupuesto", "satisfaccion"],
  [
      ["Boda Sánchez-Lara", "boda", "2026-06-13", "150", "138", "65.00", "3200", "1800", "15000", "9.2"],
      ["Cena empresa Nubia", "corporativo", "2026-12-04", "80", "71", "42.40", "1200", "300", "5000", "7.8"],
      ["Comunión Pablo", "comunión", "2026-05-09", "60", "64", "38.00", "600", "250", "3200", "8.5"],
      ["Congreso Agrotec", "corporativo", "2026-03-18", "300", "245", "28.00", "5400", "900", "14000", ""],
      ["Cumple 50 Rosa", "cumpleaños", "2026-09-26", "45", "0", "35.00", "400", "150", "2000", ""],
      ["Boda Marín", "boda", "2026-07-04", "200", "187", "72.00", "4100", "2600", "20000", "8.9"],
      ["Bautizo Leo", "bautizo", "2026-10-17", "35", "33", "30.00", "0", "120", "1400", "9.6"],
  ])

w("placas_solares.csv",
  ["instalación", "municipio", "potencia (kWp)", "superficie (m²)", "producción anual (kWh)", "consumo anual (kWh)", "coste instalación (€)", "subvención (€)", "fecha alta"],
  [
      ["Casa Robles", "Teruel", "4.4", "22", "6380", "5200", "6100", "1500", "2023-07-14"],
      ["Chalet Pinos", "Cáceres", "6.6", "33", "10230", "8900", "8450", "2200", "2022-05-03"],
      ["Ático Centro", "Madrid", "2.2", "11", "3080", "4100", "3400", "0", "2024-11-20"],
      ["Unifamiliar Vega", "Almería", "8.0", "40", "13600", "9800", "9900", "3000", "2021-03-09"],
      ["Casa Molino", "Lugo", "3.3", "17", "3630", "4500", "4700", "", "2025-02-17"],
      ["Adosado Sur", "Córdoba", "5.5", "28", "8800", "7300", "7200", "1800", "2024-06-01"],
      ["Masía Ferrer", "Lleida", "3.0", "15", "0", "6200", "5300", "1000", "2026-11-28"],
  ])

w("residencia.csv",
  ["Residente", "Fecha nacimiento", "Fecha ingreso", "Habitación", "Grado dependencia", "Cuota mensual", "Pensión", "Aportación familia", "Ayuda dependencia", "Visitas/mes"],
  [
      ["Carmen Ruiz", "1938-04-12", "2021-09-01", "101", "II", "1850", "980", "400", "400", "6"],
      ["José Martín", "1941-11-30", "2023-02-15", "102", "III", "2300", "1150", "500", "650", "2"],
      ["Dolores Vega", "1935-07-08", "2019-06-20", "103", "I", "1500", "890", "610", "0", "10"],
      ["Antonio Pérez", "1944-02-28", "2025-10-01", "104", "II", "1850", "1320", "", "470", "0"],
      ["Pilar Gómez", "1932-12-05", "2018-03-12", "105", "III", "2300", "760", "700", "650", "4"],
      ["Manuel Ortega", "1946-08-19", "2026-07-01", "106", "I", "1500", "1450", "0", "0", "8"],
      ["Rosa Lozano", "1939-01-25", "2020-11-11", "107", "II", "1850", "1010", "300", "470", ""],
  ])

print("CSV generados")
