"""Genera los 12 CSV pequeños del banco mix1 (UTF-8, coma, punto decimal, fechas ISO)."""
import csv
import os

DIR = os.path.dirname(os.path.abspath(__file__))


def escribir(nombre, cabecera, filas):
    with open(os.path.join(DIR, nombre), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cabecera)
        for fila in filas:
            w.writerow(["" if v is None else v for v in fila])


# 1. Apicultura
escribir("apicultura.csv",
         ["colmena", "apiario", "fecha_cata", "kg_miel", "kg_cera", "precio_kg (€)", "cuadros"],
         [["C-01", "Los Robles", "2026-06-12", 18.4, 1.2, 9.5, 10],
          ["C-02", "Los Robles", "2026-06-12", 22.1, 1.5, 9.5, 10],
          ["C-03", "Peña Alta", "2026-06-20", 0, 0.3, 11.0, 8],
          ["C-04", "Peña Alta", "2026-06-20", 15.7, None, 11.0, 8],
          ["C-05", "El Brezal", "2026-07-03", 27.6, 2.1, 10.25, 12],
          ["C-06", "El Brezal", "2026-07-03", 12.3, 0.9, 10.25, 0],
          ["C-07", "Los Robles", "2026-07-15", 19.6, 1.4, 9.5, 10]])

# 2. Herrador (Total factura = herraduras * precio + km * 0.40, columna derivada)
herr = [["Hípica Sierra", "Tormenta", "2026-03-02", 4, 22, 12],
        ["Finca La Dehesa", "Lucero", "2026-03-09", 4, 22, 35],
        ["Ana Ruiz", "Canela", "2026-03-15", 2, 25, 8],
        ["Club Hípico Norte", "Bandido", "2026-04-01", 4, 20, 0],
        ["Finca La Dehesa", "Duque", "2026-04-01", 4, 22, 35],
        ["Pedro Gil", "Rayo", "2026-04-18", 2, 25, 51]]
escribir("herrador.csv",
         ["Cliente", "Caballo", "Fecha", "Nº herraduras", "Precio/herradura", "Km desplazamiento", "Total factura"],
         [r + [round(r[3] * r[4] + r[5] * 0.40, 2)] for r in herr])

# 3. Escalada
escribir("escalada.csv",
         ["via", "sector", "grado", "longitud_m", "intentos", "encadenada", "fecha"],
         [["Espolón Rojo", "Cara Norte", "6a", 25, 3, "si", "2026-05-04"],
          ["La Fisura", "Cara Norte", "6b+", 30, 7, "no", "2026-05-04"],
          ["Pared de Cristal", "El Circo", "7a", 18, 12, "si", "2026-05-17"],
          ["Diedro Fácil", "El Circo", "5c", 22, 1, "si", "2026-05-17"],
          ["Techo del Búho", "Los Bloques", "6c", 12, 0, "no", "2026-06-01"],
          ["Arista Sur", "Cara Norte", "6a+", 40, 2, "si", "2026-06-08"],
          ["Mojito", "Los Bloques", "7a+", 10, 9, "no", "2026-06-14"]])

# 4. Observatorio
escribir("observatorio.csv",
         ["objeto", "tipo", "magnitud", "distancia_al", "hora_inicio", "hora_fin", "fecha"],
         [["M31", "galaxia", 3.4, 2537000, "22:10", "23:05", "2026-09-14"],
          ["M42", "nebulosa", 4.0, 1344, "23:15", "23:50", "2026-09-14"],
          ["Júpiter", "planeta", -2.7, None, "01:10", "01:40", "2026-09-15"],
          ["M13", "cúmulo globular", 5.8, 22200, "21:30", "22:00", "2026-09-20"],
          ["M57", "nebulosa", 8.8, 2570, "22:05", "22:45", "2026-09-20"],
          ["NGC 7000", "nebulosa", 4.0, 2590, "20:50", "21:40", "2026-09-21"],
          ["Albireo", "estrella doble", 3.1, 415, "21:45", "21:55", "2026-09-21"]])

# 5. Registro civil
escribir("registro_civil.csv",
         ["expediente", "tipo_tramite", "fecha_entrada", "fecha_resolucion", "tasa_eur", "oficina"],
         [["EXP-2026-0141", "matrimonio", "2026-01-08", "2026-02-19", 0, "Centro"],
          ["EXP-2026-0152", "nacionalidad", "2026-01-12", None, 104.05, "Centro"],
          ["EXP-2026-0167", "certificado", "2026-01-20", "2026-01-22", 3.5, "Norte"],
          ["EXP-2026-0170", "nacionalidad", "2026-02-03", "2026-07-30", 104.05, "Norte"],
          ["EXP-2026-0188", "cambio de nombre", "2026-02-11", "2026-04-02", 12.0, "Centro"],
          ["EXP-2026-0195", "certificado", "2026-02-14", "2026-02-14", 3.5, "Sur"],
          ["EXP-2026-0201", "matrimonio", "2026-03-01", "2026-04-15", 0, "Sur"]])

# 6. Liga de petanca (Pts = PG * 3, columna derivada)
pet = [["Los Boliches", 10, 8, 2, 118, 74],
       ["La Bocha", 10, 6, 4, 101, 95],
       ["Arrimadores", 10, 5, 5, 99, 98],
       ["Club Petanca Ribera", 10, 3, 7, 82, 110],
       ["Los Tiradores", 10, 7, 3, 112, 80],
       ["Jubilados Unidos", 10, 1, 9, 60, 123]]
escribir("liga_petanca.csv",
         ["Equipo", "PJ", "PG", "PP", "Puntos a favor", "Puntos en contra", "Pts"],
         [r + [r[2] * 3] for r in pet])

# 7. Vendimia
escribir("vendimia.csv",
         ["parcela", "variedad", "superficie (ha)", "kg uva", "grado brix", "fecha_vendimia", "€/kg"],
         [["P1", "Tempranillo", 2.5, 18750, 24.1, "2026-09-08", 0.62],
          ["P2", "Garnacha", 1.8, 11160, 25.3, "2026-09-15", 0.58],
          ["P3", "Verdejo", 3.2, 28800, 21.7, "2026-09-02", 0.55],
          ["P4", "Tempranillo", 0.9, None, 23.8, "2026-09-10", 0.62],
          ["P5", "Albariño", 1.4, 10360, 20.9, "2026-09-01", 0.85],
          ["P6", "Garnacha", 2.1, 14700, 24.6, "2026-09-18", 0.58],
          ["P7", "Verdejo", 1.1, 0, None, "2026-09-03", 0.55]])

# 8. Teleférico (nombres en inglés)
escribir("teleferico.csv",
         ["date", "trips", "passengers", "revenue_eur", "incidents", "downtime_min"],
         [["2026-08-01", 42, 1260, 15120.0, 0, 0],
          ["2026-08-02", 45, 1395, 16461.0, 1, 25],
          ["2026-08-03", 30, 790, 9322.5, 2, 70],
          ["2026-08-04", 0, 0, 0, 1, 480],
          ["2026-08-05", 38, 1118, 13080.6, 0, 0],
          ["2026-08-06", 44, 1364, 15913.2, 0, 5],
          ["2026-08-07", 47, 1511, 17680.4, 1, 15]])

# 9. Taller de restauración
escribir("restauracion.csv",
         ["Obra", "Autor", "Año obra", "Ancho cm", "Alto cm", "Horas trabajo", "Tarifa €/h", "Ingreso", "Entrega"],
         [["Bodegón con perdices", "Anónimo", 1680, 90, 65, 120, 45, "2026-01-15", "2026-04-10"],
          ["Retrato de dama", "Federico de Madrazo", 1852, 60, 80, 85, 55, "2026-02-01", "2026-03-20"],
          ["Virgen con Niño", "Escuela sevillana", 1640, 110, 145, 210, 50, "2026-02-10", None],
          ["Paisaje del Guadarrama", "Aureliano de Beruete", 1910, 100, 70, 40, 55, "2026-03-05", "2026-03-30"],
          ["Marina", "Anónimo", 1795, 45, 30, 25, 45, "2026-03-12", "2026-04-02"],
          ["San Jerónimo", "Taller de Ribera", 1650, 125, 160, 300, 60, "2026-04-01", "2026-09-15"]])

# 10. Muestras de suelo
escribir("muestras_suelo.csv",
         ["Sample ID", "Finca", "pH", "MO %", "Peso húmedo (g)", "Peso seco (g)", "Fecha muestreo", "Profundidad cm"],
         [["S-101", "Valdelobos", 6.8, 2.4, 250.0, 212.5, "2026-02-10", 30],
          ["S-102", "Valdelobos", 7.2, 1.9, 248.0, 220.7, "2026-02-10", 30],
          ["S-103", "El Pinar", 5.9, 3.6, 251.5, 198.7, "2026-02-17", 20],
          ["S-104", "El Pinar", 6.1, None, 249.0, 203.0, "2026-02-17", 20],
          ["S-105", "Cañada Real", 8.1, 0.8, 252.0, 236.9, "2026-03-03", 40],
          ["S-106", "Cañada Real", 7.9, 1.1, 250.5, 0, "2026-03-03", 40]])

# 11. Escape room
escribir("escape_room.csv",
         ["sala", "grupo", "jugadores", "fecha", "hora_entrada", "hora_salida", "pistas", "precio_total", "escapó"],
         [["El Faraón", "Los Primos", 4, "2026-10-03", "17:00", "17:52", 2, 80, "sí"],
          ["Laboratorio Z", "Team Pizza", 6, "2026-10-03", "18:30", "19:30", 5, 108, "no"],
          ["El Faraón", "Oficina 3B", 5, "2026-10-04", "11:00", "11:48", 1, 90, "sí"],
          ["Manicomio", "Despedida Laura", 8, "2026-10-04", "20:15", "21:10", 3, 136, "sí"],
          ["Laboratorio Z", "Familia Ortega", 3, "2026-10-05", "12:00", "13:00", 4, 66, "no"],
          ["Manicomio", "Los Novatos", 2, "2026-10-05", "16:45", "17:40", 0, 50, "sí"]])

# 12. Trail (carrera del 2026-10-18; tiempo en HH:MM; vacío = no terminó)
escribir("trail.csv",
         ["dorsal", "nombre", "apellido", "fecha_nac", "sexo", "distancia_km", "tiempo", "desnivel_m", "club"],
         [[101, "Lucía", "Ferrer", "1988-04-12", "F", 42, "05:12", 2300, "CA Montaña"],
          [102, "Jorge", "Saiz", "1975-11-30", "M", 42, "04:48", 2300, None],
          [103, "Marta", "Iglesias", "1996-07-05", "F", 21, "02:21", 1100, "Trail Sierra"],
          [104, "Iñaki", "Etxeberria", "1969-01-22", "M", 42, "06:05", 2300, "CA Montaña"],
          [105, "Sara", "Domínguez", "2001-09-14", "F", 21, "02:05", 1100, "Trail Sierra"],
          [106, "Raúl", "Pastor", "1983-12-03", "M", 21, None, 1100, None],
          [107, "Elena", "Vidal", "1992-02-28", "F", 42, "05:33", 2300, "Independiente"]])

print("CSV generados en", DIR)
