"""Genera los 14 CSV del lote 5 (biblioteca estándar)."""
import csv
import os

DIR = os.path.dirname(os.path.abspath(__file__))


def escribir(nombre, cabecera, filas):
    with open(os.path.join(DIR, nombre), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cabecera)
        for fila in filas:
            w.writerow(["" if v is None else v for v in fila])


def f2(x):
    return f"{x:.2f}"


# 1. Apicultura
colm = [
    ("C-01", "Sierra Norte", "18.5", "9.20", "12.50", 10, "2026-05-14"),
    ("C-02", "Sierra Norte", "22.0", "9.20", "15.00", 10, "2026-05-20"),
    ("C-03", "Valle Bajo", "0", "8.50", "9.80", 8, "2026-06-02"),
    ("C-04", "Valle Bajo", "14.2", "8.50", "11.00", 8, "2026-04-28"),
    ("C-05", "Romeral", "25.3", "10.00", "18.40", 12, "2026-06-15"),
    ("C-06", "Romeral", "19.8", "10.00", None, 12, "2026-05-30"),
]
escribir(
    "colmenas.csv",
    ["colmena", "apiario", "kg_miel", "precio_kg_€", "ingreso_total_€", "coste_tratamiento",
     "n_cuadros", "fecha_ultima_revision"],
    [(c, a, kg, p, f2(round(float(kg) * float(p), 2)), ct, n, fe) for c, a, kg, p, ct, n, fe in colm],
)

# 2. Observatorio astronómico (sesiones públicas)
escribir(
    "observatorio_sesiones.csv",
    ["fecha", "hora_inicio", "hora_fin", "objeto", "telescopio", "Apertura (mm)", "Focal (mm)",
     "nubosidad_pct", "asistentes", "precio_entrada"],
    [
        ("2026-03-02", "20:30", "22:15", "Luna", "Dobson", 254, 1200, 10, 18, "6.00"),
        ("2026-03-07", "21:00", "23:40", "Pléyades", "Refractor", 120, 900, 35, 31, "6.00"),
        ("2026-03-13", "20:45", "22:00", "Júpiter", "Dobson", 254, 1200, 60, 9, "6.00"),
        ("2026-03-21", "21:15", "23:50", "Nebulosa de Orión", "Schmidt-Cassegrain", 203, 2032, 25, 27, "8.00"),
        ("2026-03-27", "22:00", "23:30", "Saturno", "Schmidt-Cassegrain", 203, 2032, 0, 25, "8.00"),
        ("2026-04-04", "21:30", "23:05", "M13", "Dobson", 254, 1200, 50, 0, "8.00"),
        ("2026-04-09", "20:50", "22:35", "Andrómeda", "Refractor", 120, 900, 80, 14, "6.00"),
    ],
)

# 3. Taller de reparación de bicicletas
escribir(
    "taller_bicis.csv",
    ["orden", "cliente", "fecha_entrada", "fecha_entrega", "horas_mano_obra", "tarifa_hora",
     "coste_piezas", "descuento_pct"],
    [
        ("OT-101", "Marta Ruiz", "2026-09-01", "2026-09-03", "1.5", 28, "34.90", 0),
        ("OT-102", "Joan Vidal", "2026-09-02", "2026-09-09", "3.0", 28, "112.00", 10),
        ("OT-103", "Lucía Gómez", "2026-09-04", None, "0.5", 28, "0.00", 0),
        ("OT-104", "Pedro Sanz", "2026-09-05", "2026-09-06", "2.25", 32, "58.50", 5),
        ("OT-105", "Ana Torres", "2026-09-08", "2026-09-15", "4.0", 32, "210.00", 15),
        ("OT-106", "Iker Etxeberria", "2026-09-10", "2026-09-12", "1.0", 28, "12.30", 0),
        ("OT-107", "Sofía Marín", "2026-09-11", "2026-09-18", "2.75", 32, "76.40", 10),
    ],
)

# 4. Torneo de ajedrez
escribir(
    "ajedrez_torneo.csv",
    ["Jugador", "Club", "ELO inicial", "ELO final", "Partidas", "Victorias", "Tablas", "Derrotas",
     "Fecha nacimiento"],
    [
        ("Laura Méndez", "Peón Negro", 1850, 1878, 7, 4, 2, 1, "1994-03-12"),
        ("Tomás Rey", "Caballo Loco", 2105, 2096, 7, 3, 3, 1, "1979-11-30"),
        ("Nerea Ibáñez", "Peón Negro", 1540, 1592, 7, 3, 2, 2, "2009-12-05"),
        ("Diego Fuentes", "Torre Blanca", 1995, 2012, 7, 4, 1, 2, "1988-12-01"),
        ("Carmen Llorente", "Caballo Loco", 1720, 1701, 6, 2, 1, 3, "1965-07-22"),
        ("Hugo Paredes", "Torre Blanca", 1610, 1610, 0, 0, 0, 0, "2001-02-28"),
        ("Irene Calvo", "Peón Negro", 2010, 1990, 7, 2, 4, 1, "1999-06-14"),
        ("Mateo Gil", "Caballo Loco", 1588, 1605, 7, 3, 1, 3, "2011-04-03"),
    ],
)

# 5. Subasta filatélica
escribir(
    "filatelia_subasta.csv",
    ["lote", "país", "año_emisión", "precio_salida", "precio_remate", "comision_comprador_pct", "pujas"],
    [
        ("L01", "España", 1850, 120, 340, 18, 12),
        ("L02", "Francia", 1849, 200, None, 18, 0),
        ("L03", "Reino Unido", 1840, 950, 1420, 20, 25),
        ("L04", "México", 1856, 80, 96, 18, 3),
        ("L05", "Cuba", 1855, 60, 150, 15, 9),
        ("L06", "España", 1931, 35, 35, 15, 1),
        ("L07", "Italia", 1862, 150, 410, 20, 17),
    ],
)

# 6. Inmersiones de buceo
escribir(
    "buceo_inmersiones.csv",
    ["Inmersión", "Fecha", "Profundidad máx (m)", "Duración (min)", "Presión inicial (bar)",
     "Presión final (bar)", "Volumen botella (L)", "Temp agua (°C)"],
    [
        ("Islas Medas", "2026-08-02", "18.5", 52, 200, 60, 15, 21),
        ("Bajo de Fuera", "2026-08-04", "32.0", 41, 210, 50, 15, 19),
        ("Bajo de Dentro", "2026-08-05", "27.3", 38, 200, 70, 12, None),
        ("Cala Montgó", "2026-08-09", "9.8", 64, 200, 90, 12, 23),
        ("Pecio Thorsa", "2026-08-11", "24.0", 45, 220, 40, 15, 20),
        ("Illa Mateua", "2026-08-14", "14.6", 58, 200, 80, 10, 22),
    ],
)

# 7. Compostaje comunitario (mensual)
escribir(
    "compostaje_mensual.csv",
    ["mes", "kg_entrada", "kg_compost", "horas_volteo", "voluntarios", "coste_eur"],
    [
        ("2026-01-01", 820, 210, 14, 6, "145.00"),
        ("2026-02-01", 760, 198, 12, 5, "132.50"),
        ("2026-03-01", 905, 240, 16, 7, "160.00"),
        ("2026-04-01", 1010, 296, 18, 8, "171.20"),
        ("2026-05-01", 1180, 351, 22, 9, "198.00"),
        ("2026-06-01", 1095, 330, 20, 8, "187.40"),
        ("2026-07-01", 990, 287, 15, 6, "150.00"),
        ("2026-08-01", 870, 255, 10, 0, "120.00"),
    ],
)

# 8. Refugio de montaña (mensual, con ocupación ya calculada)
ref = [
    ("2026-05-01", 40, 20, 312, "6240.00", "4100.00"),
    ("2026-06-01", 40, 30, 655, "13100.00", "5600.00"),
    ("2026-07-01", 40, 31, 1104, "23184.00", "7900.00"),
    ("2026-08-01", 40, 31, 1189, "24969.00", "8350.00"),
    ("2026-09-01", 40, 30, 702, "14040.00", "5900.00"),
    ("2026-10-01", 40, 12, 140, "2660.00", "3200.00"),
    ("2026-11-01", 40, 0, 0, "0.00", "850.00"),
]
escribir(
    "refugio_montana.csv",
    ["Mes", "Plazas", "Días abiertos", "Pernoctaciones", "Ocupación (%)", "Ingresos (€)", "Gastos (€)"],
    [(m, pl, d, pe, (f"{pe / (pl * d) * 100:.1f}" if d else None), i, g) for m, pl, d, pe, i, g in ref],
)

# 9. Taller de luthier (encargos)
escribir(
    "luthier_encargos.csv",
    ["instrumento", "madera", "nombre_cliente", "apellido_cliente", "fecha_encargo", "entrega_prevista",
     "horas_trabajo", "coste_materiales_eur", "precio_acordado_eur", "anticipo_eur"],
    [
        ("Guitarra clásica", "Cedro", "Elena", "Soto", "2026-01-15", "2026-04-30", 158, 620, 3200, 1000),
        ("Violín", "Arce", "Marcos", "Quintana", "2026-02-03", "2026-07-15", 240, 480, 5400, 1500),
        ("Ukelele", "Koa", "Paula", "Ferrer", "2026-03-10", "2026-04-21", 45, 210, 950, 0),
        ("Viola da gamba", "Arce", "Andrés", "de la Vega", "2026-03-22", "2026-11-30", 380, 1150, 9800, 3000),
        ("Laúd", "Nogal", "Rocío", "Benítez", "2026-05-05", "2026-08-14", 130, 390, 2600, 2600),
        ("Bandurria", "Ciprés", "Jaime", "Oller", "2026-06-18", "2026-09-01", 95, 260, 1800, 500),
    ],
)

# 10. Piscifactoría (biomasa ya calculada)
pisc = [
    ("T1", 125, 4500, 350, "47.25", 38, "16.2"),
    ("T2", 120, 5200, 280, "43.68", 61, "16.8"),
    ("T3", 80, 0, 0, "0", 0, "15.1"),
    ("T4", 200, 7800, 410, "92.00", 95, "17.4"),
    ("T5", 150, 6100, 120, "21.96", 140, "15.9"),
    ("T6", 80, 2900, 520, "22.60", 12, "16.6"),
]
escribir(
    "piscifactoria.csv",
    ["tanque", "volumen_m3", "n_peces", "peso_medio_g", "pienso_kg_dia", "bajas_mes", "temp_C", "biomasa_kg"],
    [(t, v, n, p, pi, b, te, f"{n * p / 1000:g}") for t, v, n, p, pi, b, te in pisc],
)

# 11. Traducción autónoma
escribir(
    "traducciones.csv",
    ["proyecto", "par_idiomas", "palabras", "tarifa_palabra_eur", "fecha_recepcion", "plazo_dias",
     "fecha_entrega"],
    [
        ("Manual lavadora", "EN>ES", 4200, "0.08", "2026-10-01", 5, "2026-10-05"),
        ("Web hotel rural", "FR>ES", 2800, "0.09", "2026-10-02", 4, "2026-10-07"),
        ("Contrato arrendamiento", "EN>ES", 6150, "0.10", "2026-10-06", 7, "2026-10-12"),
        ("Catálogo cerámica", "ES>EN", 1900, "0.085", "2026-10-08", 3, "2026-10-08"),
        ("Folleto museo", "DE>ES", 3400, "0.11", "2026-10-12", 6, None),
        ("Subtítulos documental", "EN>ES", 5300, "0.07", "2026-10-15", 10, "2026-10-27"),
        ("Patente válvula", "ES>DE", 7200, "0.12", "2026-10-20", 12, "2026-10-30"),
    ],
)

# 12. Regatas de remo
escribir(
    "regatas_remo.csv",
    ["Tripulación", "Embarcación", "Distancia (m)", "Tiempo (s)", "Remeros", "Peso total (kg)", "Paladas/min"],
    [
        ("Club Náutico Sevilla", "4x", 2000, 372, 4, 312, 34),
        ("Remo Ourense", "8+", 2000, 352, 8, 680, 38),
        ("Getxo Arraun", "2-", 1000, 214, 2, 171, 36),
        ("Real Club Mediterráneo", "1x", 2000, 452, 1, 79, 30),
        ("Banyoles Rem", "4-", 1500, 301, 4, 318, 35),
        ("Club Remo Tortosa", "2x", 2000, 418, 2, 149, 33),
    ],
)

# 13. Estación meteorológica (diaria)
escribir(
    "meteo_diaria.csv",
    ["fecha", "T_max (°C)", "T_min (°C)", "Precip (mm)", "Viento (km/h)", "Humedad (%)"],
    [
        ("2026-07-10", "31.4", "18.2", "0", 14, 35),
        ("2026-07-11", "34.8", "20.1", "0", 22, 24),
        ("2026-07-12", "36.2", "21.5", "0", 31, 19),
        ("2026-07-13", "29.7", "19.8", "12.4", 18, 68),
        ("2026-07-14", "27.3", "17.6", "6.2", 12, 72),
        ("2026-07-15", "30.5", "16.9", None, 9, 45),
        ("2026-07-16", "33.1", "18.8", "0", 26, 28),
        ("2026-07-17", "32.0", "19.4", "1.8", 20, 29),
    ],
)

# 14. Protectora de animales
escribir(
    "protectora_adopciones.csv",
    ["nombre", "especie", "fecha_nacimiento", "fecha_ingreso", "fecha_adopcion", "peso_kg",
     "cuota_adopcion_eur", "gastos_vet_eur"],
    [
        ("Luna", "perro", "2021-04-10", "2025-11-03", "2026-01-20", "18.4", 150, "210.50"),
        ("Misi", "gato", "2023-08-22", "2026-02-14", "2026-03-01", "4.1", 80, "45.00"),
        ("Rocco", "perro", "2016-09-30", "2026-03-28", None, "27.9", 120, "380.75"),
        ("Nala", "gato", "2025-01-05", "2026-05-02", "2026-06-18", "3.2", 80, "62.30"),
        ("Bruno", "perro", "2019-05-02", "2026-05-02", "2026-09-12", "31.5", 120, "120.00"),
        ("Kira", "perro", "2024-12-11", "2026-07-19", None, "12.6", 150, "95.00"),
        ("Tom", "gato", "2012-07-15", "2026-08-30", "2026-10-02", "5.0", 50, "140.00"),
    ],
)

print("CSV generados en", DIR)
