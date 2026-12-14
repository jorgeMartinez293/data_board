#!/usr/bin/env python3
"""Genera los 14 CSV del lote 7 (biblioteca estandar)."""
import csv
import os

DIR = os.path.dirname(os.path.abspath(__file__))

DATOS = {
    "luthier_encargos.csv": (
        ["encargo", "instrumento", "cliente", "Coste madera (€)", "coste_herrajes", "horas taller",
         "tarifa €/h", "precio_final", "fecha_encargo", "fecha_entrega"],
        [
            ["L-101", "guitarra clásica", "Marta Ibáñez", 320, 85.5, 140, 22, 4900, "2026-01-12", "2026-03-20"],
            ["L-102", "ukelele", "Jorge Peña", 95, 30, 48, 22, 1450, "2026-02-03", "2026-03-01"],
            ["L-103", "violín", "Ana Soler", 410, 120.75, 210, 25, 7200, "2026-02-15", "2026-06-30"],
            ["L-104", "laúd", "Pablo Ruiz", 280, "", 160, 22, 5100, "2026-03-02", "2026-05-18"],
            ["L-105", "guitarra flamenca", "Lucía Mora", 350, 90, 150, 24, 5600, "2026-04-10", ""],
            ["L-106", "bandurria", "Tomás Gil", 150, 45.25, 90, 22, 2600, "2026-04-22", "2026-06-05"],
        ],
    ),
    "esgrima_tiradores.csv": (
        ["Tirador", "arma", "fecha_nac", "asaltos_ganados", "asaltos_perdidos", "touches_given",
         "touches_received", "cuota_mensual"],
        [
            ["Irene Vidal", "florete", "2004-05-17", 12, 4, 61, 38, 45],
            ["Diego Sanz", "espada", "1998-11-02", 8, 8, 52, 50, 45],
            ["Carla Núñez", "sable", "2009-01-25", 0, 0, 0, 0, 30],
            ["Óscar Prieto", "espada", "1985-07-09", 15, 3, 70, 31, 45],
            ["Nerea Gómez", "florete", "2012-09-30", 5, 9, 33, 47, 30],
            ["Hugo Castro", "sable", "2001-03-14", 10, 6, 58, 44, 45],
        ],
    ),
    "caracoles_lotes.csv": (
        ["lote", "fecha_entrada", "fecha_salida", "peso_ini_kg", "peso_fin_kg", "pienso_kg",
         "mortalidad_%", "precio_€/kg"],
        [
            ["C1", "2026-02-01", "2026-05-02", 120, 410.5, 262, 4.5, 6.8],
            ["C2", "2026-02-20", "2026-05-25", 95, 330, 205, 6, 6.8],
            ["C3", "2026-03-10", "2026-06-14", 140, 455.2, 300, 3.2, 7.1],
            ["C4", "2026-04-05", "", 110, "", 180, "", 7.1],
            ["C5", "2026-04-28", "2026-08-01", 100, 362, 228, 5.5, 7.4],
            ["C6", "2026-05-15", "2026-08-20", 130, 421, 272, 4, 7.4],
        ],
    ),
    "refugio_ocupacion.csv": (
        ["fecha", "huéspedes", "plazas", "cenas", "precio cena", "precio noche", "agua (L)", "ingresos_totales"],
        [
            ["2026-07-01", 28, 40, 25, 18, 22, 1350],
            ["2026-07-02", 35, 40, 33, 18, 22, 1610],
            ["2026-07-03", 40, 40, 38, 18, 22, 1820],
            ["2026-07-04", 22, 40, 20, 18, 22, 1100],
            ["2026-07-05", 0, 40, 0, 18, 22, 180],
            ["2026-07-06", 31, 40, 30, 20, 24, 1490],
            ["2026-07-07", 37, 40, 36, 20, 24, 1705],
        ],
    ),
    "tatuajes_citas.csv": (
        ["fecha", "Cliente", "Diseño", "Área (cm²)", "hora_inicio", "hora_fin", "tarifa_hora", "propina", "depósito"],
        [
            ["2026-09-03", "Laura P.", "mandala", 150, "10:00", "13:30", 90, 20, 100],
            ["2026-09-03", "Raúl M.", "lettering", 40, "11:15", "12:00", 90, 0, 50],
            ["2026-09-04", "Sofía T.", "realismo", 300, "09:30", "15:45", 110, 50, 200],
            ["2026-09-04", "Iker L.", "tradicional", 80, "16:00", "18:20", 90, "", 80],
            ["2026-09-05", "Noa R.", "acuarela", 120, "12:10", "14:40", 100, 15, 100],
            ["2026-09-05", "Mario B.", "geométrico", 60, "17:05", "18:00", 90, 10, 50],
        ],
    ),
    "globos_vuelos.csv": (
        ["pilot", "balloon", "date", "takeoff", "landing", "distance_km", "max_alt_ft", "propane_l", "pax", "ticket_eur"],
        [
            ["Elena Ríos", "Aurora", "2026-06-14", "06:40", "08:05", 18.4, 3200, 180, 6, 210],
            ["Marc Font", "Cierzo", "2026-06-14", "06:55", "07:50", 11.2, 2500, 125, 4, 210],
            ["Elena Ríos", "Aurora", "2026-06-21", "06:35", "08:20", 23.9, 4100, 205, 8, 195],
            ["Javier Olmo", "Nube", "2026-06-21", "07:10", "08:00", 9.6, 1800, 110, 0, 195],
            ["Marc Font", "Cierzo", "2026-06-28", "06:45", "08:15", 20.3, 3600, 190, 5, 225],
            ["Javier Olmo", "Nube", "2026-06-28", "06:50", "07:58", 14.75, 2900, 140, 7, 225],
        ],
    ),
    "filatelia_subasta.csv": (
        ["Lote", "País", "Año emisión", "Precio salida", "Valor catálogo", "Puja final", "% comisión",
         "fecha_subasta", "estado"],
        [
            ["F-01", "España", 1850, 1200, 2200, 1980, 15, "2026-10-04", "vendido"],
            ["F-02", "Cuba", 1898, 300, 380, 410, 15, "2026-10-04", "vendido"],
            ["F-03", "Francia", 1923, 150, 260, "", 12, "2026-10-04", "retirado"],
            ["F-04", "Chile", 1867, 800, 1100, 1325, 15, "2026-10-11", "vendido"],
            ["F-05", "Japón", 1871, 2500, 3000, 2610, 18, "2026-10-11", "vendido"],
            ["F-06", "México", 1931, 450, 590, 615, 12, "2026-10-11", "vendido"],
        ],
    ),
    "alpacas_rebano.csv": (
        ["nombre", "sexo", "f_nacim", "peso_kg", "vellon_g", "micras", "color", "precio_fibra_eur_kg"],
        [
            ["Canela", "H", "2019-04-12", 62.5, 2350, 21.4, "marrón", 38],
            ["Trueno", "M", "2016-08-30", 71, 3100, 26.8, "negro", 30],
            ["Nieve", "H", "2021-05-02", 55.2, 1980, 18.9, "blanco", 45],
            ["Pampa", "M", "2018-11-19", 68.4, 2720, 23.5, "gris", 38],
            ["Lucero", "H", "2022-07-07", 49, "", 19.6, "blanco", 45],
            ["Tizón", "M", "2015-03-23", 74.8, 3350, 28.2, "negro", 30],
        ],
    ),
    "escape_room_partidas.csv": (
        ["fecha", "sala", "grupo", "n_jug", "min_usados", "limite_min", "pistas", "precio_pp", "escapado"],
        [
            ["2026-11-06", "La Cripta", "Los Linces", 4, 52, 60, 2, 18, "sí"],
            ["2026-11-06", "Laboratorio X", "Familia Ortega", 6, 60, 60, 5, 16, "no"],
            ["2026-11-07", "La Cripta", "Team Bravo", 3, 47, 60, 1, 20, "sí"],
            ["2026-11-07", "El Submarino", "Amigas del 5º", 5, 68, 75, 3, 17, "sí"],
            ["2026-11-08", "Laboratorio X", "Los Chicos", 2, 55, 60, 0, 22, "sí"],
            ["2026-11-08", "El Submarino", "Despedida Ana", 7, 75, 75, 6, 15, "no"],
        ],
    ),
    "ascensores_revisiones.csv": (
        ["edificio", "direccion", "paradas", "viajes_mes", "averias_año", "ult_revision", "periodicidad_dias",
         "carga_max_kg", "personas_max"],
        [
            ["Torre Alba", "C/ Mayor 12", 14, 9200, 3, "2026-09-15", 90, 1000, 13],
            ["Residencial Olivo", "Av. del Río 4", 6, 2100, 0, "2026-10-02", 180, 450, 6],
            ["Oficinas Puerto", "Pl. del Puerto 1", 9, 5400, 5, "2026-07-28", 90, 800, 10],
            ["Hotel Brisa", "Paseo Marítimo 33", 8, 7600, 2, "2026-08-30", 120, 675, 8],
            ["Colegio Arce", "C/ Arce 7", 4, 1300, 1, "2026-06-10", 180, 450, 6],
            ["Parking Norte", "C/ Norte s/n", 5, 0, 0, "2026-11-20", 180, 1600, 21],
        ],
    ),
    "salinas_produccion.csv": (
        ["semana_inicio", "evaporación (mm)", "lluvia_mm", "sal_t", "salinidad_g_l", "Temp media (°C)", "operarios"],
        [
            ["2026-06-01", 41.2, 0, 18.5, 245, 24.3, 6],
            ["2026-06-08", 45.8, 2.4, 21.2, 252, 25.9, 6],
            ["2026-06-15", 38.1, 11.6, 14.9, 231, 23.1, 5],
            ["2026-06-22", 50.3, 0, 24.7, 260, 27.4, 7],
            ["2026-06-29", 52.6, 0, 26.1, 266, 28.8, 7],
            ["2026-07-06", 47.9, 5.2, "", 249, 27.0, 7],
            ["2026-07-13", 55.4, 0, 28.3, 271, 29.6, 8],
        ],
    ),
    "peluqueria_canina.csv": (
        ["perro", "raza", "peso (kg)", "servicio", "precio_base", "dto %", "fecha_cita", "hora_llegada",
         "hora_recogida", "dueño"],
        [
            ["Toby", "caniche", 7.5, "baño y corte", 45, 10, "2026-11-20", "09:15", "11:00", "Elena Martín"],
            ["Luna", "golden retriever", 31.2, "baño", 55, 0, "2026-11-20", "10:00", "11:40", "Paco Díaz"],
            ["Kira", "pastor alemán", 34.8, "deslanado", 65, 15, "2026-11-21", "09:30", "12:15", "Rosa León"],
            ["Coco", "yorkshire", 3.1, "corte", 35, "", "2026-11-21", "11:00", "12:10", "Iván Sáez"],
            ["Bruno", "bulldog francés", 12.4, "baño", 40, 5, "2026-11-22", "16:00", "17:05", "Celia Ramos"],
            ["Maya", "border collie", 18.9, "baño y corte", 50, 20, "2026-11-22", "17:20", "19:00", "Ángel Vela"],
        ],
    ),
    "veleros_alquiler.csv": (
        ["barco", "modelo", "LOA_ft", "salida", "regreso", "tarifa_dia", "fianza", "millas", "gasoil_l",
         "con_patron", "tripulantes"],
        [
            ["Brisa", "Bavaria 37", 37, "2026-08-01", "2026-08-08", 310, 1500, 182, 95, "no", 6],
            ["Gaviota", "Beneteau 41", 41, "2026-08-03", "2026-08-06", 390, 2000, 74, 40, "sí", 8],
            ["Albatros", "Dufour 35", 35, "2026-08-05", "2026-08-15", 280, 1500, 260, 130, "no", 4],
            ["Marea", "Hanse 45", 45, "2026-08-10", "2026-08-12", 450, 2500, 0, 12, "sí", 9],
            ["Céfiro", "Jeanneau 33", 33, "2026-08-12", "2026-08-19", 250, 1200, 151, 70, "no", 5],
        ],
    ),
    "velas_artesanas.csv": (
        ["ref", "aroma", "cera_g", "cera_eur_kg", "coste_mecha", "coste_envase", "coste_unitario",
         "uds_fabricadas", "uds_vendidas", "PVP", "horas_combustion"],
        [
            ["V-LAV", "lavanda", 180, 9.5, 0.12, 1.8, 120, 104, 14.9, 40],
            ["V-CIT", "citronela", 250, 8.2, 0.15, 2.1, 200, 186, 16.5, 55],
            ["V-VAI", "vainilla", 120, 9.5, 0.1, 1.5, 150, 92, 11.9, 28],
            ["V-MAR", "brisa marina", 300, 10.4, 0.18, 2.6, 80, 0, 21.5, 65],
            ["V-CAN", "canela", 200, 8.2, 0.12, 1.9, 0, 0, 15.5, ""],
            ["V-RSA", "rosa", 160, 11.0, 0.1, 1.7, 90, 77, 13.9, 35],
        ],
    ),
}


def main():
    for nombre, (cab, filas) in DATOS.items():
        if nombre == "refugio_ocupacion.csv":
            # columna derivada: ingresos = huéspedes*precio noche + cenas*precio cena
            filas = [f + [f[1] * f[5] + f[3] * f[4]] for f in filas]
        if nombre == "velas_artesanas.csv":
            # columna derivada: coste unitario = cera(kg)*€/kg + mecha + envase
            nuevas = []
            for f in filas:
                cu = round(f[2] / 1000 * f[3] + f[4] + f[5] + 1e-9, 2)
                nuevas.append(f[:6] + [f"{cu:.2f}"] + f[6:])
            filas = nuevas
        assert all(len(f) == len(cab) for f in filas), nombre
        with open(os.path.join(DIR, nombre), "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(cab)
            w.writerows(filas)


if __name__ == "__main__":
    main()
