"""Genera los 10 CSV del lote 2 del banco de pruebas de columnas calculadas.

Uso: python3 generar_csv.py   (escribe los CSV junto a este script)
"""
import csv
from decimal import Decimal
from pathlib import Path

DIR = Path(__file__).resolve().parent

DATOS = {
    "taller_mecanico.csv": (
        ["id_orden", "matrícula", "fecha_entrada", "fecha_salida", "horas_mo",
         "tarifa_hora", "coste piezas", "total_facturado", "km"],
        [
            ["OT-101", "1234-KLM", "2026-03-02", "2026-03-04", "3.5", "45", "120.40", "320.00", "85400"],
            ["OT-102", "5678-BCD", "2026-03-03", "2026-03-03", "1.0", "45", "0", "55.00", "123900"],
            ["OT-103", "9012-FGH", "2026-03-05", "2026-03-12", "12.0", "50", "860.00", "1650.00", "45210"],
            ["OT-104", "3456-JKL", "2026-03-09", "2026-03-10", "2.5", "45", "", "140.00", "201330"],
            ["OT-105", "7890-MNP", "2026-03-10", "2026-03-13", "6.0", "50", "310.75", "700.00", "67020"],
            ["OT-106", "2468-RST", "2026-03-16", "2026-03-16", "0.5", "45", "18.90", "45.00", "9800"],
            ["OT-107", "1357-VWX", "2026-03-17", "2026-03-20", "8.0", "50", "455.00", "980.00", "150075"],
            ["OT-108", "8642-YZB", "2026-03-23", "2026-03-25", "4.0", "45", "95.20", "290.00", "98760"],
        ],
    ),
    "academia_idiomas.csv": (
        ["alumno", "idioma", "nivel", "nota_oral", "nota_escrita", "asistencias",
         "clases_totales", "cuota_mensual", "meses_pagados", "fecha_alta"],
        [
            ["Lucía Gómez", "inglés", "B1", "7.5", "6.8", "22", "24", "85", "6", "2025-09-15"],
            ["Mateo Ruiz", "francés", "A2", "5.0", "4.2", "15", "24", "85", "6", "2025-09-15"],
            ["Sara Iglesias", "inglés", "C1", "9.1", "8.7", "24", "24", "110", "9", "2025-01-10"],
            ["Hugo Martín", "alemán", "A1", "4.5", "5.5", "10", "20", "90", "3", "2026-02-01"],
            ["Carmen Vidal", "inglés", "B2", "6.0", "", "18", "24", "95", "6", "2025-09-20"],
            ["Iván Torres", "italiano", "A1", "8.0", "7.0", "0", "0", "80", "1", "2026-11-25"],
            ["Elena Sanz", "francés", "B1", "6.5", "7.5", "20", "22", "85", "4", "2026-06-03"],
            ["Pablo Ortega", "alemán", "A2", "3.8", "4.9", "12", "20", "90", "5", "2026-03-10"],
            ["Noa Prieto", "inglés", "B1", "7.0", "7.0", "19", "24", "85", "7", "2025-11-05"],
        ],
    ),
    "granja_avicola.csv": (
        ["lote", "nave", "gallinas", "huevos_semana", "huevos_rotos", "pienso_kg",
         "precio_docena", "fecha_entrada_lote"],
        [
            ["L01", "Nave A", "1200", "7380", "110", "840", "2.10", "2025-10-01"],
            ["L02", "Nave A", "950", "5600", "62", "665", "2.10", "2025-11-15"],
            ["L03", "Nave B", "1500", "9800", "245", "1050", "1.95", "2025-08-20"],
            ["L04", "Nave B", "0", "0", "0", "0", "1.95", "2026-12-01"],
            ["L05", "Nave C", "800", "4130", "38", "560", "2.25", "2026-01-10"],
            ["L06", "Nave C", "1100", "6900", "95", "", "2.25", "2025-12-05"],
            ["L07", "Nave D", "700", "4480", "51", "490", "2.40", "2026-02-14"],
        ],
    ),
    "hotel_reservas.csv": (
        ["reserva", "habitación", "tipo", "check_in", "check_out", "huéspedes",
         "precio_noche", "descuento_pct", "extras"],
        [
            ["R-2001", "101", "doble", "2026-07-03", "2026-07-07", "2", "95", "0", "30.50"],
            ["R-2002", "204", "suite", "2026-07-04", "2026-07-06", "2", "210", "10", "0"],
            ["R-2003", "105", "individual", "2026-07-10", "2026-07-11", "1", "60", "0", "12.00"],
            ["R-2004", "310", "familiar", "2026-07-12", "2026-07-19", "4", "140", "15", "85.20"],
            ["R-2005", "102", "doble", "2026-08-01", "2026-08-03", "2", "105", "5", ""],
            ["R-2006", "208", "suite", "2026-08-14", "2026-08-18", "3", "230", "0", "150.00"],
            ["R-2007", "107", "individual", "2026-08-20", "2026-08-22", "1", "65", "20", "0"],
            ["R-2008", "305", "familiar", "2026-08-28", "2026-09-02", "5", "150", "10", "40.00"],
        ],
    ),
    "gimnasio_socios.csv": (
        ["socio", "edad", "peso_kg", "altura_cm", "cuota €", "minutos_semana",
         "fecha_alta", "fecha_baja"],
        [
            ["S-01", "34", "82.5", "178", "39.90", "240", "2024-02-10", ""],
            ["S-02", "27", "61.0", "165", "29.90", "150", "2025-06-01", "2026-01-31"],
            ["S-03", "45", "95.2", "182", "39.90", "90", "2023-09-15", ""],
            ["S-04", "52", "70.4", "170", "24.90", "0", "2025-01-20", "2025-04-20"],
            ["S-05", "19", "58.3", "160", "29.90", "320", "2026-03-01", ""],
            ["S-06", "38", "", "175", "39.90", "180", "2024-11-11", "2026-06-30"],
            ["S-07", "61", "77.0", "168", "24.90", "135", "2022-05-05", ""],
            ["S-08", "31", "88.1", "190", "39.90", "405", "2025-10-10", ""],
        ],
    ),
    "imprenta_pedidos.csv": (
        ["pedido", "cliente", "trabajo", "uds", "coste unitario", "PVP unitario",
         "peso_ud_g", "fecha_pedido", "fecha_entrega", "plazo_prometido_dias"],
        [
            ["P-501", "Librería Atenea", "folletos", "5000", "0.04", "0.09", "6", "2026-04-01", "2026-04-06", "5"],
            ["P-502", "Ayto. Villalba", "carteles", "300", "0.85", "1.60", "45", "2026-04-02", "2026-04-10", "7"],
            ["P-503", "Bodegas Lur", "etiquetas", "12000", "0.012", "0.03", "1.5", "2026-04-03", "2026-04-08", "5"],
            ["P-504", "Club Náutico", "revistas", "800", "1.90", "3.20", "180", "2026-04-07", "2026-04-21", "10"],
            ["P-505", "Clínica Dental Sur", "tarjetas", "1000", "0.03", "0.08", "2", "2026-04-08", "2026-04-09", "3"],
            ["P-506", "Editorial Brisa", "libros", "250", "4.75", "9.50", "420", "2026-04-10", "2026-04-30", "15"],
            ["P-507", "Gimnasio Forma", "flyers", "0", "0.05", "0.10", "5", "2026-04-14", "", "4"],
            ["P-508", "Restaurante Olmo", "menús", "150", "2.20", "4.00", "60", "2026-04-15", "2026-04-20", "5"],
        ],
    ),
    "farmacia_ventas.csv": (
        ["codigo", "producto", "categoría", "uds", "pvp_sin_iva", "iva_%",
         "coste_compra", "imp_neto", "stock", "stock_min"],
        [
            ["F001", "Ibuprofeno 600 mg", "medicamento", "140", "2.50", "4", "1.40", None, "60", "40"],
            ["F002", "Crema solar SPF50", "dermocosmética", "35", "14.90", "21", "8.20", None, "12", "15"],
            ["F003", "Paracetamol 1 g", "medicamento", "210", "1.95", "4", "1.05", None, "90", "50"],
            ["F004", "Mascarillas FFP2 (10)", "sanitario", "48", "6.20", "21", "3.10", None, "0", "20"],
            ["F005", "Vitamina D gotas", "suplemento", "22", "9.80", "10", "5.40", None, "30", "10"],
            ["F006", "Tiritas surtidas", "sanitario", "64", "3.40", "21", "1.60", None, "25", "25"],
            ["F007", "Champú anticaspa", "dermocosmética", "0", "7.75", "21", "4.10", None, "18", "8"],
            ["F008", "Omeprazol 20 mg", "medicamento", "95", "2.80", "4", "", None, "45", "30"],
            ["F009", "Probióticos", "suplemento", "17", "16.50", "10", "9.90", None, "9", "12"],
        ],
    ),
    "club_deportivo.csv": (
        ["player", "team", "matches_played", "goals", "assists", "minutes",
         "yellow_cards", "birth_date"],
        [
            ["Álex Moreno", "Infantil A", "18", "12", "5", "1360", "2", "2012-03-14"],
            ["Bruno Díaz", "Infantil A", "20", "3", "9", "1680", "4", "2012-11-02"],
            ["Carla Núñez", "Cadete", "15", "9", "2", "1100", "1", "2010-07-21"],
            ["Dani Ferrer", "Cadete", "0", "0", "0", "0", "0", "2010-01-30"],
            ["Eva Soler", "Juvenil", "22", "17", "6", "1890", "3", "2008-09-09"],
            ["Fran Gil", "Juvenil", "19", "0", "4", "1520", "6", "2009-02-17"],
            ["Gael Pons", "Infantil A", "12", "5", "1", "640", "0", "2012-05-05"],
            ["Hana Ríos", "Cadete", "17", "6", "8", "1230", "2", "2010-12-12"],
            ["Iker Vega", "Juvenil", "21", "11", "3", "1770", "5", "2008-04-30"],
        ],
    ),
    "alquiler_bicis.csv": (
        ["Alquiler", "Bici", "Tipo", "Fecha inicio", "Fecha fin", "Km recorridos",
         "Tarifa día (€)", "Fianza", "Daños"],
        [
            ["A-01", "B12", "urbana", "2026-04-29", "2026-05-01", "42.5", "12", "50", "0"],
            ["A-02", "E04", "eléctrica", "2026-05-02", "2026-05-02", "18.0", "25", "100", "0"],
            ["A-03", "M07", "montaña", "2026-05-05", "2026-05-09", "163.2", "18", "80", "35"],
            ["A-04", "B03", "urbana", "2026-05-10", "2026-05-11", "27.8", "12", "50", "0"],
            ["A-05", "E09", "eléctrica", "2026-05-15", "2026-05-22", "311.0", "22", "100", "60"],
            ["A-06", "M02", "montaña", "2026-05-16", "2026-05-17", "", "18", "80", "0"],
            ["A-07", "B12", "urbana", "2026-05-23", "2026-05-30", "95.4", "10", "50", ""],
            ["A-08", "E04", "eléctrica", "2026-06-02", "2026-06-05", "88.8", "25", "100", "0"],
        ],
    ),
    "panaderia_produccion.csv": (
        ["fecha", "producto", "piezas_hechas", "piezas_vendidas", "precio_venta",
         "coste_ud", "harina_g", "horno_min"],
        [
            ["2026-10-05", "barra", "320", "298", "1.10", "0.38", "250", "25"],
            ["2026-10-05", "croissant", "120", "120", "1.45", "0.52", "60", "18"],
            ["2026-10-06", "barra", "300", "271", "1.10", "0.38", "250", "25"],
            ["2026-10-06", "pan integral", "80", "64", "2.60", "0.95", "450", "40"],
            ["2026-10-07", "ensaimada", "0", "0", "1.80", "0.70", "90", "22"],
            ["2026-10-08", "barra", "310", "305", "1.10", "0.38", "250", "25"],
            ["2026-10-09", "croissant", "150", "131", "1.45", "0.52", "60", "18"],
            ["2026-10-10", "pan integral", "90", "", "2.60", "0.95", "450", "40"],
        ],
    ),
}


def main():
    # imp_neto de la farmacia = uds * pvp_sin_iva (coherente con los datos)
    for fila in DATOS["farmacia_ventas.csv"][1]:
        fila[7] = f"{Decimal(fila[3]) * Decimal(fila[4]):.2f}"
    for nombre, (cab, filas) in DATOS.items():
        assert 6 <= len(filas) <= 10, nombre
        assert all(len(f) == len(cab) for f in filas), nombre
        with open(DIR / nombre, "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, lineterminator="\n")
            w.writerow(cab)
            w.writerows(filas)
        print(f"{nombre}: {len(filas)} filas")


if __name__ == "__main__":
    main()
