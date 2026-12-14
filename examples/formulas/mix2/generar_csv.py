"""Genera los 12 CSV pequeños del banco mix2 (UTF-8, coma, punto decimal)."""
import os

DIR = os.path.dirname(os.path.abspath(__file__))

CSVS = {
    "mantenimiento_maquinas.csv": """orden,máquina,fecha_aviso,fecha_cierre,horas_parada,coste_piezas_eur,coste_mano_obra_eur,tecnico
OT-101,Prensa hidráulica,2025-03-02,2025-03-04,14.5,320.00,180.00,Marta
OT-102,Torno CNC,2025-03-05,2025-03-05,3.0,0,95.50,Luis
OT-103,Compresor,2025-03-10,2025-03-17,40.0,1250.75,410.00,Marta
OT-104,Cinta transportadora,2025-03-12,,6.5,88.20,60.00,Iván
OT-105,Fresadora,2025-03-20,2025-03-22,11.0,540.00,,Luis
OT-106,Prensa hidráulica,2025-03-25,2025-03-26,8.0,215.40,150.00,Iván
""",
    "club_ajedrez.csv": """socio,fecha_nacimiento,ELO inicial,ELO actual,partidas jugadas,partidas ganadas,cuota anual (€)
Ana Ruiz,1988-06-14,1520,1610,42,20,60
Bruno Gil,2007-11-02,1300,1455,35,19,30
Carmen Soto,1975-01-30,1810,1795,28,11,60
Diego Paz,2012-04-22,1100,1180,0,0,15
Elena Vidal,1999-09-09,1650,1702,51,27,60
Fermín Ros,1962-12-01,1720,1688,19,6,45
Gala Mena,2010-07-18,1250,1390,24,15,15
""",
    "comedor_escolar.csv": """curso,alumnos_matriculados,alumnos_comedor,menus_servidos,precio_menu,dias_lectivos
1º Primaria,48,40,760,4.85,20
2º Primaria,50,44,836,4.85,20
3º Primaria,46,31,589,4.85,20
4º Primaria,52,0,0,4.85,20
5º Primaria,49,38,684,5.10,19
6º Primaria,51,,612,5.10,19
""",
    "ong_donaciones.csv": """Donante,Fecha donación,Importe (€),Desgravación %,Proyecto,País
Fundación Alba,2025-01-15,1500,80,Agua potable,Senegal
Pedro Lago,2025-02-03,120,80,Becas,Perú
Comercial Nerea SL,2025-02-28,3000,40,Agua potable,Senegal
Lucía Ferro,2025-04-11,75.5,80,Huertos,Bolivia
Asoc. Vecinal Norte,2025-05-19,640,35,Becas,Perú
Tomás Rial,2025-06-30,,80,Huertos,Bolivia
Iberia Paper SA,2025-09-12,2200,40,Becas,Perú
""",
    "carrera_trail.csv": """dorsal,nombre,categoria,hora_salida,hora_llegada,distancia_km,desnivel_m
101,Irene Castro,Senior,08:00,10:47,21.5,1250
102,Raúl Blanco,Veterano,08:00,11:32,21.5,1250
103,Sara Núñez,Junior,08:30,09:58,12,640
104,Óscar Lema,Senior,08:00,10:21,21.5,1250
105,Nuria Feijoo,Veterano,08:30,10:05,12,640
106,Hugo Varela,Junior,08:30,,12,640
107,Alba Pazos,Senior,08:00,11:05,21.5,1250
108,Iker Souto,Veterano,08:30,09:51,12,640
""",
    "laboratorio_muestras.csv": """muestra_id,peso_inicial_g,peso_seco_g,humedad_%,temp_C,pH,fecha_recepcion,fecha_analisis
M-01,12.40,9.92,20.0,4,6.8,2025-10-01,2025-10-03
M-02,15.00,13.20,12.0,4,7.1,2025-10-01,2025-10-06
M-03,8.75,7.00,20.0,-18,5.9,2025-10-02,2025-10-02
M-04,20.10,15.08,24.98,4,6.2,2025-10-04,2025-10-09
M-05,10.00,8.50,15.0,22,7.4,2025-10-05,
M-06,9.60,6.72,30.0,-18,6.5,2025-10-07,2025-10-10
""",
    "ayuntamiento_licencias.csv": """expediente,tipo_obra,barrio,presupuesto_ejecucion,tasa_icio_pct,fecha_solicitud,plazo_resolucion_dias,fecha_concesion
LIC-2025-014,Reforma,Centro,18500,4,2025-02-10,30,2025-03-05
LIC-2025-022,Obra nueva,Ensanche,245000,4,2025-02-18,90,2025-05-30
LIC-2025-031,Fachada,Centro,32000,3.5,2025-03-03,45,
LIC-2025-047,Reforma,Puerto,9600,4,2025-03-21,30,2025-04-15
LIC-2025-052,Piscina,Ensanche,27400,4,2025-04-02,45,2025-05-28
LIC-2025-060,Fachada,Puerto,41250,3.5,2025-04-15,45,2025-05-20
LIC-2025-073,Obra nueva,Centro,310800,4,2025-05-06,90,2025-07-31
""",
    "granja_gallinas.csv": """nave,raza,gallinas,huevos_semana,huevos_rotos,pienso_kg_semana,precio_docena_eur
N1,Isa Brown,1200,7350,88,890,2.40
N2,Isa Brown,1150,6900,102,860,2.40
N3,Camperas,600,3020,25,480,3.90
N4,Camperas,0,0,0,0,3.90
N5,Leghorn,980,6120,61,700,2.20
N6,Leghorn,1010,6250,,715,2.20
""",
    "taller_ceramica.csv": """Pieza,Tipo,Arcilla (g),Horas torno,Horas esmaltado,Coste material €,PVP €,Unidades vendidas
Taza grande,Menaje,420,0.75,0.5,3.20,24,18
Cuenco ramen,Menaje,780,1.25,0.75,5.10,38,9
Jarrón alto,Decoración,1650,2.5,1.5,11.80,95,3
Plato llano,Menaje,610,0.5,0.5,4.00,22,25
Lámpara,Decoración,2100,3.0,2.0,18.50,140,0
Maceta mini,Jardín,350,0.4,0.25,2.10,12,40
Maceta grande,Jardín,1900,1.75,1.0,9.90,58,7
""",
    "alquiler_trasteros.csv": """trastero,planta,ancho_m,largo_m,superficie_m2,renta_mes_eur,fecha_inicio,fecha_fin,fianza_eur,inquilino
T-01,-1,2.0,3.0,6.0,65,2024-01-15,2025-01-14,130,Sergio M.
T-02,-1,2.5,4.0,10.0,95,2024-06-01,2026-05-31,190,Rosa T.
T-03,-2,1.5,2.0,3.0,38,2025-02-01,2025-07-31,76,Andrés P.
T-04,-2,3.0,4.5,13.5,120,2023-09-10,2026-09-09,240,Claudia V.
T-05,-1,2.0,2.5,5.0,55,2025-03-01,,110,Jaime L.
T-06,0,4.0,5.0,20.0,185,2024-11-20,2025-11-19,370,Logística Bes SL
T-07,-2,1.0,1.5,1.5,25,2025-05-05,2025-08-04,0,Paula G.
""",
    "bus_lineas.csv": """line,route_name,daily_riders,trips_per_day,km_per_trip,revenue_eur,operating_cost_eur,avg_delay_min
L1,Centro - Hospital,5400,64,11.2,4320,6150,3.5
L2,Estación - Universidad,7200,80,9.8,5760,6980,4.8
L3,Puerto - Polígono,1850,30,14.5,1480,3900,2.1
L4,Circular Norte,3300,48,16.0,2640,5200,6.2
N1,Búho nocturno,420,8,18.3,378,1150,0.0
L5,Aeropuerto,2100,36,22.4,3150,4980,7.9
L6,Barrios Altos,960,24,8.7,768,2210,
L7,Playa (verano),0,0,12.0,0,0,0.0
""",
    "apicultura_colmenas.csv": """colmena,apiario,kg miel 2024,kg miel 2025,cuadros_cria,ult_revision,estado,altitud_m
C-01,Valle,18.5,22.0,6,2025-08-14,fuerte,420
C-02,Valle,21.0,17.5,5,2025-08-14,media,420
C-03,Monte,12.0,15.5,4,2025-08-20,media,980
C-04,Monte,0,9.0,3,2025-08-20,débil,980
C-05,Monte,16.5,,2,2025-07-30,débil,980
C-06,Ribera,25.0,28.5,7,2025-09-02,fuerte,150
C-07,Ribera,19.0,20.0,6,2025-09-02,fuerte,150
""",
}

if __name__ == "__main__":
    for nombre, texto in CSVS.items():
        with open(os.path.join(DIR, nombre), "w", encoding="utf-8", newline="") as f:
            f.write(texto)
    print(f"{len(CSVS)} CSV escritos en {DIR}")
