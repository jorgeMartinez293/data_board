# Genera los 12 CSV del banco mix3 (UTF-8, coma, punto decimal, fechas ISO).
import os

DIR = os.path.dirname(os.path.abspath(__file__))

CSVS = {
"queseria_curacion.csv": """lote,tipo_queso,fecha_elaboracion,fecha_venta,peso_inicial_kg,peso_final_kg,precio_eur_kg
Q01,oveja,2026-01-10,2026-04-15,3.20,2.71,24.50
Q02,cabra,2026-01-22,2026-03-05,2.10,1.87,19.90
Q03,vaca,2026-02-03,2026-06-20,4.50,3.62,16.75
Q04,oveja,2026-02-18,2026-07-01,3.05,2.44,26.30
Q05,mezcla,2026-03-01,,2.80,,
Q06,cabra,2026-03-12,2026-05-02,1.95,1.71,21.40
""",
"inmersiones_buceo.csv": """Dive ID,Buceador,Fecha,Hora entrada,Hora salida,Prof. máx (m),Bar inicio,Bar fin,Temp agua (°C)
D1,Lucía,2026-06-02,09:15,10:02,18.4,200,70,19
D2,Marcos,2026-06-02,09:20,09:58,21.0,210,60,19
D3,Lucía,2026-06-09,11:40,12:31,12.5,200,90,21
D4,Iker,2026-06-09,11:45,12:20,25.3,220,,21
D5,Marcos,2026-06-16,08:50,09:47,16.8,200,80,20
D6,Iker,2026-06-23,10:05,10:49,30.1,230,50,18
D7,Lucía,2026-06-23,10:10,11:06,9.7,190,100,18
""",
"lavanderia_pedidos.csv": """pedido,cliente,kg ropa,precio kg,urgente,fecha_entrega,fecha_recogida
L-101,Hostal Brisa,12.5,2.40,no,2026-09-01,2026-09-03
L-102,Sra. Pons,4.0,2.90,si,2026-09-01,2026-09-02
L-103,Peluquería Ana,8.2,2.40,no,2026-09-02,2026-09-07
L-104,Gimnasio Fit,15.0,2.20,si,2026-09-03,2026-09-04
L-105,Sr. Vidal,3.5,2.90,no,2026-09-04,
L-106,Hostal Brisa,10.0,2.40,si,2026-09-05,2026-09-06
""",
"perrera_adopciones.csv": """nombre,raza,fecha_nacimiento,fecha_ingreso,fecha_adopcion,peso_kg,cuota_adopcion
Toby,mestizo,2019-04-12,2026-01-08,2026-02-20,14.2,80
Luna,galgo,2021-11-30,2026-02-14,2026-03-01,22.5,120
Rocky,podenco,2017-06-03,2026-02-27,,18.0,60
Nala,mestizo,2023-08-19,2026-03-10,2026-03-18,9.8,100
Bruno,mastín,2020-01-25,2026-04-02,2026-07-15,48.3,90
Kira,galgo,2022-05-07,2026-04-20,2026-05-04,24.1,120
Coco,chihuahua,2024-02-11,2026-05-05,2026-05-09,2.6,0
""",
"imprenta_pedidos.csv": """Order,Client,Copies,Pages,Unit Cost,Discount %,Total
P-01,Ayto. Lugo,500,12,0.85,10,382.5
P-02,Librería Sol,200,48,2.30,5,437
P-03,Club Remo,1000,4,0.22,15,187
P-04,Estudio Mar,50,120,6.40,0,320
P-05,Colegio Fray,300,24,1.15,8,317.4
P-06,Ayto. Lugo,800,8,0.48,12,337.92
""",
"huerto_cosechas.csv": """parcela,cultivo,superficie_m2,kg_cosechados,agua_litros,fecha_cosecha
A1,tomate,12,38.5,950,2026-08-03
A2,pimiento,8,14.2,610,2026-08-05
B1,calabacín,10,41.0,820,2026-08-07
B2,tomate,15,52.3,1200,2026-08-10
C1,lechuga,6,9.6,0,2026-08-12
C2,judía verde,9,11.4,540,2026-08-15
D1,pimiento,7,,480,2026-08-18
D2,calabacín,11,36.7,880,2026-08-21
""",
"coro_ensayos.csv": """fecha,sopranos,altos,tenores,bajos,convocados,duración (min)
2026-10-01,8,6,4,5,26,90
2026-10-08,7,7,3,5,26,95
2026-10-15,9,6,4,4,26,120
2026-10-22,6,5,2,4,27,80
2026-10-29,8,7,4,5,27,100
2026-11-05,9,7,5,6,27,135
2026-11-12,7,6,3,5,27,90
""",
"vinoteca_catas.csv": """vino,bodega,añada,precio botella,nota_vista,nota_nariz,nota_boca,región
Albar,Bodega Ríos,2019,14.50,8.0,7.5,8.5,Rías Baixas
Cumbre,Viñas Altas,2016,32.00,9.0,8.5,9.0,Ribera
Lienzo,Casa Ferrer,2021,9.90,7.0,7.0,6.5,La Mancha
Sendero,Bodega Ríos,2018,18.75,8.5,9.0,8.0,Rías Baixas
Mirador,Viñas Altas,2020,22.40,7.5,8.0,8.5,Ribera
Raíz,Casa Ferrer,2015,41.00,9.5,9.0,9.5,Priorat
""",
"mudanzas_servicios.csv": """servicio,origen,destino,km,m3,operarios,horas,tarifa €/h·operario
M1,Valencia,Castellón,74,18,3,6.5,22
M2,Madrid,Madrid,12,9,2,4,24
M3,Sevilla,Málaga,206,32,4,11,22
M4,Bilbao,Santander,100,14,3,7.5,25
M5,Zaragoza,Huesca,72,,2,5,22
M6,Murcia,Alicante,85,22,3,8,23
""",
"relojeria_reparaciones.csv": """ticket,marca,tipo_reparación,fecha_entrada,fecha_salida,coste_piezas,horas_mano_obra,iva_%
R01,Seiko,pila,2026-03-02,2026-03-02,8.50,0.25,21
R02,Omega,revisión completa,2026-03-04,2026-04-10,145.00,4.5,21
R03,Casio,correa,2026-03-09,2026-03-11,22.00,0.5,21
R04,Tissot,cristal,2026-03-15,2026-03-29,38.00,1.0,21
R05,Longines,revisión completa,2026-03-20,,160.00,5.0,21
R06,Seiko,cristal,2026-04-01,2026-04-08,30.00,1.0,21
R07,Orient,pila,2026-04-03,2026-04-03,7.00,0.25,21
""",
"banco_alimentos.csv": """Fecha,Donante,Categoría,Kg donados,Kg caducados,Familias atendidas
2026-11-02,Super Norte,legumbres,120,0,15
2026-11-03,Panadería Sol,pan,45,6,9
2026-11-05,Particulares,conservas,80,2,12
2026-11-09,Super Norte,lácteos,95,11,14
2026-11-12,Hotel Mar,frescos,60,9,10
2026-11-16,Particulares,legumbres,35,0,
2026-11-19,Panadería Sol,pan,50,8,8
2026-11-23,Super Norte,conservas,110,1,16
""",
"cetreria_vuelos.csv": """ave,especie,sexo,peso_g,distancia_m,tiempo_s,fecha_vuelo,hora
Aura,halcón peregrino,H,1050,800,22.4,2026-05-04,08:30
Trueno,azor,M,780,350,14.1,2026-05-04,09:10
Sombra,águila de Harris,H,1120,500,25.0,2026-05-11,08:45
Bruma,halcón peregrino,M,640,750,19.8,2026-05-11,09:30
Cierzo,cernícalo,M,190,200,0,2026-05-18,10:00
Niebla,águila de Harris,M,880,450,21.6,2026-05-18,10:40
""",
}

if __name__ == "__main__":
    for nombre, contenido in CSVS.items():
        with open(os.path.join(DIR, nombre), "w", encoding="utf-8", newline="") as f:
            f.write(contenido)
    print(f"{len(CSVS)} CSV escritos en {DIR}")
