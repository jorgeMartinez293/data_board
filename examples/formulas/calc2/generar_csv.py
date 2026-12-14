"""Genera los 12 CSV pequeños del banco calc2 (UTF-8, coma, punto decimal, fechas ISO)."""
from pathlib import Path

DIR = Path(__file__).resolve().parent

CSVS = {
"colmenas.csv": """colmena_id,apiario,fecha_revision,kg_miel,kg_cera,cuadros_ocupados,cuadros_totales,varroa_por_100
C01,Robledal,2026-05-12,18.5,1.2,8,10,1.5
C02,Robledal,2026-05-12,22.0,1.6,9,10,0.8
C03,Brezal,2026-05-14,12.3,0.9,6,10,2.4
C04,Brezal,2026-05-14,0,0.3,3,10,
C05,Brezal,2026-05-15,15.8,1.1,7,12,1.9
C06,Robledal,2026-05-16,25.4,1.8,11,12,0.6
C07,Castañar,2026-05-18,9.7,0.7,5,8,3.1
""",
"alquiler_kayaks.csv": """Fecha,Tipo kayak,Horas alquiler,Precio/hora (€),Descuento %,Personas
2026-07-03,individual,2,12,0,1
2026-07-03,doble,3,18,10,2
2026-07-04,individual,1.5,12,0,1
2026-07-05,doble,4,18,15,2
2026-07-05,sit-on-top,2.5,15,,1
2026-07-06,individual,3,12,5,1
2026-07-07,doble,2,18,0,2
2026-07-07,sit-on-top,1,15,0,1
""",
"funciones_teatro.csv": """obra,sala,fecha,aforo,entradas vendidas,precio_medio_eur,invitaciones
La vida es sueño,Principal,2026-02-06,320,287,18.5,12
La vida es sueño,Principal,2026-02-07,320,320,18.5,0
Luces de bohemia,Sala B,2026-02-13,140,96,14,8
Luces de bohemia,Sala B,2026-02-14,140,131,14,5
Yerma,Principal,2026-02-20,320,214,16,20
Yerma,Sala B,2026-02-21,140,140,15,0
Yerma,Principal,2026-02-22,320,198,16,
""",
"hornadas_ceramica.csv": """hornada,tipo_cocción,fecha_carga,fecha_descarga,temp_máx_°C,piezas_cargadas,piezas_rotas,gas_m3
H-101,bizcocho,2026-03-02,2026-03-04,980,64,2,31.5
H-102,esmalte,2026-03-05,2026-03-07,1240,48,5,44.0
H-103,bizcocho,2026-03-09,2026-03-10,960,70,0,29.8
H-104,esmalte,2026-03-12,2026-03-15,1260,40,7,47.2
H-105,rakú,2026-03-16,2026-03-16,1000,12,3,8.5
H-106,esmalte,2026-03-18,2026-03-20,1230,52,4,
H-107,bizcocho,2026-03-23,2026-03-25,990,66,1,30.9
""",
"curacion_quesos.csv": """batch,cheese_type,date_in,date_out,initial_weight_kg,final_weight_kg,wheels
Q-01,oveja,2026-01-10,2026-04-10,52.0,44.2,20
Q-02,cabra,2026-01-15,2026-03-01,30.5,26.9,15
Q-03,oveja,2026-02-01,2026-05-20,48.8,40.1,18
Q-04,mezcla,2026-02-12,2026-04-02,40.0,34.6,16
Q-05,cabra,2026-03-03,2026-04-14,28.2,24.7,14
Q-06,oveja,2026-03-20,,55.0,,22
""",
"observatorio.csv": """noche,telesc,h_cielo,h_nubes,n_img,n_img_ok,seeing_as
2026-09-01,R40,7.5,0.5,120,104,1.8
2026-09-02,R40,6.0,2.0,85,61,2.3
2026-09-02,C28,6.5,1.5,140,119,2.1
2026-09-05,R40,0,8.0,0,0,
2026-09-06,C28,8.0,0,160,151,1.5
2026-09-07,R40,5.5,2.5,70,52,2.6
2026-09-08,C28,7.0,1.0,150,128,1.9
""",
"refugio_adopciones.csv": """Nombre,Especie,Edad (meses),Fecha ingreso,Fecha adopción,Peso kg,Gastos veterinarios €
Luna,perro,14,2026-01-08,2026-02-20,12.4,85
Tomás,gato,30,2026-01-15,2026-01-29,4.1,40
Rufo,perro,72,2026-01-20,2026-04-02,23.0,210
Mía,gato,5,2026-02-03,2026-02-17,1.9,60
Copo,conejo,10,2026-02-10,2026-03-15,1.6,0
Bruno,perro,36,2026-02-25,,18.7,130
Nala,gato,18,2026-03-01,2026-03-22,3.8,45
""",
"torneo_ajedrez.csv": """jugador,categoría,elo_inicial,elo_final,partidas,victorias,tablas,derrotas
Irene P.,sub18,1650,1688,7,4,2,1
Marcos L.,absoluta,2010,1996,7,3,2,2
Ana G.,absoluta,1890,1921,7,4,1,2
Pablo R.,sub18,1520,1504,7,2,1,4
Lucía M.,veteranos,1780,1795,7,3,3,1
Héctor S.,veteranos,1705,1705,7,2,3,2
Sara T.,absoluta,2105,2131,7,5,1,1
Diego F.,sub18,1430,1449,6,2,2,2
""",
"banco_semillas.csv": """variedad,familia,fecha_recepcion,sobres,semillas_x_sobre,sembradas_test,germinadas_test
Tomate Rosa de Barbastro,solanáceas,2026-02-02,12,25,20,17
Pimiento de Padrón,solanáceas,2026-02-02,8,30,20,15
Judía del Ganxet,leguminosas,2026-02-09,15,40,25,23
Calabaza Cabello de ángel,cucurbitáceas,2026-02-16,6,15,10,7
Lechuga Trocadero,asteráceas,2026-02-23,20,100,50,44
Haba Muchamiel,leguminosas,2026-03-02,10,20,20,0
Melón Piel de sapo,cucurbitáceas,2026-03-09,9,20,0,0
""",
"ensayos_coro.csv": """Fecha,Cuerda,Hora inicio,Hora fin,Asistentes,Convocados
2026-10-05,sopranos,19:00,20:30,11,14
2026-10-05,tenores,19:00,20:15,6,8
2026-10-07,contraltos,18:30,20:00,9,12
2026-10-07,bajos,18:30,19:45,5,7
2026-10-12,sopranos,19:15,21:00,13,14
2026-10-12,tenores,19:15,20:45,8,8
2026-10-14,contraltos,18:45,20:15,10,12
2026-10-14,bajos,18:45,20:00,0,7
""",
"vuelos_parapente.csv": """piloto,date,despegue,hora_despegue,hora_aterrizaje,distancia_km,alt_max_m
Nerea,2026-06-02,Piedrahíta,12:10,14:40,48.5,2650
Javi,2026-06-02,Piedrahíta,12:25,13:35,21.0,2380
Nerea,2026-06-09,Àger,11:50,15:20,72.3,2910
Óscar,2026-06-09,Àger,12:05,12:35,0,1850
Javi,2026-06-16,Castejón,13:00,15:05,39.8,2540
Óscar,2026-06-16,Castejón,12:40,14:10,27.4,
Marta,2026-06-23,Piedrahíta,11:30,16:00,95.1,3120
""",
"rutas_senderismo.csv": """Ruta,Dificultad,Fecha salida,Distancia (km),Desnivel (m),Duración h,Participantes,Cuota €
Hayedo de Tejera Negra,media,2026-04-05,14.2,520,5.0,18,12
Pico Ocejón,alta,2026-04-19,16.8,1150,7.5,11,15
Senda del Cares,media,2026-05-03,22.0,600,6.5,24,20
Laguna Grande,baja,2026-05-17,9.5,250,3.0,30,8
Valle de Iruelas,baja,2026-05-31,11.0,310,,16,8
Peñalara circular,alta,2026-06-14,13.4,980,6.0,0,15
""",
}

if __name__ == "__main__":
    for nombre, texto in CSVS.items():
        (DIR / nombre).write_text(texto, encoding="utf-8")
        print("escrito", nombre, len(texto.strip().splitlines()) - 1, "filas")
