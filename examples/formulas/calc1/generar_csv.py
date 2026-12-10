"""Genera los 10 CSV pequeños del banco calc1 (datos fijos)."""
from pathlib import Path

DIR = Path(__file__).resolve().parent

CSVS = {
"ventas_tienda.csv": """fecha,producto,categoria,unidades,precio_unitario,coste_unitario,region
2026-01-05,Auriculares,Electrónica,12,45.50,28.00,Norte
2026-01-07,Cafetera,Hogar,5,89.90,52.30,Sur
2026-01-12,Teclado,Electrónica,8,32.00,19.50,Centro
2026-01-15,Sartén,Hogar,15,24.75,11.20,Norte
2026-01-20,Monitor,Electrónica,3,179.00,121.00,Sur
2026-01-22,Lámpara,Hogar,0,39.99,21.00,Centro
2026-01-28,Ratón,Electrónica,20,15.90,7.80,Norte
2026-02-02,Tostadora,Hogar,7,34.50,18.40,Sur
""",
"empleados.csv": """Nombre,Departamento,Salario anual,Fecha alta,Horas semana,Bonus
Lucía Martín,Ventas,31500,2019-03-11,40,2500
Andrés Gil,IT,42000,2021-07-01,40,
Marta Ruiz,Ventas,28900,2023-01-16,30,1200
Pedro Sanz,RRHH,35200,2017-10-02,40,0
Elena Díaz,IT,47800,2015-05-25,40,4000
Javier Mora,Ventas,30100,2022-09-05,35,1800
Carmen Vidal,RRHH,33000,2020-02-17,25,
Sergio León,IT,39500,2024-04-08,40,1500
""",
"inventory.csv": """sku,item,warehouse,qty_on_hand,unit_cost,reorder_level,last_restock
A100,Bolts M6,Madrid,1200,0.08,500,2026-10-02
A101,Nuts M6,Madrid,300,0.05,500,2026-09-15
B200,Hinge,Valencia,85,2.40,100,2026-11-20
B201,Handle,Valencia,0,3.75,50,2026-08-30
C300,Paint 1L,Madrid,42,7.90,30,2026-10-28
C301,Brush,Sevilla,150,1.60,60,
D400,Sandpaper,Sevilla,610,0.35,200,2026-11-05
""",
"consumo_energia.csv": """mes,edificio,kWh,coste €,superficie m2,ocupantes
2026-01-01,Sede,18500,3330.00,2400,120
2026-01-01,Almacén,7200,1224.00,5000,15
2026-01-01,Oficina Norte,5400,1026.00,800,45
2026-02-01,Sede,16900,3042.00,2400,118
2026-02-01,Almacén,6800,1156.00,5000,15
2026-02-01,Oficina Norte,5100,969.00,800,
2026-03-01,Sede,15200,2736.00,2400,121
2026-03-01,Almacén,6100,1037.00,5000,14
2026-03-01,Oficina Norte,4700,893.00,800,44
""",
"pedidos_online.csv": """id_pedido,fecha_pedido,fecha_entrega,importe,gastos_envio,estado,canal
P-001,2026-03-01,2026-03-04,58.40,4.95,entregado,web
P-002,2026-03-02,2026-03-09,120.00,0,entregado,app
P-003,2026-03-03,,35.90,4.95,cancelado,web
P-004,2026-03-05,2026-03-07,210.50,0,entregado,web
P-005,2026-03-06,2026-03-12,74.25,4.95,entregado,marketplace
P-006,2026-03-08,,99.00,0,en tránsito,app
P-007,2026-03-09,2026-03-11,15.60,3.50,entregado,app
P-008,2026-03-10,2026-03-15,142.80,0,devuelto,marketplace
P-009,2026-03-12,2026-03-14,47.30,4.95,entregado,web
P-010,2026-03-13,,63.00,4.95,cancelado,marketplace
""",
"notas_alumnos.csv": """alumno,grupo,Nota Examen,Nota Prácticas,Asistencia %,créditos
Ana,A,7.5,8.0,95,6
Bruno,A,4.2,6.5,70,6
Clara,B,9.1,9.5,100,4.5
David,B,5.0,,80,4.5
Eva,A,6.3,7.0,88,6
Fran,C,3.8,5.5,60,3
Gema,C,8.4,7.8,92,3
Hugo,B,0,4.0,40,4.5
""",
"flota_vehiculos.csv": """matrícula,tipo,km_recorridos,litros_combustible,fecha_revision,coste_mant
1234-KLM,furgoneta,18450,1660,2026-05-12,820.00
5678-BCD,turismo,22100,1370,2026-07-03,540.00
9012-FGH,camión,31800,9540,2026-02-20,2310.00
3456-JKL,turismo,9800,610,2026-09-15,0
7890-MNP,furgoneta,25600,2410,2026-04-28,1150.00
2345-QRS,camión,27400,8030,,1980.00
6789-TVW,eléctrico,15200,0,2026-08-01,300.00
""",
"proyectos.csv": """Proyecto,Cliente,Presupuesto,Gasto real,Fecha inicio,Fecha fin,Estado
Web corporativa,Acme,12000,13450,2026-01-10,2026-03-20,Cerrado
App reservas,Hotel Sol,25000,21800,2026-02-01,2026-06-15,Cerrado
Migración ERP,Industrias Gómez,60000,48200,2026-03-15,,En curso
Auditoría seguridad,Banco Norte,18000,18000,2026-04-01,2026-05-10,Cerrado
Tienda online,Moda Lía,30000,34100,2026-05-05,2026-09-30,Cerrado
Dashboard ventas,Acme,9500,4100,2026-09-01,,En curso
""",
"clinica_citas.csv": """paciente_id,especialidad,fecha_cita,duracion_min,tarifa,pagado
P01,Fisioterapia,2026-11-02,45,40,si
P02,Dermatología,2026-11-02,20,65,si
P03,Fisioterapia,2026-11-03,60,50,no
P04,Nutrición,2026-11-04,30,35,si
P05,Dermatología,2026-11-05,15,65,no
P06,Fisioterapia,2026-11-06,45,40,si
P07,Nutrición,2026-11-09,40,35,si
P08,Psicología,2026-11-10,50,60,si
P09,Psicología,2026-11-11,50,60,no
""",
"cosechas.csv": """parcela,cultivo,sup_ha,kg_cosechados,precio_kg,fecha_siembra,fecha_cosecha
P1,Tomate,1.2,54000,0.85,2026-03-10,2026-07-25
P2,Pimiento,0.8,22400,1.10,2026-03-20,2026-08-10
P3,Calabacín,0.5,16500,0.70,2026-04-05,2026-06-30
P4,Tomate,2.0,82000,0.80,2026-03-15,2026-08-01
P5,Lechuga,0.6,18000,0.60,2026-02-20,2026-04-30
P6,Pimiento,1.0,0,1.15,2026-04-01,
P7,Melón,1.5,37500,0.95,2026-04-10,2026-08-20
""",
}

if __name__ == "__main__":
    for nombre, texto in CSVS.items():
        (DIR / nombre).write_text(texto, encoding="utf-8")
        print("escrito", nombre)
