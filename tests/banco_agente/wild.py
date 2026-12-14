"""Questions as people ask them, on files with many columns. There is no score: run it and READ the answers.

    uv run python tests/banco_agente/wild.py [--only titanic]
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

from correr_statqa import Cliente  # noqa: E402

from data_board.agent import ChartAgent  # noqa: E402
from data_board.cleaning import apply_fixes, propose_fixes  # noqa: E402
from data_board.profile import Dataset, load_dataset  # noqa: E402
from data_board.settings import Settings  # noqa: E402

ASKED = {
    "modeldata_attrition": ["¿en qué departamento se va más gente?", "¿las horas extra tienen que ver con que la gente se vaya?",
                            "what are the main drivers of attrition?", "¿cuánto gana de media un Manager frente a un Sales_Representative?",
                            "¿qué probabilidad hay de que se vaya alguien de 25 años con horas extra y un sueldo mensual de 2500?"],
    "seaborn_titanic": ["¿qué edad tenía el pasajero más mayor?", "¿cuántos niños viajaban solos?",
                        "histograma de la edad de los que sobrevivieron", "is fare skewed? should I take logs?",
                        "¿qué porcentaje de mujeres de primera clase sobrevivió?"],
    "ggplot2_mpg": ["¿qué fabricante tiene los coches que menos gastan en carretera?", "¿ha mejorado el consumo entre 1999 y 2008?",
                    "compare cty and hwy"],
    "modeldata_ames": ["predict the price of a house with Gr_Liv_Area 2000 built in 1990", "top 5 de barrios más caros",
                       "¿cuánto sube el precio si tiene aire acondicionado central?", "which columns are most correlated with Sale_Price?"],
    "openintro_hfi": ["evolución de hf_score en España", "¿qué regiones tienen más libertad económica (ef_score)? ¿es significativo?",
                      "¿en qué puesto mundial de hf_score está España en 2016?"],
    "ggplot2_txhousing": ["¿en qué ciudad es más alto el precio mediano?", "predice las ventas (sales) de Houston para los próximos 12 meses",
                          "compara el precio mediano de Austin y Dallas",
                          "are sales and median price related in Houston since 2010?"],
    "seaborn_taxis": ["¿a qué hora hay más carreras?", "¿dejan más propina los que pagan con tarjeta?", "¿cuánto cuesta de media cada milla?"],
    "seaborn_tips": ["¿qué porcentaje de propina se deja de media?", "¿los fumadores dejan mayor porcentaje de propina?"],
    "survival_lung": ["¿es normal esta columna?"],      # a file with a single column
    "seaborn_penguins": ["agrupa los pingüinos en grupos parecidos", "escribe un poema sobre los pingüinos", "¿qué más podría analizar aquí?"],
    # second batch, written after iteration 13
    "AER_CPS1985": ["¿cobran menos las mujeres con la misma educación y experiencia?", "does union membership raise wages?",
                    "¿cuánto cobraría una mujer con 16 años de educación y 5 de experiencia?", "¿qué sector paga mejor?"],
    "ggplot2_economics": ["¿cuándo fue máximo el paro?", "¿qué porcentaje de la población estaba en paro en 2010?",
                          "forecast unemploy for the next 2 years", "¿ha bajado la tasa de ahorro desde 1967?"],
    "carData_Salaries": ["¿hay brecha salarial entre hombres y mujeres?", "media de salario por rango y sexo",
                         "¿cuántas mujeres catedráticas (Prof) hay?", "is the salary gap still there among full professors?"],
    "datasets_airquality": ["¿qué mes tiene más ozono?", "¿cuántos datos faltan?", "¿el ozono sube con la temperatura?",
                            "¿cuántos días superó el ozono 100?", "pasa la temperatura a grados centígrados y dame la media"],
    "seaborn_flights": ["predice los pasajeros de 1961", "¿en qué mes vuela más gente?", "¿cuánto creció el tráfico de 1949 a 1960?"],
    "Ecdat_Caschool": ["does class size (str) affect test scores?", "¿y si controlas por la renta y el inglés (elpct)?",
                       "los 10 distritos con mejor nota"],
    "MASS_survey": ["¿los que hacen más ejercicio tienen menos pulso?", "¿fuman más los hombres?", "altura media por sexo",
                    "¿cuántos zurdos hay?"],
    "seaborn_healthexp": ["¿qué país gasta más en sanidad en 2020?", "compara la esperanza de vida de España y Japón",
                          "evolución del gasto en USA y Japón", "does spending more buy a longer life?"],
    "carData_Chile": ["¿qué porcentaje votaría sí entre los mayores de 50?", "¿influye la educación en el voto?"],
    # third batch, written after iteration 15
    "carData_Greene": ["¿qué juez es más duro?", "does the rater's opinion predict the decision?",
                       "¿tienen más éxito los que hablan francés en Montreal que en Toronto?"],
    "AER_NMES1988": ["¿cuántas visitas al médico hace alguien con mala salud?", "what drives the number of visits?",
                     "¿van más al médico los que tienen seguro, a igual salud?", "qué porcentaje no fue nunca al médico"],
    "openintro_babies": ["¿fumar afecta al peso del bebé?", "peso esperado de un bebé de madre fumadora con 270 días de gestación",
                         "¿cuántos gramos de diferencia son? el peso está en onzas", "are there any weird values in this file?"],
    "Stat2Data_FirstYearGPA": ["can high school GPA predict first year GPA?", "¿es mejor predictor el SAT verbal o el de matemáticas?",
                               "¿la primera generación de universitarios saca peor nota? ¿y con el mismo HSGPA?"],
    "seaborn_exercise": ["¿cómo cambia el pulso con el tiempo según el tipo de ejercicio?", "¿influye la dieta en el pulso?"],
    "carData_Davis": ["¿la gente miente sobre su peso?", "calcula el IMC y dime cuántos tienen sobrepeso (IMC mayor de 25)",
                      "¿hay algún dato erróneo?"],
    "survival_veteran": ["¿funciona el tratamiento?", "which cell type survives longest?", "median time by treatment and cell type"],
    "datasets_USAccDeaths": ["¿en qué mes muere más gente?", "previsión para 1979", "usa un ETS en vez de eso"],
    "AER_Affairs": ["¿qué tiene que ver con ser infiel?", "¿cuántos han tenido al menos una aventura?",
                    "do people with children have more affairs?"],
    "MASS_Cars93": ["los 5 coches más caros", "¿qué coche tiene más caballos?", "¿cuánto más caros son los coches con airbag?",
                    "make a scatter of weight and city mpg, by origin", "¿qué relación hay entre el peso y el consumo en ciudad?"],
    # fourth batch: business files with dirt, cleaned first as the app proposes
    "lote1/01_ventas_tienda.csv": ["¿qué tienda factura más?", "¿cuál es el producto estrella?", "evolución de las ventas por mes",
                                   "¿cuánto se vendería el mes que viene?"],
    "lote1/02_pacientes_hospital.csv": ["¿qué servicio atiende a los pacientes más mayores?", "calcula el IMC medio por sexo",
                                        "¿cuántos pacientes ingresaron en 2023?"],
    "lote1/04_envios_logistica.csv": ["¿a qué ciudad se envían más paquetes?", "peso medio por origen", "¿cuánto tardan los envíos en llegar?"],
    "lote1/08_empleados_rrhh.csv": ["¿qué departamento paga mejor?", "¿los que llevan más tiempo cobran más?",
                                    "¿hay brecha salarial entre hombres y mujeres?", "pon los salarios en un histograma"],
    "lote1/10_notas_alumnos.csv": ["¿qué asignatura se suspende más?", "¿mejoran las notas a lo largo del curso?", "los 5 mejores alumnos",
                                   "¿qué grupo va mejor en matemáticas?"],
    "lote1/17_viajeros_transporte.csv": ["¿qué línea lleva más viajeros?", "¿cuánto se recauda por viajero en cada línea?"],
    "lote1/18_maraton_resultados.csv": ["¿cuál es el tiempo medio de hombres y de mujeres?", "¿cuántos bajaron de 4 horas?"],
    "lote2/01_cosechas_cooperativa_jaen.csv": ["¿qué cultivo deja más dinero por hectárea?", "¿influye el tamaño de la parcela en el rendimiento?"],
    "lote2/04_flight_arrivals_mad.csv": ["which airline is the most punctual?", "what share of flights arrived more than 15 minutes late?",
                                         "¿a qué hora del día hay más retrasos?"],
    "lote2/06_viviendas_en_venta.csv": ["¿cuánto cuesta el metro cuadrado en cada ciudad?", "¿cuánto valdría un piso de 90 m2 con 3 habitaciones en Madrid?",
                                        "¿el ascensor sube el precio?"],
    "lote2/11_siniestros_seguros_hogar_auto.csv": ["¿qué porcentaje de lo reclamado se acaba pagando?", "¿en qué ramo se tarda más en declarar?"],
    "lote2/19_facturas_proveedores.csv": ["¿cuánto debemos todavía?", "¿a qué proveedor le compramos más?", "gasto por mes"],
    # fifth batch
    "lote1/03_nba_player_stats.csv": ["who improved the most in points from one season to the next?", "do taller players get more rebounds?",
                                      "what would a player with 8 rebounds and 5 assists be expected to score?", "use only the last season"],
    "lote1/16_clinical_trial.csv": ["did randomisation work? are the arms comparable?", "how old were they when they enrolled?",
                                    "is blood pressure different in diabetics, adjusting for age?"],
    "lote2/14_calidad_aire_estaciones_madrid.csv": ["¿qué estación tiene peor aire?", "¿a qué hora hay más no2?",
                                                    "¿cuántas veces se superan los 40 de no2?", "prevé el no2 de las próximas 24 horas con un ets"],
    "lote2/09_nominas_empleados.csv": ["¿cuánto nos gastamos al año en salarios?", "¿quién cobra más?", "salario neto medio por departamento"],
    "lote3/03_hotel_bookings_costa.csv": ["which channel brings the most revenue?", "what is the average price per night by room type?",
                                          "does breakfast make the stay more expensive, whatever the number of nights?"],
    "lote3/07_solar_plants_daily.csv": ["¿qué planta es más productiva para su tamaño?", "¿la energía depende de la irradiancia?",
                                        "hazlo con una regresión cuadrática"],
    "lote3/09_bike_sharing_trips.csv": ["¿van más rápido los abonados que los ocasionales?", "¿cuál es el trayecto más repetido?",
                                        "¿qué día de la semana se usan más?"],
    "lote3/10_solicitudes_hipoteca.csv": ["¿qué influye en que denieguen una hipoteca?", "¿qué porcentaje se aprueba?",
                                          "¿qué probabilidad tiene alguien que gana 30000 y pide 200000?"],
    "lote3/14_centralita_atencion_cliente.csv": ["¿qué agente resuelve más llamadas?", "¿esperar más baja la satisfacción?",
                                                 "¿cuánto dura una llamada de media?"],
    "lote3/15_alquiler_coches.csv": ["¿cuántos km hacen de media por día de alquiler?", "¿cuánto cuesta el día en cada oficina?"],
    "lote3/19_adopciones_mascotas_control.csv": ["¿cuánto tardan en adoptar a un perro y a un gato?", "¿los jóvenes se adoptan antes?",
                                                 "¿cuántos siguen sin adoptar?"],
    "lote2/08_partidos_liga_baloncesto.csv": ["¿jugar en casa da ventaja?", "¿qué equipo mete más puntos jugando fuera?",
                                          "¿va más gente cuando juega el Real Madrid?"],
    "lote2/15_socios_gimnasio.csv": ["¿cuánto ingresamos al mes con los socios activos?", "¿qué plan pierde más socios?", "¿cuánto dura un socio de media antes de irse?"],
    "lote3/05_notas_grado_ingenieria.csv": ["¿el que saca buena nota en el parcial aprueba el final?", "¿qué grupo va mejor en Física I?"],
    "lote3/11_registro_vacunacion_covid.csv": ["¿qué edad tenían al vacunarse?", "¿cuántas dosis puso cada centro?"],
    "lote3/12_inspecciones_restaurantes.csv": ["¿hay inspectores más duros que otros?", "¿qué distrito tiene más suspensos en la inspección?"],
    "lote3/13_precios_cereales_lonjas.csv": ["¿cómo ha ido el precio del trigo blando?", "¿en qué lonja está más cara la cebada?", "¿qué cereal ha subido más?"],
    "lote3/18_esports_matches_lol.csv": ["does the blue side win more often?", "which team has the best win rate?", "how long is a match on average?"],
    "../data/liga.csv": ["¿el dinero da puntos?", "¿qué equipo rinde más de lo que toca por su presupuesto?"],
    "../data/gastos_hogar.csv": ["¿en qué se nos va el dinero?", "¿cuánto gastaremos el mes que viene?"],
    "../data/temperaturas.csv": ["¿cuándo hace más calor en Madrid?", "¿en qué ciudad llueve más y cuántos días?"],
}


def load(name: str) -> Dataset:
    """A file of the bench, or one of examples/ciegos after approving every fix the app proposes."""
    if "/" not in name:
        return load_dataset(HERE / "datos" / f"{name}.csv")
    raw = load_dataset(HERE.parents[1] / "examples" / "ciegos" / name)
    fixes = propose_fixes(raw)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / (Path(name).stem + ".csv")
        apply_fixes(raw.df, fixes).write_csv(path)
        return load_dataset(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="", help="regular expression on the dataset name")
    ap.add_argument("--talk", action="store_true", help="the questions of each file are one conversation")
    a = ap.parse_args()
    client = Cliente(Settings.load())
    for name, questions in ASKED.items():
        if not re.search(a.only, name):
            continue
        original = load(name)
        print(f"\n===== {name}", flush=True)
        talk = ChartAgent(client)
        for q in questions:
            agent, t0 = (talk if a.talk else ChartAgent(client)), time.perf_counter()
            try:
                p = agent.ask(q, original, [], None, [])
                r = agent.analyze(q, p.dataset or original, p) if p.analyze or p.brief else p
            except Exception as exc:  # noqa: BLE001 - keep reading the rest
                print(f"\n? {q}\n  CRASH {type(exc).__name__}: {exc}", flush=True)
                continue
            original = p.dataset if a.talk and p.dataset is not None else original
            charts = [{k: v for k, v in c.items() if k not in ("title", "panel")} for c in p.templates if isinstance(c, dict)]
            done = {"charts": charts, "tests": p.tests, "model": p.modelo, "queries": p.queries, "missing": p.missing,
                    "columns": [f"{c['column']} = {c['formula']}" for c in p.columns], "errors": p.errors}
            print(f"\n? {q}   ({time.perf_counter() - t0:.1f} s)\n  {({k: v for k, v in done.items() if v})}\n  > {r.message}", flush=True)


if __name__ == "__main__":
    main()
