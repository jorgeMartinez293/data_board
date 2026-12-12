"""Motor estadístico de Data board (etapa 7).

El código calcula cada test; Qwen solo elige cuál pedir (bloque [STATS]) y redacta con las cifras ya
formateadas de `ResultadoTest.texto`. Ver `catalogo.TESTS` para la lista completa.
"""

from .catalogo import FAMILIAS, GRAFICOS, PARAMETROS, TESTS, esquema, para_qwen
from .comun import Peticion
from .datos import columnas_peso, contexto, huella
from .motor import ejecutar
from .multiplicidad import Familia, benjamini_hochberg
from .resultado import ResultadoTest
from .verificar import verificar

__all__ = ["FAMILIAS", "GRAFICOS", "PARAMETROS", "TESTS", "Familia", "Peticion", "ResultadoTest",
           "benjamini_hochberg", "columnas_peso", "contexto", "ejecutar", "esquema", "huella", "para_qwen",
           "verificar"]
