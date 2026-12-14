"""Motor de modelos predictivos de Data board (etapa 8, fase M1: regresión lineal y GLM).

Qwen pide un modelo con el bloque [MODELO] (por defecto en modo automático; en modo manual solo cuando el
usuario pide cambiarlo). El código elige o valida el modelo, lo ajusta, lo valida fuera de muestra y
devuelve un `ResultadoModelo` con las cifras ya formateadas en `texto`.
"""

from .catalogo import MODELOS, disponibles
from .motor import Almacen, ejecutar_modelo, r_disponible, resolver
from .resultado import ResultadoComparacion, ResultadoModelo
from .spec import SpecInvalida, esquema

__all__ = ["MODELOS", "Almacen", "ResultadoComparacion", "ResultadoModelo", "SpecInvalida", "disponibles",
           "ejecutar_modelo", "esquema", "r_disponible", "resolver"]
