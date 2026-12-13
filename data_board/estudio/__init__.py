"""Estudios guiados (etapa 9): de un objetivo amplio («entiende qué mueve el consumo») a una lista de pasos que el
código construye, Qwen redacta y el usuario aprueba; luego se ejecutan con los motores `stats/` y `modelos/`.

Regla de siempre: el código calcula, valida y decide el orden; Qwen extrae el objetivo, elige entre opciones
cerradas y explica. Un estudio entero se puede ejecutar sin Qwen (textos del código).
"""

from .disco import Estudios, comprobar_huellas
from .ejecutor import Contexto, ejecutar_estudio, ejecutar_paso, reconstruir
from .informe import ficha, informe_codigo, lineas_hallazgo
from .modelo import (
                         ESTADOS_PASO,
                         TIPOS_OBJETIVO,
                         EdicionInvalida,
                         Estudio,
                         Objetivo,
                         Paso,
)
from .plantillas import (
                         CATALOGO,
                         ObjetivoInvalido,
                         candidatos_respuesta,
                         construir,
                         estimar_segundos,
                         motor_texto,
                         validar_objetivo,
)

__all__ = ["CATALOGO", "ESTADOS_PASO", "TIPOS_OBJETIVO", "Contexto", "EdicionInvalida", "Estudio", "Estudios",
           "Objetivo", "ObjetivoInvalido", "Paso", "candidatos_respuesta", "comprobar_huellas", "construir",
           "ejecutar_estudio", "ejecutar_paso", "estimar_segundos", "ficha", "informe_codigo", "lineas_hallazgo",
           "motor_texto", "reconstruir", "validar_objetivo"]
