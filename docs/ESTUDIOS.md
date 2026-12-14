# Estudios guiados (etapa 9)

Un estudio convierte un objetivo amplio («entiende qué mueve el consumo») en una lista de pasos que **el código
construye** con una plantilla, **Qwen redacta** (fase E2) y **el usuario aprueba o cambia** antes de ejecutar nada.
Cada paso reutiliza `stats/` y `modelos/`; el estudio entero funciona sin Qwen (textos del código).

## Fase E1 (hecha): motor sin Qwen

Paquete `data_board/estudio/`:

| Módulo | Qué hace |
| --- | --- |
| `modelo.py` | `Objetivo`, `Paso`, `Estudio`: estados, dependencias, quitar/recuperar/mover/añadir, aprobar, rehacer |
| `plantillas.py` | catálogo cerrado de pasos, `validar_objetivo` (pide elección si falta la variable), `construir` (plan determinista por tipo), columnas de calendario, exclusiones (ids, pesos, redundantes, determinadas por otra) |
| `ejecutor.py` | ejecuta los pasos aprobados en orden; decide prueba paramétrica o no; familia BH del estudio; rehace los textos del código cuando cambian las p corregidas; parar/seguir |
| `hallazgos.py` | línea de hallazgo (≤ 200 caracteres, memoria del estudio) y texto del código de cada paso |
| `informe.py` | conclusiones sin Qwen + ficha técnica |
| `disco.py` | `estudios/` en el espacio de trabajo (`index.json`, `e1.json`, `e1.resultados.json`, `e1.informe.md`) y huellas |

Tipos de objetivo: `describir`, `explicar`, `comparar`, `relacionar`, `predecir`.

Probar desde la línea de comandos (sin Qwen):

```
uv run python -m data_board.estudio datos.csv --tipo explicar --respuesta consumo_kwh
uv run python -m data_board.estudio datos.csv --tipo comparar --respuesta nota --grupo grupo
uv run python -m data_board.estudio datos.csv --tipo predecir --respuesta consumo --horizonte 14
uv run python -m data_board.estudio datos.csv --tipo explicar --respuesta consumo --solo-plan
```

Tests: `uv run pytest tests/test_estudio.py`.

## Fase E0: prueba real con Qwen

`uv run python tests/prueba_real/prueba_e0.py` (con Strata encendido): 20 peticiones [PLAN] sobre `examples/data`
y 12 frases de objetivo (¿es un estudio o una petición suelta?). Deja la tabla en `~/.data_board/prueba_e0/`.

## Fase E2 (hecha): Qwen dentro del estudio

`data_board/estudio/qwen.py`, clase `RedactorQwen(llm, dataset)`. Todas las llamadas llevan el MISMO mensaje de
sistema que el [PLAN] (GUIDE + perfil; las instrucciones del estudio van al final del GUIDE en `GUIA_ESTUDIO`) y un
único mensaje de usuario hecho por el código, sin historial: la caché de Strata sirve y cada llamada añade ≤ ~1,7k
tokens al sistema (~4,6k). Medido en el CSV de prueba: la peor llamada ~6,4k tokens (presupuesto del test: 12k).

- Arranque: el [PLAN] tiene `"estudio": bool`. Si Qwen lo marca, `AgentReply.estudio = True`, sin gráficos, tests
  ni modelo: la interfaz (E3) llama a `objetivo(frase)` -> `construir` -> `redactar_plan` y enseña el plan.
- `objetivo(frase)`: [OBJETIVO] con columnas como enum -> `validar_objetivo`. Si no vale, `ObjetivoInvalido` con
  candidatos (la interfaz ofrece la elección cerrada).
- `redactar_plan(e)`: [ESTUDIO] -> título del estudio, título y motivo de cada paso (ids como enum) y ≤ 2
  sugerencias de `pasos_opcionales` (serie, potencia, matriz, respuesta: solo las que el código sabe construir).
- `editar(e, frase)`: [ESTUDIO-EDITAR] -> operaciones cerradas (quitar, recuperar, mover, añadir, cambiar respuesta,
  grupo o factores) aplicadas con las mismas reglas que los botones (`aplicar_ops`); cambiar el objetivo rehace el
  plan con la plantilla y solo en borrador o parado.
- `paso(e, p, resultados)` (lo llama el ejecutor vía `Contexto.redactor`): [PASO] con el objetivo, las líneas de
  hallazgo anteriores y las cifras del paso (el cribado va como ranking + los 5 primeros). Calidad, limpieza y
  supuestos no gastan llamada. El texto pasa por `verificar()`, por la comprobación del SENTIDO (una frase que dice
  que un factor sube la respuesta cuando su efecto significativo es negativo, o al revés) y, en el informe, por la
  de RESPALDO (no presentar como influyente un factor que el código descartó). Un reintento con los fallos; si
  vuelve a fallar se queda el texto del código (`verificacion.modo = "sustituida"`).
- Conclusiones: [INFORME] con las líneas de hallazgo, `INFLUYEN`/`NO INFLUYEN` (decide el código: significativo en
  el cribado o con algún coeficiente significativo en el modelo; que el AIC retenga un predictor no basta) y la
  ficha. La ficha técnica del código se añade siempre al final.
- Modo demo (`MockLLM`): responde a `estudio_*` con frases del propio código, para probar la interfaz sin Qwen.

Tests: `uv run pytest tests/test_estudio_qwen.py` (18).

## En el chat (hecha, provisional hasta E3)

`data_board/estudio/chat.py`: cuando el [PLAN] marca `study`, `agent.py` entiende el objetivo, aprueba el plan del código tal
cual, lo ejecuta entero y pone hasta 4 gráficos en el tablero; `analyze()` escribe las conclusiones. Solo dos llamadas al
modelo (objetivo e informe): los pasos no se redactan uno a uno. Si el objetivo no vale, la respuesta dice qué columnas se
pueden estudiar. Cuando exista la tarjeta del plan (E3), será el punto donde enseñarlo antes de ejecutar.

Tests: `uv run pytest tests/test_study_chat.py`.

## Siguiente

E3 (interfaz: tarjeta del plan en el chat + vista Estudio), E4 (banco de objetivos con Qwen real), E5 (informe
exportable). Plan completo: Claude Doc «Etapa 9: estudios completos guiados».
