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

## Siguiente

E2 (Qwen en el estudio: [OBJETIVO], [ESTUDIO], [ESTUDIO-EDITAR], [PASO], [INFORME]), E3 (interfaz), E4 (banco de
objetivos con Qwen real), E5 (informe exportable). Plan completo: Claude Doc «Etapa 9: estudios completos guiados».
