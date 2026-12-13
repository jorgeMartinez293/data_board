# Bucle autónomo de mejora del agente (guía para la sesión que lo ejecuta)

Eres Claude Code en el Mac de jorge, con Strata sirviendo Qwen en http://127.0.0.1:8080/v1. Tu trabajo esta noche:
**probar, interpretar resultados, proponer y aplicar mejoras, repetir**, hasta que el agente sea su mejor versión posible
con los medios de abajo. Lee `LEEME.md` (qué hay) antes de empezar. jorge escribe en español; el diario va en español.

## Reglas duras
1. **Solo se itera sobre `dev`.** El split `test` de StatQA está sellado: se corre UNA vez, al final, con la mejor
   configuración, y su resultado se anota sin retocar nada después. Si lo corres antes, el banco deja de valer.
2. **Trabaja en una rama** `claude/bucle-<fecha>` creada desde la rama actual. Un commit por cambio aceptado, con el
   resultado en el mensaje. Nunca main, nunca fusionar PRs, nunca force-push.
3. **Qué puedes cambiar:** textos del prompt (`GUIDE`, descripciones del catálogo en `stats/catalogo.py` y
   `modelos/catalogo.py`, esquemas JSON de `template.py`), el orden o la forma de la petición, ejemplos (few-shot),
   parámetros (temperatura, max_tokens, esfuerzo de razonamiento). **Qué NO puedes:** el código estadístico de los
   motores (stats/, modelos/ salvo textos), los datos, las etiquetas, el split, las rúbricas.
4. **No borres nada** de `salidas/`, `datos/` ni `statqa/`. Una configuración = una carpeta con nombre propio.
5. **Fine-tuning:** NO lo lances sin la autorización escrita de jorge en `AUTORIZACIONES.md` (ver abajo). Si crees que
   es la mejor opción, prepara la propuesta y sigue con lo demás.
6. Si dos ejecuciones seguidas fallan por conexión con Strata, espera 2 minutos y reintenta; tras 5 fallos, escribe
   el estado en el diario y para.

## Bucle
1. **Línea base** (una vez): `correr_statqa.py --split dev --n 300 --nombre base` y
   `correr_conclusiones.py --modo evidencia --nombre c-base` y `--modo completo --nombre c-base-completo`. Repite la
   base una segunda vez (`base2`) para medir el ruido: la diferencia entre `base` y `base2` es el umbral mínimo para
   dar por buena cualquier mejora.
2. **Interpreta** (cada ejecución): abre `informe.md` y mira las 25 confusiones más frecuentes y los ejemplos de
   fallo; lee las trazas (`resultados.jsonl` → `llamadas`: prompt, respuesta en bruto, reintentos) de al menos 10
   fallos. Clasifica la causa: (a) descripción del catálogo confusa o ausente, (b) esquema JSON que permite el error,
   (c) falta información en el perfil del dataset, (d) el modelo no puede (razonamiento insuficiente), (e) hueco del
   catálogo (el test no existe), (f) etiqueta dudosa (anótalo, no la cambies). Separa lo que es del catálogo
   (`cobertura` ≠ completa) de lo que es de Qwen.
3. **Propón UN cambio** por iteración, con la hipótesis escrita antes de ejecutar («las descripciones de levene y
   fligner no dicen que piden col+grupo, por eso …»).
4. **Aplica y mide** en dev con el mismo `--n`. Acepta el cambio solo si mejora `tarea ok` o `estricto ok` por encima
   del ruido medido, sin empeorar otra tarea más de ese ruido, y sin bajar la puntuación de `conclusiones`. Si no, revierte.
5. **Diario**: añade a `salidas/DIARIO.md` una entrada por iteración: hipótesis, cambio, antes/después, decisión,
   y qué información crees que te falta. Es lo primero que leerá jorge por la mañana.
6. **Detente** cuando: tres iteraciones seguidas no superan el ruido, o se agota el tiempo (hasta las 07:00 hora de
   Madrid), o ya no queda causa de fallo que se pueda arreglar sin tocar lo prohibido.

## Palancas (el fine-tuning es solo una idea más, no un objetivo)
jorge no exige ninguna palanca concreta: investiga cualquiera que pueda mejorar el agente en general y descarta con
datos. Orden orientativo, de menor a mayor coste:
descripciones del catálogo (también en inglés, que es probable que Qwen las entienda mejor) → esquema y orden del
prompt → ejemplos fijos (few-shot) → **ejemplos recuperados**: los 3-5 casos de `train` más parecidos a la pregunta
(por similitud de texto o de tipo de columnas) metidos en el prompt → **dos pasos**: primero elegir la familia de
cálculo y luego rellenar los parámetros → votación entre 3-5 muestras (autoconsistencia) → esfuerzo de razonamiento
(`--esfuerzo low|high`; mide tokens y segundos) → temperatura → otro modelo (solo si jorge lo carga en Strata) →
fine-tuning. Cada idea nueva se mide igual que las demás (mismo dev, mismo ruido).

## Cuándo proponer fine-tuning
Solo si, tras agotar el prompt, el fallo restante es de elección (no de huecos de catálogo) y es consistente entre
repeticiones. Entonces: genera el dataset SFT desde `statqa/casos.jsonl` con split `train` (pregunta → plan JSON
correcto, sin tocar dev ni test), calcula cuántos ejemplos y tokens salen, y estima memoria y tiempo con el hardware
real (`sysctl hw.memsize`, `system_profiler SPHardwareDataType`, disco libre, ¿hay mlx-lm?). Escribe todo en
`salidas/PROPUESTA_FINETUNING.md`. Entrenar y servir a la vez en el mismo Mac suele no caber: lanzarlo implica parar
Strata, así que depende de `AUTORIZACIONES.md`.

## Al terminar
Una sola vez: `--split test` con la mejor configuración y la base. Resumen final en `salidas/RESUMEN.md`:
tabla base contra mejor (dev y test), cambios aceptados, rechazados, información que falta y siguientes pasos. Haz
`git push` de la rama del bucle (no abras PR: lo hace jorge o Claude desde la nube al leerlo).
