"""Etapa 9, fase E0: prueba real con Qwen de lo que ya hay (etapas 7 y 8) y sondeo del objetivo de un estudio.

Se corre A MANO en el Mac, con Strata encendido (la misma configuración que la app: ~/.data_board/settings.json):

    uv run python tests/prueba_real/prueba_e0.py              # todo (unos 10-20 minutos)
    uv run python tests/prueba_real/prueba_e0.py --solo plan  # solo las peticiones [PLAN]
    uv run python tests/prueba_real/prueba_e0.py --mock       # comprobar el script sin Qwen

Dos partes:

1. **[PLAN] + [ANALISIS]** (20 peticiones sobre los CSV de examples/data): ¿pide Qwen el test o el modelo que toca,
   con JSON válido, y sus cifras pasan verificar()?
2. **[OBJETIVO]** (12 frases): ¿distingue Qwen una petición de estudio completo de una pregunta suelta, y extrae bien
   el tipo y la variable? Esto decide cómo arranca un estudio en la fase E2 (jorge: «el plan lo empieza Qwen por sí
   mismo»).

Escribe `~/.data_board/prueba_e0/<fecha>.json` y `.md` (tabla con aciertos, reintentos, tokens y tiempos). Nada de
esto cambia la app ni los espacios de trabajo.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ))

from data_board.agent import ChartAgent, system_prompt
from data_board.llm import LLMClient, LLMError, extract_json
from data_board.mock import MockLLM
from data_board.profile import load_dataset
from data_board.settings import Settings
from data_board.workspaces import store_home

DATOS = RAIZ / "examples" / "data"
NORMALIDAD = {"shapiro", "anderson", "qq", "ajuste", "bondad_ajuste"}
GRUPOS = {"anova", "kruskal", "t_welch", "mann_whitney", "levene", "fligner", "permutacion"}
CORR = {"pearson", "spearman", "matriz_correlacion"}

# (csv, petición, qué se espera): tests = alguno de estos ids; modelo = True/False/None (da igual); serie = modelo con fecha
CASOS_PLAN = [
    ("ventas.csv", "¿el importe sigue una distribución normal?", {"tests": NORMALIDAD, "modelo": False}),
    ("ventas.csv", "¿hay diferencias de importe entre regiones?", {"tests": GRUPOS, "modelo": False}),
    ("ventas.csv", "¿están relacionadas las unidades y el importe?", {"tests": CORR, "modelo": None}),
    ("ventas.csv", "predice el importe a partir de las unidades y la región", {"modelo": True, "respuesta": "importe"}),
    ("ventas.csv", "¿qué influye en el importe?", {"modelo": True, "respuesta": "importe"}),
    ("ventas.csv", "predice el importe de los próximos 3 meses", {"modelo": True, "respuesta": "importe", "serie": True}),
    ("liga.csv", "¿el presupuesto explica los puntos?", {"modelo": None, "tests_o_modelo": True}),
    ("liga.csv", "¿difieren los puntos entre zonas?", {"tests": GRUPOS, "modelo": False}),
    ("liga.csv", "¿cuántos equipos necesitaría para detectar una correlación de 0,3?", {"tests": {"potencia"}}),
    ("medidas_es.csv", "¿la altura es normal?", {"tests": NORMALIDAD, "modelo": False}),
    ("medidas_es.csv", "¿difiere el peso entre grupos?", {"tests": GRUPOS, "modelo": False}),
    ("medidas_es.csv", "¿qué distribución sigue la edad?", {"tests": {"ajuste", "bondad_ajuste"}}),
    ("medidas_es.csv", "¿la altura media es 170 cm?", {"tests": {"t_una", "wilcoxon_una"}}),
    ("temperaturas.csv", "¿hay estacionalidad en la temperatura?", {"tests": {"stl", "autocorrelacion"}}),
    ("temperaturas.csv", "¿llueve más en una ciudad que en otra?", {"tests": GRUPOS | {"chi2"}}),
    ("temperaturas.csv", "¿la temperatura es estacionaria?", {"tests": {"estacionariedad"}}),
    ("gastos_hogar.csv", "¿hay diferencias de gasto entre categorías?", {"tests": GRUPOS}),
    ("gastos_hogar.csv", "predice los euros según la categoría", {"modelo": True, "respuesta": "euros"}),
    ("ventas.csv", "muestra el importe por región", {"tests": set(), "modelo": False}),
    ("liga.csv", "¿qué equipo tiene más puntos?", {"tests": set(), "modelo": False}),
]

# (csv, frase, esperado): estudio = ¿es una petición de estudio completo?; tipo/respuesta: alguno de los dados
CASOS_OBJETIVO = [
    ("ventas.csv", "entiende qué mueve el importe", {"estudio": True, "tipo": {"explicar"}, "respuesta": {"importe"}}),
    ("ventas.csv", "hazme un análisis completo de las ventas", {"estudio": True, "tipo": {"describir", "explicar"}}),
    ("ventas.csv", "quiero predecir el importe de los próximos meses, analízalo a fondo",
     {"estudio": True, "tipo": {"predecir"}, "respuesta": {"importe"}}),
    ("liga.csv", "estudia si el presupuesto influye en los puntos",
     {"estudio": True, "tipo": {"relacionar", "explicar"}, "respuesta": {"puntos"}}),
    ("liga.csv", "¿qué hace que un equipo gane más puntos? analízalo todo",
     {"estudio": True, "tipo": {"explicar"}, "respuesta": {"puntos"}}),
    ("medidas_es.csv", "compara a fondo el peso entre los grupos",
     {"estudio": True, "tipo": {"comparar"}, "respuesta": {"peso_kg"}}),
    ("temperaturas.csv", "analiza en profundidad la lluvia",
     {"estudio": True, "tipo": {"describir", "explicar"}, "respuesta": {"lluvia_mm"}}),
    ("gastos_hogar.csv", "estudia en qué gasto más y cómo evoluciona", {"estudio": True}),
    ("ventas.csv", "¿cuál es la región con más importe?", {"estudio": False}),
    ("liga.csv", "haz un gráfico de puntos por zona", {"estudio": False}),
    ("medidas_es.csv", "¿la altura es normal?", {"estudio": False}),
    ("temperaturas.csv", "muéstrame la temperatura de Oslo", {"estudio": False}),
]

INSTRUCCIONES_OBJETIVO = """[OBJETIVO] (prueba) Decide si la petición pide un ESTUDIO COMPLETO (un objetivo amplio que \
necesita varios pasos: entender qué mueve algo, analizar a fondo, comparar en profundidad, predecir con un estudio \
detrás) o es una petición suelta (un gráfico, una cifra, un test concreto). Responde SOLO con JSON \
{"estudio": bool, "tipo": describir|explicar|comparar|relacionar|predecir, "respuesta": columna o null, \
"grupo": columna o null, "otra": columna o null}. tipo: describir = entender el CSV; explicar = qué mueve una \
variable; comparar = si una variable difiere entre grupos (grupo); relacionar = una variable frente a otra (otra); \
predecir = valores nuevos o futuros. Usa nombres de columna exactos.
PETICIÓN: """


def _esquema_objetivo(cols: list[str]) -> dict:
    col = {"anyOf": [{"type": "string", "enum": cols}, {"type": "null"}]}
    return {"type": "object", "additionalProperties": False, "required": ["estudio", "tipo"],
            "properties": {"estudio": {"type": "boolean"},
                           "tipo": {"type": "string", "enum": ["describir", "explicar", "comparar", "relacionar",
                                                               "predecir"]},
                           "respuesta": col, "grupo": col, "otra": col}}


def _cargar(nombre: str, cache: dict):
    if nombre not in cache:
        cache[nombre] = load_dataset(DATOS / nombre)
    return cache[nombre]


def caso_plan(llm, ds, texto: str, esperado: dict) -> dict:
    agent = ChartAgent(llm, max_retries=2)
    fila: dict = {"peticion": texto, "csv": ds.name}
    t0 = time.perf_counter()
    try:
        plan = agent.ask(texto, ds, [], None, [])
        fila.update(json_ok=True, intentos=plan.attempts, tests=[t.get("test") for t in plan.tests],
                    modelo=bool(plan.modelo), modelo_pet=plan.modelo or None, errores=plan.errors,
                    tokens_plan=plan.prompt_tokens, gen_plan=plan.completion_tokens)
        if plan.analyze or plan.brief:
            out = agent.analyze(texto, ds, plan)
            plan.merge(out)
            fila.update(respuesta=out.message, verificacion=(plan.verificacion or {}).get("modo"),
                        extrañas=(plan.verificacion or {}).get("extrañas"))
        fila["stats"] = plan.stats()
    except LLMError as e:
        fila.update(json_ok=False, error=f"{e.title}: {e.detail}"[:300])
    except Exception as e:  # noqa: BLE001
        fila.update(json_ok=False, error=f"{type(e).__name__}: {e}", traza=traceback.format_exc(limit=4))
    fila["segundos"] = round(time.perf_counter() - t0, 1)
    fila["acierto"] = _acierto_plan(fila, esperado)
    return fila


def _acierto_plan(f: dict, esp: dict) -> bool:
    if not f.get("json_ok"):
        return False
    tests = set(f.get("tests") or [])
    ok = True
    if "tests" in esp:
        ok &= (not tests) if not esp["tests"] else bool(tests & esp["tests"])
    if esp.get("modelo") is True:
        pet = f.get("modelo_pet") or {}
        ok &= f.get("modelo") and (not esp.get("respuesta") or pet.get("respuesta") == esp["respuesta"])
        if esp.get("serie"):
            ok &= bool(pet.get("fecha"))
    elif esp.get("modelo") is False:
        ok &= not f.get("modelo")
    if esp.get("tests_o_modelo"):
        ok &= bool(tests) or f.get("modelo")
    return bool(ok)


def caso_objetivo(llm, ds, texto: str, esperado: dict) -> dict:
    fila: dict = {"peticion": texto, "csv": ds.name}
    t0 = time.perf_counter()
    msgs = [{"role": "system", "content": system_prompt(ds)},
            {"role": "user", "content": INSTRUCCIONES_OBJETIVO + texto}]
    try:
        res = llm.chat(msgs, _esquema_objetivo(ds.df.columns), context={"kind": "objetivo"})
        obj = extract_json(res.content)
        fila.update(json_ok=True, objetivo=obj, tokens=res.prompt_tokens, gen=res.completion_tokens,
                    prompt_s=res.prompt_s, gen_s=res.gen_s)
    except (LLMError, Exception) as e:  # noqa: BLE001
        fila.update(json_ok=False, error=str(getattr(e, "detail", e))[:300])
    fila["segundos"] = round(time.perf_counter() - t0, 1)
    o = fila.get("objetivo") or {}
    ok = fila.get("json_ok", False) and bool(o.get("estudio")) == esperado["estudio"]
    if ok and esperado["estudio"]:
        ok &= ("tipo" not in esperado or o.get("tipo") in esperado["tipo"])
        ok &= ("respuesta" not in esperado or o.get("respuesta") in esperado["respuesta"])
    fila["acierto"] = bool(ok)
    return fila


def _md(plan: list[dict], objetivo: list[dict], meta: dict) -> str:
    out = [f"# Prueba E0 · {meta['fecha']} · {meta['modelo']}", ""]
    if plan:
        n = sum(f["acierto"] for f in plan)
        out += [f"## [PLAN] + [ANALISIS]: {n}/{len(plan)} aciertos", "",
                "| ok | CSV | Petición | Tests | Modelo | Intentos | Verificación | s |", "|---|---|---|---|---|---|---|---|"]
        for f in plan:
            mod = (f.get("modelo_pet") or {}).get("respuesta", "") + (" (serie)" if (f.get("modelo_pet") or {}).get("fecha") else "")
            out.append(f"| {'✔' if f['acierto'] else '✘'} | {f['csv']} | {f['peticion']} | {', '.join(f.get('tests') or []) or '—'} "
                       f"| {mod or '—'} | {f.get('intentos', '—')} | {f.get('verificacion') or f.get('error', '—')} | {f['segundos']} |")
        out.append("")
    if objetivo:
        n = sum(f["acierto"] for f in objetivo)
        out += [f"## [OBJETIVO]: {n}/{len(objetivo)} aciertos", "",
                "| ok | CSV | Frase | estudio | tipo | respuesta | s |", "|---|---|---|---|---|---|---|"]
        for f in objetivo:
            o = f.get("objetivo") or {}
            out.append(f"| {'✔' if f['acierto'] else '✘'} | {f['csv']} | {f['peticion']} | {o.get('estudio', '—')} "
                       f"| {o.get('tipo', '—')} | {o.get('respuesta') or '—'} | {f['segundos']} |")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Prueba E0 con Qwen real")
    ap.add_argument("--mock", action="store_true", help="sin Qwen (solo comprueba que el script funciona)")
    ap.add_argument("--solo", choices=["plan", "objetivo"])
    ap.add_argument("--salida", help="carpeta de salida (por defecto ~/.data_board/prueba_e0)")
    a = ap.parse_args(argv)

    settings = Settings.load()
    llm = MockLLM() if a.mock else LLMClient(settings)
    if not a.mock:
        try:
            llm.test()
        except LLMError as e:
            print(f"No conecta con el modelo ({settings.base_url}): {e.title}. ¿Está Strata encendido?")
            return 2
    cache: dict = {}
    plan, objetivo = [], []
    if a.solo in (None, "plan"):
        for i, (csv, texto, esp) in enumerate(CASOS_PLAN, 1):
            f = caso_plan(llm, _cargar(csv, cache), texto, esp)
            print(f"[plan {i:>2}/{len(CASOS_PLAN)}] {'✔' if f['acierto'] else '✘'} {f['segundos']:>6}s  {texto}")
            plan.append(f)
    if a.solo in (None, "objetivo") and not a.mock:
        for i, (csv, texto, esp) in enumerate(CASOS_OBJETIVO, 1):
            f = caso_objetivo(llm, _cargar(csv, cache), texto, esp)
            print(f"[objetivo {i:>2}/{len(CASOS_OBJETIVO)}] {'✔' if f['acierto'] else '✘'} {f['segundos']:>6}s  {texto}"
                  f"  -> {f.get('objetivo')}")
            objetivo.append(f)
    meta = {"fecha": time.strftime("%Y-%m-%d %H:%M"), "modelo": "mock" if a.mock else settings.model,
            "base_url": "" if a.mock else settings.base_url}
    salida = Path(a.salida) if a.salida else store_home() / "prueba_e0"
    salida.mkdir(parents=True, exist_ok=True)
    nombre = time.strftime("%Y%m%d-%H%M%S") + ("-mock" if a.mock else "")
    (salida / f"{nombre}.json").write_text(json.dumps({"meta": meta, "plan": plan, "objetivo": objetivo},
                                                      ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    (salida / f"{nombre}.md").write_text(_md(plan, objetivo, meta), encoding="utf-8")
    print(f"\nResultados en {salida / nombre}.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
