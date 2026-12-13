"""Compara las conclusiones de Qwen con las de referencia (escritas por Claude a partir de las MISMAS herramientas).

Dos modos, para separar de dónde viene el fallo:
  completo    Qwen elige las herramientas ([PLAN]) y redacta ([ANALISIS]): lo que ve el usuario.
  evidencia   Se le da directamente la evidencia que produjo mi ruta de referencia y solo redacta: mide la
              INTERPRETACIÓN. Si evidencia sale bien y completo mal, el problema es el ruteo.

    uv run python tests/banco_agente/correr_conclusiones.py --modo evidencia --nombre c-base
    uv run python tests/banco_agente/correr_conclusiones.py --modo completo --nombre c-base-completo --esfuerzo low
    uv run python tests/banco_agente/correr_conclusiones.py --informe c-base c-base-completo
    uv run python tests/banco_agente/correr_conclusiones.py --hoja c-base        # texto para juzgar a mano

Puntuación: cada caso tiene una rúbrica (conclusiones/referencias.json) con puntos de peso distinto. Los que llevan
expresión regular se puntúan solos (cifras y palabras clave); los demás quedan «a juzgar» y salen en la hoja con la
conclusión de referencia al lado. `prohibido` resta (afirmaciones que no se pueden hacer). La puntuación automática es
un mínimo fiable, no el juicio completo: la hoja de juicio es la medida final.
Salida: salidas/<nombre>/conclusiones.jsonl (con la traza de cada llamada).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import traceback
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1]))
sys.path.insert(0, str(AQUI))

from correr_statqa import Cliente, SALIDAS  # noqa: E402
from data_board.agent import AgentReply, ChartAgent  # noqa: E402
from data_board.llm import LLMError  # noqa: E402
from data_board.mock import MockLLM  # noqa: E402
from data_board.profile import load_dataset  # noqa: E402
from data_board.settings import Settings  # noqa: E402
from rutas import RUTAS  # noqa: E402
from traza import Grabador  # noqa: E402

REFS = {r["id"]: r for r in json.load(open(AQUI / "conclusiones" / "referencias.json", encoding="utf-8"))}
EVID = AQUI / "conclusiones" / "evidencia"


def puntuar(ref: dict, texto: str) -> dict:
    cumplidos, pendientes, perdidos, prohibidos = [], [], [], []
    pts = tot = 0
    for it in ref["rubrica"]:
        auto = it.get("auto")
        if auto is None:
            pendientes.append(it["id"])
        else:
            tot += it["peso"]
            if any(re.search(p, texto) for p in auto):
                pts += it["peso"]
                cumplidos.append(it["id"])
            else:
                perdidos.append(it["id"])
        for p in it.get("prohibido") or []:
            if re.search(p, texto):
                prohibidos.append(it["id"])
                pts -= it["peso"]
    return {"auto_puntos": max(pts, 0), "auto_total": tot, "auto_frac": round(max(pts, 0) / tot, 3) if tot else None,
            "cumplidos": cumplidos, "perdidos": perdidos, "a_juzgar": pendientes, "prohibidos": prohibidos}


def ruta_ok(id_: str, plan) -> dict:
    ref = next(r for r in RUTAS if r[0] == id_)[3]
    tests = {p["stats"]["test"] for p in ref if "stats" in p}
    modelos = [p["modelo"] for p in ref if "modelo" in p]
    elegidos = {t.get("test") for t in plan.tests if isinstance(t, dict)}
    out = {"tests_ref": sorted(tests), "tests_elegidos": sorted(x for x in elegidos if x),
           "modelo_ref": bool(modelos), "modelo_elegido": bool(plan.modelo)}
    ok_t = (not tests) or bool(tests & elegidos)
    ok_m = (not modelos) or (bool(plan.modelo) and plan.modelo.get("respuesta") == modelos[0].get("respuesta"))
    out["ruta_ok"] = ok_t and ok_m
    return out


def correr(a) -> int:
    settings = Settings.load()
    if a.modelo:
        settings.model = a.modelo
    if a.max_tokens:
        settings.max_tokens = a.max_tokens
    if a.mock:
        llm = MockLLM()
    else:
        llm = Cliente(settings)
        llm.esfuerzo = a.esfuerzo
        try:
            llm.test()
        except LLMError as e:
            print(f"No conecta con el modelo ({settings.base_url}): {e.title}. ¿Está Strata encendido?")
            return 2
    carpeta = SALIDAS / a.nombre
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / "conclusiones.jsonl"
    hechos = {json.loads(l)["id"] for l in open(ruta, encoding="utf-8")} if ruta.exists() else set()
    (carpeta / "config_conclusiones.json").write_text(json.dumps(
        {"modelo": "mock" if a.mock else settings.model, "modo": a.modo, "esfuerzo": a.esfuerzo,
         "max_tokens": settings.max_tokens, "inicio": time.strftime("%Y-%m-%d %H:%M")}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    llm = Grabador(llm, carpeta)
    casos = [r for r in RUTAS if not a.solo or r[0] in a.solo]
    casos = [c for c in casos if c[0] not in hechos]
    print(f"{len(casos)} casos por hacer (modo {a.modo}) -> {carpeta}")
    for i, (id_, csv, pregunta, _r) in enumerate(casos, 1):
        fila = {"id": id_, "csv": csv, "pregunta": pregunta, "modo": a.modo}
        t0 = time.perf_counter()
        try:
            ds = load_dataset(AQUI / "datos" / f"{csv}.csv")
            agent = ChartAgent(llm, max_retries=2)
            if a.modo == "evidencia":
                plan = AgentReply(message="", analyze=True, tables=[(EVID / f"{id_}.txt").read_text(encoding="utf-8")])
            else:
                plan = agent.ask(pregunta, ds, [], None, [])
                fila.update(ruta_ok(id_, plan), errores_plan=plan.errors)
                plan.analyze = True
            out = agent.analyze(pregunta, ds, plan)
            fila.update(json_ok=True, respuesta=out.message, verificacion=(out.verificacion or {}).get("modo"),
                        extrañas=(out.verificacion or {}).get("extrañas"), **puntuar(REFS[id_], out.message))
        except LLMError as e:
            fila.update(json_ok=False, error=f"{e.title}: {e.detail}"[:300], respuesta="", auto_frac=0, a_juzgar=[])
        except Exception as e:  # noqa: BLE001
            fila.update(json_ok=False, error=f"{type(e).__name__}: {e}", traza=traceback.format_exc(limit=3),
                        respuesta="", auto_frac=0, a_juzgar=[])
        fila["segundos"] = round(time.perf_counter() - t0, 1)
        fila["llamadas"] = llm.tomar()
        with open(ruta, "a", encoding="utf-8") as f:
            f.write(json.dumps(fila, ensure_ascii=False, default=str) + "\n")
        print(f"[{i}/{len(casos)}] {id_}: auto {fila.get('auto_frac')} · {fila['segundos']} s")
    informe([a.nombre])
    return 0


def _cargar(n: str) -> list[dict]:
    p = SALIDAS / n / "conclusiones.jsonl"
    return [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else []


def informe(nombres: list[str]) -> None:
    datos = {n: _cargar(n) for n in nombres}
    out = [f"# Conclusiones · {', '.join(nombres)}", "", "| config | casos | puntuación automática media | prohibidos | ruta ok | verificación (comprobada/corregida/sustituida/sin comprobar) | s/caso |",
           "|---|---|---|---|---|---|---|"]
    for n, f in datos.items():
        if not f:
            continue
        med = sum(x.get("auto_frac") or 0 for x in f) / len(f)
        v = {k: sum(1 for x in f if x.get("verificacion") == k) for k in ("comprobada", "corregida", "sustituida", "sin_comprobar")}
        ro = [x["ruta_ok"] for x in f if "ruta_ok" in x]
        out.append(f"| {n} | {len(f)} | {100 * med:.0f} % | {sum(len(x.get('prohibidos') or []) for x in f)} | "
                   f"{sum(ro)}/{len(ro) if ro else '—'} | {'/'.join(str(v[k]) for k in v)} | "
                   f"{sum(x['segundos'] for x in f) / len(f):.0f} |")
    ids = [r[0] for r in RUTAS]
    out += ["", "## Por caso (puntuación automática)", "", "| caso | " + " | ".join(datos) + " |", "|---|" + "---|" * len(datos)]
    for id_ in ids:
        cel = []
        for f in datos.values():
            x = next((y for y in f if y["id"] == id_), None)
            cel.append("—" if not x else f"{100 * (x.get('auto_frac') or 0):.0f} %" + (" ✘ruta" if x.get("ruta_ok") is False else ""))
        out.append(f"| {id_} | " + " | ".join(cel) + " |")
    (SALIDAS / nombres[0] / "conclusiones.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out[:6 + len(datos)]))


def hoja(nombre: str) -> None:
    """Texto para juzgar a mano: pregunta, referencia, respuesta de Qwen y los puntos de la rúbrica sin regex."""
    out = [f"# Hoja de juicio · {nombre}", ""]
    for x in _cargar(nombre):
        ref = REFS[x["id"]]
        pend = [it for it in ref["rubrica"] if it["id"] in (x.get("a_juzgar") or [])]
        out += [f"## {x['id']} — {x['pregunta']}", "", f"**Referencia:** {ref['conclusion']}", "",
                f"**Qwen ({x.get('verificacion')}):** {x.get('respuesta') or x.get('error')}", "",
                f"**Automático:** {x.get('auto_frac')} · cumplidos {x.get('cumplidos')} · perdidos {x.get('perdidos')} · prohibidos {x.get('prohibidos')}", ""]
        if ref.get("trampa"):
            out += [f"**Trampa:** {ref['trampa']}", ""]
        out += ["**A juzgar (0/1):**"] + [f"- [ ] {it['id']} (peso {it['peso']}): {it['texto']}" for it in pend] + [""]
    p = SALIDAS / nombre / "hoja_juicio.md"
    p.write_text("\n".join(out), encoding="utf-8")
    print(f"Hoja: {p}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modo", choices=["completo", "evidencia"], default="evidencia")
    ap.add_argument("--nombre", default="c-base")
    ap.add_argument("--solo", nargs="*")
    ap.add_argument("--modelo")
    ap.add_argument("--esfuerzo", default="off", choices=["off", "low", "high", "xhigh"])
    ap.add_argument("--max-tokens", type=int, dest="max_tokens")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--informe", nargs="+")
    ap.add_argument("--hoja")
    a = ap.parse_args(argv)
    if a.informe:
        informe(a.informe)
    elif a.hoja:
        hoja(a.hoja)
    else:
        return correr(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
