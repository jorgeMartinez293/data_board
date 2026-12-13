"""Corre el [PLAN] de Qwen sobre las preguntas de StatQA ya convertidas (statqa_importar.py) y puntúa si elige la
tarea, el test y las columnas correctos. Pensado para dejarlo toda la noche con Strata: guarda cada caso nada más
terminarlo y, si se corta, al relanzar con la misma configuración continúa donde se quedó.

    uv run python tests/banco_agente/correr_statqa.py --split dev --n 300 --nombre base
    uv run python tests/banco_agente/correr_statqa.py --split dev --n 300 --nombre esfuerzo-low --esfuerzo low
    uv run python tests/banco_agente/correr_statqa.py --informe base esfuerzo-low        # compara configuraciones
    uv run python tests/banco_agente/correr_statqa.py --split dev --n 6 --mock --nombre prueba   # sin Qwen

Solo se llama a [PLAN] (una llamada por pregunta, sin redactar respuesta): mide la ELECCIÓN del cálculo. Los casos
se ordenan por dataset para que Strata reutilice el prompt (el perfil del dataset va en el system prompt).
Salida: tests/banco_agente/salidas/<nombre>/resultados.jsonl (con la traza de cada llamada), prompts/ e informe.md. El split «test» solo se corre al final.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from collections import Counter, defaultdict
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parents[1]))
sys.path.insert(0, str(AQUI))

from data_board.agent import ChartAgent  # noqa: E402
from data_board.llm import LLMClient, LLMError  # noqa: E402
from data_board.mock import MockLLM  # noqa: E402
from data_board.profile import load_dataset  # noqa: E402
from data_board.settings import Settings  # noqa: E402
from traza import Grabador  # noqa: E402

SALIDAS = AQUI / "salidas"
COLS_PET = ("col", "col2", "grupo", "sujeto")


def norm(c) -> str:
    return " ".join(str(c).strip().lower().split())


class Cliente(LLMClient):
    """LLMClient con nivel de razonamiento configurable (la app lo fija en «off»)."""

    esfuerzo = "off"

    def _payload(self, messages, schema, mode, kwargs_ok=False):
        p = super()._payload(messages, schema, mode, kwargs_ok)
        if self.esfuerzo != "off":
            p["chat_template_kwargs"] = {"enable_thinking": True, "reasoning_effort": self.esfuerzo}
        return p


def cargar_casos(split: str, n: int | None, solo_cobertura: str | None) -> list[dict]:
    ruta = AQUI / "statqa" / "casos.jsonl"
    if not ruta.exists():
        sys.exit(f"Falta {ruta}: corre statqa_importar.py (ver su cabecera).")
    casos = [json.loads(l) for l in open(ruta, encoding="utf-8")]
    casos = [c for c in casos if c["split"] == split and (not solo_cobertura or c["cobertura"] == solo_cobertura)]
    casos.sort(key=lambda c: c["orden"])
    casos = casos[:n] if n else casos
    return sorted(casos, key=lambda c: (c["dataset"], c["orden"]))   # por dataset: reutiliza el prompt


def puntuar(c: dict, plan) -> dict:
    tests = [t for t in plan.tests if isinstance(t, dict) and t.get("test")]
    ids = [t["test"] for t in tests]
    cols = {norm(t[k]) for t in tests for k in COLS_PET if t.get(k)}
    for t in tests:
        cols |= {norm(x) for x in t.get("cols") or []}
    consultas = [q for q in plan.queries if isinstance(q, dict) and q.get("op") in ("describe", "quantiles", "unique")]
    for q in consultas:
        cols |= {norm(q[k]) for k in ("col",) if q.get(k)}
    esp = set(c["columnas"]) - set(c["columnas_control"]) if c["tarea"] == "correlacion" else set(c["columnas"])
    ruta_descriptiva = c["tarea"] == "descriptiva" and (bool(consultas) or "describir" in ids or bool(plan.charts))
    fam = bool(set(ids) & set(c["familia"])) or ruta_descriptiva
    out = {"ids": ids, "columnas_elegidas": sorted(cols), "familia_ok": fam,
           "test_ok": bool(set(ids) & set(c["tests_ok"])) or (c["tarea"] == "descriptiva" and fam),
           "test_ok_laxo": bool(set(ids) & set(c["tests_ok_laxo"])) or (c["tarea"] == "descriptiva" and fam),
           "columnas_ok": esp <= cols, "columnas_exactas": esp == cols, "sin_test": not ids and not ruta_descriptiva}
    out["tarea_ok"] = out["familia_ok"] and out["columnas_ok"]
    out["estricto_ok"] = out["test_ok"] and out["columnas_ok"]
    out["error"] = ("" if out["tarea_ok"] else "sin_test" if out["sin_test"] else
                    "familia_equivocada" if not fam else "columnas_equivocadas")
    return out


def correr(a) -> int:
    settings = Settings.load()
    if a.modelo:
        settings.model = a.modelo
    if a.temperatura is not None:
        settings.temperature = a.temperatura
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
    casos = cargar_casos(a.split, a.n, a.cobertura)
    carpeta = SALIDAS / a.nombre
    carpeta.mkdir(parents=True, exist_ok=True)
    res_path = carpeta / "resultados.jsonl"
    hechos = {json.loads(l)["id"] for l in open(res_path, encoding="utf-8")} if res_path.exists() else set()
    (carpeta / "config.json").write_text(json.dumps(
        {"modelo": "mock" if a.mock else settings.model, "esfuerzo": a.esfuerzo, "temperatura": settings.temperature,
         "max_tokens": settings.max_tokens, "split": a.split, "n": a.n, "base_url": settings.base_url,
         "inicio": time.strftime("%Y-%m-%d %H:%M")}, ensure_ascii=False, indent=1), encoding="utf-8")
    llm = Grabador(llm, carpeta)
    cache: dict = {}
    pendientes = [c for c in casos if c["id"] not in hechos]
    print(f"{len(casos)} casos, {len(hechos)} ya hechos, {len(pendientes)} por hacer -> {carpeta}")
    t_ini = time.perf_counter()
    for i, c in enumerate(pendientes, 1):
        fila = {"id": c["id"], "tarea": c["tarea"], "dificultad": c["dificultad"], "cobertura": c["cobertura"],
                "dataset": c["dataset"], "peticion": c["peticion"], "esperado_ok": c["tests_ok"],
                "esperado_laxo": c["tests_ok_laxo"], "columnas": c["columnas"]}
        t0 = time.perf_counter()
        try:
            if c["dataset"] not in cache:
                cache.clear()
                cache[c["dataset"]] = load_dataset(AQUI / c["csv_ruta"])
            plan = ChartAgent(llm, max_retries=2).ask(c["peticion"], cache[c["dataset"]], [], None, [])
            fila.update(json_ok=True, intentos=plan.attempts, tests=plan.tests, queries=plan.queries,
                        modelo=plan.modelo or None, errores=plan.errors, tokens=plan.prompt_tokens,
                        gen=plan.completion_tokens, razonamiento=plan.reasoning_tokens, missing=plan.missing,
                        **puntuar(c, plan))
        except LLMError as e:
            fila.update(json_ok=False, error="llm", detalle=f"{e.title}: {e.detail}"[:300], tarea_ok=False,
                        estricto_ok=False, familia_ok=False, test_ok=False, test_ok_laxo=False, columnas_ok=False)
        except Exception as e:  # noqa: BLE001
            fila.update(json_ok=False, error="excepcion", detalle=f"{type(e).__name__}: {e}"[:300],
                        traza=traceback.format_exc(limit=3), tarea_ok=False, estricto_ok=False, familia_ok=False,
                        test_ok=False, test_ok_laxo=False, columnas_ok=False)
        fila["segundos"] = round(time.perf_counter() - t0, 1)
        fila["llamadas"] = llm.tomar()   # traza completa (prompt, respuesta en bruto, reintentos)
        with open(res_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(fila, ensure_ascii=False, default=str) + "\n")
        if i % 10 == 0 or i == len(pendientes):
            ritmo = (time.perf_counter() - t_ini) / i
            print(f"[{i}/{len(pendientes)}] {ritmo:.1f} s/caso, faltan ~{ritmo * (len(pendientes) - i) / 60:.0f} min")
    informe([a.nombre])
    return 0


def _pct(x: list[bool]) -> str:
    return f"{100 * sum(x) / len(x):.0f} % ({sum(x)}/{len(x)})" if x else "—"


def informe(nombres: list[str]) -> None:
    datos = {}
    for n in nombres:
        p = SALIDAS / n / "resultados.jsonl"
        if p.exists():
            datos[n] = [json.loads(l) for l in open(p, encoding="utf-8")]
    out = [f"# Informe StatQA · {', '.join(datos)}", ""]
    out += ["## Resumen (tarea correcta = familia de test + columnas; estricto = además el test exacto)", "",
            "| config | casos | tarea ok | estricto ok | sin test | familia mal | columnas mal | JSON/LLM fallos | s/caso | tokens prompt |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    for n, f in datos.items():
        e = Counter(x.get("error") or "" for x in f)
        out.append(f"| {n} | {len(f)} | {_pct([x['tarea_ok'] for x in f])} | {_pct([x['estricto_ok'] for x in f])} "
                   f"| {e['sin_test']} | {e['familia_equivocada']} | {e['columnas_equivocadas']} "
                   f"| {e['llm'] + e['excepcion']} | {sum(x['segundos'] for x in f) / len(f):.1f} "
                   f"| {sum(x.get('tokens') or 0 for x in f) // len(f)} |")
    for titulo, clave in (("Por tarea", "tarea"), ("Por dificultad", "dificultad"), ("Por cobertura del catálogo", "cobertura")):
        vals = sorted({x[clave] for f in datos.values() for x in f})
        out += ["", f"## {titulo} (tarea ok / estricto ok)", "", "| config | " + " | ".join(vals) + " |",
                "|---|" + "---|" * len(vals)]
        for n, f in datos.items():
            cel = []
            for v in vals:
                s = [x for x in f if x[clave] == v]
                cel.append(f"{_pct([x['tarea_ok'] for x in s])} / {_pct([x['estricto_ok'] for x in s])}" if s else "—")
            out.append(f"| {n} | " + " | ".join(cel) + " |")
    for n, f in datos.items():
        conf: dict = defaultdict(Counter)
        for x in f:
            if x.get("json_ok"):
                esp = "/".join(x["esperado_ok"] or x["esperado_laxo"] or ["(sin equivalente)"])
                conf[esp][", ".join(x.get("ids") or []) or "(ninguno)"] += 1
        out += ["", f"## Confusión en {n}: test esperado -> test elegido (los 25 pares más frecuentes)", "",
                "| esperado | elegido | veces |", "|---|---|---|"]
        pares = sorted(((c, e, k) for e, cs in conf.items() for k, c in cs.items()), reverse=True)[:25]
        out += [f"| {e} | {k} | {c} |" for c, e, k in pares]
        malos = [x for x in f if not x["tarea_ok"] and x.get("json_ok")][:12]
        out += ["", f"### Ejemplos de fallos en {n}", "", "| tarea | pregunta | esperado | elegido | columnas esperadas | elegidas |",
                "|---|---|---|---|---|---|"]
        out += [f"| {x['tarea']} | {x['peticion'][:90]} | {'/'.join(x['esperado_ok'] or x['esperado_laxo'])} | "
                f"{', '.join(x['ids']) or '—'} | {', '.join(x['columnas'])} | {', '.join(x['columnas_elegidas']) or '—'} |"
                for x in malos]
    destino = SALIDAS / nombres[0] / ("informe.md" if len(nombres) == 1 else "comparacion.md")
    destino.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"Informe: {destino}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["train", "dev", "test"], default="dev")
    ap.add_argument("--n", type=int, help="primeros N casos estratificados del split (todos si se omite)")
    ap.add_argument("--cobertura", choices=["completa", "parcial", "forma", "fuera"])
    ap.add_argument("--nombre", default="base", help="nombre de la configuración (carpeta de salida)")
    ap.add_argument("--modelo")
    ap.add_argument("--esfuerzo", default="off", choices=["off", "low", "high", "xhigh"])
    ap.add_argument("--temperatura", type=float)
    ap.add_argument("--max-tokens", type=int, dest="max_tokens")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--informe", nargs="+", metavar="NOMBRE")
    a = ap.parse_args(argv)
    if a.informe:
        informe(a.informe)
        return 0
    return correr(a)


if __name__ == "__main__":
    sys.exit(main())
