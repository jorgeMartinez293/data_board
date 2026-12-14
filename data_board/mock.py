"""Modo demo: un "LLM" falso que contesta por palabras clave, sin servidor.

Sirve para probar la interfaz (cola, rejilla, pestañas, tiempos...) separándola
de los problemas del modelo real. Usa la misma interfaz que ``LLMClient.chat``,
así que el agente, la validación y el tablero se ejercitan de verdad.
"""

from __future__ import annotations

import json
import threading
import time

from .llm import LLMCancelled, LLMResult
from .profile import Dataset


def _cols(ds: Dataset):
    cat = [c.name for c in ds.columns if c.kind == "text" and 2 <= c.n_unique <= 12]
    return ds.by_kind("numeric"), cat, ds.by_kind("date")


class MockLLM:
    model_name = "demo (sin modelo)"

    def __init__(self):
        self.cancel_event = threading.Event()  # como LLMClient: «parar» corta la respuesta en curso

    def abort(self) -> None:
        self.cancel_event.set()

    def _sleep(self, s: float, partial: str = "") -> None:
        if self.cancel_event.wait(s):
            raise LLMCancelled(partial)

    def chat(self, messages, schema=None, context=None, on_text=None, on_first=None) -> LLMResult:
        t0 = time.perf_counter()
        kind = (context or {}).get("kind", "plan")
        self._sleep(0.5)  # "leer el prompt"
        on_first and on_first("content")
        if kind == "prune":
            content = json.dumps({"keep": context["ids"][-5:]})
        elif kind == "suggest":
            content = self._suggest(context["dataset"])
        elif kind == "clean":  # aprueba todo y lo cuenta
            fixes = context.get("fixes") or []
            content = json.dumps({"approve": [f.id for f in fixes],
                                  "message": "\n".join(f"{(f.column or 'filas')}: {getattr(f, 'kind', 'arreglo')}" for f in fixes[:3])},
                                 ensure_ascii=False)
        elif kind == "say":
            content = "Aquí tienes lo que pedías."
            on_text and on_text(content)
        elif kind == "analyze":
            content = self._analyze(context)
            words = content.split(" ")
            for i in range(1, len(words) + 1):  # streaming simulado
                self._sleep(0.04, " ".join(words[:i - 1]))
                on_text and on_text(" ".join(words[:i]))
        elif kind.startswith("estudio_"):
            content = self._estudio(kind[8:], context, messages[-1]["content"], schema)
            on_text and schema is None and on_text(content)
        else:
            self._sleep(0.4)  # "generar"
            content = self._plan(context)
        dt = time.perf_counter() - t0
        return LLMResult(content, dt, 900, 60, 0, 0.5, dt - 0.5, 0)

    # ---- [PROPUESTAS]
    def _suggest(self, ds: Dataset) -> str:
        num, cat, date = _cols(ds)
        out = []
        if cat and num:
            out.append(f"¿Qué {cat[0]} tiene más {num[0]}?")
            out.append(f"Reparto de {num[0]} por {cat[0]}")
        if date and num:
            out.append(f"Evolución mensual de {num[0]}")
        if len(num) >= 2:
            out.append(f"Relación entre {num[0]} y {num[1]}")
        out += ["Distribución de " + (num[0] if num else ds.columns[0].name), "Resumen visual del dataset"]
        return json.dumps({"suggestions": out[:2]}, ensure_ascii=False)

    # ---- [ANALISIS]
    def _analyze(self, ctx) -> str:
        tables = ctx["plan"].tables
        if not tables:
            return "(modo demo) No tengo gráficos con los que responder."
        for t in tables:   # resultado de un test: su conclusión ya redactada por el motor
            if t.startswith("## RESULTADO"):
                frase = next((ln.split(": ", 1)[1] for ln in t.splitlines() if ln.startswith(("conclusión:", "NO APLICA:"))), "")
                return f"(modo demo) {frase or t.splitlines()[0][3:]}"
        for t in tables:   # modelo: la primera frase del motor (qué modelo y por qué)
            if t.startswith(("## MODELO", "## COMPARACIÓN")):
                ls = [ln for ln in t.splitlines()[1:] if not ln.startswith("modo:")]
                return f"(modo demo) {ls[0] if ls else t.splitlines()[0][3:]}"
        lines = tables[0].splitlines()
        title, header, first = lines[0].lstrip("# "), lines[1].split(" | "), lines[2].split(" | ") if len(lines) > 2 else []
        row = ", ".join(f"{h} = {v}" for h, v in zip(header, first))
        return f"(modo demo) En «{title}» el primer resultado es {row}."

    # ---- estudio guiado ([OBJETIVO], [ESTUDIO], [ESTUDIO-EDITAR], [PASO], [INFORME])
    def _estudio(self, tarea: str, ctx, usuario: str, schema) -> str:
        ds: Dataset = ctx["dataset"]
        if tarea == "objetivo":
            q = (ctx.get("texto") or "").lower()
            num = ds.by_kind("numeric")
            menc = sorted((c.name for c in ds.columns if c.name.lower() in q), key=lambda c: q.index(c.lower()))
            tipo = ("predecir" if any(w in q for w in ("predic", "previs", "futuro")) else
                    "comparar" if "compar" in q or "diferencia" in q else
                    "relacionar" if "relaci" in q else
                    "explicar" if any(w in q for w in ("explica", "influye", "mueve", "depende", "qué afecta")) else
                    "describir")
            num_menc = [c for c in menc if c in num]
            out: dict = {"tipo": tipo}
            if tipo != "describir" or num_menc:
                out["respuesta"] = (num_menc or num or [None])[0]
            otros = [c for c in menc if c != out.get("respuesta")]
            if tipo == "comparar" and otros:
                out["grupo"] = otros[0]
            if tipo == "relacionar" and otros:
                out["otra"] = otros[0]
            return json.dumps(out, ensure_ascii=False)
        if tarea == "plan":
            opc = (((schema or {}).get("properties") or {}).get("sugerencias") or {}).get("items", {}).get("enum", [])
            return json.dumps({"titulo": "Estudio (modo demo)", "pasos": [], "sugerencias": opc[:1]}, ensure_ascii=False)
        if tarea == "editar":
            import re as _re
            q = usuario.rsplit("CAMBIO:", 1)[-1].lower()
            ops = []
            if any(w in q for w in ("quita", "sin ", "elimina")):
                for linea in usuario.splitlines():   # «3. e3 [tipo] título — ...»
                    m = _re.match(r"\d+\. (\w+) \[(\w+)\] ([^—]+)", linea)
                    if m and (m.group(2) in q or m.group(3).strip().lower() in q):
                        ops.append({"op": "quitar", "paso": m.group(1)})
                        break
            return json.dumps({"ops": ops}, ensure_ascii=False)
        # [PASO] / [INFORME]: frases del propio código (pasan la verificación)
        cuerpo = usuario.split("RESULTADOS:", 1)[-1] if tarea == "paso" else usuario.split("HALLAZGOS:", 1)[-1]
        frases = [ln.split(": ", 1)[1] for ln in cuerpo.splitlines() if ln.startswith(("conclusión:", "NO APLICA:"))]
        if not frases:
            frases = [ln.split(" ", 1)[-1] for ln in cuerpo.splitlines() if _re_hallazgo(ln)][:4]
        return "(modo demo) " + (" ".join(frases[:3]) or "Paso completado.")

    # ---- [PLAN]
    def _plan(self, ctx) -> str:
        ds: Dataset = ctx["dataset"]
        q = ctx["text"].lower()
        num, cat, date = _cols(ds)
        charts: list[dict] = []
        want = lambda *ws: any(w in q for w in ws)
        question = want("cuál", "cual", "qué ", "que ", "cuánto", "cuanto", "más vendido", "mayor", "menor") or q.startswith("¿")

        import re as _re
        ids = _re.findall(r"^(c\d+) ", ctx["messages"][-1]["content"], _re.MULTILINE)
        actions: list[dict] = []
        queries: list[dict] = []
        if ids and want("agranda", "más grande", "mas grande", "amplía", "amplia"):
            actions.append({"op": "size", "id": ids[-1], "size": "xl" if want("muy") else "l"})
        if ids and want("reduce", "pequeñ", "encoge"):
            actions.append({"op": "size", "id": ids[0], "size": "s"})
        if ids and want("quita", "borra", "elimina"):
            actions.append({"op": "remove", "id": ids[0]})
        if ids and want("fija"):
            actions.append({"op": "pin", "id": ids[-1]})
        if ids and want("mueve", "primero"):
            actions.append({"op": "move", "id": ids[-1], "to": 1})
        if ids and want("pantalla completa", "céntrate"):
            actions.append({"op": "focus", "id": ids[-1]})
        if want("pestañas"):
            actions.append({"op": "layout", "layout": "tabs"})
        if want("rejilla"):
            actions.append({"op": "layout", "layout": "grid"})
        if want("estad", "describe", "cuantiles"):
            queries.append({"op": "describe"})
        if want("estudio completo", "estudia a fondo", "análisis completo", "analisis completo", "haz un estudio"):
            return json.dumps({"charts": [], "estudio": True, "analyze": False})
        modelo: dict = {}
        if want("predic", "predice", "modelo", "influye", "estima") and num:
            modelo = {"accion": "ajustar", "respuesta": num[0]}
            if date and want("futuro", "próxim", "proxim", "siguiente", "serie", "por mes", "mensual"):
                modelo["fecha"] = date[0]   # serie temporal: auto.arima
                if want("compara"):
                    modelo = {"accion": "comparar", "respuesta": num[0], "fecha": date[0],
                              "candidatos": [{"modelo": "auto_arima"}, {"modelo": "ets"}]}
            elif want("compara") and len(num) >= 2:
                modelo = {"accion": "comparar", "respuesta": num[0],
                          "candidatos": [{"modelo": "lineal"}, {"modelo": "lineal_robusta"}]}
        controlling = bool(actions) or bool(modelo)
        if want("resumen", "todo", "dashboard", "varios"):
            q += " barra línea tarta dispersión"
        if want("tarta", "pie", "reparto", "donut", "porcentaje") and cat and num:
            charts.append({"type": "pie", "title": f"Reparto de {num[0]} por {cat[0]}", "x": cat[0], "y": num[0],
                           "agg": "sum", "donut": True})
        if want("línea", "linea", "evoluci", "tiempo", "mes", "semana") and date and num:
            charts.append({"type": "line", "title": f"Evolución mensual de {num[0]}", "x": date[0], "y": num[0],
                           **({"group": cat[0]} if cat else {}), "bucket": "month", "agg": "sum", "smooth": True})
        if want("dispers", "relaci", "scatter", " vs ") and len(num) >= 2:
            charts.append({"type": "scatter", "title": f"{num[1]} frente a {num[0]}", "x": num[0], "y": num[1],
                           **({"group": cat[0]} if cat else {})})
        if want("histograma", "distribuci") and num:
            charts.append({"type": "histogram", "title": f"Distribución de {num[0]}", "x": num[0], "bins": 20})
        if want("barra", "compar", "por ") and cat and num:
            charts.append({"type": "bar", "title": f"{num[0]} por {cat[0]}", "x": cat[0], "y": num[0], "agg": "sum", "sort": "-y"})
        if want("rompe", "error") and num:  # para ver cómo se muestran los fallos (filtro con valor imposible)
            charts.append({"type": "bar", "title": "Gráfico que se queda sin filas", "x": cat[0] if cat else num[0], "y": num[0],
                           "filters": [{"col": num[0], "op": ">", "value": "99999999"}]})
        if not charts and num and cat and not controlling and not queries:
            charts = [{"type": "bar", "title": f"{num[0]} por {cat[0]}", "x": cat[0], "y": num[0], "agg": "sum", "sort": "-y"}]
            if not question:
                charts.append({"type": "histogram", "title": f"Distribución de {num[0]}", "x": num[0]})
        # Si es un reintento por error, el "modelo" corrige quitando lo que falló.
        if "fallaron" in ctx["messages"][-1]["content"]:
            charts = [c for c in charts if not c.get("filters")]
        out: dict = {"charts": charts}
        if actions:
            out["actions"] = actions
        if queries:
            out["queries"] = queries
        if modelo:
            out["modelo"] = modelo
        out["analyze"] = question or bool(modelo)
        return json.dumps(out, ensure_ascii=False)

    def model(self) -> str:
        return self.model_name

    def list_models(self) -> list[str]:
        return [self.model_name]

    def test(self) -> dict:
        return {"models": [self.model_name], "seconds": 0.0}


def _re_hallazgo(linea: str) -> bool:
    """Línea de hallazgo del estudio: «p3 Título: ...»."""
    import re as _re
    return bool(_re.match(r"p\d+ ", linea))
