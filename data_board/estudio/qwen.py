"""El modelo dentro del estudio: extrae el objetivo, redacta el plan, aplica ediciones con palabras y explica cada paso.
El código calcula y valida todo lo que devuelve.

Cada llamada lleva el MISMO mensaje de sistema que el [PLAN] (guía + perfil: el servidor lo reutiliza) y un único mensaje
de usuario con las instrucciones de la tarea (protocol.guide.STUDY_TASKS) y sus datos, en inglés. La memoria del estudio
son las líneas de hallazgo (código), nunca textos del modelo. El JSON llega con claves en inglés y se traduce aquí.

  goal    frase -> {"kind", "target", "by", "other", "factors", "horizon"}
  plan    plan del código -> títulos y motivos + hasta 2 pasos sugeridos
  edit    plan + frase -> operaciones cerradas que aplica el código
  step    objetivo + hallazgos previos + cifras del paso -> 1-4 frases (verificadas)
  report  objetivo + hallazgos + ficha -> conclusiones (verificadas)
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from ..llm import LLMError, extract_json
from ..protocol import vocabulary as V
from ..protocol.digest import brief, result_digest
from ..protocol.guide import STUDY_TASKS, system_prompt
from ..protocol.language import DEFAULT, Language, detect, english_values, localize
from ..protocol.plan import anchor
from ..stats import verificar
from . import hallazgos as H
from .informe import ficha, informe_codigo, lineas_hallazgo
from .modelo import TIPOS_OBJETIVO, EdicionInvalida, Estudio, Objetivo, Paso
from .plantillas import (
    CATALOGO,
    MAX_FACTORES,
    ObjetivoInvalido,
    construir,
    validar_objetivo,
)

STEPS = {  # tipo de paso -> qué hace, para el modelo
    "calidad": "data quality review", "limpieza": "cleaning", "respuesta": "what the target looks like",
    "distribuciones": "distributions", "cribado": "screening of every factor against the target",
    "matriz": "correlation matrix", "grupos": "target by group", "serie": "evolution over time",
    "supuestos": "test assumptions", "contraste": "hypothesis test", "potencia": "power and sample size",
    "relacion": "relation between two columns", "modelo": "predictive model", "diagnostico": "model diagnostics",
    "prediccion": "predictions", "conclusiones": "conclusions",
}
# pasos que Qwen explica (en los demás basta el texto del código y una llamada cuesta ~15-30 s)
PASOS_REDACTADOS = frozenset({"respuesta", "distribuciones", "cribado", "matriz", "grupos", "serie", "contraste",
                              "potencia", "relacion", "modelo", "diagnostico", "prediccion", "conclusiones"})
MAX_DIGEST_CRIBADO = 5
CARACTERES_POR_TOKEN = 3.2


def tokens_aprox(texto: str) -> int:
    return int(len(texto) / CARACTERES_POR_TOKEN) + 1


def _plano(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in s if not unicodedata.combining(c))


# ------------------------------------------------------------------------------------------- esquemas
def esquema_objetivo(cols: list[str]) -> dict:
    col = {"type": "string", "enum": cols}
    return {"type": "object", "additionalProperties": False, "required": ["kind"],
            "properties": {"kind": {"type": "string", "enum": list(V.STUDY_KINDS)}, "target": col, "by": col, "other": col,
                           "factors": {"type": "array", "maxItems": MAX_FACTORES, "items": col},
                           "horizon": {"type": "integer", "minimum": 1, "maximum": 500}}}


def esquema_plan(ids: list[str], opcionales: list[str]) -> dict:
    paso = {"type": "object", "additionalProperties": False, "required": ["id", "title", "why"],
            "properties": {"id": {"type": "string", "enum": ids}, "title": {"type": "string", "maxLength": 70},
                           "why": {"type": "string", "maxLength": 160}}}
    props: dict[str, Any] = {"title": {"type": "string", "maxLength": 70},
                             "steps": {"type": "array", "maxItems": len(ids), "items": paso}}
    if opcionales:
        props["suggestions"] = {"type": "array", "maxItems": 2, "items": {"type": "string", "enum": opcionales}}
    return {"type": "object", "additionalProperties": False, "required": ["steps"], "properties": props}


def esquema_editar(ids: list[str], cols: list[str], opcionales: list[str]) -> dict:
    col = {"type": "string", "enum": cols}
    return {"type": "object", "additionalProperties": False, "required": ["ops"], "properties": {
        "ops": {"type": "array", "maxItems": 6, "items": {
            "type": "object", "additionalProperties": False, "required": ["op"], "properties": {
                "op": {"type": "string", "enum": list(V.STUDY_OPS)}, "step": {"type": "string", "enum": ids},
                "to": {"type": "integer", "minimum": 1, "maximum": max(1, len(ids))}, "column": col,
                "columns": {"type": "array", "maxItems": MAX_FACTORES, "items": col},
                **({"type": {"type": "string", "enum": opcionales}} if opcionales else {})}}}}}


def traducir(x: dict, cols: list[str] | None = None) -> dict:
    """Claves del JSON del estudio (inglés) -> las del código; los nombres de columna, anclados a los reales."""
    out = {V.STUDY_KEYS.get(k, k): v for k, v in x.items() if v not in (None, "", [])}
    if "kind" in x:
        out["tipo"] = V.STUDY_KINDS.get(x["kind"], x["kind"])
    if "op" in x:
        out["op"] = V.STUDY_OPS.get(x["op"], x["op"])
    for k in ("respuesta", "grupo", "otra", "columna"):
        if cols and k in out:
            out[k] = anchor(out[k], cols) or out[k]
    for k in ("factores", "columnas"):
        if cols and isinstance(out.get(k), list):
            out[k] = [anchor(c, cols) or c for c in out[k]]
    return out


# ------------------------------------------------------------------------------------------- pasos opcionales
def pasos_opcionales(e: Estudio, df) -> dict[str, Paso]:
    """Pasos del catálogo que el código sabe construir para este objetivo y que aún no están en el plan."""
    from .plantillas import _paso, _serie

    obj = e.objetivo
    ya = {p.tipo for p in e.pasos if not p.quitado}
    base = [e.pasos[0].id] if e.pasos else []
    out: dict[str, Paso] = {}
    if "serie" not in ya and obj.fecha and obj.respuesta:
        out["serie"] = _paso("serie", {"peticiones": _serie(obj.respuesta, obj.fecha)}, base,
                             titulo=f"Evolución de {obj.respuesta}", origen="qwen")
    if "potencia" not in ya and obj.tipo == "comparar" and obj.grupo:
        k = df[obj.grupo].drop_nulls().n_unique()
        out["potencia"] = _paso("potencia", {"peticiones": [{"test": "potencia", "referencia": "t" if k == 2 else
                                                             "anova", "col": obj.respuesta, "grupo": obj.grupo}]},
                                base, origen="qwen")
    nums = [c for c in df.columns if df.schema[c].is_numeric() and c not in e.excluidas]
    if "matriz" not in ya and len(nums) >= 3:
        out["matriz"] = _paso("matriz", {"peticiones": [{"test": "matriz_correlacion", "cols": nums[:8]}]}, base,
                              origen="qwen")
    if "respuesta" not in ya and obj.respuesta and df.schema[obj.respuesta].is_numeric():
        out["respuesta"] = _paso("respuesta", {"peticiones": [{"test": "describir", "col": obj.respuesta},
                                                              {"test": "shapiro", "col": obj.respuesta}]}, base,
                                 titulo=f"Cómo es {obj.respuesta}", origen="qwen")
    return out


# ------------------------------------------------------------------------------------------- sentido y respaldo
_SUBE = re.compile(r"\b(aumenta\w*|sube\w*|subi\w*|incrementa\w*|crece\w*|suma\w*|mas alt\w*|eleva\w*)\b")
_BAJA = re.compile(r"\b(disminu\w*|baja\w*|reduc\w*|resta\w*|cae\w*|mas baj\w*|descien\w*)\b")
_INFLUYE = re.compile(r"\b(influ\w*|afect\w*|explic\w*|depend\w*|determin\w*|mueve\w*|impuls\w*|condicion\w*)\b")
_NIEGA = re.compile(r"\b(no|sin|ningun\w*|ni|apenas|tampoco)\b")


def signos(resultados: list[Any]) -> dict[str, int]:
    """Factor -> +1/−1 según los coeficientes significativos del modelo (numéricos) y las correlaciones."""
    out: dict[str, int] = {}
    for r in resultados:
        d = r.to_dict() if hasattr(r, "to_dict") else r
        if d.get("estado") != "ok":
            continue
        if d.get("test") == "modelo":
            for c in d.get("coeficientes") or []:
                t = str(c.get("termino", ""))
                if "[" in t or t.startswith("(") or c.get("p") is None or c["p"] >= 0.05:
                    continue
                out[t] = 1 if c["estimacion"] > 0 else -1
        elif d.get("test") in ("spearman", "pearson") and H.significativo(d):
            v = (d.get("efecto") or {}).get("valor")
            x = (d.get("columnas") or {}).get("x")
            if v and x and x not in out:
                out[x] = 1 if v > 0 else -1
    return out


def _frases(texto: str) -> list[str]:
    return [f for f in re.split(r"(?<=[.;!?])\s+|\n+", texto) if f.strip()]


# "repwt has 17 missing values, which reduces the sample" is about the data, not about the effect of repwt
_DATOS = re.compile(r"\b(nulos?|faltan\w*|ausentes?|muestras?|missing|sample size|nulls?)\b")


def comprobar_sentido(texto: str, sig: dict[str, int]) -> list[str]:
    """Frases que dicen que un factor sube la variable cuando su efecto es negativo (o al revés). Solo se juzga una
    frase con palabras de un único sentido: «a más temperatura, menos consumo» no se marca por ambigua."""
    problemas = []
    for f in _frases(texto):
        fp = _plano(f)
        sube, baja = bool(_SUBE.search(fp)), bool(_BAJA.search(fp))
        if sube == baja or _DATOS.search(fp):
            continue
        for factor, s in sig.items():
            contrario = (sube and s < 0) or (baja and s > 0)
            if contrario and re.search(rf"(?<!\w){re.escape(_plano(factor))}(?!\w)", fp):
                problemas.append(f"«{factor}» tiene efecto {'negativo' if s < 0 else 'positivo'} y la frase dice "
                                 f"que {'aumenta' if sube else 'disminuye'}: «{f.strip()[:120]}»")
    return problemas


def influyen(e: Estudio, vivos: dict) -> tuple[list[str], list[str]]:
    """(factores que influyen, factores que no) según el código: significativos en el cribado (p BH) o con algún
    coeficiente significativo en el modelo. Que la selección por AIC deje un predictor no basta (el AIC es generoso:
    retiene con p ≈ 0,15). Qwen no decide esta lista."""
    si: list[str] = []
    no: list[str] = []
    for p in e.pasos:
        if p.estado != "hecho":
            continue
        res = [vivos[c] for c in p.claves if c in vivos]
        if p.tipo == "cribado":
            for f, d in H.ranking_cribado(res, p.extra.get("factores")):
                (si if H.significativo(d) else no).append(f)
        if p.tipo == "modelo" and res:
            d = res[0].to_dict() if hasattr(res[0], "to_dict") else res[0]
            preds = [x.get("col") for x in (d.get("spec") or {}).get("predictores") or [] if isinstance(x, dict)]
            coefs = d.get("coeficientes") or []
            for c in preds:
                if not c:
                    continue
                sig = any(x.get("p") is not None and x["p"] < 0.05 and
                          (x.get("termino") == c or str(x.get("termino", "")).startswith(c + "[")) for x in coefs)
                (si if sig else no).append(c)
    si = list(dict.fromkeys(si))
    no = [f for f in dict.fromkeys(no) if f not in si]
    return si, no


def comprobar_respaldo(texto: str, no_influyen: list[str]) -> list[str]:
    """Frases que dan como influyente un factor que el código descartó (y no lo niegan)."""
    problemas = []
    for f in _frases(texto):
        fp = _plano(f)
        if not _INFLUYE.search(fp) or _NIEGA.search(fp):
            continue
        for factor in no_influyen:
            if re.search(rf"(?<!\w){re.escape(_plano(factor))}(?!\w)", fp):
                problemas.append(f"«{factor}» no influye según el estudio y la frase lo presenta como influyente")
    return problemas


# ------------------------------------------------------------------------------------------- redactor
class RedactorQwen:
    """Todas las llamadas del estudio al modelo. Si una falla, se devuelve lo del código: el estudio nunca se para."""

    def __init__(self, llm, dataset, reintentos: int = 1, progress=None):
        self.llm, self.ds, self.reintentos = llm, dataset, reintentos
        self.progress = progress or (lambda _p: None)
        self.vivos: dict = {}            # lo rellena el ejecutor (Contexto.vivos) para comprobar el informe
        self.idioma: Language = DEFAULT
        self.llamadas: list[dict] = []   # tokens y tiempos de cada llamada (para el banco y la interfaz)

    # ---- llamada común
    def _system(self) -> str:
        return system_prompt(self.ds)

    def _usuario(self, tarea: str, cuerpo: str, texto: str = "") -> str:
        if texto:
            self.idioma = detect(texto, self.idioma)
        return f"[STUDY] {STUDY_TASKS[tarea]}\n\nLANGUAGE: {self.idioma.name}\n{cuerpo}"

    def _hallazgos(self, e: Estudio, menos: str = "") -> list[str]:
        """Una línea por paso hecho: sus resultados en inglés (o la línea del código si no tiene resultados)."""
        out = []
        for p in e.pasos:
            if p.estado != "hecho" or p.tipo == "conclusiones" or p.id == menos:
                continue
            res = [self.vivos[c] for c in p.claves if c in self.vivos]
            if p.tipo == "cribado" and res:
                rank = H.ranking_cribado(res, p.extra.get("factores"))
                lineas = [f"{f}: {brief(d)}" for f, d in rank[:MAX_DIGEST_CRIBADO]]
            else:
                lineas = [brief(r) for r in res[:3]]
            if lineas or p.hallazgo:
                out.append(f"{p.id} {STEPS.get(p.tipo, p.tipo)}: " + (" | ".join(lineas) or p.hallazgo))
        return out

    def _chat(self, tarea: str, usuario: str, esquema: dict | None, **ctx) -> str:
        msgs = [{"role": "system", "content": self._system()}, {"role": "user", "content": usuario}]
        self.progress(f"estudio_{tarea}")
        res = self.llm.chat(msgs, esquema, context={"kind": f"estudio_{tarea}", "dataset": self.ds, **ctx})
        self.llamadas.append({"tarea": tarea, "prompt_tokens": res.prompt_tokens, "gen_tokens": res.completion_tokens,
                              "prompt_s": res.prompt_s, "gen_s": res.gen_s, "aprox": tokens_aprox(msgs[0]["content"]
                                                                                                  + usuario)})
        return res.content

    # ---- [OBJETIVO]
    def objetivo(self, texto: str) -> Objetivo:
        """La frase del usuario -> Objetivo validado. Lanza ObjetivoInvalido (con candidatos) si Qwen no da una
        variable válida: la interfaz enseña entonces la elección cerrada."""
        cols = list(self.ds.df.columns)
        try:
            obj = extract_json(self._chat("objetivo", self._usuario("goal", f"REQUEST: {texto}", texto),
                                          esquema_objetivo(cols), texto=texto))
        except LLMError as exc:
            raise ObjetivoInvalido("No he entendido qué quieres estudiar.", [], "respuesta") from exc
        d = traducir(obj, cols)
        d["texto"] = texto
        return validar_objetivo(d, self.ds.df)

    # ---- [ESTUDIO]
    def redactar_plan(self, e: Estudio) -> Estudio:
        """Títulos y motivos de Qwen para cada paso (si los da) y hasta 2 sugerencias del catálogo."""
        opc = pasos_opcionales(e, self.ds.df)
        lineas = [f"{p.id} [{STEPS.get(p.tipo, p.tipo)}] {_peticiones(p)}" for p in e.pasos if not p.quitado]
        extra = ("\nOPTIONAL: " + ", ".join(f"{t} ({STEPS.get(t, t)})" for t in opc)) if opc else ""
        usuario = self._usuario("plan", f"GOAL: {self._meta(e)}\nPLAN:\n" + "\n".join(lineas) + extra, e.objetivo.texto)
        try:
            obj = extract_json(self._chat("plan", usuario, esquema_plan(e.ids(), list(opc)), estudio=e))
        except LLMError:
            return e
        obj = traducir(obj)
        for x in obj.get("pasos") or []:
            if not isinstance(x, dict) or x.get("id") not in e.ids():
                continue
            x, p = traducir(x), e.paso(x["id"])
            if x.get("titulo"):
                p.titulo = str(x["titulo"]).strip()[:70]
            if x.get("por_que"):
                p.por_que = str(x["por_que"]).strip()[:160]
        if obj.get("titulo"):
            e.titulo = str(obj["titulo"]).strip()[:70]
        e.sugerencias = [{"tipo": t, "titulo": CATALOGO[t].titulo} for t in (obj.get("sugerencias") or [])
                         if t in opc][:2]
        return e

    # ---- [ESTUDIO-EDITAR]
    def editar(self, e: Estudio, texto: str) -> list[str]:
        """Aplica lo que pide el usuario con palabras. Devuelve una línea por operación (hecha o por qué no)."""
        opc = pasos_opcionales(e, self.ds.df)
        cols = list(self.ds.df.columns)
        lineas = [f"{i}. {p.id} [{STEPS.get(p.tipo, p.tipo)}] {p.titulo}" + (" (removed)" if p.quitado else "")
                  for i, p in enumerate(e.pasos, 1)]
        usuario = self._usuario("edit", f"GOAL: {self._meta(e)}\nPLAN:\n" + "\n".join(lineas) +
                                ("\nOPTIONAL: " + ", ".join(f"{t} ({STEPS.get(t, t)})" for t in opc) if opc else "")
                                + f"\nCHANGE: {texto}", texto)
        try:
            obj = extract_json(self._chat("editar", usuario, esquema_editar(e.ids(), cols, list(opc)), estudio=e,
                                          texto=texto))
        except LLMError:
            return ["No he entendido el cambio; puedes hacerlo con los botones del plan."]
        ops = [traducir(o, cols) for o in obj.get("ops") or [] if isinstance(o, dict)]
        if not ops:
            return ["Ese cambio no se puede hacer en este plan."]
        return aplicar_ops(e, ops, self.ds.df)

    # ---- [PASO]
    def paso(self, e: Estudio, p: Paso, resultados: list) -> tuple[str, str, dict]:
        if p.tipo == "conclusiones":
            return self.informe(e)
        if p.tipo not in PASOS_REDACTADOS or not resultados:
            return "", "", {}
        previos = self._hallazgos(e, menos=p.id)
        cifras = digest_paso(p, resultados)
        usuario = self._usuario("step", f"GOAL: {self._meta(e)}\n"
                                + ("EARLIER FINDINGS:\n" + "\n".join(previos) + "\n" if previos else "")
                                + f"STEP: {STEPS.get(p.tipo, p.tipo)} ({p.titulo})\nRESULTS:\n{cifras}", e.objetivo.texto)
        extra = [e.objetivo.texto, p.titulo, cifras, *previos]
        return self._redactar("paso", usuario, resultados, extra, signos(resultados), [], estudio=e, paso=p)

    # ---- [INFORME]
    def informe(self, e: Estudio) -> tuple[str, str, dict]:
        todos = list(self.vivos.values())
        si, no = influyen(e, self.vivos)
        f = ficha(e)
        lineas = self._hallazgos(e) or lineas_hallazgo(e)
        usuario = self._usuario(
            "report", f"GOAL: {self._meta(e)}\nFINDINGS:\n" + "\n".join(lineas)
            + (f"\nINFLUENTIAL: {', '.join(si)}" if si else "") + (f"\nNOT INFLUENTIAL: {', '.join(no)}" if no else "")
            + f"\nSHEET: {f['hechos']} steps done, {f['contrastes']} tests (p corrected with BH), {f['modelos']} models"
            + (f"; not applicable: {', '.join(f['no_aplica'])}" if f["no_aplica"] else ""), e.objetivo.texto)
        texto, origen, verif = self._redactar("informe", usuario, todos, [e.objetivo.texto, *lineas],
                                              signos(todos), no, estudio=e)
        if origen == "codigo" or not texto:
            return informe_codigo(e), "codigo", verif
        ficha_md = informe_codigo(e).split("## Ficha técnica", 1)
        cola = ("\n\n## Ficha técnica" + ficha_md[1]) if len(ficha_md) == 2 else ""
        e.informe, e.informe_origen = texto, origen
        return f"# {e.titulo}\n\n{texto}{cola}", origen, verif

    @staticmethod
    def _meta(e: Estudio) -> str:
        """El objetivo con las palabras del usuario y cómo lo ha entendido el código."""
        o, tipos = e.objetivo, V.inverse(V.STUDY_KINDS)
        partes = [tipos.get(o.tipo, o.tipo)] + [f"{en}={v}" for en, v in (("target", o.respuesta), ("by", o.grupo),
                                                                          ("other", o.otra)) if v]
        return (f"{o.texto} " if o.texto else "") + f"({', '.join(partes)})"

    # ---- redactar + verificar + reintento
    def _redactar(self, tarea: str, usuario: str, resultados: list, extra: list[str], sig: dict[str, int],
                  no_influyen: list[str], **ctx) -> tuple[str, str, dict]:
        intentos = 0
        mensaje = usuario
        verif: dict = {}
        while True:
            intentos += 1
            try:
                texto = _limpio(self._chat(tarea, mensaje, None, **ctx))
            except LLMError:
                return "", "codigo", {"ok": False, "error": "sin respuesta del modelo"}
            ok, raras = verificar(texto, resultados, extra=extra)
            sentido = comprobar_sentido(texto, sig)
            respaldo = comprobar_respaldo(texto, no_influyen)
            verif = {"ok": ok and not sentido and not respaldo, "extrañas": raras, "sentido": sentido,
                     "respaldo": respaldo, "intentos": intentos}
            if verif["ok"] and texto:
                return localize(texto, self.idioma, english_values([usuario])), "qwen", verif
            if intentos > self.reintentos:
                verif["modo"] = "sustituida"
                return "", "codigo", verif          # el ejecutor deja el texto del código
            fallos = []
            if raras:
                fallos.append("these figures are not in the results: " + ", ".join(raras[:8]))
            fallos += sentido[:3] + respaldo[:3]
            mensaje = usuario + "\n\nYour previous answer had errors (" + "; ".join(fallos) + \
                ").\nWrite it again, copying the figures exactly and with the right direction."


def _limpio(texto: str) -> str:
    t = re.sub(r"<think>.*?</think>", "", texto or "", flags=re.DOTALL).strip()
    if t.startswith("{"):
        try:
            obj = extract_json(t)
            t = str(obj.get("message") or obj.get("texto") or t)
        except LLMError:
            pass
    return t


def _peticiones(p: Paso) -> str:
    """Qué calcula un paso, para el modelo: nombres de los tests o modelos y sus columnas."""
    out = []
    for q in (p.params.get("peticiones") or [])[:4]:
        cols = [str(q[k]) for k in ("respuesta", "col", "col2", "grupo", "fecha") if q.get(k)]
        out.append(f"{V.TEST_NAMES.get(q.get('test'), 'model')} ({', '.join(cols)})")
    return "; ".join(out)


def digest_paso(p: Paso, resultados: list) -> str:
    """Las cifras del paso para el modelo. El cribado se resume en un ranking y solo los primeros llevan su resultado."""
    if p.tipo == "cribado":
        rank = H.ranking_cribado(resultados, p.extra.get("factores"))
        filas = [f"{i}. {f}: {brief(d)}" + ("" if H.significativo(d) else " (no clear relation)")
                 for i, (f, d) in enumerate(rank, 1)]
        return "RANKING:\n" + "\n".join(filas) + "\n\n" + "\n\n".join(result_digest(d) for _, d in rank[:MAX_DIGEST_CRIBADO])
    return "\n\n".join(result_digest(r) for r in resultados)


# ------------------------------------------------------------------------------------------- operaciones
def aplicar_ops(e: Estudio, ops: list[dict], df) -> list[str]:
    """Aplica las operaciones de [ESTUDIO-EDITAR] con las mismas reglas que los botones. Nada se ejecuta."""
    out: list[str] = []
    for op in ops:
        if not isinstance(op, dict):
            continue
        tipo = op.get("op")
        try:
            if tipo == "quitar":
                q = e.quitar(op["paso"])
                out.append("Quitado: " + ", ".join(e.paso(i).titulo for i in q) + ".")
            elif tipo == "recuperar":
                v = e.recuperar(op["paso"])
                out.append("Recuperado: " + ", ".join(e.paso(i).titulo for i in v) + "." if v else
                           "Ese paso ya estaba en el plan.")
            elif tipo == "mover":
                e.mover(op["paso"], int(op["a"]))
                out.append(f"Movido «{e.paso(op['paso']).titulo}» a la posición {int(op['a'])}.")
            elif tipo == "anadir":
                opc = pasos_opcionales(e, df)
                if op.get("tipo") not in opc:
                    raise EdicionInvalida(f"No sé añadir un paso «{op.get('tipo')}» a este estudio.")
                nuevo = e.anadir(opc[op["tipo"]])
                out.append(f"Añadido «{nuevo.titulo}».")
            elif tipo in ("cambiar_respuesta", "cambiar_grupo", "cambiar_factores"):
                obj = Objetivo.from_dict(e.objetivo.to_dict())
                if tipo == "cambiar_respuesta":
                    obj.respuesta, obj.factores = op["columna"], [f for f in obj.factores if f != op["columna"]]
                elif tipo == "cambiar_grupo":
                    obj.grupo = op["columna"]
                else:
                    obj.factores = list(op.get("columnas") or [])
                rehacer(e, obj, df)
                out.append(f"Plan rehecho: {obj.describe()}.")
            else:
                out.append(f"Operación desconocida «{tipo}».")
        except (EdicionInvalida, ObjetivoInvalido, KeyError, ValueError) as exc:
            out.append(f"No se pudo: {getattr(exc, 'motivo', None) or exc}")
    return out


def rehacer(e: Estudio, obj: Objetivo, df) -> None:
    """Cambia el objetivo de un estudio en borrador y rehace su plan con la plantilla (mismo id)."""
    if e.estado not in ("borrador", "parado"):
        raise EdicionInvalida("El plan está en marcha: párelo antes de cambiarlo.")
    obj = validar_objetivo(obj, df)
    nuevo = construir(obj, df, id_=e.id, limpieza_pendiente=any(p.tipo == "limpieza" for p in e.pasos))
    e.objetivo, e.pasos, e.excluidas, e.derivadas = nuevo.objetivo, nuevo.pasos, nuevo.excluidas, nuevo.derivadas
    e.titulo, e.resultados, e.sugerencias = nuevo.titulo, {}, []
    e.estado = "borrador"
