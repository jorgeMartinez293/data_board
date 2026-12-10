"""Paso del agente que decide si una petición necesita una COLUMNA CALCULADA y la escribe.

Qwen solo devuelve JSON con la fórmula (texto); formulas.py la valida y la evalúa. Si la fórmula falla o la
previsualización huele mal (todo vacío, todo error), los problemas vuelven al modelo para que la corrija.

    res = plan_column(client, df, "grafícame el beneficio por producto")
    res["accion"]   # "crear" | "no_hace_falta" | "faltan_datos"
    res["op"]       # FormulaOp (si accion == "crear" y la fórmula es válida)
    res["preview"]  # dict de formulas.preview
    res["mensaje"]  # explicación de Qwen (para el chat)
"""
from __future__ import annotations

import json
from typing import Any

import polars as pl

from .formulas import FormulaOp, preview, prompt_help
from .llm import extract_json

SCHEMA = {
    "type": "object",
    "properties": {
        "razonamiento": {"type": "string"},
        "accion": {"type": "string", "enum": ["crear", "no_hace_falta", "faltan_datos"]},
        "columna": {"type": "string"},
        "formula": {"type": "string"},
        "explicacion": {"type": "string"},
    },
    "required": ["razonamiento", "accion", "columna", "formula", "explicacion"],
    "additionalProperties": False,
}

SYSTEM = """Eres el asistente de un tablero de análisis de datos. Antes de responder al usuario decides si su \
petición necesita una COLUMNA CALCULADA nueva (un valor por fila obtenido de otras columnas).

Rellena primero "razonamiento" (1-2 frases): qué medida pide el usuario y con qué columnas EXACTAS se calcula \
(lee bien las unidades: "por kilo" = peso en kg, "por km" = distancia; "por hora" = horas...).

accion:
- "crear": la petición pide, o necesita para su gráfico o pregunta, un valor que no está tal cual en ninguna \
columna pero se calcula con las existentes. El gráfico solo sabe agrupar, filtrar, ordenar, contar, sumar y \
hacer medias de columnas QUE YA EXISTEN: cualquier operación sobre los valores (restar, dividir, aplicar un %, \
IVA, clasificar en etiquetas, extraer el mes, días entre fechas, comparar con la media) necesita "crear".
- "no_hace_falta": SOLO si el valor que se quiere ver, filtrar o agrupar está TAL CUAL en una columna. Si hay \
que aplicarle cualquier función o cuenta (dia_semana(fecha), comparar con la media o el total, etc.) es "crear"; \
los filtros del gráfico solo comparan con valores fijos. Se responde con columnas que ya existen tal cual (agrupando, filtrando, sumando o \
haciendo la media por grupos). Antes de crear, mira si alguna columna YA es esa medida aunque tenga un nombre \
abreviado o en otro idioma (imp_neto = importe neto, uds = unidades, total, amount, revenue...).
- "faltan_datos": la medida necesita información que el CSV no tiene (p. ej. beneficio sin ninguna columna de \
costes). No la inventes ni la aproximes con otra columna. No uses "faltan_datos" porque te parezca que falta \
una función: revisa la lista de funciones, que cubre fechas, porcentajes, medias y condiciones.

Reglas de la fórmula:
- Un valor por fila; filtros como "últimos dos meses" o "por producto" NO van en la fórmula (los hace el gráfico).
- Si el usuario pide N decimales o "sin decimales", envuelve TODA la fórmula en redondear(..., N). Si no lo \
pide, NO redondees.
- No supongas tasas, porcentajes ni constantes que ni el usuario ni el CSV dan (IRPF, comisiones, márgenes...): \
si hacen falta y no están, es "faltan_datos". Las constantes que el usuario sí da (IVA 10 %, 1 m = 3,28 ft) se usan.
- Revisa el orden de las restas y divisiones: escribe la fórmula en el mismo orden que la describe el usuario.
- Porcentajes en escala 0-100 si el usuario no dice otra cosa; etiquetas exactamente como las escribe el usuario.
- Copia los nombres de columna tal cual; si llevan espacios o tildes, entre corchetes.
- "columna": nombre corto en minúsculas para la columna nueva, que no exista ya.
Si accion no es "crear", deja "columna" y "formula" vacías.

{help}

Primeras filas del CSV:
{rows}"""


def _rows(df: pl.DataFrame, n: int = 3) -> str:
    head = df.head(n)
    lines = [",".join(head.columns)]
    for r in head.iter_rows():
        lines.append(",".join("" if v is None else str(v) for v in r))
    return "\n".join(lines)


def build_messages(df: pl.DataFrame, request: str) -> list[dict]:
    system = SYSTEM.format(help=prompt_help(df.schema), rows=_rows(df))
    return [{"role": "system", "content": system}, {"role": "user", "content": request}]


def _feedback(pv: dict) -> str | None:
    """Problemas que merecen que el modelo lo intente otra vez."""
    if not pv["ok"]:
        return "La fórmula no es válida: " + "; ".join(pv["problems"]) + ". Corrígela."
    if pv["rows"] and pv["nulls"] + pv["errors"] == pv["rows"]:
        return "La fórmula da vacío o error en TODAS las filas. Revísala."
    return None


def action_line(pv: dict) -> str:
    """Línea para mostrar bajo la respuesta del chat (como los cambios del tablero)."""
    extra = []
    if pv.get("errors"):
        n = pv["errors"]
        extra.append(f"{n} fila{'s' if n != 1 else ''} con error")
    if pv.get("nulls"):
        n = pv["nulls"]
        extra.append(f"{n} vacía{'s' if n != 1 else ''}")
    return pv["summary"] + (f" ({', '.join(extra)})" if extra else "")


def existing_equal(df: pl.DataFrame, op: FormulaOp) -> str | None:
    """Columna del CSV que ya tiene EXACTAMENTE esos valores (p. ej. uds × pvp = imp_neto), o None."""
    try:
        new = op.apply(df)[op.column]
    except Exception:  # noqa: BLE001
        return None
    if new.null_count() == len(new):
        return None
    for c in df.columns:
        old = df[c]
        if old.dtype.is_numeric() and new.dtype.is_numeric():
            a, b = new.cast(pl.Float64), old.cast(pl.Float64)
            if not (a.is_null() == b.is_null()).all():
                continue
            both = a.is_not_null()
            diff = ((a - b).abs() <= (b.abs() * 1e-6).clip(lower_bound=1e-9)).filter(both)
            if diff.len() and diff.all():
                return c
        elif old.dtype == new.dtype and new.equals(old):
            return c
    return None


def plan_column(client, df: pl.DataFrame, request: str, max_retries: int = 2) -> dict[str, Any]:
    messages = build_messages(df, request)
    out: dict[str, Any] = {"accion": None, "op": None, "preview": None, "mensaje": "", "intentos": 0, "raw": []}
    for attempt in range(max_retries + 1):
        out["intentos"] = attempt + 1
        res = client.chat(messages, schema=SCHEMA)
        out["raw"].append(res.content)
        try:
            data = extract_json(res.content)
        except Exception as exc:  # noqa: BLE001
            messages += [{"role": "assistant", "content": res.content},
                         {"role": "user", "content": f"Responde solo con el JSON pedido ({exc})."}]
            continue
        accion = data.get("accion")
        out["accion"], out["mensaje"] = accion, data.get("explicacion", "")
        if accion != "crear":
            return out
        op = FormulaOp(str(data.get("columna", "")).strip(), str(data.get("formula", "")))
        pv = preview(df, op)
        out["op"], out["preview"] = op, pv
        fb = _feedback(pv)
        if fb is None:
            same = existing_equal(df, op)
            if same:
                out.update(accion="no_hace_falta", op=None, preview=None, existe=same,
                           mensaje=f"Esa medida ya está en la columna «{same}»; no hace falta crear otra.")
            out["resumen"] = action_line(pv)
            return out
        messages += [{"role": "assistant", "content": json.dumps(data, ensure_ascii=False)},
                     {"role": "user", "content": fb}]
    return out
