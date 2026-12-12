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

from .formulas import FormulaOp, calculate, preview, prompt_help
from .llm import extract_json

SCHEMA = {
    "type": "object",
    "properties": {
        "razonamiento": {"type": "string"},
        "accion": {"type": "string", "enum": ["crear", "calcular", "no_hace_falta", "faltan_datos"]},
        "columna": {"type": "string"},
        "formula": {"type": "string"},
        "calculos": {"type": "array", "maxItems": 4, "items": {
            "type": "object", "properties": {"nombre": {"type": "string"}, "formula": {"type": "string"}},
            "required": ["nombre", "formula"], "additionalProperties": False}},
        "explicacion": {"type": "string"},
    },
    "required": ["razonamiento", "accion", "columna", "formula", "calculos", "explicacion"],
    "additionalProperties": False,
}

SYSTEM = """Eres el asistente de un tablero de análisis de datos. Antes de responder al usuario decides si su \
petición necesita una COLUMNA CALCULADA nueva (un valor por fila obtenido de otras columnas) o un CÁLCULO \
puntual (uno o pocos números para todo el CSV). Las cuentas las hace el programa con tus fórmulas: tú nunca \
calculas de cabeza.

Rellena primero "razonamiento" (1-2 frases): qué medida pide el usuario y con qué columnas EXACTAS se calcula \
(lee bien las unidades: "por kilo" = peso en kg, "por km" = distancia; "por hora" = horas...). Comprueba que \
lo que significa cada columna coincide con lo que nombra el usuario; traduce bien los nombres en inglés \
(riders = viajeros, no conductores; revenue = ingresos, no beneficio).

accion:
- "crear": la petición pide, o necesita para su gráfico o pregunta, un valor que no está tal cual en ninguna \
columna pero se calcula con las existentes. El gráfico solo sabe agrupar, filtrar, ordenar, contar, sumar y \
hacer medias de columnas QUE YA EXISTEN: cualquier operación sobre los valores (restar, dividir, aplicar un %, \
IVA, clasificar en etiquetas, extraer el mes, días entre fechas, comparar con la media) necesita "crear".
- "calcular": la respuesta es uno o pocos NÚMEROS sueltos: un total, una media, un porcentaje de filas que \
cumplen algo, el valor de un grupo concreto o la comparación entre dos grupos concretos ("¿cuánto facturamos \
en total con IVA?", "¿qué % de envíos llegó tarde?", "¿gana más el norte o el sur?"). Escribe en "calculos" \
hasta 4 fórmulas, cada una con UN solo valor (todo lo que sea por fila va dentro de suma, media, minimo, maximo, \
contar_si, suma_si o media_si) y un "nombre" corto. No es "calcular" si piden un valor POR CADA grupo (por \
producto, por mes...), un gráfico o un ranking, ni si piden expresamente una columna. Una pregunta por un \
número suelto es "calcular" aunque sea la simple media o el total de una columna que ya existe. "¿Cuánto \
sumarían todas...?", "¿cuánto sale en total?" es "calcular" con suma(...) aunque la cuenta por fila sea larga. Si piden una diferencia, cociente o \
porcentaje ENTRE valores, el último cálculo es ese resultado final en una sola fórmula \
(media_si(x, g = "A") - media_si(x, g = "B")).
- "no_hace_falta": SOLO si el valor que se quiere ver, filtrar o agrupar está TAL CUAL en una columna. Si hay \
que aplicarle cualquier función o cuenta (dia_semana(fecha), comparar con la media o el total, etc.) es "crear"; \
los filtros del gráfico solo comparan con valores fijos. Se responde con columnas que ya existen tal cual (agrupando, filtrando, sumando o \
haciendo la media por grupos). Antes de crear, mira si alguna columna YA es esa medida aunque tenga un nombre \
abreviado o en otro idioma (imp_neto = importe neto, uds = unidades, total, amount, revenue...).
- "faltan_datos": cada cosa que nombra el usuario (cliente, médico, proveedor, coste, tasa...) tiene que \
existir como columna; no la sustituyas por otra parecida (pedido no es cliente, especialidad no es médico, \
ingresos no es beneficio). Si no está, es "faltan_datos". Vale también para agrupar o comparar: si \
piden "por escalador", "qué cliente"... y no hay columna de eso, es "faltan_datos", no agrupes por otra cosa. También si la medida necesita información que el CSV no tiene (p. ej. beneficio sin ninguna columna de \
costes). No la inventes ni la aproximes con otra columna. No uses "faltan_datos" porque te parezca que falta \
una función: revisa la lista de funciones, que cubre fechas, porcentajes, medias y condiciones.

Reglas de la fórmula:
- Un valor por fila; filtros como "últimos dos meses" o "por producto" NO van en la fórmula (los hace el gráfico).
- Si el usuario pide N decimales o "sin decimales", envuelve TODA la fórmula en redondear(..., N). Si no lo \
pide, NO redondees.
- No supongas tasas, porcentajes ni constantes que ni el usuario ni el CSV dan (IRPF, comisiones, márgenes...): \
si hacen falta y no están, es "faltan_datos". Las constantes que el usuario sí da (IVA 10 %, 1 m = 3,28 ft) se usan.
- Usa solo las columnas que la medida pide literalmente; no sumes ni restes otras columnas por tu cuenta \
(si piden precio − coste, no restes además el envío o los impuestos porque existan esas columnas).
- Si el usuario dice qué hacer con un dato vacío ("si no tiene descuento, el precio tal cual", "si falta, \
pon 0"), usa si_vacio(columna, valor) en esa columna.
- "A por B" dentro de una cuenta es multiplicar ("largo por número de intentos" = largo * intentos); \
"por cada", "por unidad", "por kilo", "por hora" es dividir.
- Revisa el orden de las restas y divisiones: escribe la fórmula en el mismo orden que la describe el usuario.
- suma(x)/media(x) ignoran los vacíos de x, pero solo los de x: en suma(a) / suma(b) cada suma usa sus filas. Si \
el usuario pide ignorar las filas sin un dato ("solo las que tienen el dato"), filtra TODO el cálculo: \
suma(a) / suma_si(b, no vacio(a)).
- "Este mes", "este año", "en total" sin una columna que diga el periodo = todas las filas (el CSV ya es de \
ese periodo); no filtres por fechas de alta, nacimiento o similares.
- Un 0 es un dato, no un vacío (no lo excluyas salvo que lo pidan).
- Para una columna sí/no (verdadero/falso) basta la comparación sin si(): coste > ingresos.
- Porcentajes en escala 0-100 si el usuario no dice otra cosa; etiquetas exactamente como las escribe el usuario.
- Copia los nombres de columna tal cual; si llevan espacios o tildes, entre corchetes.
- "columna": nombre corto en minúsculas para la columna nueva, que no exista ya.
Si accion no es "crear", deja "columna" y "formula" vacías; si no es "calcular", deja "calculos" vacía.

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


_BETWEEN = ("dias_entre", "meses_entre", "años_entre", "anios_entre", "minutos_entre")


def _feedback(pv: dict, formula: str = "", df: pl.DataFrame | None = None, op: FormulaOp | None = None) -> str | None:
    """Problemas que merecen que el modelo lo intente otra vez."""
    if not pv["ok"]:
        return "La fórmula no es válida: " + "; ".join(pv["problems"]) + ". Corrígela."
    typos = [w for w in pv.get("warnings", []) if "no aparece nunca" in w]
    if typos:
        return "Ojo: " + "; ".join(typos) + ". Escribe los textos exactamente como están en el CSV."
    if pv["rows"] and pv["nulls"] + pv["errors"] == pv["rows"]:
        return "La fórmula da vacío o error en TODAS las filas. Revísala."
    if df is not None and op is not None and any(f in formula for f in _BETWEEN):
        try:
            vals = op.apply(df)[op.column].drop_nulls()
        except Exception:  # noqa: BLE001
            vals = None
        if vals is not None and vals.dtype.is_numeric() and vals.len() and (vals < 0).sum() > vals.len() / 2:
            return ("Salen duraciones negativas en la mayoría de filas: en dias_entre/minutos_entre/meses_entre/"
                    "años_entre va primero la fecha u hora ANTERIOR (inicio, entrada) y después la posterior. "
                    "Revisa el orden.")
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


def _sample_text(pv: dict, column: str) -> str:
    lines = []
    for r in pv["sample"]:
        ins = ", ".join(f"{k}={v}" for k, v in r.items() if k not in ("fila", column))
        lines.append(f"fila {r['fila']}: {ins} -> {column}={r[column]}")
    return "\n".join(lines)


VERIFY = ("Antes de aplicarlo, comprueba el resultado. {shown}\n"
          "Relee la petición del usuario: ¿esto es EXACTAMENTE lo que pide? Revisa el orden de restas, divisiones y "
          "fechas (que no salgan negativos sin motivo), que las columnas signifiquen lo que nombra el usuario, la "
          "escala (0-100), las unidades, el redondeo pedido y qué pasa con los vacíos. Si está bien, repite el mismo "
          "JSON sin cambios. Si no, devuelve el JSON corregido.")


def plan(client, df: pl.DataFrame, request: str, max_retries: int = 2, verify: bool = True) -> dict[str, Any]:
    """Decide y prepara: columna nueva (op + preview), cálculo puntual (valores) o nada.

    Con ``verify`` el modelo ve el resultado (5 filas de ejemplo o los valores calculados) y lo confirma o lo
    corrige una vez antes de darlo por bueno.

    ``resumen``: la línea (o líneas) para mostrar bajo la respuesta del chat, como los cambios del tablero:
    «Columna nueva «margen» = ventas − coste» o «Cálculo: total con IVA = suma(importe × 1.21) → 12.345,6».
    """
    messages = build_messages(df, request)
    out: dict[str, Any] = {"accion": None, "op": None, "preview": None, "calculos": [], "mensaje": "",
                           "resumen": "", "intentos": 0, "raw": [], "verificado": False}
    verified = not verify
    good: dict[str, Any] | None = None  # último resultado válido (por si la corrección sale peor)
    attempts = 0
    while attempts < max_retries + 1 + (0 if verified else 1):
        attempts += 1
        out["intentos"] = attempts
        res = client.chat(messages, schema=SCHEMA)
        out["raw"].append(res.content)
        try:
            data = extract_json(res.content)
        except Exception as exc:  # noqa: BLE001
            messages += [{"role": "assistant", "content": res.content},
                         {"role": "user", "content": f"Responde solo con el JSON pedido ({exc})."}]
            continue
        accion = data.get("accion")
        out.update(accion=accion, mensaje=data.get("explicacion", ""), op=None, preview=None, calculos=[])
        shown = ""
        if accion == "calcular":
            results = [calculate(df, str(c.get("formula", "")), str(c.get("nombre", "")).strip())
                       for c in (data.get("calculos") or [])[:4]]
            out["calculos"] = results
            bad = [f"«{r['formula']}»: " + "; ".join(r["problems"]) for r in results if not r["ok"]]
            if results and not bad:
                out["resumen"] = "\n".join(r["summary"] for r in results)
                shown = "Los cálculos dan:\n" + "\n".join(r["summary"] for r in results)
                warns = [w for r in results for w in r.get("warnings", [])]
                if warns:
                    shown += "\nOjo: " + " | ".join(dict.fromkeys(warns))
                fb = None
            else:
                fb = ("No hay ningún cálculo en \"calculos\"." if not results else
                      "Algún cálculo no es válido: " + " | ".join(bad) + ". Corrígelo.")
        elif accion == "crear":
            op = FormulaOp(str(data.get("columna", "")).strip(), str(data.get("formula", "")))
            pv = preview(df, op)
            out["op"], out["preview"] = op, pv
            fb = _feedback(pv, op.formula, df, op)
            if fb is None:
                same = existing_equal(df, op)
                if same and same in (pv.get("columns") or []):
                    # la fórmula devuelve una de sus propias columnas (a / b * b): casi seguro, paréntesis mal puestos
                    fb = (f"Tu fórmula da exactamente los mismos valores que la columna «{same}», que ya usa: "
                          f"revisa los paréntesis y el orden de las operaciones (a / (b * c), no a / b * c). "
                          f"Devuelve el JSON corregido.")
                    messages += [{"role": "assistant", "content": json.dumps(data, ensure_ascii=False)},
                                 {"role": "user", "content": fb}]
                    continue
                if same:
                    out.update(accion="no_hace_falta", op=None, preview=None, existe=same,
                               mensaje=f"Esa medida ya está en la columna «{same}»; no hace falta crear otra.")
                    return out
                out["resumen"] = action_line(pv)
                shown = f"La columna «{op.column}» = {pv['canonical']} queda así:\n" + _sample_text(pv, op.column)
        else:
            return out
        if fb is None:
            if verified:
                out["verificado"] = True
                return out
            verified = True
            good = dict(out)
            messages += [{"role": "assistant", "content": json.dumps(data, ensure_ascii=False)},
                         {"role": "user", "content": VERIFY.format(shown=shown)}]
            continue
        messages += [{"role": "assistant", "content": json.dumps(data, ensure_ascii=False)},
                     {"role": "user", "content": fb}]
    if good is not None and (out.get("accion") not in ("crear", "calcular") or not out.get("resumen")):
        return good  # la corrección no llegó a buen puerto: se queda lo que ya funcionaba
    return out


plan_column = plan  # nombre antiguo
