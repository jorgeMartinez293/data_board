"""Líneas de hallazgo y textos de cada paso, hechos por el código con las cifras de los resultados.

* La **línea de hallazgo** (≤ 200 caracteres) es la memoria del estudio: es lo único que los pasos siguientes (y
  Qwen, en la fase E2) ven de un paso ya hecho. Nunca sale del texto de Qwen.
* El **texto del código** es lo que ve el usuario cuando no hay Qwen o cuando su redacción no pasa la verificación.

Todas las cifras salen de `ResultadoTest.texto` / `efecto` / `p_ajustado` con el formato del motor (coma decimal),
así que `verificar()` las reconoce.
"""

from __future__ import annotations

import re
from typing import Any

from ..stats import formato as F

MAX_LINEA = 200


def _d(r: Any) -> dict:
    return r.to_dict() if hasattr(r, "to_dict") else (r or {})


def _ok(r: Any) -> bool:
    return _d(r).get("estado") == "ok"


def p_usado(d: dict) -> float | None:
    pa = d.get("p_ajustado") or {}
    if (pa.get("familia") or 1) > 1 and pa.get("valor") is not None:
        return pa["valor"]
    return d.get("p")


def significativo(d: dict) -> bool | None:
    pv = p_usado(d)
    return None if pv is None else pv < (d.get("alfa") or 0.05)


def _p_corto(d: dict) -> str:
    pv = p_usado(d)
    pa = d.get("p_ajustado") or {}
    s = F.p(pv)
    if (pa.get("familia") or 1) > 1:
        s = s.replace("p", "p_BH", 1)
    return s


def _efecto(d: dict) -> str:
    """El efecto tal como lo escribe el motor (sin el IC), para que verificar() reconozca la cifra."""
    t = (d.get("texto") or {}).get("efecto")
    if t:
        return t.split(" [")[0].split(" (")[0].strip()
    ef = d.get("efecto") or {}
    if not ef or ef.get("valor") is None:
        return ""
    nombre = str(ef.get("nombre") or "efecto").split(" de ")[0]
    return f"{nombre} = {F.num(ef['valor'])}"


def _col_factor(d: dict) -> str:
    """En un contraste del cribado, la columna que hace de factor (la que no es la respuesta)."""
    cols = d.get("columnas") or {}
    return str(cols.get("grupo") or cols.get("x") or cols.get("col") or "")


def _recortar(partes: list[str], cabeza: str) -> str:
    out = cabeza
    for i, p in enumerate(partes):
        sep = "; " if i else " "
        if len(out) + len(sep) + len(p) > MAX_LINEA - 4:
            return out + "; …"
        out += sep + p
    return out


# ------------------------------------------------------------------------------------------- por resultado
def resumen_test(r: Any) -> str:
    """«ρ = 0,905, p < 0,001» / «media = 87; mediana = 86» / «NO APLICA: …»."""
    d = _d(r)
    if d.get("estado") != "ok":
        return f"no aplica ({(d.get('motivo') or '')[:80]})"
    t = d.get("texto") or {}
    if d.get("test") == "describir":
        nombres = {"media": "media", "mediana": "mediana", "de": "DE", "asimetria": "asimetría"}
        return "; ".join(f"{nombres[k]} {t[k]}" for k in nombres if t.get(k))
    claves = {"potencia": ("mde",), "estacionariedad": ("adf", "kpss", "diferenciada"), "stl": ("periodo", "fuerza")}
    if d.get("test") in claves:
        return "; ".join(t[k] for k in claves[d["test"]] if t.get(k))
    if d.get("test") in ("autocorrelacion", "matriz_correlacion"):
        frase = (d.get("conclusion") or {}).get("frase") or "; ".join(v for k, v in t.items() if k != "test")
        return frase[:110].rstrip() + ("…" if len(frase) > 110 else "")
    partes = [x for x in (_efecto(d), _p_corto(d) if d.get("p") is not None else "") if x]
    return ", ".join(partes)


def texto_test(r: Any) -> str:
    """Frase del código para el usuario: la conclusión del motor y, si los hay, los avisos importantes."""
    d = _d(r)
    if d.get("estado") != "ok":
        alt = f" Alternativa: {d['alternativa']}." if d.get("alternativa") else ""
        return f"No se pudo calcular «{d.get('test')}»: {d.get('motivo') or 'no aplica con estos datos'}.{alt}"
    t = d.get("texto") or {}
    frase = (d.get("conclusion") or {}).get("frase")
    if frase:
        base = frase
    else:
        base = ". ".join(v for k, v in t.items() if k not in ("test", "hipotesis") and v)
    avisos = [f"Aviso: {a}" for a in (d.get("avisos") or [])[:1]]
    return " ".join([base.rstrip(".") + ".", *avisos]).strip()


MAX_NIVELES_TEXTO = 3


def efectos_compactos(d: dict) -> str:
    """Los efectos del modelo, pero un factor con muchos niveles (la hora del día) se resume en una frase con su
    nivel más bajo y más alto, en vez de una frase por nivel."""
    t = d.get("texto") or {}
    frases = [f.strip() for f in re.split(r"(?<=\.)\s+(?=[«C])", t.get("efectos") or "") if f.strip()]
    grupos: dict[str, list[str]] = {}
    orden: list[str] = []
    for f in frases:
        m = re.match(r"«([^»]+)» = ", f)
        clave = m.group(1) if m else f
        if clave not in grupos:
            grupos[clave], _ = [], orden.append(clave)
        grupos[clave].append(f)
    out = []
    for clave in orden:
        fs = grupos[clave]
        if len(fs) <= MAX_NIVELES_TEXTO:
            out += fs
            continue
        coefs = [c for c in d.get("coeficientes") or [] if str(c.get("termino", "")).startswith(clave + "[")]
        if not coefs:
            out += fs[:MAX_NIVELES_TEXTO]
            continue
        lo = min(coefs, key=lambda c: c["estimacion"])
        hi = max(coefs, key=lambda c: c["estimacion"])
        corte = len(clave) + 1
        sig = sum(1 for c in coefs if c.get("p") is not None and c["p"] < 0.05)
        out.append(f"«{clave}» ({len(coefs) + 1} niveles): frente al nivel de referencia, el efecto va de "
                   f"{F.num(lo['estimacion'])} ({str(lo['termino'])[corte:-1]}) a {F.num(hi['estimacion'])} ({str(hi['termino'])[corte:-1]}); "
                   f"{sig} de {len(coefs)} niveles difieren de la referencia.")
    return " ".join(out)


def texto_modelo(r: Any) -> str:
    d = _d(r)
    if d.get("estado") != "ok":
        return texto_test(d)
    t = d.get("texto") or {}
    partes = [t.get(k) for k in ("modelo", "eleccion") if t.get(k)]
    partes.append(efectos_compactos(d))
    partes += [t.get(k) for k in ("validacion",) if t.get(k)]
    return " ".join(p.rstrip(".") + "." for p in partes if p)


# ------------------------------------------------------------------------------------------- por paso
def ranking_cribado(resultados: list[Any], factores: list[str] | None = None) -> list[tuple[str, dict]]:
    """(factor, resultado) ordenados: primero los significativos (p BH), luego por |efecto|. `factores` va en el
    mismo orden que los resultados (los nombres no se deducen de las columnas del test)."""
    filas = []
    for i, r in enumerate(resultados):
        d = _d(r)
        if d.get("estado") != "ok":
            continue
        ef = abs(float((d.get("efecto") or {}).get("valor") or 0.0))
        sig = significativo(d)
        nombre = factores[i] if factores and i < len(factores) else _col_factor(d)
        filas.append((0 if sig else 1, -ef, nombre, d))
    filas.sort(key=lambda f: (f[0], f[1]))
    return [(f[2], f[3]) for f in filas]


def linea(tipo: str, titulo: str, resultados: list[Any], extra: dict | None = None) -> str:
    """La línea de hallazgo de un paso (≤ 200 caracteres)."""
    extra = extra or {}
    if tipo == "calidad":
        exc = extra.get("excluidas") or {}
        n = extra.get("avisos", 0)
        cab = f"calidad: {n} aviso{'s' if n != 1 else ''} del CSV"
        return _recortar([f"fuera {c} ({m})" for c, m in exc.items()], cab + ("." if not exc else ";"))
    if tipo == "limpieza":
        return f"limpieza: {extra.get('mensaje') or 'sin cambios'}"[:MAX_LINEA]
    if tipo == "cribado":
        rank = ranking_cribado(resultados, extra.get("factores"))
        sig = [f"{c} {resumen_test(d)}" for c, d in rank if significativo(d)]
        nosig = [c for c, d in rank if not significativo(d)]
        partes = sig + ([("sin relación clara: " + ", ".join(nosig))] if nosig else [])
        return _recortar(partes, "cribado:")
    if tipo in ("modelo", "diagnostico", "prediccion"):
        d = _d(resultados[0]) if resultados else {}
        if d.get("estado") != "ok":
            return f"{tipo}: no aplica ({(d.get('motivo') or '')[:120]})"
        t = d.get("texto") or {}
        if tipo == "modelo":
            val = t.get("validacion", "").split(":")[-1].strip()
            return _recortar([d.get("nombre_modelo", ""), d.get("formula", ""), val], "modelo:")
        if tipo == "diagnostico":
            sup = [f"{s.get('nombre')}: {s.get('estado')}" for s in d.get("supuestos") or []
                   if s.get("estado") in ("rojo", "amarillo")]
            sob = "con sobreajuste" if (d.get("validacion") or {}).get("sobreajuste") else "sin sobreajuste"
            return _recortar([sob, *sup, *[a[:60] for a in (d.get("avisos") or [])[:1]]], "diagnóstico:")
        return _recortar([t.get("prediccion", "")[:180]], "predicción:")
    if tipo == "contraste" and resultados:
        d = _d(resultados[0])
        return _recortar([f"{d.get('test')}: {resumen_test(d)}", extra.get("eleccion", "")], "contraste:")
    partes = []
    for r in resultados:
        d = _d(r)
        cols = d.get("columnas") or {}
        cols = cols if isinstance(cols, dict) else {}
        if cols.get("valor") and cols.get("grupo"):
            quien = f"{cols['valor']} por {cols['grupo']}"
        elif cols.get("x") and cols.get("y"):
            quien = f"{cols['x']} ~ {cols['y']}"
        else:
            quien = cols.get("valor") or cols.get("x") or ""
        partes.append((f"{d.get('test')}({quien}) " if quien else f"{d.get('test')} ") + resumen_test(d))
    return _recortar(partes, f"{tipo}:")


def texto_paso(tipo: str, resultados: list[Any], extra: dict | None = None) -> str:
    """Lo que ve el usuario de un paso sin Qwen."""
    extra = extra or {}
    if tipo == "calidad":
        avisos = extra.get("lista") or []
        exc = extra.get("excluidas") or {}
        partes = []
        if avisos:
            partes.append("La revisión del CSV encontró: " + "; ".join(avisos[:4]) +
                          (f" (y {len(avisos) - 4} más)" if len(avisos) > 4 else "") + ".")
        else:
            partes.append("La revisión automática no encontró problemas en el CSV.")
        if exc:
            partes.append("No se usan como factor: " + "; ".join(f"{c} ({m})" for c, m in exc.items()) + ".")
        return " ".join(partes)
    if tipo == "limpieza":
        return extra.get("mensaje") or "No hacía falta limpiar nada."
    if tipo == "cribado":
        rank = ranking_cribado(resultados, extra.get("factores"))
        sig = [f"{c} ({resumen_test(d)})" for c, d in rank if significativo(d)]
        nosig = [c for c, d in rank if not significativo(d)]
        out = []
        if sig:
            out.append("Se relacionan con la variable: " + "; ".join(sig) + ".")
        if nosig:
            out.append("Sin relación clara tras corregir por hacer muchos contrastes: " + ", ".join(nosig) + ".")
        return " ".join(out) or "Ningún factor se pudo contrastar."
    if tipo == "modelo":
        return texto_modelo(resultados[0]) if resultados else ""
    if tipo == "diagnostico":
        d = _d(resultados[0]) if resultados else {}
        if d.get("estado") != "ok":
            return texto_test(d)
        t = d.get("texto") or {}
        sob = (d.get("validacion") or {}).get("sobreajuste")
        partes = [t.get("supuestos", "").rstrip(".") + ".", "Predice " + ("peor" if sob else "igual de bien") +
                  " con datos no vistos que con los de ajuste" + (" (sobreajuste)." if sob else ".")]
        partes += [f"Aviso: {a}" for a in (d.get("avisos") or [])[:2]]
        return " ".join(p for p in partes if p)
    if tipo == "prediccion":
        d = _d(resultados[0]) if resultados else {}
        return (d.get("texto") or {}).get("prediccion") or "El modelo no trae predicción."
    partes = [texto_test(r) for r in resultados]
    if extra.get("eleccion"):
        partes.append(extra["eleccion"])
    return " ".join(p for p in partes if p)
