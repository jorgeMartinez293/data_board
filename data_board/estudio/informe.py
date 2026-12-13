"""Conclusiones del estudio sin Qwen: ficha técnica + resumen hecho con las líneas de hallazgo y las frases del motor.

En la fase E2 Qwen redacta el informe a partir de lo mismo (objetivo + hallazgos + ficha) y su texto se verifica
contra la unión de resultados; si no pasa, se queda este.
"""

from __future__ import annotations

from .modelo import Estudio

_ICONO = {"hecho": "✓", "omitido": "–", "no_aplica": "∅", "fallido": "✗", "desactualizado": "⟳",
          "aprobado": "○", "propuesto": "○", "en_curso": "…"}


def ficha(e: Estudio) -> dict:
    """Cifras del estudio en sí: pasos, contrastes (para la corrección BH), modelos, desactualizados."""
    contrastes = [d for d in e.resultados.values()
                  if d.get("estado") == "ok" and d.get("p") is not None and not d.get("_fuera_familia")]
    return {
        "pasos": sum(p.tipo != "conclusiones" for p in e.activos()),
        "hechos": sum(p.estado == "hecho" and p.tipo != "conclusiones" for p in e.pasos),
        "contrastes": len(contrastes),
        "modelos": sum(d.get("test") == "modelo" and d.get("estado") == "ok" for d in e.resultados.values()),
        "desactualizados": [p.id for p in e.pasos if p.estado == "desactualizado"],
        "no_aplica": [p.id for p in e.pasos if p.estado == "no_aplica"],
        "fallidos": [p.id for p in e.pasos if p.estado == "fallido"],
        "excluidas": dict(e.excluidas),
    }


def lineas_hallazgo(e: Estudio) -> list[str]:
    """La memoria del estudio: una línea por paso hecho (lo que recibe Qwen en [PASO] e [INFORME])."""
    return [f"{p.id} {p.hallazgo}" for p in e.pasos if p.estado == "hecho" and p.hallazgo and p.tipo != "conclusiones"]


def informe_codigo(e: Estudio) -> str:
    """Informe en Markdown con lo que dice cada paso (texto vigente: el de Qwen verificado o el del código)."""
    f = ficha(e)
    out = [f"# {e.titulo or 'Estudio'}", "", f"Objetivo: {e.objetivo.texto or e.objetivo.describe()}", ""]
    for p in e.pasos:
        if p.tipo == "conclusiones" or p.quitado:
            continue
        cab = f"## {_ICONO.get(p.estado, '?')} {p.titulo}"
        out.append(cab)
        if p.estado == "hecho":
            out.append(p.texto or p.hallazgo)
        elif p.estado == "desactualizado":
            out.append(f"Desactualizado: {p.motivo}. No se cita.")
        elif p.motivo:
            out.append(f"{p.estado.replace('_', ' ').capitalize()}: {p.motivo}")
        out += [f"- {n}" for n in p.notas if not n.startswith("Detalle técnico")]
        out.append("")
    out.append("## Ficha técnica")
    out.append(f"- Pasos hechos: {f['hechos']} de {f['pasos']}.")
    if f["contrastes"]:
        out.append(f"- Contrastes con p: {f['contrastes']} (p corregidas por Benjamini-Hochberg dentro del estudio).")
    if f["modelos"]:
        out.append(f"- Modelos ajustados: {f['modelos']}.")
    if f["excluidas"]:
        out.append("- Columnas que no entran como factor: " +
                   "; ".join(f"{c} ({m})" for c, m in f["excluidas"].items()) + ".")
    if f["desactualizados"]:
        out.append("- Pasos desactualizados (el CSV cambió): " + ", ".join(f["desactualizados"]) + ".")
    out.append("- Relación no es causa: el estudio mide asociaciones y capacidad de predicción, no efectos causales.")
    return "\n".join(out).strip()
