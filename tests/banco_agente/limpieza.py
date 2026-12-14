"""Casos de LIMPIEZA con verdad conocida: un CSV real (datos/) se estropea a propósito con una semilla fija y la
verdad es el original. El agente (propose_fixes + [LIMPIEZA] de Qwen) debe dejarlo igual que el original.

Corrupciones: variantes (mayúsculas/espacios en categorías), europeo (';' y coma decimal), nulos_texto (N/A, s/d,
-999 donde faltaba el dato), duplicados (filas repetidas al final), erratas (letras cambiadas en categorías).
Métrica: celdas iguales al original tras limpiar (con «techo» = aprobar TODOS los arreglos propuestos, sin Qwen).
"""
from __future__ import annotations

import csv
import io
import random
from pathlib import Path

import polars as pl

DATOS = Path(__file__).resolve().parent / "datos"
CORRUPCIONES = ["variantes", "europeo", "nulos_texto", "duplicados", "erratas"]
BASES = {"variantes": ["seaborn_penguins", "seaborn_tips"], "europeo": ["seaborn_tips", "MASS_birthwt"],
         "nulos_texto": ["datasets_airquality", "seaborn_penguins"], "duplicados": ["seaborn_tips", "datasets_airquality"],
         "erratas": ["seaborn_penguins", "ggplot2_mpg"]}


def _filas(nombre: str):
    with open(DATOS / f"{nombre}.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    return rows[0], rows[1:]


def _tipos(cab, filas):
    """Índices de columnas numéricas y de texto categórico (≤12 valores) según el contenido."""
    num, cat = [], []
    for j in range(len(cab)):
        vals = [r[j] for r in filas if r[j] != ""]
        try:
            [float(v) for v in vals]
            if len(set(vals)) > 2:
                num.append(j)
            continue
        except ValueError:
            pass
        if 2 <= len(set(vals)) <= 12:
            cat.append(j)
    return num, cat


def estropear(nombre: str, corrupcion: str, destino: Path, semilla: int = 7) -> Path:
    rnd = random.Random(f"{semilla}-{nombre}-{corrupcion}")
    cab, filas = _filas(nombre)
    filas = [r[:] for r in filas]
    num, cat = _tipos(cab, filas)
    sep, dec = ",", None
    if corrupcion == "variantes":
        for j in cat[:2]:
            for r in filas:
                if r[j] and rnd.random() < 0.15:
                    r[j] = rnd.choice([r[j].upper(), r[j].lower(), f" {r[j]}", f"{r[j]}  "])
    elif corrupcion == "erratas":
        for j in cat[:1]:
            idx = [i for i, r in enumerate(filas) if len(r[j]) > 4]
            for i in rnd.sample(idx, min(4, len(idx))):
                v = filas[i][j]
                k = rnd.randrange(1, len(v) - 2)
                filas[i][j] = v[:k] + v[k + 1] + v[k] + v[k + 2:]   # dos letras cambiadas de sitio
    elif corrupcion == "europeo":
        sep, dec = ";", ","
    elif corrupcion == "nulos_texto":
        for j in num:
            for r in filas:
                if r[j] == "":
                    r[j] = rnd.choice(["N/A", "s/d", "-999"])
        for j in cat:
            for r in filas:
                if r[j] == "":
                    r[j] = rnd.choice(["N/A", "s/d"])
    elif corrupcion == "duplicados":
        filas += [filas[i][:] for i in rnd.sample(range(len(filas)), 6)]
    out = io.StringIO()
    w = csv.writer(out, delimiter=sep, lineterminator="\n")
    w.writerow(cab)
    for r in filas:
        w.writerow([v.replace(".", dec) if dec and j in num and v else v for j, v in enumerate(r)])
    destino.mkdir(parents=True, exist_ok=True)
    p = destino / f"{nombre}__{corrupcion}.csv"
    p.write_text(out.getvalue(), encoding="utf-8")
    return p


def comparar(original: pl.DataFrame, limpio: pl.DataFrame) -> dict:
    """Celdas iguales al original, alineando por posición de fila y por nombre de columna."""
    n = min(original.height, limpio.height)
    cols = [c for c in original.columns if c in limpio.columns]
    ok = tot = 0
    for c in cols:
        a, b = original[c].head(n).to_list(), limpio[c].head(n).to_list()
        for x, y in zip(a, b):
            tot += 1
            if x is None or y is None:
                ok += x is None and y is None
            elif isinstance(x, (int, float)) and isinstance(y, (int, float)) and not isinstance(x, bool):
                ok += abs(x - y) <= 1e-9 * max(1.0, abs(x))
            else:
                ok += str(x).strip() == str(y).strip()
    tot += (original.width - len(cols)) * n
    return {"celdas_ok": ok / max(tot, 1), "filas": [original.height, limpio.height],
            "columnas_perdidas": [c for c in original.columns if c not in limpio.columns]}


def casos() -> list[dict]:
    out = []
    for cor in CORRUPCIONES:
        for nombre in BASES[cor]:
            out.append({"id": f"limpieza-{cor}-{nombre.split('_', 1)[1]}", "tipo": "limpieza", "csv": nombre,
                        "corrupcion": cor, "peticion": "(limpieza al abrir el fichero)",
                        "esperado": {"limpieza": True}, "cifras": [],
                        "verificacion": "verdad = el CSV real original; corrupción con semilla fija"})
    return out
