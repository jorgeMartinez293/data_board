"""Convierte StatQA (Zhu et al., NeurIPS 2024; GPL-3.0; https://github.com/derrickzhuyz/StatQA) al formato del banco.

    git clone --depth 1 https://github.com/derrickzhuyz/StatQA /ruta/StatQA
    uv run python tests/banco_agente/statqa_importar.py /ruta/StatQA

Escribe en tests/banco_agente/statqa/ (NO se commitea: la licencia de StatQA es GPL-3.0 y los CSV vienen de Kaggle y
Rdatasets con las suyas):
  casos.jsonl   un caso por pregunta (ver campos abajo)
  datos/<dataset>.csv   solo los CSV usados
  LEEME.txt     recuento por split y tarea

Cada pregunta de StatQA trae `ground_truth`: las columnas relevantes y los métodos ESTADÍSTICAMENTE APLICABLES a esos
datos (calculado por su código con los supuestos: normalidad, tamaño…). Aquí se traduce al catálogo de la app:
  tests_ok        ids de NUESTRO catálogo equivalentes exactos a algún método aplicable
  tests_ok_laxo   además los aproximados (p. ej. Kendall -> spearman, Lilliefors -> bondad_ajuste)
  familia         ids que resuelven la misma tarea aunque el método no sea el más apropiado
  cobertura       completa | parcial (solo aproximado) | forma (el catálogo no admite la forma de la pregunta, p. ej.
                  comparar la varianza de DOS COLUMNAS: levene pide col+grupo) | fuera (no hay test equivalente)
Splits (por DATASET, nunca por pregunta): train = los 42 de Rdatasets (D_train de StatQA); los 36 de Kaggle (el
StatQA original de test) se reparten en dev (12) y test (24) por hash estable del nombre. `orden` recorre los estratos
(tarea x dificultad) en turnos, así que las N primeras de un split están balanceadas.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

csv.field_size_limit(10**9)
AQUI = Path(__file__).resolve().parent
SALIDA = AQUI / "statqa"

# método de StatQA -> (ids exactos, ids aproximados)
MAPA = {
    "Shapiro-Wilk Test of Normality": (["shapiro"], []),
    "Anderson-Darling Test": (["anderson"], ["bondad_ajuste"]),
    "Kolmogorov-Smirnov Test for Normality": ([], ["bondad_ajuste", "shapiro", "anderson"]),
    "Lilliefors Test": ([], ["bondad_ajuste", "shapiro", "anderson"]),
    "Kolmogorov-Smirnov Test for Exponential distribution": ([], ["bondad_ajuste"]),
    "Kolmogorov-Smirnov Test for Gamma distribution": ([], ["bondad_ajuste"]),
    "Kolmogorov-Smirnov Test for Uniform distribution": ([], []),
    "Kolmogorov-Smirnov Test": ([], []),
    "Pearson Correlation Coefficient": (["pearson"], []),
    "Spearman Correlation Coefficient": (["spearman"], []),
    "Kendall Correlation Coefficient": ([], ["spearman"]),
    "Partial Correlation Coefficient": ([], []),
    "Chi-square Independence Test": (["chi2"], []),
    "Fisher Exact Test": ([], ["chi2"]),
    "Mantel-Haenszel Test": ([], []),
    "Levene Test": (["levene"], []),
    "Mood Variance Test": ([], ["fligner"]),
    "Bartlett Test": ([], ["levene"]),
    "F-Test for Variance": ([], ["levene"]),
}
DESCRIPTIVOS = {"Mean", "Median", "Mode", "Quartile", "Range", "Skewness", "Kurtosis", "Standard Deviation"}
FAMILIA = {
    "Descriptive Statistics": ["describir"],
    "Contingency Table Test": ["chi2", "proporciones"],
    "Correlation Analysis": ["pearson", "spearman", "matriz_correlacion"],
    "Distribution Compliance Test": ["shapiro", "anderson", "qq", "ajuste", "bondad_ajuste"],
    "Variance Test": ["levene", "fligner"],
    "KS distribution comparison": [],
}
TAREAS_ES = {"Descriptive Statistics": "descriptiva", "Contingency Table Test": "tabla_contingencia",
             "Correlation Analysis": "correlacion", "Distribution Compliance Test": "distribucion",
             "Variance Test": "varianza"}


def norm(c: str) -> str:
    return " ".join(str(c).strip().lower().split())


def convertir(r: dict, split: str, n: int, ruta_csv: str) -> dict:
    gt = json.loads(r["ground_truth"])
    metodos = gt["methods"]
    tarea = r["task"]
    if tarea == "Descriptive Statistics":
        ok = ["describir"] if set(metodos) & DESCRIPTIVOS else []
        laxo = ok
    else:
        ok = sorted({i for m in metodos for i in MAPA.get(m, ([], []))[0]})
        laxo = sorted(set(ok) | {i for m in metodos for i in MAPA.get(m, ([], []))[1]})
    familia = FAMILIA.get(tarea, [])
    if tarea == "Variance Test":
        cobertura = "forma"          # levene/fligner piden (col, grupo); StatQA compara dos columnas
    elif ok:
        cobertura = "completa"
    elif laxo:
        cobertura = "parcial"
    else:
        cobertura = "fuera"
    cols = json.loads(r["relevant_column"])
    cifras = []
    if tarea == "Descriptive Statistics":
        try:
            res = json.loads(r["results"])[0]
            v = float(res["result"])
            cifras = [{"nombre": res["method"], "valor": v, "req": True}]
        except (ValueError, KeyError, IndexError, TypeError):
            pass
    return {"id": f"statqa-{split}-{n:05d}", "tipo": "statqa", "split": split, "csv_ruta": ruta_csv,
            "dataset": r["dataset"], "peticion": r["refined_question"], "tarea": TAREAS_ES.get(tarea, tarea),
            "tarea_original": tarea, "dificultad": r["difficulty"],
            "columnas": [norm(c) for c in gt["columns"]],
            "columnas_control": [norm(c["column_header"]) for c in cols if c.get("is_control") or c.get("is_strata")],
            "metodos_statqa": metodos, "tests_ok": ok, "tests_ok_laxo": laxo, "familia": familia,
            "cobertura": cobertura, "cifras": cifras,
            "verificacion": "etiqueta de StatQA (métodos aplicables calculados con sus supuestos), traducida al catálogo"}


def main(repo: Path) -> int:
    B = repo / "Data/Integrated Dataset/Balanced Benchmark"
    D = repo / "Data/Downloaded Dataset"
    dir_test = D / "Dataset for subsequent test - from kaggle/Dataset"
    dir_train = D / "Dataset for subsequent training and finetuning - from Rdatasets/Dataset"
    filas = [("train", dict(r), dir_train) for r in csv.DictReader(open(B / "D_train.csv", encoding="utf-8"))]
    filas += [("kaggle", dict(r), dir_test) for r in csv.DictReader(open(B / "StatQA.csv", encoding="utf-8"))]
    # dev/test por hash estable del nombre del dataset (≈1/3 dev)
    kaggle = sorted({r["dataset"] for s, r, _ in filas if s == "kaggle"})
    ranked = sorted(kaggle, key=lambda d: hashlib.sha1(d.encode()).hexdigest())
    dev = set(ranked[:len(ranked) // 3])
    (SALIDA / "datos").mkdir(parents=True, exist_ok=True)
    casos, usados, n = [], set(), Counter()
    for s, r, carpeta in filas:
        split = "train" if s == "train" else ("dev" if r["dataset"] in dev else "test")
        n[split] += 1
        origen = carpeta / f"{r['dataset']}.csv"
        destino = SALIDA / "datos" / f"{r['dataset']}.csv"
        if origen not in usados:
            shutil.copy(origen, destino)
            usados.add(origen)
        casos.append(convertir(r, split, n[split], f"statqa/datos/{r['dataset']}.csv"))
    # orden estratificado dentro de cada split (turnos entre tarea x dificultad, barajado con semilla)
    for split in ("train", "dev", "test"):
        est = defaultdict(list)
        for c in (c for c in casos if c["split"] == split):
            est[(c["tarea"], c["dificultad"])].append(c)
        for k, v in est.items():
            random.Random(f"{split}-{k}").shuffle(v)
        i, vivos = 0, sorted(est)
        while any(est[k] for k in vivos):
            for k in vivos:
                if est[k]:
                    est[k].pop()["orden"] = i
                    i += 1
    with open(SALIDA / "casos.jsonl", "w", encoding="utf-8") as f:
        for c in casos:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    res = ["StatQA convertido (ver statqa_importar.py)", f"datasets usados: {len(usados)}"]
    for split in ("train", "dev", "test"):
        sub = [c for c in casos if c["split"] == split]
        res.append(f"{split}: {len(sub)} casos, {len({c['dataset'] for c in sub})} datasets; "
                   f"por tarea {dict(Counter(c['tarea'] for c in sub))}; cobertura {dict(Counter(c['cobertura'] for c in sub))}")
    (SALIDA / "LEEME.txt").write_text("\n".join(res) + "\n", encoding="utf-8")
    print("\n".join(res))
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(Path(sys.argv[1])))
