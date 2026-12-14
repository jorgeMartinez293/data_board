"""Galería de los gráficos de análisis: una página HTML autocontenida para verlos con un CSV.

    uv run python -m data_board.stats.galeria                 # datos de ejemplo: los 29 tests
    uv run python -m data_board.stats.galeria ventas.csv      # elige los tests según las columnas del CSV
    uv run python -m data_board.stats.galeria ventas.csv --abrir --salida galeria.html

Cada análisis es una fila con su conclusión y sus gráficos; arriba se elige el tamaño de las tarjetas entre los
8 del tablero (pequeño, mediano... completo) para ver cómo cambia la tarjeta de cifras. Es una herramienta de
revisión: el histórico de verdad llega en la fase 3.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import webbrowser
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from ..pipeline import WEB_DIR
from .catalogo import TESTS
from .graficos import construir_todos
from .motor import ejecutar
from .multiplicidad import Familia

# Los 8 tamaños del tablero (columnas × filas de la rejilla 6×2) en un tablero de referencia de 1000 × 760 px
# con huecos de 12 px: así se ve la tarjeta como en la ventana.
TABLERO_W, TABLERO_H, HUECO, CABECERA = 1000, 760, 12, 48
TAMANOS = {"s": (2, 1, "pequeño"), "m": (3, 1, "mediano"), "a": (4, 1, "amplio"), "w": (6, 1, "ancho completo"),
           "t": (2, 2, "alto"), "l": (3, 2, "grande"), "g": (4, 2, "muy grande"), "f": (6, 2, "completo")}


def medidas(tam: str) -> tuple[int, int]:
    """(ancho, alto) en px de una tarjeta de ese tamaño en el tablero de referencia (con cabecera)."""
    c, f, _ = TAMANOS[tam]
    cw = (TABLERO_W - 5 * HUECO) / 6
    ch = (TABLERO_H - HUECO) / 2
    return round(c * cw + (c - 1) * HUECO), round(f * ch + (f - 1) * HUECO)


# ─────────────────────────────────────────────────────────────── datos y peticiones
def datos_demo(n: int = 360, semilla: int = 7) -> pl.DataFrame:
    rng = np.random.default_rng(semilla)
    fechas = [dt.date(2023, 1, 1) + dt.timedelta(days=i) for i in range(n)]
    grupo3 = rng.choice(["Norte", "Centro", "Sur"], n)
    precio = rng.lognormal(3, 0.35, n) + np.where(grupo3 == "Sur", 4, 0)
    return pl.DataFrame({
        "fecha": fechas,
        "precio": precio,
        "peso": rng.normal(70, 9, n),
        "altura": rng.normal(170, 8, n),
        "tienda": rng.choice(["A", "B"], n),
        "zona": grupo3,
        "compra": rng.choice(["sí", "no"], n, p=[0.42, 0.58]),
        "canal": rng.choice(["web", "tienda", "teléfono"], n),
        "sujeto": np.repeat(np.arange(n // 3), 3),
        "momento": np.tile(["antes", "durante", "después"], n // 3),
        "nota": np.repeat(rng.normal(6, 1.2, n // 3), 3) + np.tile([0, 0.3, 0.6], n // 3) + rng.normal(0, .5, n),
        "ventas": 100 + np.arange(n) * 0.15 + 12 * np.sin(np.arange(n) * 2 * np.pi / 7) + rng.normal(0, 4, n),
    }).with_columns((pl.col("peso") * 0.4 + pl.col("altura") * 0.2 + rng.normal(0, 4, n)).alias("gasto"))


PETICIONES_DEMO = [
    {"test": "describir", "col": "precio"}, {"test": "shapiro", "col": "peso"}, {"test": "anderson", "col": "precio"},
    {"test": "qq", "col": "precio"}, {"test": "ajuste", "col": "precio"},
    {"test": "bondad_ajuste", "col": "precio", "distribucion": "lognormal"},
    {"test": "levene", "col": "precio", "grupo": "zona"}, {"test": "fligner", "col": "precio", "grupo": "zona"},
    {"test": "t_welch", "col": "peso", "grupo": "tienda"}, {"test": "anova", "col": "precio", "grupo": "zona"},
    {"test": "mann_whitney", "col": "precio", "grupo": "tienda"}, {"test": "kruskal", "col": "precio", "grupo": "zona"},
    {"test": "permutacion", "col": "peso", "grupo": "tienda"},
    {"test": "t_pareada", "col": "peso", "col2": "gasto"}, {"test": "wilcoxon_pareado", "col": "peso", "col2": "gasto"},
    {"test": "friedman", "col": "nota", "grupo": "momento", "sujeto": "sujeto"},
    {"test": "t_una", "col": "peso", "valor_h0": 71}, {"test": "wilcoxon_una", "col": "precio", "valor_h0": 22},
    {"test": "varianza_una", "col": "peso", "valor_h0": 81}, {"test": "proporcion_una", "col": "compra", "valor_h0": 0.5,
                                                               "exito": "sí"},
    {"test": "proporciones", "col": "compra", "grupo": "tienda", "exito": "sí"},
    {"test": "chi2", "col": "canal", "col2": "zona"}, {"test": "pearson", "col": "peso", "col2": "gasto"},
    {"test": "spearman", "col": "altura", "col2": "gasto"},
    {"test": "kendall", "col": "altura", "col2": "gasto"},
    {"test": "parcial", "col": "peso", "col2": "gasto", "cols": ["altura"]},
    {"test": "mantel_haenszel", "col": "compra", "col2": "tienda", "grupo": "zona"},
    {"test": "ks2", "col": "precio", "grupo": "tienda"},
    {"test": "matriz_correlacion", "cols": ["precio", "peso", "altura", "gasto", "nota"]},
    {"test": "potencia", "referencia": "t", "efecto": 0.4, "col": "peso", "grupo": "tienda"},
    {"test": "stl", "fecha": "fecha", "col": "ventas"}, {"test": "estacionariedad", "fecha": "fecha", "col": "ventas"},
    {"test": "autocorrelacion", "fecha": "fecha", "col": "ventas"},
]


def peticiones_para(df: pl.DataFrame, maximo: int = 14) -> list[dict]:
    """Tests razonables según los tipos de columna (para mirar un CSV sin escribir peticiones)."""
    num = [c for c, t in df.schema.items() if t.is_numeric()]
    fechas = [c for c, t in df.schema.items() if t.is_temporal()]
    cats = [c for c, t in df.schema.items() if t in (pl.Utf8, pl.Categorical, pl.Boolean)
            and 2 <= df[c].n_unique() <= 30]
    dos = [c for c in cats if df[c].drop_nulls().n_unique() == 2]
    varias = [c for c in cats if df[c].drop_nulls().n_unique() >= 3]
    out: list[dict] = []
    if num:
        x = num[0]
        out += [{"test": "describir", "col": x}, {"test": "shapiro", "col": x}, {"test": "ajuste", "col": x}]
    if num and dos:
        out += [{"test": "t_welch", "col": num[0], "grupo": dos[0]}, {"test": "mann_whitney", "col": num[0],
                                                                       "grupo": dos[0]}]
    if num and varias:
        out += [{"test": "anova", "col": num[0], "grupo": varias[0]}, {"test": "kruskal", "col": num[0],
                                                                        "grupo": varias[0]},
                {"test": "levene", "col": num[0], "grupo": varias[0]}]
    if len(num) >= 2:
        out += [{"test": "pearson", "col": num[0], "col2": num[1]}, {"test": "spearman", "col": num[0], "col2": num[1]}]
    if len(num) >= 3:
        out.append({"test": "matriz_correlacion", "cols": num[:8]})
    if len(cats) >= 2:
        out.append({"test": "chi2", "col": cats[0], "col2": cats[1]})
    if fechas and num:
        out += [{"test": "stl", "fecha": fechas[0], "col": num[0]},
                {"test": "autocorrelacion", "fecha": fechas[0], "col": num[0]}]
    return out[:maximo]


def calcular(df: pl.DataFrame, peticiones: list[dict]) -> list[dict]:
    fam = Familia()
    salida = []
    for p in peticiones:
        r = ejecutar(df, p, familia=fam)
        d = r.to_dict()
        salida.append({"peticion": p, "estado": r.estado, "motivo": r.motivo, "test": r.test,
                       "nombre": TESTS[r.test].nombre if r.test in TESTS else r.test,
                       "frase": (r.conclusion or {}).get("frase", ""), "graficos": construir_todos(d)})
    return salida


# ─────────────────────────────────────────────────────────────────────── HTML
def html(analisis: list[dict], titulo: str, tam: str = "m") -> str:
    tam_js = {k: {"wh": medidas(k), "nombre": v[2]} for k, v in TAMANOS.items()}
    datos = json.dumps({"analisis": analisis, "tamanos": tam_js, "tam": tam}, ensure_ascii=False).replace("</", "<\\/")
    css = (WEB_DIR / "stats.css").read_text(encoding="utf-8")
    js = (WEB_DIR / "echarts.min.js").read_text(encoding="utf-8") + "\n" + (WEB_DIR / "chart.js").read_text(
        encoding="utf-8")
    return f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><title>{titulo}</title>
<style>
:root {{ --bg:#141414; --card:#191919; --card-2:#202020; --line:#2c2c2c; --line-strong:#444; --text:#efefef; --text-2:#cfcfcf;
  --muted:#9c9c9c; --faint:#6f6f6f; --accent:#257de0; --accent-hover:#338ced; --ok:#0aac23; --warn:#f2a600; --err:#eb6263;
  --font:-apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif; --mono:ui-monospace,"SF Mono",Menlo,monospace;
  --fs-small:12px; --fs-meta:11px; color-scheme: dark; }}
body {{ margin:0; background:var(--bg); color:var(--text); font:13.5px/1.45 var(--font); }}
header {{ position:sticky; top:0; z-index:10; display:flex; gap:12px; align-items:center; padding:12px 20px;
  background:var(--bg); border-bottom:1px solid var(--line); }}
header h1 {{ font-size:15px; margin:0; flex:1; }}
header button {{ background:var(--card-2); color:var(--muted); border:1px solid var(--line); border-radius:8px; padding:4px 10px; cursor:pointer; }}
header button.on {{ color:var(--text); border-color:var(--accent); }}
section {{ padding:16px 20px 8px; border-bottom:1px solid var(--line); }}
section h2 {{ font-size:14px; margin:0 0 2px; }} section p {{ margin:0 0 10px; color:var(--muted); max-width:1100px; }}
section .na {{ color:var(--warn); }}
.fila {{ display:flex; gap:12px; overflow-x:auto; padding-bottom:22px; }}
.card {{ position:relative; flex:none; background:var(--card); border:1px solid var(--line); border-radius:12px; display:flex; flex-direction:column; }}
.card-h {{ height:48px; box-sizing:border-box; padding:12px 16px 0; font-weight:600; font-size:14px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.card-b {{ flex:1; position:relative; overflow:hidden; border-radius:0 0 12px 12px; }}
.plot {{ position:absolute; inset:0; }}
.card-h .lg {{ float:right; font-weight:400; font-size:11px; color:var(--muted); }}
.card-h .lg i {{ display:inline-block; width:8px; height:8px; border-radius:2px; margin:0 4px 0 10px; }}
.estado {{ position:absolute; right:8px; bottom:-16px; font:11px var(--mono); color:var(--faint); }}
{css}
</style></head><body>
<header><h1>{titulo}</h1><span id="tams"></span></header>
<main id="main"></main>
<script>{js}</script>
<script>
const D = {datos};
const renderers = [];
function pinta() {{
  renderers.forEach((r) => r.dispose()); renderers.length = 0;
  const [w, h] = D.tamanos[D.tam].wh;
  const main = document.getElementById("main"); main.textContent = "";
  D.analisis.forEach((a, i) => {{
    const sec = document.createElement("section");
    sec.innerHTML = `<h2>${{a.nombre}}</h2><p class="${{a.estado === "ok" ? "" : "na"}}"></p><div class="fila"></div>`;
    sec.querySelector("p").textContent = a.estado === "ok" ? a.frase : (a.estado + ": " + a.motivo);
    main.appendChild(sec);
    a.graficos.forEach((g, j) => {{
      const card = document.createElement("div");
      card.className = "card"; card.style.width = w + "px"; card.style.height = h + "px";
      card.innerHTML = `<div class="card-h"></div><div class="card-b"><div class="plot"></div></div><span class="estado"></span>`;
      card.querySelector(".card-h").textContent = g.titulo;
      card.dataset.id = a.test + "." + g.grafico;
      sec.querySelector(".fila").appendChild(card);
      const lg = document.createElement("span"); lg.className = "lg"; card.querySelector(".card-h").prepend(lg);
      const r = makeRenderer(card.querySelector(".plot"), {{ embedded: true, key: "galeria:" + a.test + "." + g.grafico,
        onLegend(items) {{ lg.innerHTML = items.map((it) => `<i style="background:${{it.color}}"></i>${{it.name}}`).join(""); }} }});
      r.draw(g);
      renderers.push(r);
      card._r = r;
    }});
  }});
}}
function marcaEstados() {{
  document.querySelectorAll(".card").forEach((c) => {{ const s = c._r && c._r.cardState(); c.querySelector(".estado").textContent = s ? s.state + " · " + s.corner : ""; }});
}}
setInterval(marcaEstados, 700);
const tams = document.getElementById("tams");
Object.entries(D.tamanos).forEach(([k, v]) => {{
  const b = document.createElement("button"); b.textContent = v.nombre; b.dataset.k = k;
  b.onclick = () => {{ D.tam = k; tams.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x.dataset.k === k)); pinta(); }};
  tams.appendChild(b);
}});
tams.querySelector(`[data-k="${{D.tam}}"]`).classList.add("on");
pinta();
window.__galeria = {{ D, renderers }};
</script></body></html>"""


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Galería de los gráficos de análisis (etapa 7).")
    ap.add_argument("csv", nargs="?", help="CSV a analizar (sin él, datos de ejemplo con los 29 tests)")
    ap.add_argument("--peticiones", help="JSON con una lista de peticiones [STATS] (si no, se eligen solas)")
    ap.add_argument("--salida", default="galeria_analisis.html")
    ap.add_argument("--tam", default="m", choices=list(TAMANOS))
    ap.add_argument("--abrir", action="store_true", help="abrir en el navegador al terminar")
    a = ap.parse_args(argv)
    if a.csv:
        from ..profile import load_dataset

        df = load_dataset(a.csv).df
        titulo = f"Análisis de {Path(a.csv).name}"
    else:
        df = datos_demo()
        titulo = "Galería de análisis (datos de ejemplo)"
    if a.peticiones:
        pets = json.loads(Path(a.peticiones).read_text(encoding="utf-8"))
    else:
        pets = PETICIONES_DEMO if not a.csv else peticiones_para(df)
    res = calcular(df, pets)
    out = Path(a.salida).resolve()
    out.write_text(html(res, titulo, a.tam), encoding="utf-8")
    n_ok = sum(r["estado"] == "ok" for r in res)
    n_g = sum(len(r["graficos"]) for r in res)
    print(f"{n_ok}/{len(res)} análisis, {n_g} gráficos → {out}")
    if a.abrir:
        webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()
