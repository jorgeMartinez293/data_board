"""Tarjeta de cifras: la leyenda con las cifras clave que se pinta en una esquina del gráfico.

La calcula el código (nunca Qwen) y viaja dentro del payload como `"tarjeta"`. chart.js decide el estado
(fija completa, fija compacta o pastilla al pasar el ratón) y la esquina; aquí solo se decide QUÉ dice.

    {
      "titulo":    "t de Welch · n = 300",
      "hipotesis": "H0: μ(A) = μ(B) · H1: μ(A) ≠ μ(B)",     # opcional
      "lineas":    ["t(283,5) = −1,13 · p = 0,259", "g = −0,13 [−0,36; 0,096] · despreciable", ...],
      "compacta":  ["p = 0,259", "g = −0,13 · despreciable"],   # las 2 líneas de la versión compacta
      "semaforo":  [{"nombre": "normalidad", "estado": "verde", "detalle": "..."}],
      "aviso":     "texto secundario",                        # opcional
      "punto":     "verde" | "amarillo" | "rojo" | "neutro"   # el color de la pastilla
    }

No es exclusiva de los tests: `tarjeta_grafico` da la de cualquier gráfico del tablero con cifras relevantes
(total y variación en una serie, n y nulos en unas barras...). Un gráfico sin cifras relevantes no lleva tarjeta.
"""

from __future__ import annotations

import re
from typing import Any

from . import formato as F

# Cifras del `texto` de cada test que van en la tarjeta tras estadístico, p, efecto e IC (en este orden).
TEXTO_EXTRA: dict[str, tuple[tuple[str, str], ...]] = {
    "describir": (("media", "media"), ("mediana", "mediana"), ("de", "DE"), ("rango", "rango")),
    "shapiro": (("forma", ""),), "anderson": (("forma", ""),), "qq": (("forma", ""),),
    "ajuste": (("mejor", "mejor:"), ("bondad", "")), "bondad_ajuste": (("bondad", ""),),
    "levene": (("razon_de", ""),), "fligner": (("razon_de", ""),),
    "proporciones": (("proporciones", ""),),
    "matriz_correlacion": (("fuertes", "correlaciones:"),),
    "potencia": (("n_necesario", "n necesario:"), ("mde", "efecto mínimo detectable:")),
    "stl": (("fuerza", ""), ("periodo", "")),
    "estacionariedad": (("adf", ""), ("kpss", ""), ("veredicto", "")),
    "autocorrelacion": (("acf", ""),),
}

ORDEN = {"rojo": 3, "amarillo": 2, "verde": 1, "no_requerido": 0}


def _peor(supuestos: list[dict]) -> str:
    peor = max((ORDEN.get(s.get("estado"), 0) for s in supuestos), default=0)
    return {3: "rojo", 2: "amarillo", 1: "verde"}.get(peor, "neutro")


def _nombre_test(d: dict) -> str:
    nombre = (d.get("texto") or {}).get("test") or d.get("test", "")
    # «t de Welch (Student si varianzas_iguales)» → «t de Welch»: los paréntesis describen el catálogo, no el resultado
    return re.sub(r"\s*\([^)]*\)", "", nombre).strip()


def _p_texto(d: dict, corto: bool = False) -> str | None:
    """p-valor; si hay varios contrastes sobre el mismo CSV, también el ajustado por Benjamini-Hochberg (p_BH)."""
    t = d.get("texto") or {}
    pa = d.get("p_ajustado") or {}
    if pa.get("familia", 1) > 1 and pa.get("valor") is not None:
        bh = F.p(pa["valor"]).replace("p", "p_BH", 1)
        if corto:
            return bh
        return f"{t.get('p') or F.p(d.get('p'))} · {bh} ({pa['familia']} contrastes)"
    if t.get("p"):
        return t["p"]
    return F.p(d["p"]) if d.get("p") is not None else None


def _efecto_texto(d: dict, corto: bool = False) -> str | None:
    e = d.get("efecto")
    t = d.get("texto") or {}
    if not e:
        return None
    if corto:
        simbolo = (t.get("efecto") or "").split(" = ")[0] or e["nombre"]
        out = f"{simbolo} = {F.num(e['valor'], 2)}"
        return out + (f" · {e['magnitud']}" if e.get("magnitud") else "")
    if t.get("efecto"):
        return t["efecto"].replace(" (", " · ").rstrip(")") if e.get("magnitud") and t["efecto"].endswith(
            f"({e['magnitud']})") else t["efecto"]
    txt = F.con_ic(e["nombre"], e["valor"], *(e.get("ic") or [None, None]))
    return txt + (f" · {e['magnitud']}" if e.get("magnitud") else "")


def _ic_texto(d: dict) -> str | None:
    ic = d.get("ic")
    if not ic or not ic.get("ic"):
        return None
    u = f" {ic['unidad']}" if ic.get("unidad") else ""
    return f"{ic['que']} {F.num(ic['valor'])}{u} {F.ic(*ic['ic'])}"


def _n_texto(d: dict) -> str:
    dt = d.get("datos") or {}
    t = d.get("texto") or {}
    if dt.get("n_total") and dt.get("n_usado") and dt["n_usado"] != dt["n_total"]:
        return F.n(dt["n_total"], dt["n_usado"]) + (", muestra" if dt.get("metodo") == "muestra" else "")
    return t.get("n") or (F.n(dt["n_usado"]) if dt.get("n_usado") else "")


# Línea propia de algunos gráficos: la cifra que ese gráfico enseña y la tarjeta general no tiene.
def _linea_grafico(d: dict, g: str) -> str | None:
    tb = d.get("tablas") or {}
    ex = d.get("extra") or {}
    if g in ("qq", "residuos_qq") and "qq" in tb:
        q = tb["qq"]
        r2 = ex.get("r2_qq")
        return (f"R² del QQ {F.num(r2, 3)} · " if r2 is not None else "") + \
            f"{F.num(100 * q['fuera_banda'], 2)} % fuera de la banda"
    if g in ("ecdf_normal", "ecdf_ajuste"):
        e = tb.get(g)
        return f"distancia máxima D = {F.num(e['d'], 3)}" if e else None
    if g == "bland_altman" and "bland_altman" in tb:
        b = tb["bland_altman"]
        return f"sesgo {F.num(b['sesgo'])} · límites {F.ic(*b['limites'])}"
    if g == "dispersion_recta" and tb.get("recta", {}).get("r2") is not None:
        rc = tb["recta"]
        return f"y = {F.num(rc['corte'])} + {F.num(rc['pendiente'])}·x · R² = {F.num(rc['r2'], 3)}"
    if g == "tabla_atipicos" and ex.get("atipicos"):
        a = ex["atipicos"]
        return f"atípicos: {a['tukey']} (Tukey) · {a['mad']} (z robusta)"
    if g == "post_hoc" and (d.get("texto") or {}).get("post_hoc"):
        return d["texto"]["post_hoc"]
    if g == "residuos_calor" and (d.get("texto") or {}).get("residuos"):
        return d["texto"]["residuos"]
    return None


def tarjeta_resultado(d: dict, grafico: str | None = None) -> dict | None:
    """Tarjeta de un `ResultadoTest` (en dict). Orden de las líneas, del plan: test + n (+ hipótesis aparte),
    estadístico y p, efecto con IC y magnitud, IC de la cantidad de interés, semáforo, aviso."""
    if not d or d.get("estado") != "ok":
        return None
    t = d.get("texto") or {}
    n_txt = _n_texto(d)
    titulo = " · ".join(x for x in (_nombre_test(d), n_txt) if x)
    lineas: list[str] = []
    p_txt = _p_texto(d)
    est = t.get("estadistico")
    if est or p_txt:
        lineas.append(" · ".join(x for x in (est, p_txt) if x))
    ef = _efecto_texto(d)
    if ef:
        lineas.append(ef)
    ic = _ic_texto(d) if (est or p_txt) else None
    if ic and (not ef or ic not in ef):
        lineas.append(ic)
    for clave, etiqueta in TEXTO_EXTRA.get(d.get("test", ""), ()):
        if t.get(clave):
            lineas.append(f"{etiqueta} {t[clave]}".strip())
    if grafico:
        extra = _linea_grafico(d, grafico)
        if extra and extra not in lineas and not ("R² del QQ" in extra and any("R² del QQ" in x for x in lineas)):
            lineas.append(extra)
    lineas = lineas[:5]
    sem = [{"nombre": s["nombre"], "estado": s["estado"], "detalle": s.get("detalle", "")}
           for s in d.get("supuestos") or []]
    compacta = [x for x in (_p_texto(d, corto=True), _efecto_texto(d, corto=True)) if x] or lineas[:2]
    out: dict[str, Any] = {"titulo": titulo, "lineas": lineas, "compacta": compacta[:2], "semaforo": sem,
                           "punto": _peor(sem)}
    if t.get("hipotesis"):
        out["hipotesis"] = t["hipotesis"]
    if d.get("avisos"):
        out["aviso"] = d["avisos"][0]
    return out


# ────────────────────────────────────────────────────────── gráficos normales del tablero
def tarjeta_grafico(spec: Any, tabla: Any, crudo: Any = None) -> dict | None:
    """Tarjeta de un gráfico del tablero (ChartSpec + tabla preparada + DataFrame original opcional).

    Cifras por tipo (ninguna la calcula el modelo):
    * histograma: n, nulos, media, mediana, DE y asimetría (necesita el original);
    * línea/área con una serie: puntos, primer y último valor, variación, máximo y mínimo (y total si es suma);
    * barras/tarta agregadas con suma o recuento: total, categorías y la mayor con su porcentaje;
    * barras con media/mediana/mín/máx: rango entre categorías;
    * dispersión: n, r de Pearson y ρ de Spearman.
    """
    import polars as pl

    e, tr = spec.encoding, spec.transform
    tipo = spec.type
    try:
        if tipo == "histogram":
            if crudo is None or e.x not in crudo.columns:
                return None
            s = crudo[e.x]
            nulos = int(s.null_count())
            v = s.drop_nulls().cast(pl.Float64)
            if v.len() < 3:
                return None
            from scipy import stats as st

            lineas = [f"media {F.num(v.mean())} · mediana {F.num(v.median())}",
                      f"DE {F.num(v.std())} · asimetría {F.num(float(st.skew(v.to_numpy())), 2)}"]
            if nulos:
                lineas.append(f"{F.num(nulos)} nulos excluidos")
            return _simple(f"{e.x} · n = {F.num(v.len())}", lineas)
        if tipo == "scatter":
            y = e.y[0]
            d = tabla.select([e.x, y]).drop_nulls()
            if d.height < 3 or not d[e.x].dtype.is_numeric():
                return None
            r = d.select(pl.corr(e.x, y)).item()
            rho = d.select(pl.corr(e.x, y, method="spearman")).item()
            muestra = f" (muestra de {F.num(tr.max_points)})" if d.height >= tr.max_points else ""
            return _simple(f"{e.x} y {y} · n = {F.num(d.height)}{muestra}",
                           [f"r de Pearson = {F.num(r, 2)}", f"ρ de Spearman = {F.num(rho, 2)}"])
        if tipo in ("line", "area"):
            ys = [c for c in tabla.columns if c not in (e.x, e.group)]
            if e.group or len(ys) != 1:
                return None
            v = tabla[ys[0]].drop_nulls()
            if v.len() < 2:
                return None
            ini, fin = float(v[0]), float(v[-1])
            var = f"{'+' if fin >= ini else ''}{F.num(100 * (fin - ini) / abs(ini), 3)} %" if ini else "—"
            imax = int(tabla[ys[0]].arg_max())
            lineas = [f"de {F.num(ini)} a {F.num(fin)} · {var}",
                      f"máximo {F.num(float(v.max()))} ({_txt(tabla[e.x][imax])}) · mínimo {F.num(float(v.min()))}"]
            if tr.aggregate in ("sum", "count"):
                lineas.insert(0, f"total {F.num(float(v.sum()))}")
            return _simple(f"{ys[0]} · {F.num(v.len())} puntos", lineas)
        if tipo in ("bar", "pie"):
            ys = [c for c in tabla.columns if c not in (e.x, e.group)]
            if not ys:
                return None
            y = ys[0]
            if tr.aggregate in ("sum", "count") or tipo == "pie":
                por_cat = tabla.group_by(e.x, maintain_order=True).agg(pl.col(y).sum())
                total = float(por_cat[y].sum())
                if not total:
                    return None
                top = por_cat.sort(y, descending=True).row(0)
                lineas = [f"total {F.num(total)}", f"mayor: {_txt(top[0])} ({F.num(100 * top[1] / total, 3)} %)"]
                nulos = _nulos(crudo, e.y)
                if nulos:
                    lineas.append(nulos)
                extra = " (limitado)" if tr.limit else ""
                return _simple(f"{y} · {F.num(por_cat.height)} categorías{extra}", lineas)
            if tr.aggregate in ("mean", "median", "min", "max"):
                v = tabla[y].drop_nulls()
                if v.len() < 2:
                    return None
                imax, imin = int(tabla[y].arg_max()), int(tabla[y].arg_min())
                lineas = [f"máximo {F.num(float(v.max()))} ({_txt(tabla[e.x][imax])})",
                          f"mínimo {F.num(float(v.min()))} ({_txt(tabla[e.x][imin])})"]
                nulos = _nulos(crudo, e.y)
                if nulos:
                    lineas.append(nulos)
                nombre = {"mean": "media", "median": "mediana", "min": "mínimo", "max": "máximo"}[tr.aggregate]
                return _simple(f"{nombre} de {y} · {F.num(v.len())} categorías", lineas)
    except Exception:  # noqa: BLE001 — la tarjeta nunca rompe un gráfico
        return None
    return None


def _txt(v: Any) -> str:
    import datetime as dt

    if isinstance(v, dt.datetime):
        return v.date().isoformat() if v.time() == dt.time() else v.isoformat(sep=" ", timespec="minutes")
    if isinstance(v, dt.date):
        return v.isoformat()
    if isinstance(v, float):
        return F.num(v)
    return str(v)


def _nulos(crudo: Any, cols: list[str]) -> str | None:
    if crudo is None:
        return None
    n = sum(int(crudo[c].null_count()) for c in cols if c in crudo.columns)
    return f"{F.num(n)} nulos sin contar" if n else None


def _simple(titulo: str, lineas: list[str], compacta: list[str] | None = None) -> dict:
    return {"titulo": titulo, "lineas": lineas, "compacta": (compacta or lineas[:2])[:2], "semaforo": [],
            "punto": "neutro"}
