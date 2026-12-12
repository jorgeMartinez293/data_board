"""Control de la tasa de falsos descubrimientos (Benjamini-Hochberg) sobre una familia de tests.

La familia es el conjunto de contrastes hechos sobre el mismo CSV en la misma conversación. Cada vez que
entra un test, se recalculan los p-valores ajustados de todos. Dentro de un post hoc se sigue usando Tukey u
Holm (eso es otra familia, interna al test).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .resultado import ResultadoTest


def benjamini_hochberg(ps: list[float]) -> list[float]:
    p = np.asarray(ps, dtype=float)
    m = len(p)
    if m == 0:
        return []
    orden = np.argsort(p)
    ajust = p[orden] * m / np.arange(1, m + 1)
    ajust = np.minimum.accumulate(ajust[::-1])[::-1]
    out = np.empty(m)
    out[orden] = np.minimum(ajust, 1.0)
    return out.tolist()


@dataclass
class Familia:
    """Tests de una conversación sobre un CSV. Solo cuentan los que tienen p-valor."""

    resultados: list[ResultadoTest] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Para guardarla con la conversación. Sin `tablas` (datos de los gráficos): la corrección no las usa."""
        out = []
        for r in self.resultados:
            d = r.to_dict()
            d.pop("tablas", None)
            out.append(d)
        return {"resultados": out}

    @classmethod
    def from_dict(cls, data: dict | None) -> "Familia":
        f = cls()
        for d in (data or {}).get("resultados") or []:
            try:
                f.resultados.append(ResultadoTest.desde_dict(d))
            except (TypeError, ValueError):
                continue  # una entrada rota no tira la familia entera
        if f.resultados:
            f.ajustar()
        return f

    def agregar(self, r: ResultadoTest) -> None:
        if r.estado != "ok" or r.p is None:
            return
        self.resultados.append(r)
        self.ajustar()

    def ajustar(self) -> None:
        from . import formato as F

        ps = [r.p for r in self.resultados]
        adj = benjamini_hochberg(ps)
        m = len(ps)
        for r, a in zip(self.resultados, adj):
            r.p_ajustado = {"metodo": "Benjamini-Hochberg", "valor": a, "familia": m}
            if m > 1:
                r.texto["p_ajustado"] = F.p(a).replace("p", "p ajustado", 1) + f" (BH, {m} tests)"
                crudo = r.p < r.alfa
                ajustado = a < r.alfa
                if r.conclusion.get("rechaza_h0") is not None:
                    r.conclusion["rechaza_h0"] = ajustado
                base = r.conclusion.get("frase_sin_ajuste") or r.conclusion.get("frase", "")
                r.conclusion["frase_sin_ajuste"] = base
                if crudo and not ajustado:
                    nota = (f" Pero al corregir por los {m} contrastes hechos sobre estos datos "
                            f"({r.texto['p_ajustado']}), deja de ser significativo.")
                elif crudo:
                    nota = f" Sigue siendo significativo al corregir por los {m} contrastes ({r.texto['p_ajustado']})."
                else:
                    nota = ""
                r.conclusion["frase"] = base + nota
