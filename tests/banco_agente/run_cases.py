"""Runner for our own cases (`casos/casos.jsonl`: requests in Spanish over 66 real datasets).

    uv run python tests/banco_agente/run_cases.py --name own-1 --n 120 [--answers]

Plan: did the agent choose the right kind of tool, columns and (for tests) reach the right verdict, and is the expected
figure among what was computed? With --answers it also writes the answer and checks that the expected figure is in it,
that every figure can be traced to a result, and that it is written in the language of the question.
The cleaning cases are not about the agent and are skipped.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE)]

from correr_statqa import Cliente, norm  # noqa: E402
from traza import Grabador  # noqa: E402

from data_board.agent import ChartAgent  # noqa: E402
from data_board.profile import load_dataset  # noqa: E402
from data_board.protocol.language import detect  # noqa: E402
from data_board.settings import Settings  # noqa: E402
from data_board.stats.verificar import valores  # noqa: E402

EXTRA_TESTS = {"pearson": {"kendall", "parcial"}, "t_welch": {"proporciones", "chi2"}, "chi2": {"mantel_haenszel"}}


def load(n: int | None, kinds: list[str] | None) -> list[dict]:
    """Balanced by kind, then grouped by dataset so the prompt cache is reused."""
    by_kind = defaultdict(list)
    for c in map(json.loads, open(HERE / "casos" / "casos.jsonl", encoding="utf-8")):
        if c["tipo"] != "limpieza" and (not kinds or c["tipo"] in kinds):
            by_kind[c["tipo"]].append(c)
    order = []
    while any(by_kind.values()):
        order += [v.pop(0) for v in by_kind.values() if v]
    return sorted(order[:n] if n else order, key=lambda c: c["csv"])


def close(expected: float, seen: set[float], rel: float = 0.006) -> bool:
    e = abs(expected)
    return any(abs(e - v) <= max(rel * e, 5e-4) for v in seen)


def score(case: dict, plan) -> dict:
    exp, kind = case["esperado"], case["tipo"]
    required = [f for f in case["cifras"] if f.get("req") and f["nombre"] != "p" and f["valor"] is not None]
    seen = valores(plan.tables)
    out = {"tool": False, "columns": True, "figures": all(close(f["valor"], seen) for f in required), "verdict": True}
    if kind == "test":
        ok = set(exp["tests"]) | {x for t in exp["tests"] for x in EXTRA_TESTS.get(t, ())}
        hits = [(t, r) for t, r in zip(plan.tests, plan.results) if t["test"] in ok]
        used = {norm(v) for t, _ in hits for k, v in t.items() if k in ("col", "col2", "grupo", "cols")
                for v in (v if isinstance(v, list) else [v])}
        out["tool"], out["columns"] = bool(hits), {norm(c) for c in exp["cols"]} <= used
        verdicts = [(r.conclusion or {}).get("rechaza_h0") for _, r in hits if r.estado == "ok"]
        out["verdict"] = not verdicts or exp["rechaza_h0"] in verdicts
        out["figures"] = True                       # W or r only exist for one of the valid tests
    elif kind == "consulta":
        out["tool"] = bool(plan.queries or plan.tables) and not plan.modelo
    elif kind == "grafico":
        g = exp["grafico"]
        for s, _ in plan.charts:
            y = s.encoding.y[0] if s.encoding.y else None
            pairs = [(g["x"], g.get("y"))] + ([(g["y"], g["x"])] if g.get("xy_intercambiable") else [])
            if s.type in g["type"] and any(s.encoding.x == a and (b is None or y == b) for a, b in pairs) \
                    and (not g.get("agg") or s.transform.aggregate in g["agg"]):
                out["tool"] = True
    elif kind == "objetivo":
        out["tool"] = plan.estudio == exp["estudio"]
    else:
        m = plan.modelo_resultado or {}
        cols = m.get("columnas") or {}
        out["tool"] = m.get("estado") == "ok" and (not exp.get("familia") or m.get("modelo") in exp["familia"])
        out["columns"] = cols.get("respuesta") == exp["respuesta"] and (not exp.get("serie") or bool(cols.get("fecha")))
        preds = {p.get("col") for p in (m.get("spec") or {}).get("predictores") or []}
        if exp.get("predictores"):
            out["columns"] = out["columns"] and preds == set(exp["predictores"])
        out["figures"] = out["figures"] if m.get("modelo") in ("lineal", "lineal_robusta") else True
    out["ok"] = out["tool"] and out["columns"] and out["figures"] and out["verdict"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int)
    ap.add_argument("--kinds", nargs="*")
    ap.add_argument("--answers", action="store_true")
    ap.add_argument("--effort", default="off")
    a = ap.parse_args()
    folder = HERE / "salidas" / a.name
    folder.mkdir(parents=True, exist_ok=True)
    client = Cliente(Settings.load())
    client.esfuerzo = a.effort
    llm, rows, ds, last = Grabador(client, folder), [], None, None
    for c in load(a.n, a.kinds):
        if c["csv"] != last:
            ds, last = load_dataset(HERE / "datos" / f"{c['csv']}.csv"), c["csv"]
        agent = ChartAgent(llm)
        row = {"id": c["id"], "kind": c["tipo"], "request": c["peticion"]}
        t0 = time.perf_counter()
        try:
            plan = agent.ask(c["peticion"], ds, [], None, [])
            row["plan_s"] = time.perf_counter() - t0
            row |= score(c, plan) | {"tests": plan.tests, "model": plan.modelo, "queries": plan.queries,
                                     "charts": plan.templates, "study": plan.estudio, "missing": plan.missing}
            if a.answers and plan.analyze:
                t1, first = time.perf_counter(), []
                out = agent.analyze(c["peticion"], ds, plan, on_text=lambda _t: first or first.append(time.perf_counter()))
                figs = [f["valor"] for f in c["cifras"] if f.get("req") and f["nombre"] != "p" and f["valor"] is not None]
                seen = valores([out.message])
                row |= {"answer": out.message, "answer_s": time.perf_counter() - t1, "checked": out.verificacion,
                        "answer_first_s": (first[0] - t1) if first else None, "answer_tokens": out.completion_tokens,
                        "answer_figure": all(close(v, seen, 0.02) for v in figs) if figs and c["tipo"] == "consulta" else None,
                        "answer_language": detect(out.message).code == detect(c["peticion"]).code}
        except Exception as exc:  # noqa: BLE001 - a crash is a result of the bench
            row |= {"ok": False, "crash": f"{type(exc).__name__}: {exc}"[:300]}
        row["calls"] = llm.tomar()
        rows.append(row)
        with open(folder / "results.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    report(rows)
    return 0


def report(rows: list[dict]) -> None:
    pct = lambda xs: f"{100 * sum(xs) / len(xs):5.1f}" if xs else "    -"  # noqa: E731
    for kind in [*sorted({r["kind"] for r in rows}), None]:
        part = [r for r in rows if kind in (None, r["kind"])]
        plan = [r["plan_s"] for r in part if "plan_s" in r]
        answers = [r for r in part if "answer" in r]
        line = f"{kind or 'ALL':9} n={len(part):3}  ok {pct([r['ok'] for r in part])}  plan {sum(plan) / max(1, len(plan)):.1f} s"
        if answers:
            fig = [r["answer_figure"] for r in answers if r["answer_figure"] is not None]
            line += (f"  | answers {len(answers)}: {sum(r['answer_s'] for r in answers) / len(answers):.1f} s, first text "
                     f"{sum(r['answer_first_s'] or 0 for r in answers) / len(answers):.1f} s, "
                     f"{sum(r['answer_tokens'] or 0 for r in answers) / len(answers):.0f} tokens, traced "
                     f"{pct([r['checked']['ok'] for r in answers])}, figure {pct(fig)}, language {pct([r['answer_language'] for r in answers])}")
        print(line)


if __name__ == "__main__":
    raise SystemExit(main())
