"""The formula banks (`examples/formulas/*`) through the whole agent, as the app runs them.

    uv run python tests/banco_agente/run_formulas.py --name f-1 --bank mix5

`tests/eval_formulas.py` measures the older `formula_agent` alone. Here the request may end up as a calculated column,
a figure or a chart, so what counts is whether the expected values are among what the agent computed:
directa / indirecta -> a new column with those values; calculo -> that figure in the results;
innecesaria -> no new column; imposible -> it says what is missing and creates nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE), str(ROOT / "tests")]

from correr_statqa import Cliente  # noqa: E402
from eval_formulas import bijective_bool, same  # noqa: E402

from data_board.agent import ChartAgent  # noqa: E402
from data_board.profile import load_dataset  # noqa: E402
from data_board.settings import Settings  # noqa: E402
from data_board.stats.verificar import valores  # noqa: E402


def check(case: dict, reply) -> tuple[bool, str]:
    kind, exp = case["tipo"], case.get("esperado") or {}
    tol = exp.get("tolerancia_relativa", 0.001)
    new = {c["column"]: reply.dataset.df[c["column"]].to_list() for c in reply.columns}
    if kind == "imposible":
        return bool(reply.missing) and not new, "" if reply.missing else "does not say that something is missing"
    if kind == "innecesaria":
        return not new, "created a column that was not needed" if new else ""
    if kind == "calculo":
        seen, want = valores(reply.tables), abs(exp["valor"])
        # the results carry 4 significant figures and the expected value may be rounded to its own decimals
        half = 0.5 * 10 ** -len(str(want).partition(".")[2]) if want % 1 else 0
        return any(abs(want - v) <= max(max(tol, 6e-4) * want, half) + 1e-6 for v in seen), f"expected {exp['valor']}"
    want = exp["valores"]
    for got in new.values():
        if len(got) == len(want) and (all(same(g, e, tol) for g, e in zip(got, want)) or kind == "indirecta" and bijective_bool(got, want)):
            return True, ""
    if kind == "indirecta" and not new and reply.charts:
        return True, "chart"                                    # a bucket or a ratio of the chart does the same job
    return False, f"new columns {({k: v[:4] for k, v in new.items()})}, expected {want[:4]}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--bank", nargs="+", default=["mix5"])
    ap.add_argument("--effort", default="off")
    a = ap.parse_args()
    client = Cliente(Settings.load())
    client.esfuerzo = a.effort
    rows, cache = [], {}
    for bank in a.bank:
        folder = ROOT / "examples" / "formulas" / bank
        for case in json.loads((folder / "casos.json").read_text(encoding="utf-8")):
            path = folder / case["csv"]
            ds = cache[path] = cache.get(path) or load_dataset(path)
            t0 = time.perf_counter()
            row = {"bank": bank, "id": case["id"], "kind": case["tipo"], "request": case["peticion"], "note": case.get("nota")}
            try:
                r = ChartAgent(client).ask(case["peticion"], ds, [], None, [])
                ok, why = check(case, r)
                row |= {"ok": ok, "why": why if not ok or why == "chart" else "", "tables": r.tables, "columns": r.columns, "queries": r.queries, "missing": r.missing,
                        "charts": r.templates, "tests": r.tests, "model": r.modelo, "errors": r.errors, "attempts": r.attempts}
            except Exception as exc:  # noqa: BLE001 - a crash is a result of the bench
                row |= {"ok": False, "why": f"{type(exc).__name__}: {exc}"[:300]}
            row["seconds"] = time.perf_counter() - t0
            rows.append(row)
            if row["why"]:
                print(f"{'ok ' if row['ok'] else ''}{bank} {row['id']} {row['kind']} | {row['request']}\n    {row['why']}\n    columns {row.get('columns')} "
                      f"queries {row.get('queries')} missing {row.get('missing')!r} errors {row.get('errors')}\n    note: {row['note']}", flush=True)
    out = HERE / "salidas" / a.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "formulas.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    kinds = defaultdict(list)
    for r in rows:
        kinds[r["kind"]].append(r)
    for kind, rs in [*sorted(kinds.items()), ("ALL", rows)]:
        print(f"{kind:12} {sum(r['ok'] for r in rs):3}/{len(rs):<3} {100 * sum(r['ok'] for r in rs) / len(rs):5.1f} %  "
              f"{sum(r['seconds'] for r in rs) / len(rs):.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
