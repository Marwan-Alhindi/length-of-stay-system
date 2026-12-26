"""Prints the tables of docs/src/results.md straight from the registry, the database and the
experiment files, so the document never carries a hand-typed number.

Run:  .venv/bin/python scripts/results_tables.py
"""
from __future__ import annotations

import json

from los import db, settings
from los.config import get_config, list_families
from los.data import store
from los.registry import registry


def f(x, d=3):
    return "" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def store_table():
    rows = []
    for fam in list_families():
        periods = store.list_periods(fam)
        if periods:
            n = sum(store.row_count(fam, p) for p in periods)
            span = f"{periods[0]} to {periods[-1]}" if get_config(fam).period_kind == "year" else f"{len(periods)} batch(es)"
            rows.append([f"`{fam}`", f"{n:,}", len(periods), span])
    return table(["Family", "Rows", "Periods", "Span"], rows)


def champions_table():
    rows = []
    for fam in list_families():
        v = registry.get_alias(fam, "champion")
        if v is None:
            continue
        info = registry.version_info(fam, v)
        m = registry.run_metrics(info["run_id"])
        model = registry.load_bundle(fam, v)
        base = m.get("fresh_baseline_mae")
        gain = (1 - m["fresh_mae"] / base) if base else None
        rows.append([f"`{fam}`", f"v{v}", model.meta.get("model_kind"), f"{int(m['fresh_n']):,}", f(m["fresh_mae"]), f(base),
                     f"{gain:.1%}" if gain is not None else "", f(m.get("fresh_r2")), f(m.get("fresh_macro_f1")),
                     f(m.get("fresh_long_stay_recall")), f(m.get("fresh_long_stay_precision")),
                     f(m.get("fresh_dangerous_error_rate"), 4), f(m.get("fresh_coverage"))])
    return table(["Family", "Champion", "Model", "Test rows", "MAE (days)", "Best baseline MAE", "Better than baseline", "R2",
                  "Macro-F1", "Long-stay recall", "Long-stay precision", "Dangerous errors", "Range coverage"], rows)


def future_table():
    rows = []
    for fam in list_families():
        v = registry.get_alias(fam, "champion")
        if v is None:
            continue
        for ver in registry.list_versions(fam):
            m = registry.run_metrics(ver["run_id"])
            if "future_mae" in m:
                rows.append([f"`{fam}`", f"v{ver['version']}", ver["tags"].get("as_of"), ver["tags"].get("state"), f"{int(m['future_n']):,}",
                             f(m["future_mae"]), f(m.get("future_baseline_mae")), f(m.get("future_macro_f1")), f(m.get("future_coverage"))])
    return table(["Family", "Version", "Trained as of", "State now", "Next-year rows", "MAE on the next year", "Baseline MAE", "Macro-F1", "Range coverage"], rows)


def replay_table(family="sparcs"):
    rows = []
    with db.session() as s:
        runs = s.query(db.TrainingRun).filter_by(family=family).order_by(db.TrainingRun.id).all()
        for r in runs:
            gate = (r.metrics or {}).get("gate", {})
            checks = {c["name"]: c for c in gate.get("checks", [])}
            main = checks.get("better_on_main_metric", {})
            cov = checks.get("honest_range", {})
            failed = [c["name"] for c in gate.get("checks", []) if not c["passed"]]
            fresh = (r.metrics or {}).get("fresh", {})
            rows.append([r.as_of, f"v{r.model_version}", f(main.get("champion_value")), f(fresh.get("mae")),
                         f(cov.get("champion_value")), f(cov.get("challenger_value")), r.status, ", ".join(failed)])
    return table(["Year that arrived", "Challenger", "Champion MAE on the new year", "Challenger MAE", "Champion coverage",
                  "Challenger coverage", "Decision", "Failed checks"], rows)


def promotions_table(family="sparcs"):
    with db.session() as s:
        rows = [[p.mode, f"v{p.from_version}" if p.from_version else "none", f"v{p.to_version}", (p.reason or "")[:90]]
                for p in s.query(db.Promotion).filter_by(family=family).order_by(db.Promotion.id).all()]
    return table(["Mode", "From", "To", "Reason"], rows)


def json_block(name):
    path = settings.REPORTS_DIR / name
    return json.loads(path.read_text()) if path.exists() else None


if __name__ == "__main__":
    print("### store\n" + store_table())
    print("\n### champions\n" + champions_table())
    print("\n### future\n" + future_table())
    print("\n### replay\n" + replay_table())
    print("\n### promotions\n" + promotions_table())
    pooled = json_block("pooled_experiment.json")
    if pooled:
        print("\n### pooled\n" + table(["Family", "Test rows", "Own model MAE", "Pooled model MAE", "Pooled against own"],
                                          [[f"`{r['family']}`", f"{r['test_rows']:,}", r["own_model_mae"], r["pooled_model_mae"], r["pooled_vs_own"]] for r in pooled["results"]]))
        print(f"pooled columns: {pooled['pooled_columns']}")
    coded = json_block("sparcs_coded_reference.json")
    if coded:
        rows = []
        for fs in ("admission", "coded"):
            for part in ("fresh", "future"):
                m = coded[fs].get(part)
                if m:
                    rows.append([fs, part, f"{m['n']:,}", f(m["mae"]), f(coded[fs].get(f"baseline_{part}_mae")), f(m["r2"]), f(m["macro_f1"]), f(m["long_stay_recall"])])
        print("\n### coded (as of %s)\n" % coded["as_of"] + table(["Feature set", "Rows", "n", "MAE", "Baseline MAE", "R2", "Macro-F1", "Long-stay recall"], rows))
        print("top inputs admission:", coded["admission"]["top_inputs"])
        print("top inputs coded:", coded["coded"]["top_inputs"])
