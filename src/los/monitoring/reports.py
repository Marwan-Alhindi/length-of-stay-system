"""Plain HTML reports written by the worker: one per retrain, a status page, and the replay summary."""
from __future__ import annotations

import html
from datetime import datetime, timezone
from pathlib import Path

from los import db, settings
from los.config import FamilyConfig, get_config, list_families
from los.registry import registry

CSS = """
body{font-family:-apple-system,Helvetica,Arial,sans-serif;margin:28px auto;max-width:1040px;color:#1b1f24;font-size:14px;line-height:1.45}
h1{color:#1f4e79;border-bottom:2px solid #1f4e79;padding-bottom:6px} h2{color:#1f4e79;margin-top:28px;border-bottom:1px solid #d0d7de}
table{border-collapse:collapse;width:100%;margin:8px 0 14px;font-size:13px} th,td{border:1px solid #c9d1d9;padding:4px 8px;text-align:left}
th{background:#eaf1f8;color:#1f4e79} .pass{color:#1a7f37;font-weight:600} .fail{color:#cf222e;font-weight:600}
.pill{display:inline-block;padding:1px 9px;border-radius:10px;background:#eaf1f8;color:#1f4e79;font-weight:600}
.muted{color:#57606a} code{background:#f1f3f5;padding:1px 4px;border-radius:3px}
"""


def _e(x) -> str:
    return html.escape(str(x))


def _num(x, digits=4) -> str:
    if x is None:
        return ""
    if isinstance(x, float):
        return f"{x:.{digits}f}"
    return _e(x)


def _table(headers: list[str], rows: list[list]) -> str:
    head = "".join(f"<th>{_e(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c if isinstance(c, str) and c.startswith('<') else _e(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{head}</tr>{body}</table>"


def _page(title: str, body: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>{_e(title)}</title><style>{CSS}</style></head>"
            f"<body><h1>{_e(title)}</h1><p class='muted'>Written {stamp}</p>{body}</body></html>")


def line_chart(series: dict[str, list[tuple[str, float]]], width=900, height=280, ylabel="") -> str:
    """Tiny inline SVG line chart. series: name -> [(x label, y), ...]."""
    colors = ["#1f4e79", "#cf222e", "#1a7f37", "#9a6700"]
    labels = list(dict.fromkeys(x for pts in series.values() for x, _ in pts))
    ys = [y for pts in series.values() for _, y in pts if y is not None]
    if not labels or not ys:
        return ""
    lo, hi = min(ys), max(ys)
    pad = (hi - lo) * 0.12 or 0.1
    lo, hi = lo - pad, hi + pad
    L, R, T, B = 60, 20, 16, 40

    def X(i): return L + (width - L - R) * (i / max(1, len(labels) - 1))
    def Y(v): return T + (height - T - B) * (1 - (v - lo) / (hi - lo))

    parts = [f"<svg viewBox='0 0 {width} {height}' width='100%' style='max-width:{width}px'>"]
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        parts.append(f"<line x1='{L}' x2='{width-R}' y1='{Y(v):.1f}' y2='{Y(v):.1f}' stroke='#e5e9ee'/>"
                     f"<text x='{L-6}' y='{Y(v)+4:.1f}' font-size='11' text-anchor='end' fill='#57606a'>{v:.2f}</text>")
    for i, lab in enumerate(labels):
        parts.append(f"<text x='{X(i):.1f}' y='{height-B+16}' font-size='11' text-anchor='middle' fill='#57606a'>{_e(lab)}</text>")
    for n, (name, pts) in enumerate(series.items()):
        c = colors[n % len(colors)]
        coords = [(X(labels.index(x)), Y(y)) for x, y in pts if y is not None]
        if coords:
            parts.append("<polyline fill='none' stroke='%s' stroke-width='2' points='%s'/>" % (c, " ".join(f"{a:.1f},{b:.1f}" for a, b in coords)))
            parts.extend(f"<circle cx='{a:.1f}' cy='{b:.1f}' r='3' fill='{c}'/>" for a, b in coords)
        parts.append(f"<rect x='{L + 10 + n*210}' y='{height-14}' width='10' height='10' fill='{c}'/>"
                     f"<text x='{L + 25 + n*210}' y='{height-5}' font-size='11' fill='#1b1f24'>{_e(name)}</text>")
    if ylabel:
        parts.append(f"<text x='12' y='{T+8}' font-size='11' fill='#57606a'>{_e(ylabel)}</text>")
    parts.append("</svg>")
    return "".join(parts)


def _metric_rows(evaluation: dict) -> list[list]:
    rows = []
    names = {"val": "Validation", "fresh": "Fresh holdout (the gate's test)", "locked": "Older locked rows", "future": "Next period (future)"}
    for key, label in names.items():
        m = evaluation.get(key)
        if not m:
            continue
        b = evaluation["baselines"].get(key, {})
        rows.append([label, f"{m['n']:,}", _num(m["mae"]), _num(b.get("best_mae")), _num(m["rmse"]), _num(m["r2"]),
                     _num(m["macro_f1"]), _num(m["long_stay_recall"]), _num(m["dangerous_error_rate"], 5), _num(m["coverage"], 3)])
    return rows


def write_run_report(cfg: FamilyConfig, result) -> Path:
    out_dir = settings.REPORTS_DIR / cfg.family
    out_dir.mkdir(parents=True, exist_ok=True)
    d, ev, meta = result.decision, result.evaluation, result.meta
    status_cls = "pass" if result.status == "promoted" else ("fail" if result.status == "rejected" else "")
    body = [f"<p><span class='pill'>{_e(cfg.family)}</span> version <b>v{result.version}</b> "
            f"<span class='{status_cls}'>{_e(result.status)}</span>. Champion before: "
            f"{'none (first model)' if result.champion_before is None else 'v' + str(result.champion_before)}. "
            f"Trigger: {_e(meta.get('trigger', ''))}.</p>"]
    body.append("<h2>Gate</h2>")
    if d is not None:
        body.append(_table(["Check", "Result", "Champion", "Challenger", "Rule", "Detail"],
                           [[c.name, f"<span class='{'pass' if c.passed else 'fail'}'>{'pass' if c.passed else 'FAIL'}</span>",
                             _num(c.champion_value), _num(c.challenger_value), c.threshold, c.detail] for c in d.checks]))
    body.append("<h2>Scores</h2>")
    body.append(_table(["Rows", "n", "MAE (days)", "Best baseline MAE", "RMSE", "R2", "Macro-F1", "Long-stay recall",
                        "Dangerous errors", "Range coverage"], _metric_rows(ev)))
    fresh = ev.get("fresh", {})
    if fresh.get("per_bucket"):
        body.append("<h2>Per bucket (fresh holdout)</h2>")
        body.append(_table(["Bucket", "Precision", "Recall", "F1", "Rows"],
                           [[k, _num(v["precision"], 3), _num(v["recall"], 3), _num(v["f1"], 3), f"{v['support']:,}"]
                            for k, v in fresh["per_bucket"].items()]))
    for col, levels in (fresh.get("subgroups") or {}).items():
        body.append(f"<h2>Error by {_e(col)} (fresh holdout)</h2>")
        body.append(_table([col, "Rows", "MAE (days)"], [[k, f"{v['n']:,}", _num(v["mae"], 3)] for k, v in list(levels.items())[:12]]))
    body.append("<h2>How it was trained</h2>")
    body.append(_table(["Item", "Value"], [
        ["As of period", meta.get("as_of")], ["Periods in the window", meta.get("periods")], ["Rows", meta.get("counts")],
        ["Data version", (meta.get("dataset") or {}).get("content_hash")], ["Code version", meta.get("code_version")],
        ["Feature set", meta.get("feature_set")], ["Model", meta.get("model_kind")], ["Candidates", meta.get("candidates")],
        ["Settings", meta.get("params")], ["Bucket cut points (days)", meta.get("thresholds")],
        ["Most important inputs", ", ".join((meta.get("feature_importance") or [])[:8])]]))
    path = out_dir / f"run_{result.training_run_id}.html"
    path.write_text(_page(f"Retrain report: {cfg.family} v{result.version}", "".join(body)), encoding="utf-8")
    return path


def write_replay_report(family: str, steps: list[dict]) -> Path:
    out_dir = settings.REPORTS_DIR / family
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, champ_pts, chall_pts, base_pts = [], [], [], []
    for s in steps:
        rows.append([s["period"], s.get("trigger", ""), "v" + str(s["champion_before"]) if s.get("champion_before") else "none",
                     _num(s.get("champion_mae")), _num(s.get("challenger_mae")), _num(s.get("baseline_mae")),
                     f"<span class='{'pass' if s['status'] == 'promoted' else 'fail'}'>{_e(s['status'])}</span>",
                     ", ".join(s.get("failed", [])), _num(s.get("max_psi"), 3), s.get("worst_feature", "")])
        x = str(s["period"])
        champ_pts.append((x, s.get("champion_mae")))
        chall_pts.append((x, s.get("challenger_mae")))
        base_pts.append((x, s.get("baseline_mae")))
    body = ["<p>Each row is one period fed to the system as new data. Both models are scored on that period's "
            "holdout rows, which neither has trained on.</p>",
            line_chart({"Champion (before)": champ_pts, "Challenger": chall_pts, "Best baseline": base_pts}, ylabel="MAE, days"),
            _table(["Period", "Trigger", "Champion before", "Champion MAE", "Challenger MAE", "Baseline MAE", "Decision",
                    "Failed checks", "Max PSI", "Most drifted input"], rows)]
    path = out_dir / "replay.html"
    path.write_text(_page(f"Replay of the retrain loop: {family}", "".join(body)), encoding="utf-8")
    return path


def write_status_page() -> Path:
    from los.monitoring import live

    settings.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    body = []
    for family in list_families():
        cfg = get_config(family)
        st = registry.status(family)
        if not cfg.servable and st["champion"] is None:
            continue
        body.append(f"<h2>{_e(family)}</h2><p>{_e(cfg.description)}</p>")
        body.append(_table(["Champion", "Previous", "Challenger waiting"],
                           [[f"v{st['champion']}" if st["champion"] else "none", f"v{st['previous']}" if st["previous"] else "none",
                             f"v{st['challenger']}" if st["challenger"] else "none"]]))
        with db.session() as s:
            runs = s.query(db.TrainingRun).filter_by(family=family).order_by(db.TrainingRun.id.desc()).limit(8).all()
            promos = s.query(db.Promotion).filter_by(family=family).order_by(db.Promotion.id.desc()).limit(8).all()
            run_rows = [[f"<a href='{family}/run_{r.id}.html'>run {r.id}</a>", r.trigger, r.as_of, f"v{r.model_version}" if r.model_version else "",
                         r.status, _num(((r.metrics or {}).get("fresh") or {}).get("mae")), str(r.started_at)[:16]] for r in runs]
            promo_rows = [[str(p.at)[:16], p.mode, f"v{p.from_version}" if p.from_version else "none", f"v{p.to_version}", p.reason or ""] for p in promos]
        if run_rows:
            body.append("<b>Recent retrains</b>" + _table(["Report", "Trigger", "As of", "Version", "Status", "Fresh MAE", "Started"], run_rows))
        if promo_rows:
            body.append("<b>Recent changes of champion</b>" + _table(["When", "Mode", "From", "To", "Reason"], promo_rows))
        acc = live.live_accuracy(cfg)
        if acc.get("rows"):
            body.append(f"<b>Live accuracy</b> on {acc['rows']:,} predictions with a reported outcome: MAE {acc['mae']:.3f} days, "
                        f"range coverage {acc['coverage']:.1%}")
            body.append(_table(["Week", "Rows", "MAE (days)"], [[w, f"{v['rows']:,}", _num(v["mae"], 3)] for w, v in sorted(acc["by_week"].items())[-10:]]))
        if (settings.REPORTS_DIR / family / "replay.html").exists():
            body.append(f"<p><a href='{family}/replay.html'>Replay of the retrain loop</a></p>")
    path = settings.REPORTS_DIR / "index.html"
    path.write_text(_page("Length of stay system: status", "".join(body) or "<p>No model yet.</p>"), encoding="utf-8")
    return path
