"""Hand-drawn SVG figures for the summary. Each function returns one <svg> string.

The numbers are the ones in results.pdf (read from the registry by scripts/results_tables.py).
build_pdf.py replaces a line `{{figure:NAME}}` in a Markdown source with FIGURES[NAME]().
"""
from __future__ import annotations

import math

BLUE, LBLUE = "#1f4e79", "#eaf1f8"
GREEN, LGREEN = "#1a7f37", "#e6f4ea"
RED, LRED = "#cf222e", "#fdecea"
AMBER, LAMBER = "#9a6700", "#fff6d6"
GREY, LGREY, LINE, INK = "#57606a", "#f3f4f6", "#8c959f", "#1b1f24"
W = 1000


def esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def svg(h: float, body: str) -> str:
    defs = ("<defs>"
            "<marker id='ah' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' orient='auto-start-reverse'>"
            f"<path d='M0,0 L10,5 L0,10 z' fill='{LINE}'/></marker>"
            "<marker id='ahg' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' orient='auto'>"
            f"<path d='M0,0 L10,5 L0,10 z' fill='{GREEN}'/></marker>"
            "<marker id='ahr' viewBox='0 0 10 10' refX='9' refY='5' markerWidth='7' markerHeight='7' orient='auto'>"
            f"<path d='M0,0 L10,5 L0,10 z' fill='{RED}'/></marker>"
            "</defs>")
    return (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {W} {h:.0f}' width='100%' "
            f"font-family='Helvetica, Arial, sans-serif'>{defs}{body}</svg>")


def text(x, y, s, size=14, weight="normal", fill=INK, anchor="middle", italic=False) -> str:
    style = " font-style='italic'" if italic else ""
    return f"<text x='{x:.1f}' y='{y:.1f}' font-size='{size}' font-weight='{weight}' fill='{fill}' text-anchor='{anchor}'{style}>{esc(s)}</text>"


def rect(x, y, w, h, fill=LBLUE, stroke=BLUE, rx=8, sw=1.5, dash=None) -> str:
    d = f" stroke-dasharray='{dash}'" if dash else ""
    return f"<rect x='{x:.1f}' y='{y:.1f}' width='{w:.1f}' height='{h:.1f}' rx='{rx}' fill='{fill}' stroke='{stroke}' stroke-width='{sw}'{d}/>"


def box(x, y, w, h, lines, fill=LBLUE, stroke=BLUE, size=14, title_fill=None, sub_fill=GREY) -> str:
    """A rounded box. The first line is bold, the others are smaller and grey."""
    out = [rect(x, y, w, h, fill, stroke)]
    lines = [lines] if isinstance(lines, str) else list(lines)
    sub = size - 2.5
    total = size + (len(lines) - 1) * (sub + 5)
    cy = y + h / 2 - total / 2 + size * 0.82
    out.append(text(x + w / 2, cy, lines[0], size, "bold", title_fill or stroke))
    for i, line in enumerate(lines[1:], 1):
        out.append(text(x + w / 2, cy + i * (sub + 5), line, sub, "normal", sub_fill))
    return "".join(out)


def arrow(x1, y1, x2, y2, label=None, color=LINE, marker="ah", size=11.5, dy=-6, dash=None, lx=None, ly=None) -> str:
    d = f" stroke-dasharray='{dash}'" if dash else ""
    out = [f"<line x1='{x1:.1f}' y1='{y1:.1f}' x2='{x2:.1f}' y2='{y2:.1f}' stroke='{color}' stroke-width='1.8' marker-end='url(#{marker})'{d}/>"]
    if label:
        out.append(text(lx if lx is not None else (x1 + x2) / 2, ly if ly is not None else (y1 + y2) / 2 + dy, label, size, "normal", GREY))
    return "".join(out)


def path_arrow(d, label=None, lx=0, ly=0, color=LINE, marker="ah", size=11.5) -> str:
    out = [f"<path d='{d}' fill='none' stroke='{color}' stroke-width='1.8' marker-end='url(#{marker})'/>"]
    if label:
        out.append(text(lx, ly, label, size, "normal", GREY))
    return "".join(out)


def chip(x, y, s, fill=LBLUE, color=BLUE, size=12) -> tuple[str, float]:
    w = len(s) * size * 0.56 + 22
    return (f"<rect x='{x:.1f}' y='{y:.1f}' width='{w:.1f}' height='{size + 12}' rx='{(size + 12) / 2}' fill='{fill}' stroke='{color}' stroke-width='1'/>"
            + text(x + w / 2, y + size + 3, s, size, "bold", color)), w


# ------------------------------------------------------------------ 1. collected and organised
def collected() -> str:
    b = [box(20, 46, 230, 92, ["WhatsApp chat with Aayah", "25 December 2026", "13 files, 5 links, 9 messages"])]
    b.append(arrow(250, 92, 330, 92, "collected"))
    b.append(box(330, 58, 160, 68, ["Mo'eentech/", "one folder"], fill="#ffffff"))
    rows = [(4, "diabetic-foot-ulcer/", "5 documents, 3 image datasets, 2 reference notes", LBLUE, BLUE),
            (68, "healora-length-of-stay/", "her 2 reports, 2 notebooks, packaged app", LBLUE, BLUE),
            (132, "length-of-stay-system/", "built by us: code, 42.2M rows of data, 5 models", LGREEN, GREEN)]
    for y, name, sub, fill, stroke in rows:
        b.append(box(600, y, 380, 50, [name, sub], fill=fill, stroke=stroke))
        b.append(path_arrow(f"M490,92 C545,92 545,{y + 25} 600,{y + 25}"))
    return svg(186, "".join(b))


# ------------------------------------------------------------------ 2. the two projects
def projects() -> str:
    b = []
    panels = [(20, "Diabetic foot ulcer assistant", ["Foot photo", "AI finds and", "Risk level"], ["", "grades the ulcer", "and action"],
               ("team: plan and app prototype", LBLUE, BLUE), ("us: data collected, nothing built", LAMBER, AMBER)),
              (515, "Hospital length of stay", ["Admission", "Model", "Days in"], ["record", "", "hospital"],
               ("team: 2 models and an app", LBLUE, BLUE), ("us: a new system, built and tested", LGREEN, GREEN))]
    for x, title, top, bottom, c1, c2 in panels:
        b.append(rect(x, 6, 465, 184, "#ffffff", "#c9d1d9", 10, 1.2))
        b.append(text(x + 232, 31, title, 16, "bold", BLUE))
        for i in range(3):
            bx = x + 18 + i * 150
            lines = [top[i]] + ([bottom[i]] if bottom[i] else [])
            b.append(rect(bx, 46, 130, 58, LBLUE, BLUE))
            if len(lines) == 2:
                b.append(text(bx + 65, 70, lines[0], 13.5, "bold", BLUE) + text(bx + 65, 89, lines[1], 13.5, "bold", BLUE))
            else:
                b.append(text(bx + 65, 80, lines[0], 13.5, "bold", BLUE))
            if i < 2:
                b.append(arrow(bx + 130, 75, bx + 150, 75))
        s1, w1 = chip(x + 18, 120, c1[0], c1[1], c1[2])
        s2, _ = chip(x + 18, 152, c2[0], c2[1], c2[2])
        b.append(s1 + s2)
    return svg(196, "".join(b))


# ------------------------------------------------------------------ 3. data in the store
def data_store() -> str:
    rows = [("sparcs", "New York hospital stays, 2009 to 2024", 37_557_456, True),
            ("nhds", "US national discharge survey, 1996 to 2010", 4_448_125, True),
            ("diabetes", "130 US hospitals, diabetic patients", 101_766, True),
            ("clinical", "Healora's dataset (simulated)", 100_000, False),
            ("icu", "Intensive care stays", 11_833, True),
            ("mimic_demo", "Three small demos, not trained", 2_578, True)]
    x0, x1, lo, hi = 380, 850, 3.0, 8.0
    b = []
    for i, (fam, desc, n, real) in enumerate(rows):
        y = 6 + i * 27
        wbar = (math.log10(n) - lo) / (hi - lo) * (x1 - x0)
        b.append(text(20, y + 16, fam, 14, "bold", BLUE, "start"))
        b.append(text(120, y + 16, desc, 12.5, "normal", GREY, "start"))
        b.append(rect(x0, y + 2, max(wbar, 4), 20, BLUE if real else AMBER, "none", 3, 0))
        b.append(text(x0 + max(wbar, 4) + 8, y + 17, f"{n:,} rows", 13, "bold", INK, "start"))
    y = 6 + len(rows) * 27 + 3
    b.append(rect(x0, y, 14, 14, BLUE, "none", 2, 0) + text(x0 + 20, y + 12, "real patients", 12, "normal", GREY, "start"))
    b.append(rect(x0 + 120, y, 14, 14, AMBER, "none", 2, 0) + text(x0 + 140, y + 12, "simulated", 12, "normal", GREY, "start"))
    b.append(text(x1 + 130, y + 12, "bar length on a log scale", 11.5, "normal", GREY, "end", True))
    return svg(y + 26, "".join(b))


# ------------------------------------------------------------------ 4. how the system works
def system() -> str:
    b = [box(20, 6, 200, 52, ["Hospital / Healora app", "asks for a prediction"], fill="#ffffff"),
         box(330, 6, 230, 52, ["API", "answers with the champion model"]),
         box(740, 6, 240, 52, ["Model registry", "every version + champion pointer"]),
         box(330, 86, 230, 42, ["Database", "predictions and real outcomes"], fill="#ffffff"),
         box(20, 152, 200, 52, ["New data", "files, or outcomes at discharge"], fill="#ffffff"),
         box(330, 152, 330, 52, ["Worker (separate process)", "validate, train a new model, test it"], fill=LGREEN, stroke=GREEN)]
    b.append(arrow(220, 22, 330, 22, "patient"))
    b.append(arrow(330, 42, 220, 42, "days, range, bucket", dy=15))
    b.append(arrow(740, 32, 560, 32))
    b.append(text(650, 24, "checks every 30 s", 11.5, "normal", GREY) + text(650, 47, "swaps, no restart", 11.5, "normal", GREY))
    b.append(arrow(445, 58, 445, 86))
    b.append(arrow(445, 128, 445, 152, "matured outcomes", lx=512, ly=144))
    b.append(arrow(220, 178, 330, 178))
    b.append(path_arrow("M660,178 C860,178 860,120 860,58", "publish = move the pointer", 762, 124, GREEN, "ahg"))
    return svg(210, "".join(b))


# ------------------------------------------------------------------ 5. the gate
def gate() -> str:
    b = [box(20, 22, 170, 52, ["Champion", "in production"], fill="#ffffff"),
         box(20, 100, 170, 52, ["Challenger", "just trained"], fill=LGREEN, stroke=GREEN)]
    b.append(rect(250, 8, 500, 158, "#ffffff", BLUE, 10, 1.8))
    b.append(text(500, 30, "GATE: same unseen rows for both models", 13.5, "bold", BLUE))
    checks = ["at least 1% more accurate", "no more dangerous errors", "long stays still caught", "no patient group worse",
              "range still honest (80%)", "old years not forgotten", "beats the simple baseline", "loads and answers fast"]
    for i, c in enumerate(checks):
        cx, cy = 268 + (i % 2) * 244, 44 + (i // 2) * 30
        b.append(rect(cx, cy, 230, 23, LBLUE, "none", 5, 0))
        b.append(text(cx + 13, cy + 16.5, "\u2713", 13, "bold", GREEN) + text(cx + 28, cy + 16, c, 12, "normal", INK, "start"))
    b.append(arrow(190, 48, 250, 70) + arrow(190, 126, 250, 104))
    b.append(box(810, 22, 170, 52, ["Published", "all checks pass"], fill=LGREEN, stroke=GREEN))
    b.append(box(810, 100, 170, 52, ["Rejected", "any check fails"], fill=LRED, stroke=RED))
    b.append(arrow(750, 70, 810, 48, color=GREEN, marker="ahg") + arrow(750, 104, 810, 126, color=RED, marker="ahr"))
    return svg(175, "".join(b))


# ------------------------------------------------------------------ 6. results against the baseline
def results() -> str:
    # family, description, MAE, baseline MAE, gain over baseline (from the registry), real data?
    rows = [("clinical", "Healora's data (simulated)", 0.236, 0.910, 0.741, False), ("icu", "intensive care (real, small)", 6.035, 6.761, 0.107, True),
            ("sparcs", "New York (real)", 3.357, 3.506, 0.043, True), ("nhds", "US survey (real)", 2.430, 2.518, 0.035, True),
            ("diabetes", "130 US hospitals (real)", 2.034, 2.087, 0.026, True)]
    x0, x1 = 330, 800
    b = [text(x0, 12, "error lower than the simple baseline by", 12, "normal", GREY, "start", True)]
    for i, (fam, desc, mae, base, gain, real) in enumerate(rows):
        y = 20 + i * 30
        wbar = gain / 0.80 * (x1 - x0)
        b.append(text(20, y + 16, fam, 14, "bold", BLUE, "start") + text(105, y + 16, desc, 12.5, "normal", GREY, "start"))
        b.append(rect(x0, y + 2, wbar, 20, BLUE if real else AMBER, "none", 3, 0))
        b.append(text(x0 + wbar + 8, y + 17, f"{gain:.1%}", 13.5, "bold", INK, "start"))
        b.append(text(980, y + 17, f"{mae:.3f} vs {base:.3f} days", 12, "normal", GREY, "end"))
    return svg(20 + len(rows) * 30 + 2, "".join(b))


# ------------------------------------------------------------------ 7. against Aayah's model
def versus() -> str:
    b = []
    panels = [(20, "Average error in days (lower is better)", [("Aayah's model", 0.2915, GREY), ("Ours", 0.2356, GREEN)], 0.32, "{:.4f}"),
              (515, "Macro-F1 (higher is better)", [("Aayah's model", 0.9016, GREEN), ("Ours", 0.8948, GREY)], 1.0, "{:.4f}")]
    for x, title, bars, top, fmt in panels:
        b.append(text(x, 16, title, 12.5, "bold", BLUE, "start"))
        for i, (name, v, color) in enumerate(bars):
            y = 26 + i * 28
            wbar = v / top * 290
            b.append(text(x, y + 15, name, 12.5, "normal", INK, "start"))
            b.append(rect(x + 110, y, wbar, 20, color, "none", 3, 0))
            b.append(text(x + 110 + wbar + 8, y + 15, fmt.format(v), 13, "bold", INK, "start"))
    return svg(84, "".join(b))


# ------------------------------------------------------------------ 8. the replay
def replay() -> str:
    years = [2018, 2019, 2020, 2021, 2022, 2023, 2024]
    champion = [None, 3.025, 3.252, 3.322, 3.369, 3.377, 3.397]
    challenger = [2.985, 2.991, 3.217, 3.303, 3.335, 3.360, 3.357]
    published = [True, True, True, False, True, False, True]
    notes = {2019: "coding scheme changed", 2020: "COVID", 2024: "county renamed in the data"}
    L, R, T, B, lo, hi = 70, 30, 30, 48, 2.90, 3.46

    def X(i): return L + (W - L - R) * i / (len(years) - 1)
    def Y(v): return T + (B_Y - T) * (1 - (v - lo) / (hi - lo))
    H = 262
    B_Y = H - B
    b = []
    for v in (3.0, 3.1, 3.2, 3.3, 3.4):
        b.append(f"<line x1='{L}' x2='{W - R}' y1='{Y(v):.1f}' y2='{Y(v):.1f}' stroke='#e5e9ee'/>" + text(L - 8, Y(v) + 4, f"{v:.1f}", 11.5, "normal", GREY, "end"))
    b.append(text(14, 14, "error on the new year (days)", 11.5, "normal", GREY, "start"))
    pts_ch = [(X(i), Y(v)) for i, v in enumerate(champion) if v is not None]
    pts_c = [(X(i), Y(v)) for i, v in enumerate(challenger)]
    b.append("<polyline fill='none' stroke='%s' stroke-width='2' stroke-dasharray='6 4' points='%s'/>" % (GREY, " ".join(f"{a:.1f},{c:.1f}" for a, c in pts_ch)))
    b.append("<polyline fill='none' stroke='%s' stroke-width='2.2' points='%s'/>" % (BLUE, " ".join(f"{a:.1f},{c:.1f}" for a, c in pts_c)))
    for a, c in pts_ch:
        b.append(f"<circle cx='{a:.1f}' cy='{c:.1f}' r='3.5' fill='{GREY}'/>")
    for i, (a, c) in enumerate(pts_c):
        col = GREEN if published[i] else RED
        b.append(f"<circle cx='{a:.1f}' cy='{c:.1f}' r='7' fill='{col}' stroke='#ffffff' stroke-width='1.5'/>")
        b.append(text(a, B_Y + 20, str(years[i]), 12.5, "bold", INK))
        b.append(text(a, B_Y + 36, "published" if published[i] else "rejected", 11.5, "bold", col))
        if years[i] in notes:
            if years[i] == 2019:      # below the points, clear of the rising line
                b.append(text(a + 14, c + 5, notes[years[i]], 11.5, "normal", AMBER, "start", True))
            else:
                anchor = "end" if i == len(years) - 1 else "middle"
                b.append(text(a + (8 if anchor == "end" else -34), Y(champion[i]) - 12, notes[years[i]], 11.5, "normal", AMBER, anchor, True))
    y = 14
    b.append(f"<line x1='{W - 470}' x2='{W - 440}' y1='{y - 4}' y2='{y - 4}' stroke='{GREY}' stroke-width='2' stroke-dasharray='6 4'/>" + text(W - 432, y, "model in production before", 11.5, "normal", GREY, "start"))
    b.append(f"<line x1='{W - 240}' x2='{W - 210}' y1='{y - 4}' y2='{y - 4}' stroke='{BLUE}' stroke-width='2.2'/>" + text(W - 202, y, "newly trained model", 11.5, "normal", GREY, "start"))
    return svg(H, "".join(b))


# ------------------------------------------------------------------ 9. what the admission-only rule costs
def admission_cost() -> str:
    bars = [("Simple baseline", 3.503, GREY, "median stay per diagnosis and age group"),
            ("Our model, inputs known at admission", 3.360, BLUE, "the model that is served"),
            ("Same model + codes assigned after the stay", 2.817, "#c9d1d9", "not usable: these codes do not exist at admission")]
    b = []
    for i, (name, v, color, note) in enumerate(bars):
        y = 4 + i * 29
        wbar = v / 3.8 * 330
        b.append(text(20, y + 15, name, 12.5, "bold" if i == 1 else "normal", INK, "start"))
        b.append(rect(330, y, wbar, 20, color, BLUE if i == 2 else "none", 3, 1 if i == 2 else 0, "4 3" if i == 2 else None))
        b.append(text(330 + wbar + 8, y + 15, f"{v:.2f} days", 13, "bold", INK, "start"))
        b.append(text(980, y + 15, note, 11.5, "normal", GREY, "end", True))
    return svg(92, "".join(b))


# ------------------------------------------------------------------ 10. still open
def open_items() -> str:
    items = [("Real hospital data", "every score here is on public data", AMBER, LAMBER),
             ("Lab values on real patients", "needs your PhysioNet credentialing", AMBER, LAMBER),
             ("Foot ulcer model", "data is ready, nothing trained", AMBER, LAMBER),
             ("Ask Aayah", "which project, and is there real data", BLUE, LBLUE)]
    b = []
    for i, (title, sub, color, fill) in enumerate(items):
        b.append(box(20 + i * 245, 6, 225, 58, [title, sub], fill=fill, stroke=color, size=13.5))
    return svg(72, "".join(b))


FIGURES = {"collected": collected, "projects": projects, "data_store": data_store, "system": system, "gate": gate,
           "results": results, "versus": versus, "replay": replay, "admission_cost": admission_cost, "open_items": open_items}
