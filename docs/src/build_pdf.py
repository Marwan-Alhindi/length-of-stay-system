"""Build the design PDFs from the Markdown sources in this folder.

Usage: python3 build_pdf.py            (builds every .md next to this script)
Output: ../<name>.pdf

Markdown -> HTML (python-markdown) -> PDF (headless Chrome). Mermaid diagrams are
drawn in the page by a local copy of mermaid.js, so nothing is downloaded.
"""
import html
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
OUT = HERE.parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
MERMAID_CANDIDATES = [
    Path.home() / ".cursor/extensions/dendron.dendron-0.124.0-universal/dist/static/js/mermaid.8-11.min.js",
]

CSS = """
@page { size: A4; margin: 16mm 15mm 16mm 15mm; }
* { box-sizing: border-box; }
body { font-family: -apple-system, "Helvetica Neue", Helvetica, Arial, sans-serif; font-size: 10.2pt;
       line-height: 1.42; color: #1b1f24; margin: 0; }
h1 { font-size: 19pt; margin: 0 0 4pt; padding-bottom: 6pt; border-bottom: 2px solid #1f4e79; color: #1f4e79; }
h1 + p { color: #57606a; font-size: 9.6pt; margin-top: 6pt; }
h2 { font-size: 13.5pt; margin: 18pt 0 5pt; color: #1f4e79; border-bottom: 1px solid #d0d7de; padding-bottom: 2pt;
     break-after: avoid; }
h3 { font-size: 11pt; margin: 12pt 0 4pt; color: #24292f; break-after: avoid; }
p { margin: 5pt 0; }
ul { margin: 4pt 0 6pt; padding-left: 16pt; }
li { margin: 2pt 0; }
code { font-family: Menlo, Consolas, monospace; font-size: 8.8pt; background: #f1f3f5; padding: 0.5pt 3pt; border-radius: 3px; }
pre { background: #f6f8fa; border: 1px solid #d0d7de; border-radius: 5px; padding: 7pt 9pt; break-inside: avoid; }
pre code { background: none; padding: 0; font-size: 8.4pt; line-height: 1.35; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 9pt; font-size: 8.9pt; }
th, td { border: 1px solid #c9d1d9; padding: 3.5pt 5.5pt; text-align: left; vertical-align: top; }
th { background: #eaf1f8; color: #1f4e79; }
tr { break-inside: avoid; }
.diagram { text-align: center; margin: 8pt 0 10pt; break-inside: avoid; }
.figure { margin: 4pt 0 6pt; break-inside: avoid; }
h2 + p { break-after: avoid; }
body.visual h2 { margin: 8pt 0 3pt; }
body.visual p { margin: 3pt 0; break-inside: avoid; }
body.visual h1 + p { margin-bottom: 0; }
.figure svg { display: block; width: 100%; height: auto; }
.diagram svg { height: auto; }
.diagram svg text, .diagram svg tspan, .diagram svg .nodeLabel, .diagram svg .edgeLabel, .diagram svg foreignObject div
  { font-family: Helvetica, Arial, sans-serif !important; }
"""

# Each diagram is drawn at its natural size times SCALE, capped at the page width (PAGE_PX).
MERMAID_INIT = """
const FONT = 'Helvetica, Arial, sans-serif';
mermaid.initialize({startOnLoad: true, theme: 'neutral', securityLevel: 'loose',
  flowchart: {useMaxWidth: false, htmlLabels: true, curve: 'basis', nodeSpacing: 34, rankSpacing: 42},
  sequence: {useMaxWidth: false, actorMargin: 28, mirrorActors: false, width: 112, height: 40, noteMargin: 7,
             messageMargin: 28, boxMargin: 6, diagramMarginX: 12, diagramMarginY: 8,
             actorFontFamily: FONT, noteFontFamily: FONT, messageFontFamily: FONT,
             actorFontSize: 15, noteFontSize: 14, messageFontSize: 14},
  themeCSS: '.note { fill: #fff6d6 !important; stroke: #c9a227 !important; } ' +
            '.noteText, .noteText > tspan { fill: #1b1f24 !important; stroke: none !important; } ' +
            '.messageText { font-weight: normal !important; stroke: none !important; }',
  themeVariables: {fontFamily: FONT, fontSize: '14px'}});
const SCALE = 0.9, PAGE_PX = 680;
window.addEventListener('load', () => setTimeout(() => {
  document.querySelectorAll('.mermaid svg').forEach(svg => {
    const box = svg.viewBox.baseVal;
    const natural = (box && box.width) ? box.width : svg.getBoundingClientRect().width;
    svg.removeAttribute('height'); svg.removeAttribute('width');
    svg.style.maxWidth = 'none'; svg.style.height = 'auto';
    svg.style.width = Math.min(natural * SCALE, PAGE_PX) + 'px';
  });
}, 800));
"""


def to_html(md_text: str, title: str, mermaid_js: Path) -> str:
    diagrams = []

    def stash(m):
        diagrams.append(m.group(1))
        return f"\n\nDIAGRAMPLACEHOLDER{len(diagrams) - 1}END\n\n"

    md_text = re.sub(r"```mermaid\n(.*?)```", stash, md_text, flags=re.S)
    figures = re.findall(r"^\{\{figure:(\w+)\}\}$", md_text, flags=re.M)
    md_text = re.sub(r"^\{\{figure:(\w+)\}\}$", r"FIGUREPLACEHOLDER\1END", md_text, flags=re.M)
    body = markdown.markdown(md_text, extensions=["tables", "fenced_code", "sane_lists"])
    if figures:
        sys.path.insert(0, str(HERE))
        from figures import FIGURES  # hand-drawn SVG figures, see figures.py
        for name in figures:
            body = body.replace(f"<p>FIGUREPLACEHOLDER{name}END</p>", f'<div class="figure">{FIGURES[name]()}</div>')
    for i, src in enumerate(diagrams):
        block = f'<div class="diagram"><div class="mermaid">{html.escape(src)}</div></div>'
        body = body.replace(f"<p>DIAGRAMPLACEHOLDER{i}END</p>", block)
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body class='{'visual' if figures else ''}'>{body}"
        f"<script src='{mermaid_js.as_uri()}'></script><script>{MERMAID_INIT}</script></body></html>"
    )


def build(md_path: Path, mermaid_js: Path) -> Path:
    text = md_path.read_text(encoding="utf-8")
    title = text.splitlines()[0].lstrip("# ").strip()
    pdf = OUT / (md_path.stem + ".pdf")
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "page.html"
        page.write_text(to_html(text, title, mermaid_js), encoding="utf-8")
        subprocess.run(
            [CHROME, "--headless=new", f"--user-data-dir={tmp}/profile", "--no-first-run", "--disable-gpu",
             "--allow-file-access-from-files", "--virtual-time-budget=20000", "--no-pdf-header-footer",
             f"--print-to-pdf={pdf}", page.as_uri()],
            check=True, capture_output=True, timeout=180,
        )
    return pdf


def main():
    mermaid_js = next((p for p in MERMAID_CANDIDATES if p.exists()), None)
    if mermaid_js is None:
        sys.exit("mermaid.js not found; update MERMAID_CANDIDATES")
    for md_path in sorted(HERE.glob("*.md")):
        print("built", build(md_path, mermaid_js))


if __name__ == "__main__":
    main()
