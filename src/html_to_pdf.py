"""Render analysis.ipynb to a clean PDF: proper margins + wrapped code (no clipping).

Self-contained: regenerates the embedded-images HTML from the notebook, converts it
to PDF, then removes the throwaway HTML. Run with: python src/html_to_pdf.py
"""

import subprocess
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).parent.parent
NOTEBOOK = ROOT / "analysis.ipynb"
HTML = ROOT / "analysis.html"
PDF = ROOT / "analysis.pdf"

# Step 1: notebook -> HTML (with images embedded so the PDF is self-contained).
subprocess.run(
    [sys.executable, "-m", "jupyter", "nbconvert", "--to", "html", "--embed-images", "analysis.ipynb"],
    cwd=str(ROOT), check=True,
)

FIX_CSS = """
@page { size: A4; margin: 12mm; }
html, body { font-size: 10.5px !important; line-height: 1.45 !important; }
body, .jp-Notebook { max-width: 100% !important; margin: 0 !important; padding: 0 !important; }
.jp-Cell, .jp-Cell-inputWrapper, .jp-CodeMirrorEditor, .jp-InputArea-editor { max-width: 100% !important; }

/* tighten vertical rhythm so pages fill up instead of leaving big gaps */
.jp-Cell { padding: 2px 0 !important; margin: 0 !important; }
.jp-MarkdownCell { margin: 0 !important; }
.jp-RenderedHTMLCommon p { margin: 0.45em 0 !important; }
/* generous space BEFORE a heading so sections breathe, tight space after */
.jp-RenderedHTMLCommon h1 { font-size: 1.55em !important; margin: 1.5em 0 0.35em !important; }
.jp-RenderedHTMLCommon h2 { font-size: 1.28em !important; margin: 1.2em 0 0.3em !important; }
.jp-RenderedHTMLCommon h3 { font-size: 1.12em !important; margin: 0.95em 0 0.25em !important; }
/* the first heading in the notebook should not push a blank gap at the very top */
.jp-Notebook > .jp-Cell:first-child .jp-RenderedHTMLCommon h1 { margin-top: 0 !important; }
.jp-OutputArea, .jp-InputArea { margin: 0 !important; }

/* wrap code, no clipping */
pre, code, .highlight pre, .cm-editor, .cm-content, .jp-RenderedText pre, .jp-OutputArea-output pre {
    white-space: pre-wrap !important;
    word-break: break-word !important;
    overflow-wrap: anywhere !important;
    font-size: 9.5px !important;
    line-height: 1.35 !important;
    margin: 0 !important;
}
.jp-InputArea-editor { overflow: visible !important; }
table { font-size: 9.5px !important; }
/* shrink charts so more fit per page and pages feel connected */
img { max-width: 66% !important; height: auto !important; display: block; }
.jp-OutputArea-output { margin: 2px 0 !important; }

/* only keep charts and tables from splitting across a page; do NOT lock whole cells
   (that is what leaves big empty gaps at the bottom of pages) */
.jp-OutputArea-output img, table, .dataframe { page-break-inside: avoid !important; }
h1, h2, h3 { page-break-after: avoid !important; }

/* remove the left prompt gutter that pushes all text right */
.jp-InputPrompt, .jp-OutputPrompt { display: none !important; }
.jp-Cell { padding-left: 0 !important; padding-right: 0 !important; }
.jp-InputArea, .jp-OutputArea, .jp-Cell-inputWrapper, .jp-Cell-outputWrapper,
.jp-InputArea-editor, .jp-OutputArea-child, .jp-MarkdownOutput {
    padding-left: 0 !important; margin-left: 0 !important;
}
"""

# Step 2: HTML -> PDF via a headless browser, with the layout fixes injected.
with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page()
    page.goto(HTML.as_uri(), wait_until="networkidle")
    page.add_style_tag(content=FIX_CSS)
    page.pdf(path=str(PDF), format="A4", print_background=True,
             margin={"top": "12mm", "bottom": "12mm", "left": "12mm", "right": "12mm"})
    browser.close()

# Step 3: drop the throwaway HTML so only the notebook and PDF remain.
HTML.unlink(missing_ok=True)

print(f"wrote {PDF} ({PDF.stat().st_size // 1024} KB)")
