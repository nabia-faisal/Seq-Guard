"""
Build the submission DOCX (and PDF) from docs/report/SeqGuard_Report.md.

The cover page, footer and page setup come from the department template, which
is copied and appended to rather than recreated, so the submitted document's
front matter is byte-identical to the one the course provided.

    python docs/report/build_report.py --template "path/to/CS320_Project_Report.docx"

Add --no-pdf to skip the PDF step (which drives Microsoft Word via COM and so
only works on Windows with Word installed).
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.enum.section import WD_SECTION
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

BODY_FONT = "Times New Roman"      # the template's Normal style
MONO_FONT = "Consolas"
BODY_PT = 11
TABLE_PT = 9
CODE_PT = 6.5

HEADING_PT = {1: 15, 2: 12.5, 3: 11}

# The template's own page setup is tuned for its cover page: a 0.54in top margin
# so the logo sits high. Applied to running text that reads as no margin at all,
# so the body gets its own section with conventional margins. The cover keeps
# the template's, untouched.
BODY_MARGIN = {"top": 1.0, "bottom": 1.0, "left": 1.0, "right": 1.0}   # inches


# --- low-level helpers -----------------------------------------------------

def _set_cell_border(cell, **kw):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn("w:tcBorders"))
    if borders is None:
        borders = tcPr.makeelement(qn("w:tcBorders"), {})
        tcPr.append(borders)
    for edge in ("top", "left", "bottom", "right"):
        el = borders.find(qn(f"w:{edge}"))
        if el is None:
            el = borders.makeelement(qn(f"w:{edge}"), {})
            borders.append(el)
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "4")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")


def _shade(cell, fill="EDEDED"):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = tcPr.makeelement(qn("w:shd"), {})
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def _style_run(run, *, mono=False, size=None, bold=None, italic=None):
    run.font.name = MONO_FONT if mono else BODY_FONT
    run.font.size = Pt(size if size is not None else BODY_PT)
    # east-asian font must be set too or Word substitutes
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is not None:
        rFonts.set(qn("w:eastAsia"), MONO_FONT if mono else BODY_FONT)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic


# --- inline markdown -------------------------------------------------------

_INLINE = re.compile(
    r"(\*\*.+?\*\*)"        # bold
    r"|(`[^`]+`)"           # code
    r"|(\*[^*\s][^*]*?\*)"  # italic
    r"|(\[[^\]]+\]\([^)]+\))"  # link -> text only
)


def add_inline(par, text, size=BODY_PT, bold_all=False):
    """Render markdown inline formatting into an existing paragraph."""
    pos = 0
    for m in _INLINE.finditer(text):
        if m.start() > pos:
            _style_run(par.add_run(text[pos:m.start()]), size=size, bold=bold_all)
        tok = m.group(0)
        if tok.startswith("**"):
            _style_run(par.add_run(tok[2:-2]), size=size, bold=True)
        elif tok.startswith("`"):
            _style_run(par.add_run(tok[1:-1]), mono=True, size=size - 1.5,
                       bold=bold_all)
        elif tok.startswith("["):
            label = tok[1:tok.index("]")]
            _style_run(par.add_run(label), size=size, bold=bold_all)
        else:
            _style_run(par.add_run(tok[1:-1]), size=size, italic=True,
                       bold=bold_all)
        pos = m.end()
    if pos < len(text):
        _style_run(par.add_run(text[pos:]), size=size, bold=bold_all)


# --- block parsing ---------------------------------------------------------

def parse_blocks(md):
    """Turn markdown into a flat list of (kind, payload) blocks."""
    lines = md.split("\n")
    blocks, i = [], 0
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()

        if not s:
            i += 1
            continue
        if s.startswith("<!--"):
            while i < len(lines) and "-->" not in lines[i]:
                i += 1
            i += 1
            continue
        if s == "---":
            i += 1
            continue

        if s.startswith("```"):
            i += 1
            buf = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            blocks.append(("code", buf))
            continue

        if s.startswith("#"):
            level = len(s) - len(s.lstrip("#"))
            blocks.append(("h", (min(level, 3), s.lstrip("# ").strip())))
            i += 1
            continue

        if s.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i].strip())
                i += 1
            blocks.append(("table", rows))
            continue

        if re.match(r"^[-*] ", s) or re.match(r"^\d+\. ", s):
            items = []
            while i < len(lines):
                cur = lines[i]
                cs = cur.strip()
                if re.match(r"^[-*] ", cs) or re.match(r"^\d+\. ", cs):
                    items.append(re.sub(r"^([-*]|\d+\.)\s+", "", cs))
                    i += 1
                elif cs and cur.startswith(("  ", "\t")) and items:
                    items[-1] += " " + cs          # wrapped continuation
                    i += 1
                else:
                    break
            blocks.append(("ul", items))
            continue

        # paragraph: join wrapped lines
        buf = []
        while i < len(lines):
            cs = lines[i].strip()
            if (not cs or cs.startswith(("|", "#", "```", "---"))
                    or re.match(r"^[-*] ", cs) or re.match(r"^\d+\. ", cs)):
                break
            buf.append(cs)
            i += 1
        blocks.append(("p", " ".join(buf)))
    return blocks


# --- rendering -------------------------------------------------------------

def split_row(row):
    return [c.strip() for c in row.strip().strip("|").split("|")]


def render(doc, blocks):
    for kind, payload in blocks:
        if kind == "h":
            level, text = payload
            par = doc.add_paragraph()
            par.paragraph_format.space_before = Pt(14 if level == 1 else 10)
            par.paragraph_format.space_after = Pt(4)
            par.paragraph_format.keep_with_next = True
            add_inline(par, text, size=HEADING_PT[level], bold_all=True)

        elif kind == "p":
            par = doc.add_paragraph()
            par.paragraph_format.space_after = Pt(6)
            par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            add_inline(par, payload)

        elif kind == "ul":
            for item in payload:
                par = doc.add_paragraph(style="List Paragraph")
                par.paragraph_format.space_after = Pt(3)
                par.paragraph_format.left_indent = Pt(24)
                _style_run(par.add_run("\u2022  "))
                add_inline(par, item)

        elif kind == "code":
            for line in payload:
                par = doc.add_paragraph()
                pf = par.paragraph_format
                pf.space_before = Pt(0)
                pf.space_after = Pt(0)
                pf.line_spacing = 1.0
                run = par.add_run(line if line.strip() else "\u00a0")
                _style_run(run, mono=True, size=CODE_PT)
                for t in run._element.findall(qn("w:t")):
                    t.set(qn("xml:space"), "preserve")

        elif kind == "table":
            rows = [r for r in payload if not re.match(r"^\|[\s:\-|]+\|?$", r)]
            spec = next((r for r in payload
                         if re.match(r"^\|[\s:\-|]+\|?$", r)), None)
            aligns = []
            if spec:
                for c in split_row(spec):
                    aligns.append(WD_ALIGN_PARAGRAPH.RIGHT if c.endswith(":")
                                  else WD_ALIGN_PARAGRAPH.LEFT)
            grid = [split_row(r) for r in rows]
            ncol = max(len(r) for r in grid)
            tbl = doc.add_table(rows=0, cols=ncol)
            tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
            tbl.autofit = True
            for ri, cells in enumerate(grid):
                wrow = tbl.add_row().cells
                for ci in range(ncol):
                    txt = cells[ci] if ci < len(cells) else ""
                    cell = wrow[ci]
                    _set_cell_border(cell)
                    par = cell.paragraphs[0]
                    par.paragraph_format.space_before = Pt(1)
                    par.paragraph_format.space_after = Pt(1)
                    if ri > 0 and ci < len(aligns):
                        par.alignment = aligns[ci]
                    add_inline(par, txt, size=TABLE_PT, bold_all=(ri == 0))
                    if ri == 0:
                        _shade(cell)
            sp = doc.add_paragraph()
            sp.paragraph_format.space_after = Pt(8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True,
                    help="the department's CS320_Project_Report.docx")
    ap.add_argument("--md", default="docs/report/SeqGuard_Report.md")
    ap.add_argument("--out", default="docs/report/SeqGuard_Report.docx")
    ap.add_argument("--no-pdf", action="store_true")
    a = ap.parse_args()

    md = Path(a.md).read_text(encoding="utf-8")
    m = re.search(r"^## Abstract$", md, re.M)   # line-anchored: the intro
    if m is None:                               # comment mentions the word too
        sys.exit("could not find the '## Abstract' heading in " + a.md)
    body = md[m.start():]                       # cover comes from the template

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(a.template, out)
    doc = docx.Document(str(out))

    # The body starts a new section, so it can carry its own margins without
    # disturbing the cover page's. The footer stays linked to the previous
    # section, so the running "ANN & DL / Page N" continues unchanged.
    body_sec = doc.add_section(WD_SECTION.NEW_PAGE)
    body_sec.top_margin = Inches(BODY_MARGIN["top"])
    body_sec.bottom_margin = Inches(BODY_MARGIN["bottom"])
    body_sec.left_margin = Inches(BODY_MARGIN["left"])
    body_sec.right_margin = Inches(BODY_MARGIN["right"])

    blocks = parse_blocks(body)
    render(doc, blocks)
    doc.save(str(out))
    print(f"wrote {out}  ({out.stat().st_size:,} bytes, {len(blocks)} blocks)")

    if a.no_pdf:
        return
    pdf = out.with_suffix(".pdf")
    import win32com.client
    word = win32com.client.Dispatch("Word.Application")
    word.Visible = False
    try:
        d = word.Documents.Open(str(out.resolve()))
        d.Fields.Update()                 # refresh the footer PAGE field
        d.ExportAsFixedFormat(str(pdf.resolve()), 17)   # 17 = wdExportFormatPDF
        pages = d.ComputeStatistics(2)    # 2 = wdStatisticPages
        d.Close(False)
    finally:
        word.Quit()
    print(f"wrote {pdf}  ({pdf.stat().st_size:,} bytes, {pages} pages)")


if __name__ == "__main__":
    main()
