"""Turn the Markdown documents in docs/ into Word files.

    .venv/bin/pip install python-docx
    .venv/bin/python docs/build_docx.py

Handles the Markdown used in these documents: # headings, paragraphs, - and 1.
lists, | tables |, ![caption](image.png), **bold**, *italic*, `code`, > notes,
```code blocks```, and a cover page block at the top (lines starting with %).
"""
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

DOCS = Path(__file__).parent
FILES = ["02_Progress_Report.md", "03_Project_Report.md", "04_Explained_Simply.md", "05_Viva_Questions.md"]


def add_runs(par, text):
    """Add text with **bold**, *italic* and `code` to a paragraph."""
    for part in re.split(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)", text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            par.add_run(part[2:-2]).bold = True
        elif part.startswith("`") and part.endswith("`"):
            r = par.add_run(part[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(9.5)
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            par.add_run(part[1:-1]).italic = True
        else:
            par.add_run(part)


def table(doc, rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    cells = [r for r in cells if not all(re.fullmatch(r":?-{2,}:?", c) for c in r)]
    t = doc.add_table(rows=len(cells), cols=len(cells[0]))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, r in enumerate(cells):
        for j, c in enumerate(r[:len(cells[0])]):
            p = t.cell(i, j).paragraphs[0]
            add_runs(p, c)
            for run in p.runs:
                run.font.size = Pt(9.5)
                if i == 0:
                    run.bold = True
    doc.add_paragraph()


def convert(md_path: Path):
    doc = Document()
    st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)
    lines = md_path.read_text(encoding="utf-8").splitlines()
    i = 0
    # cover page
    cover = []
    while i < len(lines) and lines[i].startswith("%"):
        cover.append(lines[i][1:].strip()); i += 1
    if cover:
        for n, c in enumerate(cover):
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(c)
            r.bold = n < 2
            r.font.size = Pt(20 if n == 1 else 13 if n == 0 else 11.5)
            if n == 1:
                r.font.color.rgb = RGBColor(0x1F, 0x3A, 0x68)
                doc.add_paragraph()
        doc.add_page_break()
    while i < len(lines):
        line = lines[i]
        s = line.strip()
        if not s:
            i += 1; continue
        if s.startswith("```"):
            i += 1; code = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code.append(lines[i]); i += 1
            p = doc.add_paragraph(); r = p.add_run("\n".join(code)); r.font.name = "Consolas"; r.font.size = Pt(9)
            i += 1; continue
        m = re.match(r"^(#{1,4})\s+(.*)", s)
        if m:
            doc.add_heading(m.group(2).replace("**", "").replace("`", ""), level=len(m.group(1)) - (1 if len(m.group(1)) > 1 else 0))
            i += 1; continue
        if s == "---":
            doc.add_page_break(); i += 1; continue
        m = re.match(r"^!\[(.*?)\]\((.*?)\)", s)
        if m:
            img = (md_path.parent / m.group(2)).resolve()
            if img.exists():
                doc.add_picture(str(img), width=Inches(6.2))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                cap = doc.add_paragraph(); cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
                r = cap.add_run(m.group(1)); r.italic = True; r.font.size = Pt(9.5)
            else:
                print(f"  missing image: {img}", file=sys.stderr)
            i += 1; continue
        if s.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i]); i += 1
            table(doc, rows); continue
        if re.match(r"^[-*]\s+", s):
            p = doc.add_paragraph(style="List Bullet"); add_runs(p, re.sub(r"^[-*]\s+", "", s)); i += 1; continue
        if re.match(r"^\d+\.\s+", s):
            p = doc.add_paragraph(style="List Number"); add_runs(p, re.sub(r"^\d+\.\s+", "", s)); i += 1; continue
        if s.startswith(">"):
            p = doc.add_paragraph(); add_runs(p, s.lstrip("> "))
            p.paragraph_format.left_indent = Inches(0.3)
            for r in p.runs:
                r.font.color.rgb = RGBColor(0x33, 0x55, 0x77)
            i += 1; continue
        # paragraph: join following plain lines
        buf = [s]; i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r"^(#|\||!\[|[-*]\s|\d+\.\s|>|```|---)", lines[i].strip()):
            buf.append(lines[i].strip()); i += 1
        add_runs(doc.add_paragraph(), " ".join(buf))
    out = md_path.with_suffix(".docx")
    doc.save(out)
    print("wrote", out.name)


if __name__ == "__main__":
    for name in (sys.argv[1:] or FILES):
        convert(DOCS / name)
