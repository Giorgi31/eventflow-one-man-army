"""Render report/report.md to a clearly marked working-draft PDF.

Requires reportlab 4.2.5, available in the project environment. This is an
exploration utility, not part of the model pipeline. Run from the repository
root: .venv/bin/python experiments/build_report_draft.py
"""

from __future__ import annotations

import html
import argparse
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "report" / "report.md"
OUTPUT = ROOT / "report" / "report-draft.pdf"
FINAL = False

font_pairs = [
    (Path("/System/Library/Fonts/Supplemental/Arial.ttf"), Path("/System/Library/Fonts/Supplemental/Arial Bold.ttf")),
    (Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"), Path("/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf")),
    (Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"), Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")),
]
fonts = next(((regular, bold) for regular, bold in font_pairs if regular.exists() and bold.exists()), None)
if fonts is None:
    raise FileNotFoundError("Install Arial, Liberation Sans or DejaVu Sans to render the report.")
print(f"Report font: {fonts[0]}")
pdfmetrics.registerFont(TTFont("Arial", str(fonts[0])))
pdfmetrics.registerFont(TTFont("Arial-Bold", str(fonts[1])))
pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="Arial-Bold", italic="Arial", boldItalic="Arial-Bold")

styles = getSampleStyleSheet()
body = ParagraphStyle("BodyDraft", parent=styles["BodyText"], fontName="Arial", fontSize=10.3, leading=15.3, spaceAfter=8)
title = ParagraphStyle("TitleDraft", parent=body, fontName="Arial-Bold", fontSize=24, leading=30, textColor=colors.HexColor("#142b47"), spaceAfter=18)
heading = ParagraphStyle("HeadingDraft", parent=body, fontName="Arial-Bold", fontSize=14, leading=18, textColor=colors.HexColor("#142b47"), spaceBefore=12, spaceAfter=7, keepWithNext=True)
caption = ParagraphStyle("CaptionDraft", parent=body, fontSize=8.5, leading=11, alignment=TA_CENTER, textColor=colors.HexColor("#465767"), spaceAfter=8)
cell = ParagraphStyle("CellDraft", parent=body, fontSize=8, leading=10, spaceAfter=0)
notice = ParagraphStyle("NoticeDraft", parent=body, fontName="Arial-Bold", textColor=colors.HexColor("#a53129"), fontSize=9, leading=13, spaceAfter=10)


def inline(text: str) -> str:
    """Translate the limited Markdown inline syntax used by the report."""
    text = html.escape(text.strip())
    text = re.sub(r"`([^`]+)`", r'<font name="Arial">\1</font>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*", r"<i>\1</i>", text)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", text)
    return text


def table_block(lines: list[str], width: float) -> Table:
    rows = [[item.strip() for item in line.strip().strip("|").split("|")] for line in lines]
    rows = [row for row in rows if not all(re.fullmatch(r":?-+:?", value) for value in row)]
    columns = len(rows[0])
    if any(len(row) != columns for row in rows):
        raise ValueError("Malformed Markdown table")
    content = [[Paragraph(inline(value), cell) for value in row] for row in rows]
    if columns == 4:
        widths = [width * 0.28, width * 0.16, width * 0.27, width * 0.29]
    elif columns == 2:
        widths = [width * 0.69, width * 0.31]
    else:
        widths = [width / columns] * columns
    result = Table(content, colWidths=widths, repeatRows=1, hAlign="LEFT")
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef4")),
        ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.HexColor("#8397a8")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f6f8fa")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return result


def footer(canvas, document) -> None:
    canvas.saveState()
    width, _ = A4
    canvas.setFont("Arial-Bold", 8)
    canvas.setFillColor(colors.HexColor("#a53129"))
    canvas.drawString(18 * mm, 13 * mm, "EventFlow" if FINAL else "WORKING DRAFT - NOT FOR SUBMISSION")
    canvas.setFont("Arial", 8)
    canvas.setFillColor(colors.HexColor("#465767"))
    canvas.drawRightString(width - 18 * mm, 13 * mm, str(document.page))
    canvas.restoreState()


def main() -> None:
    global OUTPUT, FINAL
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true", help="Render only after all placeholders are resolved")
    args = parser.parse_args()
    FINAL = args.final
    if FINAL:
        text = SOURCE.read_text()
        if any(phrase in text for phrase in ("PENDING", "WORKING DRAFT", "URL TO BE ADDED", "NOT READY FOR SUBMISSION")):
            raise ValueError("The report has unresolved placeholders or draft markings.")
        OUTPUT = ROOT / "report" / "report.pdf"
    lines = SOURCE.read_text().splitlines()
    document = SimpleDocTemplate(str(OUTPUT), pagesize=A4, leftMargin=19 * mm, rightMargin=19 * mm, topMargin=18 * mm, bottomMargin=20 * mm, title="EventFlow - Working Draft", author="Giorgi Kekenadze")
    story = []
    index = 0
    paragraph: list[str] = []

    def flush() -> None:
        if paragraph:
            story.append(Paragraph("<br/>".join(inline(part) for part in paragraph), body))
            paragraph.clear()

    while index < len(lines):
        line = lines[index]
        if not line.strip():
            flush()
            index += 1
            continue
        if line.startswith("# "):
            flush()
            story.append(Spacer(1, 35 * mm))
            story.append(Paragraph(inline(line[2:]), title))
        elif line.startswith("## "):
            flush()
            if line.startswith("## 1."):
                story.append(PageBreak())
            story.append(Paragraph(inline(line[3:]), heading))
        elif line.startswith("> "):
            flush()
            story.append(Paragraph(inline(line[2:]), notice))
        elif line.startswith("!["):
            flush()
            match = re.fullmatch(r"!\[([^]]+)\]\(([^)]+)\)", line.strip())
            if match is None:
                raise ValueError(f"Malformed image line: {line}")
            path = (SOURCE.parent / match.group(2)).resolve()
            img = Image(str(path), width=145 * mm, height=80 * mm, kind="proportional")
            story.append(KeepTogether([img, Paragraph(inline(match.group(1)), caption)]))
        elif line.startswith("|"):
            flush()
            block = []
            while index < len(lines) and lines[index].startswith("|"):
                block.append(lines[index])
                index += 1
            story.append(KeepTogether([table_block(block, document.width), Spacer(1, 6)]))
            continue
        else:
            paragraph.append(line.strip())
        index += 1
    flush()
    document.build(story, onFirstPage=footer, onLaterPages=footer)
    print(OUTPUT)


if __name__ == "__main__":
    main()
