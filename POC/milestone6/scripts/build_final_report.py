"""Build TerraWatch Milestone 6 Final Project Report PDF from reports/Milestone6_Final_Report.md.

Produces:
    reports/DSAI Lab_Group 7_Milestone 6_Final_Report.pdf

Features:
    - Exact IIT Madras BS DSAI Lab (BSDA4001) Group 7 white-background cover page matching
      Milestones 1-5, with circularly masked IITM emblem and "December 2026" date.
    - Windows Segoe UI + Consolas TrueType fonts with full glyph-coverage verification.
    - Continuous natural flow across main chapters and a clean page break before Appendices.
    - Automated PyMuPDF + fontTools QA verification (page count, zero missing glyphs,
      zero raw LaTeX leaks, zero unresolved markers).
"""
from __future__ import annotations

import argparse
import html as html_lib
import re
import textwrap
from io import BytesIO
from pathlib import Path

import markdown
import pymupdf
from bs4 import BeautifulSoup, NavigableString, Tag
from pypdf import PdfWriter
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parents[2]
REPORTS_DIR = REPO / "reports"
DEFAULT_MD = REPORTS_DIR / "Milestone6_Final_Report.md"
DEFAULT_PDF = REPORTS_DIR / "DSAI Lab_Group 7_Milestone 6_Final_Report.pdf"

FONTS_DIR = Path(r"C:\Windows\Fonts")
FONT_REG = "Helvetica"
FONT_BOLD = "Helvetica-Bold"
FONT_ITAL = "Helvetica-Oblique"
FONT_BOLD_ITAL = "Helvetica-BoldOblique"
FONT_MONO = "Courier"
FONT_MONO_BOLD = "Courier-Bold"

FONT_FILES: dict[str, Path] = {
    "SegoeUI": FONTS_DIR / "segoeui.ttf",
    "SegoeUI-Bold": FONTS_DIR / "segoeuib.ttf",
    "SegoeUI-Italic": FONTS_DIR / "segoeuii.ttf",
    "SegoeUI-BoldItalic": FONTS_DIR / "segoeuiz.ttf",
    "Consolas": FONTS_DIR / "consola.ttf",
    "Consolas-Bold": FONTS_DIR / "consolab.ttf",
}


def _register_fonts() -> None:
    global FONT_REG, FONT_BOLD, FONT_ITAL, FONT_BOLD_ITAL, FONT_MONO, FONT_MONO_BOLD
    if all(p.is_file() for p in FONT_FILES.values()):
        for name, path in FONT_FILES.items():
            pdfmetrics.registerFont(TTFont(name, str(path)))
        pdfmetrics.registerFontFamily(
            "SegoeUI",
            normal="SegoeUI",
            bold="SegoeUI-Bold",
            italic="SegoeUI-Italic",
            boldItalic="SegoeUI-BoldItalic",
        )
        FONT_REG = "SegoeUI"
        FONT_BOLD = "SegoeUI-Bold"
        FONT_ITAL = "SegoeUI-Italic"
        FONT_BOLD_ITAL = "SegoeUI-BoldItalic"
        FONT_MONO = "Consolas"
        FONT_MONO_BOLD = "Consolas-Bold"


_register_fonts()

# TerraWatch Capstone Palette (matching Milestones 1-5)
NAVY = colors.HexColor("#102630")
TEAL = colors.HexColor("#1B6B74")
BLUE = colors.HexColor("#1F5FAE")
INK = colors.HexColor("#1E293B")
MUTED = colors.HexColor("#64748B")
CODE_FG = "#184E5E"
CODE_BG = "#EDF4F6"
RULE_COLOR = colors.HexColor("#D2DCE1")
ZEBRA_BG = colors.HexColor("#F7FAFB")
HIGHLIGHT_BG = colors.HexColor("#E8F4F3")
PRE_BG = colors.HexColor("#F1F5F7")
CALLOUT_BG = colors.HexColor("#F0F7F8")

STYLE_SECTION = ParagraphStyle(
    "M6Section",
    fontName=FONT_BOLD,
    fontSize=12.8,
    leading=16.8,
    textColor=NAVY,
    spaceBefore=12,
    spaceAfter=3,
    keepWithNext=True,
)
STYLE_SUBSECTION = ParagraphStyle(
    "M6Subsection",
    fontName=FONT_BOLD,
    fontSize=10.4,
    leading=14.0,
    textColor=TEAL,
    spaceBefore=8.5,
    spaceAfter=3.2,
    keepWithNext=True,
)
STYLE_SUBSUBSECTION = ParagraphStyle(
    "M6SubSubsection",
    fontName=FONT_BOLD,
    fontSize=9.6,
    leading=13.2,
    textColor=NAVY,
    spaceBefore=6.5,
    spaceAfter=2.5,
    keepWithNext=True,
)
STYLE_BODY = ParagraphStyle(
    "M6Body",
    fontName=FONT_REG,
    fontSize=9.3,
    leading=13.8,
    textColor=INK,
    alignment=TA_JUSTIFY,
    spaceAfter=5.8,
)
STYLE_CALLOUT = ParagraphStyle(
    "M6Callout",
    fontName=FONT_REG,
    fontSize=9.1,
    leading=13.5,
    textColor=NAVY,
    alignment=TA_LEFT,
    spaceBefore=2,
    spaceAfter=2,
)
STYLE_BULLET = ParagraphStyle(
    "M6Bullet",
    fontName=FONT_REG,
    fontSize=9.2,
    leading=13.4,
    textColor=INK,
    leftIndent=15,
    firstLineIndent=-9,
    spaceAfter=3.8,
)
STYLE_CAPTION = ParagraphStyle(
    "M6Caption",
    fontName=FONT_ITAL,
    fontSize=8.2,
    leading=11.4,
    textColor=MUTED,
    alignment=TA_LEFT,
    spaceBefore=2.5,
    spaceAfter=7.5,
)
STYLE_CODEBLOCK = ParagraphStyle(
    "M6CodeBlock",
    fontName=FONT_MONO,
    fontSize=7.2,
    leading=9.6,
    textColor=NAVY,
    backColor=PRE_BG,
    leftIndent=6,
    rightIndent=6,
    spaceBefore=4,
    spaceAfter=6,
    borderPadding=5.5,
)
STYLE_TH = ParagraphStyle(
    "M6TH",
    fontName=FONT_BOLD,
    fontSize=7.2,
    leading=9.4,
    textColor=colors.white,
    alignment=TA_LEFT,
)
STYLE_TH_R = ParagraphStyle("M6THR", parent=STYLE_TH, alignment=TA_RIGHT)
STYLE_TD = ParagraphStyle(
    "M6TD",
    fontName=FONT_REG,
    fontSize=7.2,
    leading=9.6,
    textColor=INK,
    alignment=TA_LEFT,
)
STYLE_TD_R = ParagraphStyle("M6TDR", parent=STYLE_TD, alignment=TA_RIGHT)


def _clean_math(text: str) -> str:
    """Convert inline and display LaTeX expressions into clean Unicode supported by Segoe UI."""

    def _rep_math(m: re.Match[str]) -> str:
        s = m.group(1)
        # Note: \infty MUST appear BEFORE \in, and \tau_A / \tau_R BEFORE \tau.
        repls = [
            (r"\text{Change mIoU}", "Change mIoU"),
            (r"\text{Precision}_{\text{accept}}", "Precision(accept)"),
            (r"\text{Risk}", "Risk"),
            (r"\text{ECE}", "ECE"),
            (r"\text{Brier}", "Brier"),
            (r"\text{acc}", "acc"),
            (r"\text{conf}", "conf"),
            (r"\text{TP}_{\text{road}}", "TP_road"),
            (r"\text{FP}_{\text{road}}", "FP_road"),
            (r"\text{FN}_{\text{road}}", "FN_road"),
            (r"\text{TP}_{\text{bldg}}", "TP_bldg"),
            (r"\text{FP}_{\text{bldg}}", "FP_bldg"),
            (r"\text{FN}_{\text{bldg}}", "FN_bldg"),
            (r"\text{Accepted \& Supported}", "Accepted & Supported"),
            (r"\text{Total Accepted}", "Total Accepted"),
            (r"\text{ ms}", " ms"),
            (r"\text{ m}", " m"),
            (r"\text{class}", "class"),
            (r"\frac{1}{2}", "0.5 × "),
            (r"\frac{1}{N}", "(1/N) "),
            (r"\frac{|B_m|}{N}", "(|B_m|/N) "),
            (r"\sum_{m=1}^{M}", "Σ_{m=1..M}"),
            (r"\sum_{i=1}^{N}", "Σ_{i=1..N}"),
            (r"\sum_k", "Σ_k"),
            (r"\left(", "("),
            (r"\right)", ")"),
            (r"\ge", "≥"),
            (r"\le", "≤"),
            (r"\neq", "≠"),
            (r"\pm", "±"),
            (r"\times", "×"),
            (r"\infty", "∞"),
            (r"\in", " in "),
            (r"\kappa", "κ"),
            (r"\Delta", "Δ"),
            (r"\approx", "≈"),
            (r"\,", " "),
            (r"\cdot", "·"),
            (r"\ldots", "…"),
            (r"\gamma", "γ"),
            (r"\tau_A", "τ_A"),
            (r"\tau_R", "τ_R"),
            (r"\tau", "τ"),
            (r"^\circ", "°"),
            (r"m^2", "m²"),
            (r"\{", "{"),
            (r"\}", "}"),
            (r"\%", "%"),
            (r"\downarrow", "↓"),
            (r"\uparrow", "↑"),
            (r"\to", "→"),
            (r"\log", "log"),
            (r"\exp", "exp"),
            ("T_1", "T1"),
            ("T_2", "T2"),
        ]
        for a, b in repls:
            s = s.replace(a, b)
        s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1) / (\2)", s)
        s = re.sub(r"\\text\{([^{}]+)\}", r"\1", s)
        s = s.replace("{", "").replace("}", "").strip()
        return s

    text = re.sub(r"\$\$(.*?)\$\$", lambda m: f"\n`{_rep_math(m)}`\n", text, flags=re.S)
    text = re.sub(r"\$([^$\n]+?)\$", lambda m: _rep_math(m), text)
    return text


def _inline_markup(node: Tag | NavigableString, in_table: bool = False) -> str:
    code_sz = "6.6" if in_table else "8.0"
    parts: list[str] = []
    for child in node.children:
        if isinstance(child, NavigableString):
            parts.append(html_lib.escape(str(child)))
        elif isinstance(child, Tag):
            inner = _inline_markup(child, in_table=in_table)
            if child.name in ("strong", "b"):
                parts.append(f"<b>{inner}</b>")
            elif child.name in ("em", "i"):
                parts.append(f"<i>{inner}</i>")
            elif child.name == "code":
                if in_table:
                    parts.append(
                        f'<font name="{FONT_MONO}" size="{code_sz}" color="{CODE_FG}">{inner}</font>'
                    )
                else:
                    parts.append(
                        f'<font name="{FONT_MONO}" size="{code_sz}" color="{CODE_FG}" backColor="{CODE_BG}">{inner}</font>'
                    )
            elif child.name == "br":
                parts.append("<br/>")
            else:
                parts.append(inner)
    return "".join(parts)


def _build_callout(node: Tag, avail_width: float) -> Table:
    inner_paras = []
    for p in node.find_all("p", recursive=False):
        inner_paras.append(Paragraph(_inline_markup(p), STYLE_CALLOUT))
    if not inner_paras:
        inner_paras.append(Paragraph(_inline_markup(node), STYLE_CALLOUT))
    tbl = Table([[inner_paras]], colWidths=[avail_width], hAlign="LEFT")
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), CALLOUT_BG),
                ("LINEBEFORE", (0, 0), (0, -1), 2.5, TEAL),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return tbl


def _build_table(node: Tag, avail_width: float) -> Table:
    rows = node.find_all("tr")
    raw_rows = [r.find_all(["th", "td"], recursive=False) for r in rows]
    ncols = len(raw_rows[0])

    lens: list[float] = []
    for col in zip(*raw_rows):
        max_l = max(len(c.get_text(" ", strip=True)) for c in col)
        lens.append(max(4.5, min(28.0, float(max_l))))
    tot = sum(lens)
    ratios = [w / tot for w in lens]

    right_cols = {
        ci
        for ci, th in enumerate(raw_rows[0])
        if "right" in (th.get("style") or "").lower()
    }

    use_small = ncols >= 9
    th_l = ParagraphStyle(
        "M6THS",
        parent=STYLE_TH,
        fontSize=6.3 if use_small else 7.2,
        leading=8.3 if use_small else 9.4,
    )
    th_r = ParagraphStyle("M6THSR", parent=th_l, alignment=TA_RIGHT)
    td_l = ParagraphStyle(
        "M6TDS",
        parent=STYLE_TD,
        fontSize=6.3 if use_small else 7.2,
        leading=8.4 if use_small else 9.6,
    )
    td_r = ParagraphStyle("M6TDSR", parent=td_l, alignment=TA_RIGHT)

    cells = []
    highlight_rows = []
    for ri, row in enumerate(raw_rows):
        row_text = " ".join(c.get_text(" ", strip=True) for c in row)
        first_cell = row[0].get_text(" ", strip=True)
        if ri > 0 and (
            "(Selected)" in row_text
            or "Mask-First Hybrid" in row_text
            or "M5 Calibrated Mask-First Hybrid" in row_text
            or first_cell in ("Total", "Pooled (All 120 Claims)")
            or "Selected Production" in row_text
        ):
            highlight_rows.append(ri)
        rendered_row = []
        for ci, cell in enumerate(row):
            is_r = ci in right_cols
            st = (th_r if is_r else th_l) if ri == 0 else (td_r if is_r else td_l)
            rendered_row.append(Paragraph(_inline_markup(cell, in_table=True), st))
        cells.append(rendered_row)

    tbl = Table(cells, colWidths=[r * avail_width for r in ratios], hAlign="LEFT", repeatRows=1)
    pad = 2.8 if use_small else 4.2
    style_cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), pad),
        ("RIGHTPADDING", (0, 0), (-1, -1), pad),
        ("TOPPADDING", (0, 0), (-1, 0), 4.6),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 4.6),
        ("TOPPADDING", (0, 1), (-1, -1), 3.3),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 3.3),
        ("LINEBELOW", (0, 0), (-1, 0), 1.0, TEAL),
        ("LINEBELOW", (0, 1), (-1, -2), 0.35, RULE_COLOR),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, NAVY),
    ]
    for ri in range(1, len(raw_rows)):
        if ri in highlight_rows:
            style_cmds.append(("BACKGROUND", (0, ri), (-1, ri), HIGHLIGHT_BG))
        elif ri % 2 == 0:
            style_cmds.append(("BACKGROUND", (0, ri), (-1, ri), ZEBRA_BG))
    tbl.setStyle(TableStyle(style_cmds))
    return tbl


class ReportCanvas(canvas.Canvas):
    def __init__(self, *args, cover_offset: int = 1, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict] = []
        self._cover_offset = cover_offset

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total = len(self._saved_page_states) + self._cover_offset
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(total)
            super().showPage()
        super().save()

    def _draw_chrome(self, total: int):
        page_num = self._pageNumber + self._cover_offset
        w, h = A4
        self.saveState()
        self.setFont(FONT_BOLD, 7.8)
        self.setFillColor(NAVY)
        self.drawString(42, h - 28, "TerraWatch  |  Group 7 (BSDA4001)")
        self.setFont(FONT_REG, 7.8)
        self.setFillColor(MUTED)
        self.drawRightString(w - 42, h - 28, "Milestone 6: Final Project Report — Deployment, Documentation & Reproducibility")
        self.setStrokeColor(RULE_COLOR)
        self.setLineWidth(0.55)
        self.line(42, h - 34, w - 42, h - 34)
        self.line(42, 34, w - 42, 34)
        self.setFont(FONT_REG, 7.8)
        self.setFillColor(MUTED)
        self.drawString(42, 22, "IIT Madras BS Data Science & AI Lab")
        self.drawRightString(w - 42, 22, f"Page {page_num} of {total}")
        self.restoreState()


def build_cover() -> BytesIO:
    """Render Group 7's exact IIT Madras white-background cover matching Milestones 1-5."""
    buf = BytesIO()
    w, h = A4
    c = canvas.Canvas(buf, pagesize=A4)

    # Top course label
    c.setFillColor(colors.HexColor("#52606D"))
    c.setFont(FONT_REG, 12.2)
    c.drawCentredString(w / 2, h - 108, "DS & AI Lab Project (BSDA4001)")

    # Main 3-line project title (exact M1-M5 wording & styling)
    c.setFillColor(colors.HexColor("#14232E"))
    c.setFont(FONT_BOLD, 24.5)
    c.drawCentredString(w / 2, h - 178, "TerraWatch: Intelligent Satellite")
    c.drawCentredString(w / 2, h - 208, "Image Change Detection and")
    c.drawCentredString(w / 2, h - 238, "Analysis")

    # Blue uppercase milestone subtitle
    c.setFillColor(BLUE)
    c.setFont(FONT_BOLD, 9.0)
    c.drawCentredString(
        w / 2,
        h - 282,
        "MILESTONE 6: FINAL PROJECT REPORT — DEPLOYMENT, DOCUMENTATION & REPRODUCIBILITY",
    )

    # Centered IIT Madras emblem (circularly masked onto pure white)
    logo_path = REPO / "reports/figures/iitm_logo.png"
    if logo_path.is_file():
        from PIL import Image as PILImage, ImageDraw
        from reportlab.lib.utils import ImageReader

        with PILImage.open(logo_path) as im:
            im_rgba = im.convert("RGBA")
            iw, ih = im_rgba.size
            mask = PILImage.new("L", (iw, ih), 0)
            draw = ImageDraw.Draw(mask)
            pad_px = max(1, int(min(iw, ih) * 0.015))
            draw.ellipse((pad_px, pad_px, iw - pad_px - 1, ih - pad_px - 1), fill=255)
            bg = PILImage.new("RGB", (iw, ih), (255, 255, 255))
            bg.paste(im_rgba.convert("RGB"), (0, 0), mask)
        logo_buf = BytesIO()
        bg.save(logo_buf, format="PNG")
        logo_buf.seek(0)
        logo_sz = 114.0
        c.drawImage(
            ImageReader(logo_buf),
            (w - logo_sz) / 2,
            h - 446,
            width=logo_sz,
            height=logo_sz,
            preserveAspectRatio=True,
        )

    # Institution lines
    c.setFillColor(colors.HexColor("#14232E"))
    c.setFont(FONT_REG, 12.5)
    c.drawCentredString(w / 2, h - 478, "Indian Institute of Technology Madras")
    c.drawCentredString(w / 2, h - 498, "BS in Data Science and Applications")

    # Spaced Group 7 header
    c.setFont(FONT_BOLD, 11.2)
    c.drawCentredString(w / 2, h - 550, "G R O U P   7")

    # Exact 3-column Group 7 roster table matching Milestones 1-5
    tbl_data = [
        ["Name", "Email", "GitHub Username"],
        ["Priyanshu Agarwal", "23f2003488@ds.study.iitm.ac.in", "23f2003488"],
        ["Sarthak Saini", "23f2005347@ds.study.iitm.ac.in", "Sarthak-Saini265"],
        ["Sujal Raj Pradhan", "23f2004759@ds.study.iitm.ac.in", "SujalPradhan"],
        ["Shoaib Sadiq Salehmohamed", "24f2000857@ds.study.iitm.ac.in", "shoaib2000857"],
    ]
    col_widths = [156.0, 166.0, 103.0]
    tbl = Table(tbl_data, colWidths=col_widths)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E6ECEF")),
                ("BACKGROUND", (0, 1), (-1, -1), colors.white),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#14232E")),
                ("FONTNAME", (0, 0), (-1, 0), FONT_BOLD),
                ("FONTNAME", (0, 1), (-1, -1), FONT_REG),
                ("FONTSIZE", (0, 0), (-1, 0), 9.0),
                ("FONTSIZE", (0, 1), (-1, -1), 8.9),
                ("ALIGN", (0, 0), (-1, -1), "LEFT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
                ("GRID", (0, 0), (-1, -1), 0.55, colors.HexColor("#B8C4CC")),
            ]
        )
    )
    tw, th = tbl.wrapOn(c, w, h)
    tbl.drawOn(c, (w - tw) / 2, h - 570 - th)

    # Bottom date
    c.setFillColor(MUTED)
    c.setFont(FONT_REG, 8.8)
    c.drawCentredString(w / 2, h - 746, "December 2026")

    c.save()
    buf.seek(0)
    return buf


def _wrap_code_text(code_txt: str, width: int = 96) -> str:
    wrapped: list[str] = []
    for line in code_txt.rstrip().splitlines():
        if len(line) <= width:
            wrapped.append(line)
        else:
            indent = len(line) - len(line.lstrip(" "))
            chunks = textwrap.wrap(
                line,
                width=width,
                subsequent_indent=" " * min(indent + 4, 16),
                break_long_words=True,
                break_on_hyphens=False,
            )
            wrapped.extend(chunks or [""])
    return "\n".join(wrapped)


def build_report_pdf(md_path: Path, out_pdf: Path) -> Path:
    source = _clean_math(md_path.read_text(encoding="utf-8-sig"))
    html = markdown.markdown(
        source.replace("<!-- PAGEBREAK -->", '<div class="pagebreak"></div>'),
        extensions=["tables", "fenced_code"],
    )
    soup = BeautifulSoup(html, "html.parser")

    stream = BytesIO()
    doc = SimpleDocTemplate(
        stream,
        pagesize=A4,
        leftMargin=42,
        rightMargin=42,
        topMargin=48,
        bottomMargin=44,
        title="TerraWatch - Milestone 6: Final Project Report",
        author="Group 7 - IIT Madras BS DSAI Lab",
    )

    story = []
    fig_idx = 0
    for el in soup.children:
        if isinstance(el, NavigableString):
            continue
        if el.name == "h1":
            # Title page already renders the document title cleanly on Page 1.
            continue
        if el.name == "div":
            story.append(PageBreak())
        elif el.name == "hr":
            story.append(Spacer(1, 3))
        elif el.name == "h2":
            story.append(
                KeepTogether(
                    [
                        Paragraph(_inline_markup(el), STYLE_SECTION),
                        HRFlowable(width="100%", thickness=0.85, color=TEAL, spaceBefore=0, spaceAfter=5),
                    ]
                )
            )
        elif el.name == "h3":
            story.append(Paragraph(_inline_markup(el), STYLE_SUBSECTION))
        elif el.name == "h4":
            story.append(Paragraph(_inline_markup(el), STYLE_SUBSUBSECTION))
        elif el.name == "blockquote":
            story.extend([Spacer(1, 2), _build_callout(el, doc.width), Spacer(1, 6)])
        elif el.name == "pre":
            code_txt = _wrap_code_text(el.get_text(), width=96)
            pre_flow = Preformatted(code_txt, STYLE_CODEBLOCK)
            if len(code_txt.splitlines()) <= 28:
                story.append(KeepTogether([pre_flow]))
            else:
                story.append(pre_flow)
        elif el.name == "p":
            img = el.find("img")
            if img:
                img_path = (md_path.parent / img["src"]).resolve()
                if img_path.is_file():
                    fig_idx += 1
                    pic = Image(str(img_path))
                    max_w, max_h = doc.width, 250
                    ratio = pic.imageHeight / max(pic.imageWidth, 1)
                    w = max_w
                    h = w * ratio
                    if h > max_h:
                        h = max_h
                        w = h / ratio
                    pic.drawWidth, pic.drawHeight = w, h
                    pic.hAlign = "CENTER"
                    alt_text = img.get("alt") or f"Figure {fig_idx}"
                    story.append(
                        KeepTogether(
                            [
                                Spacer(1, 3),
                                pic,
                                Paragraph(f"Figure {fig_idx}: {html_lib.escape(alt_text)}", STYLE_CAPTION),
                            ]
                        )
                    )
                else:
                    raise FileNotFoundError(f"Referenced figure not found: {img_path}")
            else:
                story.append(Paragraph(_inline_markup(el), STYLE_BODY))
        elif el.name == "table":
            story.extend([Spacer(1, 3), _build_table(el, doc.width), Spacer(1, 7)])
        elif el.name in ("ol", "ul"):
            for i, li in enumerate(el.find_all("li", recursive=False), 1):
                prefix = f"<b>{i}.</b> " if el.name == "ol" else '<font color="#1B6B74"><b>•</b></font> '
                story.append(Paragraph(prefix + _inline_markup(li), STYLE_BULLET))
            story.append(Spacer(1, 3))

    doc.build(story, canvasmaker=lambda *a, **kw: ReportCanvas(*a, cover_offset=1, **kw))

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    writer = PdfWriter()
    writer.append(build_cover())
    stream.seek(0)
    writer.append(stream)
    writer.add_metadata(
        {
            "/Title": "TerraWatch - Milestone 6: Final Project Report",
            "/Author": "IIT Madras BS DSAI Lab - Group 7",
            "/Subject": "Deployment, Documentation, Reproducibility & End-to-End Capstone Synthesis",
        }
    )
    with out_pdf.open("wb") as f:
        writer.write(f)
    print(f"BUILT_FINAL_REPORT_PDF: {out_pdf} ({len(writer.pages)} pages, {fig_idx} figures)")
    return out_pdf


def run_pdf_qa(pdf_path: Path) -> dict[str, object]:
    """Run PyMuPDF + fontTools QA checks for missing glyphs, LaTeX leaks, and cover integrity."""
    from fontTools.ttLib import TTFont as FTFont

    doc = pymupdf.open(str(pdf_path))
    pages_text = [page.get_text("text") for page in doc]
    full_text = "\n".join(pages_text)
    cover_text = pages_text[0] if pages_text else ""

    # Check Unicode coverage against Segoe UI and Consolas
    segoe_cmap = set(FTFont(str(FONT_FILES["SegoeUI"])).getBestCmap().keys()) if FONT_FILES["SegoeUI"].is_file() else set()
    consolas_cmap = set(FTFont(str(FONT_FILES["Consolas"])).getBestCmap().keys()) if FONT_FILES["Consolas"].is_file() else set()
    combined_cmap = segoe_cmap | consolas_cmap

    missing_glyphs: list[str] = []
    if combined_cmap:
        for ch in sorted(set(full_text)):
            if ord(ch) < 32 or ch in ("\n", "\r", "\t", " "):
                continue
            if ord(ch) not in segoe_cmap and ord(ch) not in consolas_cmap:
                missing_glyphs.append(f"U+{ord(ch):04X} ({ch})")

    latex_patterns = [
        r"\\approx",
        r"\\text\{",
        r"\\frac\{",
        r"\\tau",
        r"\\kappa",
        r"\\Delta",
        r"\\ge\b",
        r"\\le\b",
        r"\\infty",
        r"\\times",
        r"\\%",
        r"\\,",
        r"\$\$",
    ]
    latex_hits: list[str] = []
    for pat in latex_patterns:
        matches = re.findall(pat, full_text)
        if matches:
            latex_hits.append(f"{pat} ({len(matches)})")

    placeholder_patterns = [r"\bTBD\b", r"\bTODO\b", r"\bFIXME\b", r"\[placeholder\]"]
    placeholder_hits: list[str] = []
    for pat in placeholder_patterns:
        matches = re.findall(pat, full_text, flags=re.IGNORECASE)
        if matches:
            placeholder_hits.append(f"{pat} ({len(matches)})")

    cover_checks = {
        "has_title": "TerraWatch: Intelligent Satellite" in cover_text,
        "has_m6_subtitle": "MILESTONE 6: FINAL PROJECT REPORT" in cover_text,
        "has_group7": "G R O U P" in cover_text and "7" in cover_text,
        "has_shoaib_full": "Shoaib Sadiq Salehmohamed" in cover_text,
        "has_dec_2026": "December 2026" in cover_text,
    }

    report = {
        "pdf_path": str(pdf_path),
        "pages": len(doc),
        "missing_glyphs_count": len(missing_glyphs),
        "missing_glyphs": missing_glyphs,
        "latex_leaks_count": len(latex_hits),
        "latex_leaks": latex_hits,
        "placeholder_leaks_count": len(placeholder_hits),
        "placeholder_leaks": placeholder_hits,
        "cover_checks": cover_checks,
        "all_passed": (
            len(missing_glyphs) == 0
            and len(latex_hits) == 0
            and len(placeholder_hits) == 0
            and all(cover_checks.values())
        ),
    }
    doc.close()
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Build TerraWatch Milestone 6 Final Project Report PDF.")
    ap.add_argument("--md-in", default=str(DEFAULT_MD), help="Input Markdown file path")
    ap.add_argument("--pdf-out", default=str(DEFAULT_PDF), help="Output PDF file path")
    ap.add_argument("--skip-qa", action="store_true", help="Skip automated PyMuPDF + fontTools QA check")
    args = ap.parse_args()

    pdf_path = build_report_pdf(Path(args.md_in).resolve(), Path(args.pdf_out).resolve())
    if not args.skip_qa:
        qa = run_pdf_qa(pdf_path)
        print("PDF_QA_RESULT:", qa)
        if not qa["all_passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
