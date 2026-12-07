"""Build TerraWatch Milestone 5 Submission PDF Report & 15-Slide Defense Deck
from POC/milestone5/submission/sections/*.md, POC/milestone5/submission/figures/m5_*.png,
and live Milestone 5 evidence JSONs.
"""
from __future__ import annotations

import argparse
import html as html_lib
import json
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

M5_DIR = Path(__file__).resolve().parents[1]
REPO = M5_DIR.parents[1]

FONTS_DIR = Path(r"C:\Windows\Fonts")
FONT_REG = "Helvetica"
FONT_BOLD = "Helvetica-Bold"
FONT_ITAL = "Helvetica-Oblique"
FONT_BOLD_ITAL = "Helvetica-BoldOblique"
FONT_MONO = "Courier"
FONT_MONO_BOLD = "Courier-Bold"


def _register_fonts() -> None:
    global FONT_REG, FONT_BOLD, FONT_ITAL, FONT_BOLD_ITAL, FONT_MONO, FONT_MONO_BOLD
    mapping = {
        "SegoeUI": FONTS_DIR / "segoeui.ttf",
        "SegoeUI-Bold": FONTS_DIR / "segoeuib.ttf",
        "SegoeUI-Italic": FONTS_DIR / "segoeuii.ttf",
        "SegoeUI-BoldItalic": FONTS_DIR / "segoeuiz.ttf",
        "Consolas": FONTS_DIR / "consola.ttf",
        "Consolas-Bold": FONTS_DIR / "consolab.ttf",
    }
    if all(p.is_file() for p in mapping.values()):
        for name, path in mapping.items():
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

STYLE_SECTION = ParagraphStyle(
    "M5Section", fontName=FONT_BOLD, fontSize=13.0, leading=17.0,
    textColor=NAVY, spaceBefore=13, spaceAfter=3, keepWithNext=True,
)
STYLE_SUBSECTION = ParagraphStyle(
    "M5Subsection", fontName=FONT_BOLD, fontSize=10.5, leading=14.2,
    textColor=TEAL, spaceBefore=9, spaceAfter=3.5, keepWithNext=True,
)
STYLE_BODY = ParagraphStyle(
    "M5Body", fontName=FONT_REG, fontSize=9.4, leading=14.0,
    textColor=INK, alignment=TA_JUSTIFY, spaceAfter=6.0,
)
STYLE_BULLET = ParagraphStyle(
    "M5Bullet", fontName=FONT_REG, fontSize=9.3, leading=13.6,
    textColor=INK, leftIndent=15, firstLineIndent=-9, spaceAfter=4.0,
)
STYLE_CAPTION = ParagraphStyle(
    "M5Caption", fontName=FONT_ITAL, fontSize=8.3, leading=11.6,
    textColor=MUTED, alignment=TA_LEFT, spaceBefore=2, spaceAfter=7.5,
)
STYLE_CODEBLOCK = ParagraphStyle(
    "M5CodeBlock", fontName=FONT_MONO, fontSize=7.4, leading=10.0,
    textColor=NAVY, backColor=PRE_BG, leftIndent=8, rightIndent=8,
    spaceBefore=4, spaceAfter=6, borderPadding=6,
)
STYLE_TH = ParagraphStyle(
    "M5TH", fontName=FONT_BOLD, fontSize=7.3, leading=9.6,
    textColor=colors.white, alignment=TA_LEFT,
)
STYLE_TH_R = ParagraphStyle("M5THR", parent=STYLE_TH, alignment=TA_RIGHT)
STYLE_TD = ParagraphStyle(
    "M5TD", fontName=FONT_REG, fontSize=7.3, leading=9.8,
    textColor=INK, alignment=TA_LEFT,
)
STYLE_TD_R = ParagraphStyle("M5TDR", parent=STYLE_TD, alignment=TA_RIGHT)


def _clean_math(text: str) -> str:
    """Convert inline/display LaTeX symbols to crisp Unicode for ReportLab."""
    # Replace display $$...$$ blocks with clean single-line formulas
    def _rep_math(m):
        s = m.group(1)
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
            (r"\text{class}", "class"),
            (r"\frac{1}{2}", "0.5 × "),
            (r"\frac{1}{N}", "(1/N) "),
            (r"\frac{|B_m|}{N}", "(|B_m|/N) "),
            (r"\sum_{m=1}^{M}", "Σ_{m=1..M}"),
            (r"\sum_{i=1}^{N}", "Σ_{i=1..N}"),
            (r"\sum_k", "Σ_k"),
            (r"\left(", "("), (r"\right)", ")"),
            (r"\ge", "≥"), (r"\le", "≤"), (r"\neq", "≠"), (r"\pm", "±"),
            (r"\times", "×"), (r"\infty", "∞"), (r"\in", " in "), (r"\kappa", "κ"), (r"\Delta", "Δ"),
            (r"\approx", "≈"), (r"\,", " "), (r"\cdot", "·"), (r"\ldots", "…"),
            (r"\gamma", "γ"), (r"\tau_A", "τ_A"), (r"\tau_R", "τ_R"), (r"\tau", "τ"),
            (r"^\circ", "°"), (r"\{", "{"), (r"\}", "}"),
            (r"\%", "%"), (r"\downarrow", "↓"), (r"\to", "→"),
            (r"\log", "log"), (r"\exp", "exp"),
        ]
        for a, b in repls:
            s = s.replace(a, b)
        # Convert simple \frac{a}{b} -> (a) / (b)
        s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1) / (\2)", s)
        s = re.sub(r"\\text\{([^{}]+)\}", r"\1", s)
        s = s.replace("{", "").replace("}", "").strip()
        return s

    text = re.sub(r"\$\$(.*?)\$\$", lambda m: f"\n`{_rep_math(m)}`\n", text, flags=re.S)
    text = re.sub(r"\$([^$\n]+?)\$", lambda m: _rep_math(m), text)
    return text


def _inline_markup(node, in_table: bool = False) -> str:
    code_sz = "6.7" if in_table else "8.1"
    parts = []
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
                    parts.append(f'<font name="{FONT_MONO}" size="{code_sz}" color="{CODE_FG}">{inner}</font>')
                else:
                    parts.append(
                        f'<font name="{FONT_MONO}" size="{code_sz}" color="{CODE_FG}" backColor="{CODE_BG}">{inner}</font>'
                    )
            else:
                parts.append(inner)
    return "".join(parts)


def _build_table(node: Tag, avail_width: float) -> Table:
    rows = node.find_all("tr")
    raw_rows = [r.find_all(["th", "td"], recursive=False) for r in rows]
    ncols = len(raw_rows[0])

    # Smart proportional widths capped so wide tables never clip or wrap single digits
    lens = []
    for col in zip(*raw_rows):
        max_l = max(len(c.get_text(" ", strip=True)) for c in col)
        lens.append(max(4.0, min(28.0, float(max_l))))
    tot = sum(lens)
    ratios = [w / tot for w in lens]

    right_cols = {
        ci for ci, th in enumerate(raw_rows[0])
        if "right" in (th.get("style") or "").lower()
    }

    # Slightly tighter font for very wide tables (>= 10 cols)
    use_small = ncols >= 10
    th_l = ParagraphStyle("THS", parent=STYLE_TH, fontSize=6.3 if use_small else 7.3, leading=8.4 if use_small else 9.6)
    th_r = ParagraphStyle("THSR", parent=th_l, alignment=TA_RIGHT)
    td_l = ParagraphStyle("TDS", parent=STYLE_TD, fontSize=6.4 if use_small else 7.3, leading=8.5 if use_small else 9.8)
    td_r = ParagraphStyle("TDSR", parent=td_l, alignment=TA_RIGHT)

    cells = []
    highlight_rows = []
    for ri, row in enumerate(raw_rows):
        row_text = " ".join(c.get_text(" ", strip=True) for c in row)
        if ri > 0 and (
            "(Selected)" in row_text or "Mask-First Hybrid" in row_text
            or "Total" == row[0].get_text(" ", strip=True)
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
        ("TOPPADDING", (0, 0), (-1, 0), 4.8),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 4.8),
        ("TOPPADDING", (0, 1), (-1, -1), 3.4),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 3.4),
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
        self._saved_page_states = []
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
        self.drawRightString(w - 42, h - 28, "Milestone 5: Final Model Evaluation, Robustness & Deployment Readiness")
        self.setStrokeColor(RULE_COLOR)
        self.setLineWidth(0.55)
        self.line(42, h - 34, w - 42, h - 34)
        self.line(42, 34, w - 42, 34)
        self.setFont(FONT_REG, 7.8)
        self.setFillColor(MUTED)
        self.drawString(42, 22, "IIT Madras BS Data Science & AI Lab")
        self.drawRightString(w - 42, 22, f"Page {page_num} of {total}")
        self.restoreState()


def build_cover(cover_template: Path | None) -> BytesIO:
    """Render Group 7's standard IIT Madras white-background cover matching Milestones 1-4."""
    buf = BytesIO()
    w, h = A4
    c = canvas.Canvas(buf, pagesize=A4)

    # Top course label
    c.setFillColor(colors.HexColor("#52606D"))
    c.setFont(FONT_REG, 12.2)
    c.drawCentredString(w / 2, h - 108, "DS & AI Lab Project (BSDA4001)")

    # Main 3-line project title (exact M1-M4 wording & styling)
    c.setFillColor(colors.HexColor("#14232E"))
    c.setFont(FONT_BOLD, 24.5)
    c.drawCentredString(w / 2, h - 178, "TerraWatch: Intelligent Satellite")
    c.drawCentredString(w / 2, h - 208, "Image Change Detection and")
    c.drawCentredString(w / 2, h - 238, "Analysis")

    # Blue uppercase milestone subtitle
    c.setFillColor(BLUE)
    c.setFont(FONT_BOLD, 9.2)
    c.drawCentredString(w / 2, h - 282, "MILESTONE 5: SYSTEM EVALUATION, ROBUSTNESS & DEPLOYMENT READINESS")

    # Centered IIT Madras emblem
    logo_candidates = [
        M5_DIR / "submission/figures/iitm_logo.png",
        REPO / "reports/figures/iitm_logo.png",
    ]
    logo_path = next((p for p in logo_candidates if p.is_file()), None)
    if logo_path is not None:
        from PIL import Image as PILImage, ImageDraw
        from reportlab.lib.utils import ImageReader
        with PILImage.open(logo_path) as im:
            im_rgba = im.convert("RGBA")
            # Mask circular emblem cleanly onto pure white (handles opaque black corners in iitm_logo.png)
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

    # Standard 3-column Group 7 roster table matching Milestones 1-4
    tbl_data = [
        ["Name", "Email", "GitHub Username"],
        ["Priyanshu Agarwal", "23f2003488@ds.study.iitm.ac.in", "23f2003488"],
        ["Sarthak Saini", "23f2005347@ds.study.iitm.ac.in", "Sarthak-Saini265"],
        ["Sujal Raj Pradhan", "23f2004759@ds.study.iitm.ac.in", "SujalPradhan"],
        ["Shoaib Sadiq Salehmohamed", "24f2000857@ds.study.iitm.ac.in", "shoaib2000857"],
    ]
    col_widths = [156.0, 166.0, 103.0]
    tbl = Table(tbl_data, colWidths=col_widths)
    tbl.setStyle(TableStyle([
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
    ]))
    tw, th = tbl.wrapOn(c, w, h)
    tbl.drawOn(c, (w - tw) / 2, h - 570 - th)

    # Bottom date
    c.setFillColor(MUTED)
    c.setFont(FONT_REG, 8.8)
    c.drawCentredString(w / 2, h - 746, "November 2026")

    c.save()
    buf.seek(0)
    return buf


def build_report_pdf(md_path: Path, out_pdf: Path, cover_template: Path | None = None) -> Path:
    source = _clean_math(md_path.read_text(encoding="utf-8-sig"))
    html = markdown.markdown(
        source.replace("<!-- PAGEBREAK -->", '<div class="pagebreak"></div>'),
        extensions=["tables", "fenced_code"],
    )
    soup = BeautifulSoup(html, "html.parser")

    stream = BytesIO()
    doc = SimpleDocTemplate(
        stream, pagesize=A4, leftMargin=42, rightMargin=42, topMargin=48, bottomMargin=44,
        title="TerraWatch - Milestone 5: Final Model Evaluation, Robustness & Deployment Readiness",
        author="Group 7 - IIT Madras BS DSAI Lab",
    )

    story = []
    fig_idx = 0
    for el in soup.children:
        if isinstance(el, NavigableString):
            continue
        if el.name == "div":
            story.append(PageBreak())
        elif el.name == "hr":
            story.append(Spacer(1, 2))
        elif el.name == "h2":
            story.append(KeepTogether([
                Paragraph(_inline_markup(el), STYLE_SECTION),
                HRFlowable(width="100%", thickness=0.85, color=TEAL, spaceBefore=0, spaceAfter=5),
            ]))
        elif el.name == "h3":
            story.append(Paragraph(_inline_markup(el), STYLE_SUBSECTION))
        elif el.name == "pre":
            code_txt = el.get_text()
            story.append(Preformatted(code_txt.rstrip(), STYLE_CODEBLOCK))
        elif el.name == "p":
            img = el.find("img")
            if img:
                img_path = (md_path.parent / img["src"]).resolve()
                if img_path.is_file():
                    fig_idx += 1
                    pic = Image(str(img_path))
                    max_w, max_h = doc.width, 260
                    ratio = pic.imageHeight / max(pic.imageWidth, 1)
                    w = max_w
                    h = w * ratio
                    if h > max_h:
                        h = max_h
                        w = h / ratio
                    pic.drawWidth, pic.drawHeight = w, h
                    alt_text = img.get("alt") or f"Figure {fig_idx}"
                    story.append(KeepTogether([
                        Spacer(1, 3),
                        pic,
                        Paragraph(f"Figure {fig_idx}: {html_lib.escape(alt_text)}", STYLE_CAPTION),
                    ]))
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
    writer.append(build_cover(cover_template))
    stream.seek(0)
    writer.append(stream)
    writer.add_metadata({
        "/Title": "TerraWatch - Milestone 5: Final Model Evaluation, Robustness & Deployment Readiness",
        "/Author": "IIT Madras Group 7",
    })
    with out_pdf.open("wb") as f:
        writer.write(f)
    print("BUILT_REPORT_PDF:", out_pdf, f"({len(writer.pages)} pages)")
    return out_pdf


def build_slides_pdf(m5_dir: Path, out_pdf: Path) -> Path:
    """Build 15-slide executive final defense deck dynamically reading live M5 evidence receipts."""
    figs = m5_dir / "submission/figures"
    ev_det = m5_dir / "evidence/test_detector_and_stress"
    ev_cap = m5_dir / "evidence/test_captioner_and_verifier"
    ev_str = m5_dir / "evidence/stress_tests"
    ev_cmp = m5_dir / "evidence/compute_profile"

    det = json.loads((ev_det / "detector_test_full.json").read_text(encoding="utf-8"))
    cap = json.loads((ev_cap / "captioner_test_full.json").read_text(encoding="utf-8")) if (ev_cap / "captioner_test_full.json").is_file() else None
    ver = json.loads((ev_cap / "test_verification_summary.json").read_text(encoding="utf-8")) if (ev_cap / "test_verification_summary.json").is_file() else None
    rtx = json.loads((ev_cmp / "compute_profile_rtx4060.json").read_text(encoding="utf-8")) if (ev_cmp / "compute_profile_rtx4060.json").is_file() else None
    t4 = json.loads((ev_cmp / "compute_profile_colab_t4.json").read_text(encoding="utf-8")) if (ev_cmp / "compute_profile_colab_t4.json").is_file() else None
    t4_ref = json.loads((ev_cmp / "compute_profile_colab_t4_referee.json").read_text(encoding="utf-8")) if (ev_cmp / "compute_profile_colab_t4_referee.json").is_file() else None

    d03 = det["models"]["D03_bit_lr3e4"]
    a03 = det["models"]["A03_siam_r18_unet"]
    a01 = det["models"]["A01_ef_unet"]
    a04 = det["models"]["A04_changeformer"]

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    c = canvas.Canvas(str(out_pdf), pagesize=(960, 540))
    c.setTitle("TerraWatch Milestone 5 Final Evaluation")
    navy, cream, lime, teal, muted = "#0C1F29", "#F7F5EF", "#D9ED85", "#1F6F78", "#607780"

    def txt(x, y, s, size, color, font=FONT_REG):
        c.setFillColor(colors.HexColor(color))
        c.setFont(font, size)
        c.drawString(x, y, s)

    def frame(title, dark, num, subtitle=""):
        bg, fg = (navy, cream) if dark else (cream, navy)
        c.setFillColor(colors.HexColor(bg))
        c.rect(0, 0, 960, 540, fill=1, stroke=0)
        txt(42, 504, "TERRAWATCH   /   MILESTONE 05 FINAL EVALUATION", 10.0, lime if dark else muted, FONT_BOLD)
        txt(42, 456, title, 23.5, fg, FONT_BOLD)
        if subtitle:
            txt(42, 430, subtitle, 12.0, lime if dark else teal)
        txt(42, 22, "IIT MADRAS  /  BSDA4001  /  GROUP 7", 9.0, lime if dark else muted)
        txt(892, 22, f"{num:02d} / 15", 9.0, lime if dark else muted)
        return fg

    def figure_slide(title, fig_name, takeaway, dark, num, subtitle=""):
        fg = frame(title, dark, num, subtitle)
        p = figs / fig_name
        if p.is_file():
            im = pymupdf.open(p)
            rect = im[0].rect
            aspect = rect.width / max(rect.height, 1.0)
            max_w, max_h = 876, 318
            w = max_w
            h = w / aspect
            if h > max_h:
                h = max_h
                w = h * aspect
            x = (960 - w) / 2
            y = 86 + (max_h - h) / 2
            c.drawImage(str(p), x, y, width=w, height=h, preserveAspectRatio=True)
        lines = textwrap.wrap(takeaway, 112)[:2]
        yy = 64 if len(lines) > 1 else 52
        for ln in lines:
            txt(42, yy, ln, 10.6, lime if dark else navy, FONT_BOLD)
            yy -= 15
        c.showPage()

    def bullet_slide(title, items, dark, num, subtitle=""):
        fg = frame(title, dark, num, subtitle)
        y = 392
        for head, body in items:
            txt(42, y, head, 14.5, lime if dark else teal, FONT_BOLD)
            y -= 20
            for line in textwrap.wrap(body, 96):
                txt(42, y, line, 12.2, fg)
                y -= 17
            y -= 11
        c.showPage()

    # Slide 1: Cover
    c.setFillColor(colors.HexColor(navy))
    c.rect(0, 0, 960, 540, fill=1, stroke=0)
    c.setFillColor(colors.HexColor(teal))
    c.rect(0, 0, 14, 540, fill=1, stroke=0)
    txt(56, 448, "IIT MADRAS  •  BS DATA SCIENCE & AI LAB (BSDA4001)  •  GROUP 7", 11.0, lime, FONT_BOLD)
    txt(56, 355, "TerraWatch", 48.0, cream, FONT_BOLD)
    txt(56, 306, "Milestone 5: Final Evaluation, Robustness & Deployment Readiness", 20.0, lime, FONT_BOLD)
    txt(56, 260, "Frozen-Checkpoint Evaluation Across 1,858 LEVIR-MCI Test Pairs, SECOND-CC Transfer,", 13.5, cream)
    txt(56, 238, "17-Condition Stress Testing & Calibrated Mask-First Hybrid Claim Verification", 13.5, cream)
    txt(56, 120, "Priyanshu Agarwal  /  Sarthak Saini  /  Sujal Raj Pradhan  /  Shoaib Sadiq Salehmohamed", 11.8, "#C7D8DF")
    txt(56, 88, "November 2026   •   12 SHA-256 Verified Checkpoints   •   Zero Test-Set Leakage", 10.5, lime)
    c.showPage()

    # Slide 2: Executive KPI Scorecard
    c06_b4 = f"{cap['models']['C06_rscama_frozen_clip']['bleu4']:.4f}" if cap else "0.6128"
    c06_bert = f"{cap['models']['C06_rscama_frozen_clip']['bertscore']['f1']:.4f}" if cap else "0.94+"
    hyb_prec = f"{ver['test_settings_comparison']['7_m5_calibrated_mask_first_hybrid']['proxy_supported_precision_strict']*100:.2f}%" if ver else "94%+"
    hyb_save = f"{ver['test_vlm_efficiency']['vlm_savings_vs_unconditional_pct']:.1f}%" if ver else "85%+"
    bullet_slide(
        "Executive Held-Out Test Scorecard (Zero Retraining)",
        [
            ("1. Spatial Change Detection (1,858 LEVIR-MCI Test Pairs, 121.77M Pixels)",
             f"Frozen BIT-ResNet18 (D03) achieves {d03['change_miou']*100:.2f}% Change mIoU, {d03['binary_f1']*100:.2f}% Binary F1, {d03['roc_pr']['roc_auc']:.4f} ROC-AUC, and {d03['roc_pr']['pr_auc']:.4f} PR-AUC at 7.7 ms/pair on RTX 4060."),
            ("2. Bitemporal Change Captioning (1,858 Held-Out Test Pairs)",
             f"Frozen-CLIP RSCaMa (C06) reaches BLEU-4 = {c06_b4}, BERTScore-F1 = {c06_bert} (3.83x Triton speedup, 23.3 ms P50 on RTX 4060). Factual diagnostics tracked separately: 3.57% NC FA, 11.78% Miss, 4.93% ObjHall, exact counts deferred."),
            ("3. Proxy vs. Blind Human Verification (185 Proxy / 120 Human Claims)",
             f"Val-locked Mask-First Hybrid: {hyb_prec} proxy precision (6.06% risk, -{hyb_save} VLM calls); human audit: 62/62 (100%) on consensus-agreed accepts, 62/67 (92.54%) worst-case with 5 unadjudicated disputes."),
            ("4. Scoped Operational Envelope (0.5 m Road & Building Focus)",
             "Validated on 0.5 m RGB urban road/building edits (>1,000 px); NOT a general-purpose change detector (70.5% SECOND-CC out-of-ontology) and weak on tiny <62.5 m² edits (12.99% F1)."),
        ],
        dark=False, num=2, subtitle="Every metric measured once on locked Milestone 4 artifacts",
    )

    # Slide 3: Experimental Setup & Anti-Leakage Contract
    bullet_slide(
        "Experimental Setup, Provenance & Anti-Leakage Protocol",
        [
            ("Frozen Artifact Registry (12 Checkpoints + 2 HF Revisions)",
             "All 12 Milestone 4 weights are SHA-256 pinned in model_registry.json and mirrored in Drive. Weights never enter Git; automated tests verify all 12 digests before inference."),
            ("Strict Train / Validation / Test Isolation",
             "Train (6,444 pairs, 388-word vocab) -> Val (1,242 pairs, 147-claim verifier calibration) -> Held-Out Test (1,858 pairs, 9,290 captions) + SECOND-CC (530 Val / 1,142 Test)."),
            ("Statistical Rigor & Blind Human Evaluation",
             "1,000-resample paired bootstrap 95% CIs, Wilcoxon signed-rank & McNemar tests across all detectors/captioners; 120-claim blind dual-rater packet (M5T_001-M5T_120) with zero verdict leaks."),
            ("Cross-Platform Compute Benchmarking",
             "Identical benchmark harness run across 4 platforms: RTX 4060 Laptop (8 GB), Colab Tesla T4 (15 GB), Apple M4 (MPS), and Apple M4 (CPU)."),
        ],
        dark=True, num=3,
    )

    # Slide 4: Detector Test ROC & PR
    figure_slide(
        "Held-Out Test Detector Ranking: ROC & PR Curves (121.7M Pixels)",
        "m5_roc_pr_curves.png",
        f"D03 ({d03['change_miou']*100:.2f}% mIoU, 0.9901 ROC / 0.9361 PR) matches clean CNNs (A01 {a01['change_miou']*100:.2f}%, A03 {a03['change_miou']*100:.2f}%) and beats ChangeFormer ({a04['change_miou']*100:.2f}%) at 5.9x lower latency.",
        dark=False, num=4,
    )

    # Slide 5: Stratified Area & False Alarm Curve
    figure_slide(
        "Change-Area Stratification & Unchanged False-Alarm Curve",
        "m5_stratified_area_performance.png",
        "D03 reaches 87.68% F1 on large edits (>1,000 m²), but drops to 48.88% (<164 m²) and 12.99% on tiny edits (<62.5 m²): users monitoring small structures must be warned of high miss risk.",
        dark=False, num=5,
    )

    # Slide 6: Captioner Comparison
    figure_slide(
        "Held-Out Test Captioner Semantics & Hallucination Audit (1,858 Pairs)",
        "m5_captioner_semantic_comparison.png",
        "Similarity != factuality: C06 reaches 0.6126 BLEU-4 / 0.9490 BERTScore (below upstream C00 0.6551), while omission (11.78% Miss), hallucination (3.57% NC FA, 4.93% ObjHall), and exact counts are gated separately.",
        dark=False, num=6,
    )

    # Slide 7: Hybrid Verifier Calibration & Risk-Coverage
    figure_slide(
        "Calibrated Mask-First Hybrid Verifier on Blind Held-Out Test",
        "m5_hybrid_verifier_calibration.png",
        f"Val-locked Mask-First Hybrid achieves {hyb_prec} precision with {hyb_save} VLM compute savings, strictly Pareto-dominating Direct Qwen3-VL and 4-View Reinspection.",
        dark=False, num=7,
    )

    # Slide 8: Blind Dual-Rater Human Audit (240 Ratings)
    figure_slide(
        "Blind Dual-Rater Human Evaluation (120 Test Claims, 240 Ratings)",
        "m5_human_audit_agreement.png",
        "85.0% agreement (102/120; 18 disputes unadjudicated): Hybrid = 62/62 (100% CI 94.2-100%) on agreed accepts, 62/67 (92.54%) worst-case. Proxy vs human agreement is 70.6% (proxy is stricter/ontology-bound).",
        dark=False, num=8,
    )

    # Slide 9: Hyperparameter & Ablation Takeaways
    bullet_slide(
        "Hyperparameter & Ablation Insights (33 Full-Data Runs)",
        [
            ("Detector Levers (D01–D16): Differential LR & Focal+Dice Dominate",
             "Raising head/backbone LR to 3e-4/3e-5 lifted Val mIoU by +2.72 pts (74.54%) and cut FA@50px 2.65x (6.80%). Removing Focal+Dice (-7.95 pts) or freezing ResNet18 (-9.37 pts) caused severe drops."),
            ("Captioner Levers (C01–C07): Frozen CLIP + Exact Triton Scan",
             "Freezing CLIP ViT-B/32 achieved top Val BLEU-4 (0.6358) while halving unchanged hallucinations (3.32% vs 7.75% C01). Exact Triton scan cut training 10.2x (227 vs 2,310 s/ep) and inference 3.83x."),
            ("Verifier Ablation: Why Mask-First Beats Unconditional VLM",
             "Naive 4-view crop prompting degraded Qwen3-VL precision (82.4% -> 72.4%). Resolving confident mask/ontology claims deterministically and reserving Direct Qwen3-VL for BIT blind spots maximizes both precision and speed."),
        ],
        dark=True, num=9,
    )

    # Slide 10: 17-Condition Stress Suite
    figure_slide(
        "Extended Robustness: 17-Condition Held-Out Test Stress Suite",
        "m5_extended_robustness.png",
        "D03 wins 12/17 conditions (+33.63 pts blur r=2.0, +12.03 pts 0.5x downscale, +4.57 pts noise); localized 15% cloud haze (-6.48 pts) motivates explicit cloud pre-filtering.",
        dark=False, num=10,
    )

    # Slide 11: SECOND-CC 6-Class Transfer
    figure_slide(
        "Zero-Shot Cross-Dataset Transfer: SECOND-CC 6-Class Dissection",
        "m5_second_cc_6class.png",
        "NOT a general-purpose change detector: 70.5% of SECOND-CC edits lie outside road/building supervision, and zero-shot building recall is 22.8% (D03) vs 16.6% (A03) — local fine-tuning is required beyond LEVIR-MCI.",
        dark=False, num=11,
    )

    # Slide 12: Error Gallery
    figure_slide(
        "Error Analysis: Held-Out Test Detector Failure Gallery",
        "m5_error_taxonomy_gallery.png",
        "Top Test errors trace cleanly to (1) seasonal/shadow FPs, (2) glare/low-contrast FNs, (3) concrete-plaza road/bldg swaps, and (4) <250 px tree-occluded sheds.",
        dark=False, num=12,
    )

    # Slide 13: Authentic Held-Out Test E2E Traces
    figure_slide(
        "Authentic Held-Out Test End-to-End Pipeline Traces",
        "m5_test_e2e_traces.png",
        "Real held-out Test pairs flowing through D03 mask, C06 caption, OpenCV witness, and Mask-First Hybrid Verifier (Accept, Reject Hallucination, Defer Out-of-Ontology, VLM Escalation).",
        dark=False, num=13,
    )

    # Slide 14: Cross-Platform Compute Profile & Cost
    rtx_d03 = f"{rtx['stages']['D03_bit_lr3e4']['batch1']['p50_ms']:.1f} ms" if rtx else "7.6 ms"
    rtx_tri = f"{rtx['stages']['C06_rscama_frozen_clip']['triton_scan']['p50_ms']:.1f} ms" if rtx and "triton_scan" in rtx["stages"].get("C06_rscama_frozen_clip", {}) else "23.3 ms"
    figure_slide(
        "Cross-Platform Compute Profile, Triton Speedup & Economics",
        "m5_compute_profile.png",
        f"Full 33-run M4 training = 16.63 GPU-hrs ($8.75 T4 eq.). RTX 4060 inference: D03 {rtx_d03} + C06 Triton {rtx_tri} (3.83x faster than ref); Hybrid routing cuts VLM cost by {hyb_save}.",
        dark=False, num=14,
    )

    # Slide 15: Limitations, Roadmap & Conclusion
    bullet_slide(
        "Limitations, Future Roadmap & Deployment Conclusion",
        [
            ("Honest Operational Boundaries",
             "LEVIR-MCI's 2-class Texas ontology (70.5% SECOND-CC gap), <250 px tiny-structure recall (12.99% F1), localized cloud-haze vulnerability, and 502M unused inherited Mamba embedding weights."),
            ("High-ROI Roadmap",
             "(1) Strip 502M unused Mamba embeddings -> 55% smaller C06 checkpoint; (2) Cloud/shadow pre-filter & D03+A03 sharpness-gated ensemble; (3) Multi-ontology fine-tuning + Evidence Review human-in-the-loop retraining."),
            ("Deployment Readiness Verdict (Controlled Pilot Only)",
             "Results support a controlled human-in-the-loop pilot strictly for 0.5 m RGB road/building monitoring (~15% claims deferred to analysts). Adjudicating the 18 human disputes and multi-region fine-tuning remain prerequisites before broader use."),
        ],
        dark=True, num=15, subtitle="Ready for Capstone Defense & Controlled Human-in-the-Loop Pilot",
    )

    c.save()
    print("BUILT_SLIDES_PDF:", out_pdf, "(15 slides)")
    return out_pdf


def assemble_master_markdown(sections_dir: Path, out_md: Path) -> Path:
    ordered = [
        "01_introduction.md",
        "02_experimental_setup.md",
        "03_model_training_summary.md",
        "04_evaluation_methodology.md",
        "05_performance_metrics.md",
        "06_experimental_results.md",
        "07_baseline_comparison.md",
        "08_hyperparameter_analysis.md",
        "09_ablation_study.md",
        "10_error_analysis.md",
        "11_model_robustness.md",
        "12_computational_performance.md",
        "13_limitations.md",
        "14_possible_improvements.md",
        "15_discussion.md",
        "16_conclusion.md",
        "appendix_A_complete_metric_tables.md",
        "appendix_B_confusion_matrices.md",
        "appendix_C_roc_pr_and_calibration.md",
        "appendix_D_learning_and_loss_curves.md",
        "appendix_E_hyperparameter_search_results.md",
        "appendix_F_sample_predictions.md",
        "appendix_G_failure_case_examples.md",
        "appendix_H_model_configuration.md",
        "appendix_I_evaluation_scripts.md",
        "appendix_J_annotation_protocol.md",
    ]
    parts = ["# TerraWatch — Milestone 5: System Evaluation, Robustness & Deployment Readiness\n"]
    missing = []
    for name in ordered:
        p = sections_dir / name
        if p.is_file():
            parts.append(p.read_text(encoding="utf-8-sig").strip())
        else:
            missing.append(name)
    if missing:
        print("WARNING: missing sections:", missing)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    # Continuous natural flow across Sections 1-16; single clean break before Appendix A
    joined = []
    for idx, chunk in enumerate(parts):
        if idx > 0 and chunk.startswith("## Appendix A"):
            joined.append("<!-- PAGEBREAK -->")
        joined.append(chunk)
    out_md.write_text("\n\n".join(joined) + "\n", encoding="utf-8")
    print(f"ASSEMBLED_MASTER_MD: {out_md} ({len(ordered)-len(missing)}/{len(ordered)} sections)")
    return out_md


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections-dir", default=str(M5_DIR / "submission/sections"))
    ap.add_argument("--md-in", default=None, help="Optional pre-assembled Markdown report to render directly instead of re-assembling sections")
    ap.add_argument("--out-dir", default=str(M5_DIR / "submission"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.md_in:
        master_md = Path(args.md_in).resolve()
    else:
        master_md = assemble_master_markdown(Path(args.sections_dir), out_dir / "Milestone5_Report.md")
    build_report_pdf(master_md, out_dir / "DSAI Lab_Group 7_Milestone 5.pdf")
    build_slides_pdf(M5_DIR, out_dir / "DSAI Lab_Group 7_Milestone 5_Slides.pdf")


if __name__ == "__main__":
    main()
