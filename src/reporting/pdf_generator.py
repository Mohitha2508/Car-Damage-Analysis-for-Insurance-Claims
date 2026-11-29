"""Professional PDF claim report built with ReportLab."""
from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image as RLImage, KeepTogether, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

from config import APP, PATHS
from src.assessment.cost_estimator import DISCLAIMER as COST_DISCLAIMER, format_money
from src.reporting.report_templates import DEMO_DISCLAIMER, DISCLAIMERS
from src.utils.image_utils import thumbnail_bytes

if TYPE_CHECKING:
    from src.claims.claim_service import ClaimService

NAVY = colors.HexColor("#0B2545")
NAVY_LIGHT = colors.HexColor("#13315C")
ACCENT = colors.HexColor("#1D6FD8")
GREY_BG = colors.HexColor("#F3F5F8")
GREY_LINE = colors.HexColor("#D7DCE3")
TEXT_MUTED = colors.HexColor("#5B6573")
SEVERITY_COLOURS = {"MINOR": colors.HexColor("#2E7D32"), "MODERATE": colors.HexColor("#E68A00"),
                    "SEVERE": colors.HexColor("#C62828"), "NONE": colors.HexColor("#5B6573")}
PAGE_W, PAGE_H = A4
MARGIN = 16 * mm


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("title", parent=base["Title"], fontName="Helvetica-Bold", fontSize=17, textColor=NAVY,
                                alignment=0, spaceAfter=2),
        "subtitle": ParagraphStyle("subtitle", parent=base["Normal"], fontSize=9, textColor=TEXT_MUTED, spaceAfter=8),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName="Helvetica-Bold", fontSize=11.5, textColor=NAVY,
                             spaceBefore=10, spaceAfter=5),
        "body": ParagraphStyle("body", parent=base["Normal"], fontSize=9, leading=12.5),
        "small": ParagraphStyle("small", parent=base["Normal"], fontSize=7.6, leading=10, textColor=TEXT_MUTED),
        "cell": ParagraphStyle("cell", parent=base["Normal"], fontSize=8, leading=10),
        "cell_b": ParagraphStyle("cell_b", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8, leading=10),
        "cell_r": ParagraphStyle("cell_r", parent=base["Normal"], fontSize=8, leading=10, alignment=TA_RIGHT),
        "banner": ParagraphStyle("banner", parent=base["Normal"], fontName="Helvetica-Bold", fontSize=8.5, leading=11,
                                 textColor=colors.HexColor("#7A4B00")),
    }


def _money(value: float | None, code: str) -> str:
    # Built-in PDF fonts lack the rupee glyph, so the ISO code is used instead.
    return format_money(float(value or 0), f"{code} ")


def _num(value: float | None) -> str:
    return format_money(float(value or 0), "")


def _pdf_text(text: str | None) -> str:
    """Built-in PDF fonts have no rupee glyph; spell the currency out."""
    return (text or "").replace("₹", "INR ")


def _header_footer(claim_id: str, demo: bool):
    def draw(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(NAVY)
        canvas.rect(0, PAGE_H - 22 * mm, PAGE_W, 22 * mm, fill=1, stroke=0)
        if PATHS.logo.is_file():
            canvas.drawImage(str(PATHS.logo), MARGIN, PAGE_H - 18 * mm, 14 * mm, 14 * mm, mask="auto")
        canvas.setFillColor(colors.white)
        canvas.setFont("Helvetica-Bold", 13)
        canvas.drawString(MARGIN + 17 * mm, PAGE_H - 11 * mm, APP.name)
        canvas.setFont("Helvetica", 8)
        canvas.drawString(MARGIN + 17 * mm, PAGE_H - 15.5 * mm, APP.tagline)
        canvas.setFont("Helvetica-Bold", 9)
        canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - 11 * mm, f"Claim {claim_id}")
        canvas.setFont("Helvetica", 7.5)
        canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - 15.5 * mm, "PRELIMINARY ASSESSMENT REPORT" + (" — DEMO MODE" if demo else ""))
        canvas.setStrokeColor(GREY_LINE)
        canvas.line(MARGIN, 13 * mm, PAGE_W - MARGIN, 13 * mm)
        canvas.setFillColor(TEXT_MUTED)
        canvas.setFont("Helvetica", 7)
        canvas.drawString(MARGIN, 9 * mm, f"{APP.company} · Preliminary AI-assisted assessment — not a claim decision")
        canvas.drawRightString(PAGE_W - MARGIN, 9 * mm, f"Page {doc.page}")
        canvas.restoreState()
    return draw


def _kv_table(rows: list[tuple[str, str]], st, col_widths) -> Table:
    data = [[Paragraph(f"<b>{escape(k)}</b>", st["cell"]), Paragraph(escape(v or "—"), st["cell"])] for k, v in rows]
    t = Table(data, colWidths=col_widths)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), GREY_BG),
        ("GRID", (0, 0), (-1, -1), 0.4, GREY_LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


def _grid_table(header: list[str], rows: list[list[Any]], col_widths, st, align_right: set[int] | None = None) -> Table:
    align_right = align_right or set()
    data = [[Paragraph(f"<b>{escape(h)}</b>", ParagraphStyle("hdr", parent=st["cell_b"], textColor=colors.white)) for h in header]]
    for r in rows:
        data.append([c if not isinstance(c, str) else Paragraph(escape(c), st["cell_r"] if i in align_right else st["cell"])
                     for i, c in enumerate(r)])
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY_LIGHT),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, GREY_BG]),
        ("GRID", (0, 0), (-1, -1), 0.4, GREY_LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return t


def _image_flowable(path: Path, max_w: float, max_h: float) -> RLImage | Paragraph:
    try:
        data = thumbnail_bytes(path, 1000)
        img = RLImage(io.BytesIO(data))
        ratio = min(max_w / img.imageWidth, max_h / img.imageHeight)
        img.drawWidth, img.drawHeight = img.imageWidth * ratio, img.imageHeight * ratio
        return img
    except Exception:
        return Paragraph("<i>Image unavailable</i>", _styles()["small"])


def build_report_story(claim: dict[str, Any], service: "ClaimService") -> list:
    st = _styles()
    usable = PAGE_W - 2 * MARGIN
    demo = claim.get("detection_mode") == "demo"
    summary = claim.get("cost_summary") or {}
    code = summary.get("currency", APP.currency)
    story: list = []

    story.append(Paragraph("Vehicle Damage Inspection Report", st["title"]))
    story.append(Paragraph(f"Generated {datetime.now():%d %b %Y, %H:%M} · Claim ID {escape(claim['claim_id'])}"
                           + (" · <b>SAMPLE DATA</b>" if claim.get("is_sample") else ""), st["subtitle"]))
    if demo:
        banner = Table([[Paragraph(escape(DEMO_DISCLAIMER), st["banner"])]], colWidths=[usable])
        banner.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF4D6")),
                                    ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#E6A700")),
                                    ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
        story += [banner, Spacer(1, 6)]

    # Key facts strip
    sev = claim.get("overall_severity") or "NONE"
    num_damages = sum(len(i["damages"]) for i in claim["inspections"])
    facts = [
        ("Status", claim["status"]),
        ("Overall severity", sev),
        ("Damaged regions", str(num_damages)),
        ("Estimated total", _money(summary.get("total"), code)),
    ]
    cells = [[Paragraph(f"<font size=7 color='#5B6573'>{escape(k.upper())}</font><br/><b>{escape(v)}</b>", st["body"]) for k, v in facts]]
    strip = Table(cells, colWidths=[usable / 4] * 4)
    strip.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), GREY_BG), ("BOX", (0, 0), (-1, -1), 0.4, GREY_LINE),
        ("LINEAFTER", (0, 0), (-2, -1), 0.4, GREY_LINE), ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6), ("TEXTCOLOR", (1, 0), (1, 0), SEVERITY_COLOURS.get(sev, NAVY)),
    ]))
    story += [strip, Spacer(1, 4)]

    # Claim & vehicle
    v = claim.get("vehicle") or {}
    story.append(Paragraph("Claim &amp; Vehicle Information", st["h2"]))
    half = usable / 2 - 3
    left = _kv_table([
        ("Claim ID", claim["claim_id"]),
        ("Inspection time", (claim.get("created_at") or "").replace("T", " ")),
        ("Claimant", claim.get("claimant_name") or ""),
        ("Policy number", claim.get("policy_number") or ""),
        ("Incident date", claim.get("incident_date") or ""),
    ], st, [32 * mm, half - 32 * mm])
    right = _kv_table([
        ("Registration", v.get("registration_number") or ""),
        ("Manufacturer", v.get("manufacturer") or ""),
        ("Model", v.get("model") or ""),
        ("Year", str(v.get("manufacture_year") or "")),
        ("Colour", v.get("color") or ""),
    ], st, [28 * mm, half - 28 * mm])
    pair = Table([[left, right]], colWidths=[half + 3, half + 3])
    pair.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]))
    story.append(pair)
    if claim.get("incident_description"):
        story += [Spacer(1, 4), Paragraph(f"<b>Incident description:</b> {escape(claim['incident_description'])}", st["body"])]

    # AI summary
    story.append(Paragraph("AI Assessment Summary", st["h2"]))
    story.append(Paragraph(escape(_pdf_text(claim.get("ai_summary"))), st["body"]))
    for reason in claim.get("severity_reasons") or []:
        story.append(Paragraph(f"• {escape(_pdf_text(reason))}", st["small"]))

    # Images and detections
    for insp in claim["inspections"]:
        block = [Paragraph(f"Photo {insp['image_index']} — {escape(insp.get('original_filename') or '')} "
                           f"<font size=8 color='#5B6573'>(view: {escape(insp.get('photo_view') or 'Unknown')}, "
                           f"{'simulated demo detections' if insp['inference_mode'] == 'demo' else 'model: ' + escape(insp.get('model_name') or '')})</font>",
                           st["h2"])]
        w = usable / 2 - 4
        orig = _image_flowable(service.original_path(insp["stored_path"]), w, 62 * mm)
        ann = _image_flowable(service.annotated_path(insp["annotated_path"]), w, 62 * mm) if insp.get("annotated_path") else Paragraph("-", st["small"])
        imgs = Table([[orig, ann], [Paragraph("Original photograph", st["small"]), Paragraph("AI-annotated damage regions", st["small"])]],
                     colWidths=[usable / 2, usable / 2])
        imgs.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
        block.append(imgs)
        story.append(KeepTogether(block))
        if insp["damages"]:
            rows = []
            for d in insp["damages"]:
                conf = f"{d['confidence'] * 100:.1f}%" if d.get("confidence") is not None else "n/a (demo)"
                sev_para = Paragraph(f"<font color='{SEVERITY_COLOURS[d['severity']].hexval().replace('0x', '#')}'><b>{d['severity']}</b></font>", st["cell"])
                rows.append([str(d["region_index"]), d["class_name"], conf, f"{d['x1']},{d['y1']} – {d['x2']},{d['y2']}",
                             d.get("component") or "", sev_para])
            story.append(Spacer(1, 3))
            story.append(_grid_table(["#", "Damage type", "Confidence", "Box (x1,y1 – x2,y2)", "Inferred component", "Severity"],
                                     rows, [8 * mm, 32 * mm, 22 * mm, 38 * mm, 42 * mm, usable - 142 * mm], st))
            for d in insp["damages"]:
                reasons = " ".join(r for r in d.get("severity_reasons", [])[:-1])
                story.append(Paragraph(f"<b>#{d['region_index']} {escape(d['class_name'])}:</b> {escape(reasons)}", st["small"]))
        else:
            story.append(Paragraph("No damaged regions were detected in this photo above the confidence threshold.", st["body"]))

    # Costs
    story.append(Paragraph("Preliminary Repair Cost Breakdown", st["h2"]))
    lines = claim.get("cost_lines") or []
    if lines:
        rows = [[l.get("damage_ref") or "", l["component"], l["damage_type"], l["severity"].title(), l["action"],
                 _num(l["repair_cost"] + l["paint_cost"]), _num(l["replacement_cost"]),
                 _num(l["labour_cost"]), _num(l["line_total"])] for l in lines]
        story.append(_grid_table(["Ref", "Component", "Damage", "Severity", "Action", f"Repair + paint ({code})",
                                  f"Replace ({code})", f"Labour ({code})", f"Total ({code})"],
                                 rows, [17 * mm, 28 * mm, 21 * mm, 16 * mm, 16 * mm, 21 * mm, 18 * mm, 18 * mm, usable - 155 * mm],
                                 st, align_right={5, 6, 7, 8}))
        totals = [
            ("Subtotal", _money(summary.get("subtotal"), code)),
            (summary.get("tax_label") or "Tax", _money(summary.get("tax_amount"), code)),
            ("Estimated total", _money(summary.get("total"), code)),
        ]
        tt = Table([[Paragraph(escape(k), st["cell_r"]), Paragraph(f"<b>{escape(v)}</b>", st["cell_r"])] for k, v in totals],
                   colWidths=[usable - 45 * mm, 45 * mm])
        tt.setStyle(TableStyle([("LINEABOVE", (0, -1), (-1, -1), 0.8, NAVY), ("TOPPADDING", (0, 0), (-1, -1), 2)]))
        story += [tt, Paragraph(f"Rate card: {escape(summary.get('pricing_version') or '')}. {escape(COST_DISCLAIMER)}", st["small"])]
    else:
        story.append(Paragraph("No repair items — no damage was detected.", st["body"]))

    # Review status & history
    hist = [[(h.get("changed_at") or "").replace("T", " "), h.get("old_status") or "—", h["new_status"], h["reviewer"], h.get("notes") or ""]
            for h in claim.get("review_history", [])]
    story.append(KeepTogether([
        Paragraph("Human Review", st["h2"]),
        Paragraph(f"<b>Current status:</b> {escape(claim['status'])}", st["body"]),
        Spacer(1, 4),
        _grid_table(["Time", "From", "To", "By", "Notes"], hist, [30 * mm, 24 * mm, 24 * mm, 34 * mm, usable - 112 * mm], st),
    ]))

    # Disclaimers
    story.append(Paragraph("Important Disclaimers", st["h2"]))
    for d in ([DEMO_DISCLAIMER] if demo else []) + DISCLAIMERS:
        story.append(Paragraph(f"• {escape(d)}", st["small"]))
    return story


def generate_claim_report(claim: dict[str, Any], service: "ClaimService", out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{claim['claim_id']}_report_{datetime.now():%Y%m%d_%H%M%S_%f}.pdf"
    doc = SimpleDocTemplate(str(path), pagesize=A4, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=28 * mm,
                            bottomMargin=18 * mm, title=f"Claim report {claim['claim_id']}", author=APP.name,
                            subject="Preliminary vehicle damage assessment")
    hf = _header_footer(claim["claim_id"], claim.get("detection_mode") == "demo")
    doc.build(build_report_story(claim, service), onFirstPage=hf, onLaterPages=hf)
    return path
