"""
billing/generate_bill.py
Generate a formatted PDF bill from a list of priced items.
"""

import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from src.utils.helpers import (
    setup_logger, load_config, ensure_dirs,
    generate_bill_id, format_inr, round_currency,
)

logger = setup_logger("billing")

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        SimpleDocTemplate, Table, TableStyle,
        Paragraph, Spacer, HRFlowable,
    )
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False
    logger.warning("reportlab not installed – PDF generation disabled. "
                   "Run: pip install reportlab")


# ── Bill data builder ─────────────────────────────────────────────────────────

def build_bill(
    priced_items: list[dict],
    config_path: str = "config/config.yaml",
) -> dict:
    """
    Compute bill totals and metadata from priced items list.

    Each item dict must have: name, price, quantity, total.
    Returns a full bill dict ready for PDF rendering or JSON response.
    """
    cfg = load_config(config_path)
    billing_cfg = cfg["billing"]

    subtotal = round_currency(sum(i["total"] for i in priced_items))
    gst_amount = round_currency(subtotal * billing_cfg["gst_rate"])
    grand_total = round_currency(subtotal + gst_amount)

    return {
        "bill_id": generate_bill_id(),
        "timestamp": datetime.now().strftime("%d %b %Y, %I:%M %p"),
        "store": {
            "name": billing_cfg["store_name"],
            "address": billing_cfg["store_address"],
            "phone": billing_cfg["store_phone"],
            "gstin": billing_cfg["store_gstin"],
        },
        "items": priced_items,
        "subtotal": subtotal,
        "gst_rate": billing_cfg["gst_rate"],
        "gst_amount": gst_amount,
        "grand_total": grand_total,
        "currency": billing_cfg["currency"],
        "item_count": len(priced_items),
        "total_qty": sum(i.get("quantity", 1) for i in priced_items),
    }


# ── PDF generation ────────────────────────────────────────────────────────────

def generate_pdf_bill(bill: dict, output_path: str) -> str:
    """
    Render a PDF bill and save it to output_path.
    Returns the absolute path of the saved file.
    """
    if not REPORTLAB_AVAILABLE:
        raise RuntimeError("reportlab is required for PDF generation.")

    ensure_dirs(os.path.dirname(output_path))
    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=1.5 * cm,
        rightMargin=1.5 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    )

    styles = getSampleStyleSheet()
    story = []

    # ── Header ────────────────────────────────────────────────────────────────
    title_style = ParagraphStyle(
        "Title",
        parent=styles["Heading1"],
        fontSize=20,
        textColor=colors.HexColor("#1a1a2e"),
        spaceAfter=4,
        alignment=1,  # centre
    )
    sub_style = ParagraphStyle(
        "Sub",
        parent=styles["Normal"],
        fontSize=9,
        textColor=colors.HexColor("#555555"),
        alignment=1,
    )
    bold_centre = ParagraphStyle(
        "BoldCentre",
        parent=styles["Normal"],
        fontSize=9,
        fontName="Helvetica-Bold",
        alignment=1,
    )

    story.append(Paragraph(bill["store"]["name"], title_style))
    story.append(Paragraph(bill["store"]["address"], sub_style))
    story.append(Paragraph(f"📞 {bill['store']['phone']}  |  GSTIN: {bill['store']['gstin']}", sub_style))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#1a1a2e")))
    story.append(Spacer(1, 6))

    # Bill meta
    meta_data = [
        ["Bill ID:", bill["bill_id"], "Date & Time:", bill["timestamp"]],
        ["Items:", str(bill["item_count"]), "Total Qty:", str(bill["total_qty"])],
    ]
    meta_table = Table(meta_data, colWidths=[3 * cm, 6 * cm, 3 * cm, 6 * cm])
    meta_table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#333333")),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.grey))
    story.append(Spacer(1, 6))

    # ── Items table ───────────────────────────────────────────────────────────
    header = ["#", "Item", "Category", "Unit Price", "Qty", "Total"]
    rows = [header]
    for idx, item in enumerate(bill["items"], 1):
        rows.append([
            str(idx),
            item["name"],
            item.get("category", "-").replace("_", " ").title(),
            format_inr(item["price"]),
            str(item.get("quantity", 1)),
            format_inr(item["total"]),
        ])

    col_widths = [1 * cm, 6.5 * cm, 3.5 * cm, 2.5 * cm, 1.5 * cm, 2.5 * cm]
    items_table = Table(rows, colWidths=col_widths, repeatRows=1)
    items_table.setStyle(TableStyle([
        # Header row
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1a1a2e")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 9),
        ("ALIGN", (0, 0), (-1, 0), "CENTER"),
        # Data rows
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 8.5),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f7ff")]),
        ("ALIGN", (0, 1), (0, -1), "CENTER"),
        ("ALIGN", (3, 1), (5, -1), "RIGHT"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
        ("LINEBELOW", (0, 0), (-1, 0), 1, colors.HexColor("#1a1a2e")),
    ]))
    story.append(items_table)
    story.append(Spacer(1, 10))

    # ── Totals section ────────────────────────────────────────────────────────
    gst_pct = int(bill["gst_rate"] * 100)
    totals_data = [
        ["Subtotal:", format_inr(bill["subtotal"])],
        [f"GST ({gst_pct}%):", format_inr(bill["gst_amount"])],
        ["GRAND TOTAL:", format_inr(bill["grand_total"])],
    ]
    totals_table = Table(totals_data, colWidths=[13 * cm, 4 * cm])
    totals_table.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (-1, 1), "Helvetica"),
        ("FONTNAME", (0, 2), (-1, 2), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 1), 9),
        ("FONTSIZE", (0, 2), (-1, 2), 11),
        ("ALIGN", (1, 0), (1, -1), "RIGHT"),
        ("ALIGN", (0, 0), (0, -1), "RIGHT"),
        ("BACKGROUND", (0, 2), (-1, 2), colors.HexColor("#1a1a2e")),
        ("TEXTCOLOR", (0, 2), (-1, 2), colors.white),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LINEABOVE", (0, 2), (-1, 2), 1, colors.HexColor("#1a1a2e")),
    ]))
    story.append(totals_table)
    story.append(Spacer(1, 18))

    # ── Footer ────────────────────────────────────────────────────────────────
    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.grey))
    story.append(Spacer(1, 6))
    story.append(Paragraph("Thank you for shopping with us! 🛒", bold_centre))
    story.append(Paragraph("Prices are inclusive of applicable taxes as shown.", sub_style))
    story.append(Paragraph(
        "This is a computer-generated bill. No signature required.",
        sub_style,
    ))

    doc.build(story)
    logger.info(f"PDF bill saved → {output_path}")
    return os.path.abspath(output_path)


# ── Text bill (fallback) ──────────────────────────────────────────────────────

def format_text_bill(bill: dict) -> str:
    """Return a plain-text representation of the bill."""
    lines = [
        "=" * 55,
        f"  {bill['store']['name']}",
        f"  {bill['store']['address']}",
        f"  Ph: {bill['store']['phone']}",
        "=" * 55,
        f"  Bill ID : {bill['bill_id']}",
        f"  Date    : {bill['timestamp']}",
        "-" * 55,
        f"  {'#':<3} {'Item':<28} {'Qty':>3} {'Unit':>7} {'Total':>7}",
        "-" * 55,
    ]
    for idx, item in enumerate(bill["items"], 1):
        lines.append(
            f"  {idx:<3} {item['name'][:28]:<28} {item.get('quantity',1):>3} "
            f"{format_inr(item['price']):>7} {format_inr(item['total']):>7}"
        )
    lines += [
        "-" * 55,
        f"  {'Subtotal':>42} {format_inr(bill['subtotal']):>7}",
        f"  {'GST (' + str(int(bill['gst_rate']*100)) + '%)':>42} {format_inr(bill['gst_amount']):>7}",
        "=" * 55,
        f"  {'GRAND TOTAL':>42} {format_inr(bill['grand_total']):>7}",
        "=" * 55,
        "  Thank you for shopping with us! 🛒",
        "=" * 55,
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    # Smoke test
    sample_items = [
        {"name": "Whole Milk 1L",    "category": "dairy",    "price": 68.0,  "quantity": 2, "total": 136.0},
        {"name": "Chips Lays 26g",   "category": "snacks",   "price": 20.0,  "quantity": 3, "total": 60.0},
        {"name": "Eggs 12pcs",       "category": "eggs",     "price": 95.0,  "quantity": 1, "total": 95.0},
        {"name": "Basmati Rice 1kg", "category": "grains",   "price": 135.0, "quantity": 1, "total": 135.0},
    ]
    bill = build_bill(sample_items)
    print(format_text_bill(bill))

    if REPORTLAB_AVAILABLE:
        path = generate_pdf_bill(bill, "app/static/bills/test_bill.pdf")
        print(f"\nPDF saved: {path}")