"""PDF report generation for Credit Card Fraud Detection."""

from datetime import datetime
import io
from typing import Any

try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False


def generate_transaction_pdf(
    report_title: str,
    transactions: list[dict[str, Any]],
    summary: dict[str, Any],
    model_metrics: dict[str, Any],
    generated_by: str = "Analyst",
) -> bytes:
    """Build a formatted PDF report using ReportLab when available, or a built-in PDF writer."""
    if HAS_REPORTLAB:
        return _build_reportlab_pdf(report_title, transactions, summary, model_metrics, generated_by)
    return _build_fallback_pdf(report_title, transactions, summary, model_metrics, generated_by)


def _build_reportlab_pdf(
    report_title: str,
    transactions: list[dict[str, Any]],
    summary: dict[str, Any],
    model_metrics: dict[str, Any],
    generated_by: str,
) -> bytes:
    """Create a styled multi-page PDF report using ReportLab."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36,
    )
    styles = getSampleStyleSheet()
    small_style = styles["Normal"].clone("SmallCell", fontSize=8.5, leading=10)
    elements = []

    navy = colors.HexColor("#0f2544")
    blue = colors.HexColor("#1d63dc")
    light_blue = colors.HexColor("#eaf2ff")
    border_blue = colors.HexColor("#d9e6fa")

    elements.append(Paragraph(f"<b>Credit Card Fraud Detection — {report_title}</b>", styles["Title"]))
    elements.append(
        Paragraph(
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} &nbsp;|&nbsp; By: {generated_by}",
            styles["Normal"],
        )
    )
    elements.append(Spacer(1, 12))

    # Executive Summary Table
    summary_data = [
        ["Total Transactions", "Genuine", "Fraudulent", "Fraud Rate", "Total Volume", "Flagged Volume"],
        [
            str(summary.get("total_count", 0)),
            str(summary.get("genuine_count", 0)),
            str(summary.get("fraud_count", 0)),
            f"{summary.get('fraud_rate', 0.0):.2f}%",
            f"${summary.get('total_amount', 0.0):,.2f}",
            f"${summary.get('fraud_amount', 0.0):,.2f}",
        ],
    ]
    summary_table = Table(summary_data, colWidths=[90, 75, 75, 75, 110, 110])
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), blue),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("BACKGROUND", (0, 1), (-1, 1), light_blue),
                ("TEXTCOLOR", (0, 1), (-1, 1), navy),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("GRID", (0, 0), (-1, -1), 0.5, border_blue),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(summary_table)
    elements.append(Spacer(1, 12))

    # ML Model Performance Block
    selected = model_metrics.get("selected_model")
    m_stats = (model_metrics.get("models") or {}).get(selected or "", {})
    if selected and m_stats:
        elements.append(Paragraph("<b>Machine Learning Model Evaluation</b>", styles["Heading3"]))
        model_data = [
            ["Active Model", "Dataset", "Precision", "Recall", "F1-Score", "ROC-AUC"],
            [
                selected,
                Paragraph(str(model_metrics.get("dataset_source", "")), small_style),
                f"{m_stats.get('precision', 0) * 100:.1f}%",
                f"{m_stats.get('recall', 0) * 100:.1f}%",
                f"{m_stats.get('f1_score', 0) * 100:.1f}%",
                f"{m_stats.get('roc_auc', 0) * 100:.1f}%",
            ],
        ]
        m_table = Table(model_data, colWidths=[95, 145, 70, 70, 75, 80])
        m_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), light_blue),
                    ("TEXTCOLOR", (0, 0), (-1, -1), navy),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("ALIGN", (2, 0), (-1, -1), "CENTER"),
                    ("GRID", (0, 0), (-1, -1), 0.5, border_blue),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        elements.append(m_table)
        elements.append(Spacer(1, 14))

    # Transactions Table
    elements.append(Paragraph(f"<b>Transactions ({len(transactions)} records)</b>", styles["Heading3"]))
    table_rows = [["Transaction ID", "Amount", "Date & Time", "Prediction", "Risk", "Fraud %", "Alert Status"]]
    for t in transactions[:250]:
        table_rows.append(
            [
                str(t.get("transaction_id", ""))[:22],
                f"${float(t.get('amount', 0)):,.2f}",
                str(t.get("created_at", ""))[:19],
                str(t.get("prediction", "")),
                str(t.get("risk_level", "")),
                f"{float(t.get('fraud_probability', 0)):.1f}%",
                str(t.get("alert_status", "None")),
            ]
        )

    # Highlight fraudulent predictions in red
    fraud_styles = [
        ("TEXTCOLOR", (3, i), (3, i), colors.HexColor("#b42318"))
        for i, row in enumerate(table_rows[1:], start=1)
        if row[3] == "Fraudulent"
    ]
    if len(transactions) > 250:
        elements.append(
            Paragraph(f"Showing the 250 most recent of {len(transactions)} records.", small_style)
        )

    tx_table = Table(table_rows, colWidths=[105, 65, 95, 70, 50, 55, 95], repeatRows=1)
    tx_table.setStyle(
        TableStyle(
            fraud_styles
            + [
                ("BACKGROUND", (0, 0), (-1, 0), navy),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7faff")]),
                ("GRID", (0, 0), (-1, -1), 0.4, border_blue),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    elements.append(tx_table)

    def _draw_footer(canvas, doc_ref):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#526580"))
        canvas.drawString(36, 20, "Credit Card Fraud Detection - Confidential")
        canvas.drawRightString(letter[0] - 36, 20, f"Page {doc_ref.page}")
        canvas.restoreState()

    doc.build(elements, onFirstPage=_draw_footer, onLaterPages=_draw_footer)
    return buffer.getvalue()


def _pdf_escape(text: str) -> str:
    """Escape text for PDF literal string operators."""
    safe = text.encode("latin-1", errors="replace").decode("latin-1")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_fallback_pdf(
    report_title: str,
    transactions: list[dict[str, Any]],
    summary: dict[str, Any],
    model_metrics: dict[str, Any],
    generated_by: str,
) -> bytes:
    """Zero-dependency valid multi-page PDF 1.4 writer when ReportLab is not installed."""
    lines: list[tuple[str, bool]] = [
        (f"Credit Card Fraud Detection - {report_title}", True),
        (f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | By: {generated_by}", False),
        ("", False),
        ("EXECUTIVE SUMMARY", True),
        (
            f"Total: {summary.get('total_count', 0)}  |  Genuine: {summary.get('genuine_count', 0)}  |  "
            f"Fraudulent: {summary.get('fraud_count', 0)}  |  Fraud Rate: {summary.get('fraud_rate', 0.0):.2f}%",
            False,
        ),
        (
            f"Total Volume: ${summary.get('total_amount', 0.0):,.2f}  |  "
            f"Flagged Volume: ${summary.get('fraud_amount', 0.0):,.2f}",
            False,
        ),
    ]

    selected = model_metrics.get("selected_model")
    m_stats = (model_metrics.get("models") or {}).get(selected or "", {})
    if selected and m_stats:
        lines.append(("", False))
        lines.append((f"ML MODEL ({selected})", True))
        lines.append(
            (
                f"Precision: {m_stats.get('precision', 0)*100:.1f}% | "
                f"Recall: {m_stats.get('recall', 0)*100:.1f}% | "
                f"F1: {m_stats.get('f1_score', 0)*100:.1f}% | "
                f"ROC-AUC: {m_stats.get('roc_auc', 0)*100:.1f}%",
                False,
            )
        )

    lines.append(("", False))
    lines.append((f"TRANSACTIONS ({len(transactions)} records)", True))
    lines.append(
        (
            f"{'Transaction ID':<20} {'Amount':>10}  {'Date/Time':<19} {'Result':<11} {'Risk':<7} {'Prob%':>6}",
            True,
        )
    )
    lines.append(("-" * 82, False))

    for t in transactions[:250]:
        lines.append(
            (
                f"{str(t.get('transaction_id', ''))[:20]:<20} "
                f"${float(t.get('amount', 0)):>9,.2f}  "
                f"{str(t.get('created_at', ''))[:19]:<19} "
                f"{str(t.get('prediction', '')):<11} "
                f"{str(t.get('risk_level', '')):<7} "
                f"{float(t.get('fraud_probability', 0)):>5.1f}%",
                False,
            )
        )

    # Paginate into 48 lines per Letter page
    page_size = 48
    pages = [lines[i : i + page_size] for i in range(0, len(lines), page_size)] or [[("No records", False)]]

    objects: list[bytes] = []
    # 1: Catalog, 2: Pages, 3: F1 Regular, 4: F2 Bold
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")

    page_obj_ids = []
    next_id = 5
    page_entries: list[tuple[int, int, bytes]] = []
    for page_lines in pages:
        content_ops = ["BT", "/F2 11 Tf", "40 755 Td"]
        y_step = -14
        for idx, (text, is_bold) in enumerate(page_lines):
            font_tag = "/F2" if is_bold else "/F1"
            font_sz = 12 if (idx == 0 and page_lines is pages[0]) else 9
            if idx > 0:
                content_ops.append(f"0 {y_step} Td")
            content_ops.append(f"{font_tag} {font_sz} Tf")
            content_ops.append(f"({_pdf_escape(text)}) Tj")
        content_ops.append("ET")
        stream_bytes = "\n".join(content_ops).encode("latin-1")

        page_id = next_id
        content_id = next_id + 1
        next_id += 2
        page_obj_ids.append(page_id)
        page_entries.append((page_id, content_id, stream_bytes))

    kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objects.append(f"2 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {len(page_obj_ids)} >>\nendobj\n".encode("ascii"))
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>\nendobj\n")
    objects.append(b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Courier-Bold >>\nendobj\n")

    for page_id, content_id, stream_bytes in page_entries:
        objects.append(
            f"{page_id} 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {content_id} 0 R >>\nendobj\n".encode("ascii")
        )
        objects.append(
            f"{content_id} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream\nendobj\n"
        )

    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(out.tell())
        out.write(obj)

    xref_pos = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.write(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.write(f"{off:010d} 00000 n \n".encode("ascii"))
    out.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return out.getvalue()

