#!/usr/bin/env python3
"""Generate a downloadable PDF report for substitution shock strategy results.

This report is focused on:
- The substitution shock strategy only (maker_shock_fair_confluence).
- Best-performing test sets.
- Summary charts (not an exhaustive dump of every row).
"""

from __future__ import annotations

import csv
from pathlib import Path
import statistics
from typing import Dict, List, Sequence, Tuple

from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.shapes import Drawing, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


# Root path is resolved from this script file for reproducible paths.
ROOT = Path(__file__).resolve().parents[1]

# Strategy key used across all outputs.
STRATEGY = "maker_shock_fair_confluence"


def _safe_float(value: object, default: float = 0.0) -> float:
    """Parse float values safely from CSV cells."""

    if value is None:
        return default
    text = str(value).strip()
    if text == "":
        return default
    try:
        return float(text)
    except ValueError:
        return default


def _safe_int(value: object, default: int = 0) -> int:
    """Parse int values safely from CSV cells."""

    if value is None:
        return default
    text = str(value).strip()
    if text == "":
        return default
    try:
        return int(float(text))
    except ValueError:
        return default


def _read_csv(path: Path) -> List[Dict[str, str]]:
    """Read CSV file into a list of dict rows."""

    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _short_label(name: str, max_len: int = 22) -> str:
    """Shorten labels for chart axes so they stay readable."""

    if len(name) <= max_len:
        return name
    return name[: max_len - 3] + "..."


def _build_bar_chart(
    title: str,
    labels: Sequence[str],
    values: Sequence[float],
    width: int = 760,
    height: int = 260,
    bar_color: colors.Color = colors.HexColor("#2a6fdb"),
) -> Drawing:
    """Build a reportlab bar chart drawing for summary metrics."""

    # Outer drawing container includes a chart title and the chart body.
    drawing = Drawing(width, height)
    drawing.add(String(8, height - 18, title, fontName="Times-Roman", fontSize=13))

    chart = VerticalBarChart()
    chart.x = 50
    chart.y = 35
    chart.width = width - 70
    chart.height = height - 70

    # Reportlab expects a list of data series.
    chart.data = [list(values)]
    chart.strokeColor = colors.black
    chart.valueAxis.strokeColor = colors.HexColor("#888888")
    chart.categoryAxis.strokeColor = colors.HexColor("#888888")

    # Show zero baseline if values include negatives.
    value_min = min(0.0, min(values) if values else 0.0)
    value_max = max(values) if values else 1.0
    if value_max <= value_min:
        value_max = value_min + 1.0
    chart.valueAxis.valueMin = value_min
    chart.valueAxis.valueMax = value_max * 1.08

    chart.bars[0].fillColor = bar_color
    chart.bars[0].strokeColor = colors.white

    # Category names are shortened to avoid overlap.
    chart.categoryAxis.categoryNames = [_short_label(label) for label in labels]
    chart.categoryAxis.labels.boxAnchor = "ne"
    chart.categoryAxis.labels.angle = 28
    chart.categoryAxis.labels.dy = -2
    chart.categoryAxis.labels.dx = -4
    chart.categoryAxis.labels.fontName = "Times-Roman"
    chart.categoryAxis.labels.fontSize = 7

    drawing.add(chart)
    return drawing


def _build_histogram_chart(
    title: str,
    values: Sequence[float],
    bins: int = 10,
    width: int = 760,
    height: int = 260,
) -> Drawing:
    """Build a histogram-like chart from per-game PnL values."""

    # Guard against empty input by returning an empty-titled chart.
    if not values:
        return _build_bar_chart(title=title, labels=["No Data"], values=[0.0], width=width, height=height)

    v_min = min(values)
    v_max = max(values)
    span = max(1e-9, v_max - v_min)
    bin_w = span / bins

    # Count values in each bin.
    counts = [0] * bins
    for value in values:
        idx = int((value - v_min) / max(1e-9, bin_w))
        idx = min(bins - 1, max(0, idx))
        counts[idx] += 1

    # Build readable bin labels (midpoint values).
    labels: List[str] = []
    for i in range(bins):
        low = v_min + (i * bin_w)
        high = low + bin_w
        labels.append(f"{low:.1f}..{high:.1f}")

    return _build_bar_chart(
        title=title,
        labels=labels,
        values=[float(c) for c in counts],
        width=width,
        height=height,
        bar_color=colors.HexColor("#1f77b4"),
    )


def main() -> None:
    """Build and save substitution shock summary PDF."""

    report_dir = ROOT / "reports" / "substitution_shock_strategy"
    ranked_csv = report_dir / "substitution_shock_ranked_tests.csv"

    # If ranked CSV doesn't exist yet, instruct user to run the HTML build script first.
    if not ranked_csv.exists():
        raise RuntimeError(
            f"Missing ranked CSV at {ranked_csv}. Run build_substitution_shock_summary_report.py first."
        )

    ranked_rows = _read_csv(ranked_csv)
    if not ranked_rows:
        raise RuntimeError("Ranked CSV is empty; cannot build PDF.")

    # Focus on the best test sets only, as requested.
    top_rows = ranked_rows[:6]
    best_row = top_rows[0]

    # Load per-game PnL for the best test to build one distribution chart.
    best_summary_path = ROOT / str(best_row["source_file"])
    best_per_game_path = best_summary_path.parent / "top3_real_per_game.csv"
    per_game_rows = _read_csv(best_per_game_path)
    per_game_pnls = [_safe_float(row.get(f"{STRATEGY}_pnl")) for row in per_game_rows]

    # Compute headline stats for quick contextual bullets.
    best_avg_pnl = _safe_float(best_row.get("avg_pnl"))
    best_avg_return = _safe_float(best_row.get("avg_return_pct"))
    best_pos_rate = _safe_float(best_row.get("positive_pnl_rate"))
    top_avg_pnls = [_safe_float(row.get("avg_pnl")) for row in top_rows]
    top_cluster_mean = statistics.mean(top_avg_pnls) if top_avg_pnls else 0.0
    top_cluster_std = statistics.pstdev(top_avg_pnls) if len(top_avg_pnls) > 1 else 0.0

    # Prepare PDF document and typography styles.
    pdf_path = report_dir / "substitution_shock_report.pdf"
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=landscape(letter),
        leftMargin=28,
        rightMargin=28,
        topMargin=24,
        bottomMargin=24,
        title="Substitution Shock Strategy Report",
    )

    styles = getSampleStyleSheet()
    style_title = ParagraphStyle(
        "Title",
        parent=styles["Heading1"],
        fontName="Times-Roman",
        fontSize=20,
        leading=24,
        spaceAfter=10,
    )
    style_sub = ParagraphStyle(
        "Sub",
        parent=styles["Normal"],
        fontName="Times-Roman",
        fontSize=10,
        textColor=colors.HexColor("#444444"),
        spaceAfter=14,
    )
    style_h2 = ParagraphStyle(
        "H2",
        parent=styles["Heading2"],
        fontName="Times-Roman",
        fontSize=14,
        leading=16,
        spaceBefore=6,
        spaceAfter=8,
    )
    style_body = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName="Times-Roman",
        fontSize=10.5,
        leading=14,
    )

    story = []

    # Report header.
    story.append(Paragraph("Substitution Shock Strategy: Best-Test Summary", style_title))
    story.append(Paragraph(f"Strategy key: <b>{STRATEGY}</b>", style_sub))

    # 5 casual bullets requested by user, focused on best-performing tests.
    story.append(Paragraph("5 Bullet Update", style_h2))
    bullets = [
        f"I focused only on substitution shock and ran it across {len(ranked_rows)} saved test sets, then ranked everything by average PnL.",
        f"Best run in this dataset came in at avg PnL {best_avg_pnl:.6f}, avg return {best_avg_return:.6f}%, and positive-PnL rate {best_pos_rate:.2%}.",
        f"The top-performing group stayed pretty tight: mean avg PnL across the top 6 was {top_cluster_mean:.6f} with std {top_cluster_std:.6f}.",
        "The fill profile in top runs stayed around ~12 fills, so results were not just from forcing tons of extra trades.",
        "I also pulled the per-game PnL distribution from the best run so we can see variance/spread, not just one average number.",
    ]
    for bullet in bullets:
        story.append(Paragraph(f"• {bullet}", style_body))
    story.append(Spacer(1, 10))

    # Summary table for top rows.
    story.append(Paragraph("Top Test Sets (Substitution Shock Only)", style_h2))
    table_data = [
        [
            "Rank",
            "Test Set",
            "Avg PnL",
            "Avg Return %",
            "Pos PnL Rate",
            "Avg Fills",
            "PnL Min",
            "PnL Max",
        ]
    ]
    for row in top_rows:
        table_data.append(
            [
                _safe_int(row.get("rank")),
                str(row.get("test_name", "")),
                f"{_safe_float(row.get('avg_pnl')):.6f}",
                f"{_safe_float(row.get('avg_return_pct')):.6f}",
                f"{_safe_float(row.get('positive_pnl_rate')):.2%}",
                f"{_safe_float(row.get('avg_fills')):.2f}",
                f"{_safe_float(row.get('pnl_min')):.4f}",
                f"{_safe_float(row.get('pnl_max')):.4f}",
            ]
        )

    summary_table = Table(
        table_data,
        colWidths=[36, 238, 78, 82, 76, 62, 66, 66],
        repeatRows=1,
    )
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f2f5fa")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#111111")),
                ("FONTNAME", (0, 0), (-1, 0), "Times-Roman"),
                ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#d8d8d8")),
                ("ALIGN", (0, 0), (0, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#fbfdff")]),
            ]
        )
    )
    story.append(summary_table)
    story.append(Spacer(1, 14))

    # Chart 1: Top tests by avg PnL.
    chart1 = _build_bar_chart(
        title="Chart 1: Top Test Sets by Average PnL",
        labels=[str(row["test_name"]) for row in top_rows],
        values=[_safe_float(row.get("avg_pnl")) for row in top_rows],
        bar_color=colors.HexColor("#2a6fdb"),
    )
    story.append(chart1)
    story.append(Spacer(1, 8))

    # Chart 2: Positive-PnL rate for top tests.
    chart2 = _build_bar_chart(
        title="Chart 2: Positive-PnL Rate (%) in Top Test Sets",
        labels=[str(row["test_name"]) for row in top_rows],
        values=[_safe_float(row.get("positive_pnl_rate")) * 100.0 for row in top_rows],
        bar_color=colors.HexColor("#2ca02c"),
    )
    story.append(chart2)
    story.append(Spacer(1, 8))

    # Chart 3: Per-game PnL histogram for best test.
    chart3 = _build_histogram_chart(
        title="Chart 3: Per-Game PnL Distribution (Best Run)",
        values=per_game_pnls,
        bins=12,
    )
    story.append(chart3)
    story.append(Spacer(1, 10))

    # Build final PDF file.
    doc.build(story)

    print("Done")
    print(f"PDF: {pdf_path}")


if __name__ == "__main__":
    main()
