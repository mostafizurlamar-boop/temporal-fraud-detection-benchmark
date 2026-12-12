"""Small dependency-free SVG charts for the reports.

The charts are written as plain SVG text so that a report can be regenerated
byte-for-byte without a plotting library. Each chart is static; the report
always carries the same numbers in a table next to it.
"""

from __future__ import annotations

import math
from html import escape

SURFACE = "#ffffff"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
# Fixed categorical order (blue, orange, aqua). Series beyond three are not supported.
SERIES_COLORS = ["#257de0", "#f47230", "#00b894"]
FONT = "font-family=\"-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif\""


def _missing(value) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value))


def _nice_ticks(maximum: float) -> list[float]:
    if maximum <= 0:
        return [0.0, 1.0]
    raw = maximum / 4.0
    magnitude = 10 ** math.floor(math.log10(raw))
    step = next(s * magnitude for s in (1, 2, 5, 10) if s * magnitude >= raw)
    if step >= 1:
        step = float(math.ceil(step))
    count = int(math.ceil(maximum / step))
    return [i * step for i in range(count + 1)]


def _marker(shape: int, x: float, y: float, color: str) -> str:
    ring = f'fill="{color}" stroke="{SURFACE}" stroke-width="2"'
    if shape == 0:
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" {ring}/>'
    if shape == 1:
        return f'<rect x="{x - 4:.1f}" y="{y - 4:.1f}" width="8" height="8" {ring}/>'
    points = f"{x:.1f},{y - 5.5:.1f} {x - 5:.1f},{y + 4:.1f} {x + 5:.1f},{y + 4:.1f}"
    return f'<polygon points="{points}" {ring}/>'


def line_chart_svg(
    x_labels: list[str],
    series: dict[str, list[float | None]],
    title: str,
    y_label: str,
    scale: str = "count",
    reference_lines: dict[str, float] | None = None,
) -> str:
    """Return an SVG line chart with one line per entry in ``series``.

    Missing values (``None`` or NaN) leave a gap in the line. ``scale`` is
    ``"count"`` (axis fitted to the data), ``"percent"`` (0-1 values shown as
    0%-100%), ``"unit"`` (0-1 values shown as decimals) or ``"decimal"``
    (axis fitted to the data, two decimal places). ``reference_lines`` maps a
    name to a value and draws each as a dashed line labelled with both.
    """
    if scale not in ("count", "percent", "unit", "decimal"):
        raise ValueError("scale must be 'count', 'percent', 'unit' or 'decimal'")
    reference_lines = reference_lines or {}
    if not 1 <= len(series) <= len(SERIES_COLORS):
        raise ValueError(f"line_chart_svg supports 1 to {len(SERIES_COLORS)} series")
    width, height = 760, 380
    left, right, top, bottom = 64, 24, 92, 48
    plot_w, plot_h = width - left - right, height - top - bottom

    values = [v for ys in series.values() for v in ys if not _missing(v)] + list(reference_lines.values())
    if scale in ("percent", "unit"):
        ticks = [0.0, 0.25, 0.5, 0.75, 1.0]
    else:
        ticks = _nice_ticks(max(values) if values else 1.0)
    y_max = ticks[-1]

    n = len(x_labels)

    def x_at(i: int) -> float:
        return left + (plot_w * (i + 0.5) / n if n else 0)

    def y_at(v: float) -> float:
        return top + plot_h * (1 - v / y_max)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
        f'height="{height}" role="img" aria-label="{escape(title)}">',
        f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>',
        f'<text x="{left}" y="24" {FONT} font-size="15" font-weight="600" fill="{TEXT_PRIMARY}">{escape(title)}</text>',
    ]

    # Legend: one row under the title, omitted for a single series. Marker shape repeats the
    # identity carried by colour.
    legend_x = float(left)
    for index, name in enumerate(series if len(series) > 1 else []):
        color = SERIES_COLORS[index]
        parts.append(
            f'<line x1="{legend_x:.1f}" y1="48" x2="{legend_x + 22:.1f}" y2="48" stroke="{color}" '
            'stroke-width="2" stroke-linecap="round"/>'
        )
        parts.append(_marker(index, legend_x + 11, 48, color))
        parts.append(
            f'<text x="{legend_x + 30:.1f}" y="52" {FONT} font-size="12" fill="{TEXT_PRIMARY}">{escape(name)}</text>'
        )
        legend_x += 30 + 6.6 * len(name) + 24

    for tick in ticks:
        y = y_at(tick)
        label = {"percent": f"{tick:.0%}", "count": f"{tick:,.0f}"}.get(scale, f"{tick:.2f}")
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(
            f'<text x="{left - 8}" y="{y + 4:.1f}" {FONT} font-size="11" text-anchor="end" '
            f'fill="{TEXT_SECONDARY}">{label}</text>'
        )
    parts.append(
        f'<text x="{left}" y="{top - 10}" {FONT} font-size="11" fill="{TEXT_SECONDARY}">{escape(y_label)}</text>'
    )

    for name, value in reference_lines.items():
        y = y_at(value)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" stroke="{TEXT_SECONDARY}" '
            'stroke-width="1.5" stroke-dasharray="6 4"/>'
        )
        parts.append(
            f'<text x="{width - right}" y="{y - 5:.1f}" {FONT} font-size="11" text-anchor="end" '
            f'fill="{TEXT_SECONDARY}">{escape(name)} ({value:g})</text>'
        )

    every = max(1, math.ceil(n / 12))
    for i, label in enumerate(x_labels):
        if i % every == 0:
            parts.append(
                f'<text x="{x_at(i):.1f}" y="{height - bottom + 20}" {FONT} font-size="11" text-anchor="middle" '
                f'fill="{TEXT_SECONDARY}">{escape(str(label))}</text>'
            )

    for index, ys in enumerate(series.values()):
        color = SERIES_COLORS[index]
        segment: list[str] = []
        segments: list[list[str]] = []
        for i, value in enumerate(ys):
            if _missing(value):
                if segment:
                    segments.append(segment)
                segment = []
            else:
                segment.append(f"{x_at(i):.1f},{y_at(value):.1f}")
        if segment:
            segments.append(segment)
        for points in segments:
            if len(points) > 1:
                parts.append(
                    f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2" '
                    'stroke-linejoin="round" stroke-linecap="round"/>'
                )
        for i, value in enumerate(ys):
            if not _missing(value):
                parts.append(_marker(index, x_at(i), y_at(value), color))

    parts.append("</svg>")
    return "\n".join(parts) + "\n"
