"""Pure-Python publication-quality vector SVG chart generators for Phase 8A.

Zero external plotting dependencies required (`matplotlib`/`seaborn` not installed in `.venv`).
Produces deterministic, crisp, accessible SVG charts with titles, subtitles, axis labels,
units, legends, sample denominators, and 95% bootstrap confidence interval error bars.
"""

from __future__ import annotations

from collections.abc import Sequence
from html import escape
from pathlib import Path

PALETTE = ("#1d4ed8", "#0f766e", "#d97706", "#b91c1c", "#6d28d9", "#475569")
FONT = "Inter, Segoe UI, Arial, sans-serif"


def _svg_open(width: int, height: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-label="{escape(title)}">',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="68" y="34" font-family="{FONT}" font-size="18" font-weight="700" '
        f'fill="#0f172a">{escape(title)}</text>',
        f'<text x="68" y="54" font-family="{FONT}" font-size="12" fill="#475569">'
        f"{escape(subtitle)}</text>",
    ]


def _write_svg(path: Path, lines: Sequence[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n</svg>\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return str(path)


def render_bar_chart(
    output_path: Path,
    title: str,
    subtitle: str,
    categories: Sequence[str],
    values: Sequence[float],
    y_label: str,
    y_min: float = 0.0,
    y_max: float = 1.0,
    colors: Sequence[str] | None = None,
    ci_lows: Sequence[float | None] | None = None,
    ci_highs: Sequence[float | None] | None = None,
    value_fmt: str = ".4f",
) -> str:
    """Render a crisp single-series vertical bar chart with optional 95% CI whiskers."""
    w, h = 760, 440
    pl, pr, pt, pb = 78, 36, 78, 86
    pw, ph = w - pl - pr, h - pt - pb
    span = max(1e-9, y_max - y_min)
    lines = _svg_open(w, h, title, subtitle)

    # Horizontal gridlines & Y ticks
    for i in range(6):
        tv = y_min + span * i / 5.0
        yy = pt + ph - (tv - y_min) / span * ph
        lines.append(
            f'<line x1="{pl}" y1="{yy:.1f}" x2="{w - pr}" y2="{yy:.1f}" stroke="#e2e8f0"/>'
        )
        lines.append(
            f'<text x="{pl - 10}" y="{yy + 4:.1f}" text-anchor="end" font-family="{FONT}" '
            f'font-size="11" fill="#475569">{tv:.2f}</text>'
        )

    lines.append(f'<line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pt + ph}" stroke="#334155"/>')
    lines.append(f'<line x1="{pl}" y1="{pt + ph}" x2="{w - pr}" y2="{pt + ph}" stroke="#334155"/>')
    lines.append(
        f'<text x="20" y="{pt + ph / 2:.1f}" transform="rotate(-90 20 {pt + ph / 2:.1f})" '
        f'text-anchor="middle" font-family="{FONT}" font-size="12" fill="#334155">'
        f"{escape(y_label)}</text>"
    )

    n = max(1, len(categories))
    slot = pw / n
    bw = min(92.0, slot * 0.56)
    for idx, (cat, val) in enumerate(zip(categories, values, strict=True)):
        cx = pl + slot * (idx + 0.5)
        col = colors[idx % len(colors)] if colors else PALETTE[idx % len(PALETTE)]
        top_y = pt + ph - max(0.0, min(1.0, (val - y_min) / span)) * ph
        bh = pt + ph - top_y
        lines.append(
            f'<rect x="{cx - bw / 2:.1f}" y="{top_y:.1f}" width="{bw:.1f}" '
            f'height="{max(0.0, bh):.1f}" rx="4" fill="{col}" opacity="0.92"/>'
        )
        label_y = top_y - 8
        if ci_lows and ci_highs and ci_lows[idx] is not None and ci_highs[idx] is not None:
            ylo = pt + ph - (float(ci_lows[idx]) - y_min) / span * ph
            yhi = pt + ph - (float(ci_highs[idx]) - y_min) / span * ph
            lines.append(
                f'<line x1="{cx:.1f}" y1="{yhi:.1f}" x2="{cx:.1f}" y2="{ylo:.1f}" '
                'stroke="#0f172a" stroke-width="1.8"/>'
            )
            lines.append(
                f'<line x1="{cx - 7:.1f}" y1="{yhi:.1f}" x2="{cx + 7:.1f}" y2="{yhi:.1f}" '
                'stroke="#0f172a" stroke-width="1.8"/>'
            )
            lines.append(
                f'<line x1="{cx - 7:.1f}" y1="{ylo:.1f}" x2="{cx + 7:.1f}" y2="{ylo:.1f}" '
                'stroke="#0f172a" stroke-width="1.8"/>'
            )
            label_y = yhi - 8
        lines.append(
            f'<text x="{cx:.1f}" y="{max(pt + 10, label_y):.1f}" text-anchor="middle" '
            f'font-family="{FONT}" font-size="11" font-weight="600" fill="#0f172a">'
            f"{format(val, value_fmt)}</text>"
        )
        lines.append(
            f'<text x="{cx:.1f}" y="{pt + ph + 22}" text-anchor="middle" '
            f'font-family="{FONT}" font-size="11" fill="#1e293b">{escape(cat)}</text>'
        )
    return _write_svg(output_path, lines)


def render_grouped_bar_chart(
    output_path: Path,
    title: str,
    subtitle: str,
    groups: Sequence[str],
    series: Sequence[tuple[str, Sequence[float]]],
    y_label: str,
    y_min: float = 0.0,
    y_max: float = 1.0,
) -> str:
    """Render a grouped bar chart with crisp legend and direct value labels."""
    w, h = 840, 460
    pl, pr, pt, pb = 78, 36, 98, 86
    pw, ph = w - pl - pr, h - pt - pb
    span = max(1e-9, y_max - y_min)
    lines = _svg_open(w, h, title, subtitle)

    # Legend row
    lx = pl
    for s_idx, (s_name, _) in enumerate(series):
        col = PALETTE[s_idx % len(PALETTE)]
        lines.append(f'<rect x="{lx}" y="68" width="12" height="12" rx="2" fill="{col}"/>')
        lines.append(
            f'<text x="{lx + 18}" y="78" font-family="{FONT}" font-size="11" '
            f'fill="#334155">{escape(s_name)}</text>'
        )
        lx += max(125, len(s_name) * 7 + 36)

    for i in range(6):
        tv = y_min + span * i / 5.0
        yy = pt + ph - (tv - y_min) / span * ph
        lines.append(
            f'<line x1="{pl}" y1="{yy:.1f}" x2="{w - pr}" y2="{yy:.1f}" stroke="#e2e8f0"/>'
        )
        lines.append(
            f'<text x="{pl - 10}" y="{yy + 4:.1f}" text-anchor="end" font-family="{FONT}" '
            f'font-size="11" fill="#475569">{tv:.2f}</text>'
        )
    lines.append(f'<line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pt + ph}" stroke="#334155"/>')
    lines.append(f'<line x1="{pl}" y1="{pt + ph}" x2="{w - pr}" y2="{pt + ph}" stroke="#334155"/>')
    lines.append(
        f'<text x="20" y="{pt + ph / 2:.1f}" transform="rotate(-90 20 {pt + ph / 2:.1f})" '
        f'text-anchor="middle" font-family="{FONT}" font-size="12" fill="#334155">'
        f"{escape(y_label)}</text>"
    )

    ng = max(1, len(groups))
    ns = max(1, len(series))
    g_slot = pw / ng
    bw = min(44.0, (g_slot * 0.76) / ns)
    for g_idx, g_name in enumerate(groups):
        gx_start = pl + g_slot * g_idx + (g_slot - bw * ns) / 2.0
        for s_idx, (_, vals) in enumerate(series):
            val = vals[g_idx]
            col = PALETTE[s_idx % len(PALETTE)]
            bx = gx_start + s_idx * bw
            top_y = pt + ph - max(0.0, min(1.0, (val - y_min) / span)) * ph
            lines.append(
                f'<rect x="{bx:.1f}" y="{top_y:.1f}" width="{bw - 2:.1f}" '
                f'height="{max(0.0, pt + ph - top_y):.1f}" rx="3" fill="{col}" opacity="0.92"/>'
            )
            lines.append(
                f'<text x="{bx + (bw - 2) / 2:.1f}" y="{max(pt + 10, top_y - 5):.1f}" '
                f'text-anchor="middle" font-family="{FONT}" font-size="9.5" fill="#0f172a">'
                f"{val:.3f}</text>"
            )
        lines.append(
            f'<text x="{pl + g_slot * (g_idx + 0.5):.1f}" y="{pt + ph + 22}" '
            f'text-anchor="middle" font-family="{FONT}" font-size="11" fill="#1e293b">'
            f"{escape(g_name)}</text>"
        )
    return _write_svg(output_path, lines)


def render_line_chart(
    output_path: Path,
    title: str,
    subtitle: str,
    x_values: Sequence[float],
    series: Sequence[tuple[str, Sequence[float]]],
    x_label: str,
    y_label: str,
    y_min: float | None = None,
    y_max: float | None = None,
    y_fmt: str = ".3f",
) -> str:
    """Render a multi-series line chart with markers and legend."""
    w, h = 800, 450
    pl, pr, pt, pb = 82, 36, 98, 72
    pw, ph = w - pl - pr, h - pt - pb
    all_y = [v for _, vs in series for v in vs]
    ylo = y_min if y_min is not None else min(all_y) * 0.9
    yhi = y_max if y_max is not None else max(all_y) * 1.08
    yspan = max(1e-9, yhi - ylo)
    xlo, xhi = min(x_values), max(x_values)
    xspan = max(1e-9, xhi - xlo)

    lines = _svg_open(w, h, title, subtitle)
    lx = pl
    for s_idx, (name, _) in enumerate(series):
        col = PALETTE[s_idx % len(PALETTE)]
        lines.append(
            f'<line x1="{lx}" y1="74" x2="{lx + 20}" y2="74" stroke="{col}" stroke-width="2.5"/>'
        )
        lines.append(
            f'<text x="{lx + 26}" y="78" font-family="{FONT}" font-size="11" fill="#334155">'
            f"{escape(name)}</text>"
        )
        lx += max(130, len(name) * 7 + 44)

    for i in range(6):
        tv = ylo + yspan * i / 5.0
        yy = pt + ph - (tv - ylo) / yspan * ph
        lines.append(
            f'<line x1="{pl}" y1="{yy:.1f}" x2="{w - pr}" y2="{yy:.1f}" stroke="#e2e8f0"/>'
        )
        lines.append(
            f'<text x="{pl - 10}" y="{yy + 4:.1f}" text-anchor="end" font-family="{FONT}" '
            f'font-size="11" fill="#475569">{format(tv, y_fmt)}</text>'
        )
    for xv in x_values:
        xx = pl + (xv - xlo) / xspan * pw
        lines.append(
            f'<text x="{xx:.1f}" y="{pt + ph + 20}" text-anchor="middle" font-family="{FONT}" '
            f'font-size="11" fill="#1e293b">{int(xv) if float(xv).is_integer() else xv}</text>'
        )

    lines.append(f'<line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pt + ph}" stroke="#334155"/>')
    lines.append(f'<line x1="{pl}" y1="{pt + ph}" x2="{w - pr}" y2="{pt + ph}" stroke="#334155"/>')
    lines.append(
        f'<text x="{pl + pw / 2:.1f}" y="{h - 20}" text-anchor="middle" font-family="{FONT}" '
        f'font-size="12" fill="#334155">{escape(x_label)}</text>'
    )
    lines.append(
        f'<text x="20" y="{pt + ph / 2:.1f}" transform="rotate(-90 20 {pt + ph / 2:.1f})" '
        f'text-anchor="middle" font-family="{FONT}" font-size="12" fill="#334155">'
        f"{escape(y_label)}</text>"
    )

    for s_idx, (_, vals) in enumerate(series):
        col = PALETTE[s_idx % len(PALETTE)]
        pts = [
            (pl + (xv - xlo) / xspan * pw, pt + ph - (yv - ylo) / yspan * ph)
            for xv, yv in zip(x_values, vals, strict=True)
        ]
        poly = " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)
        lines.append(f'<polyline points="{poly}" fill="none" stroke="{col}" stroke-width="2.5"/>')
        for px, py in pts:
            lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4.5" fill="{col}"/>')
    return _write_svg(output_path, lines)


def render_forest_ci_chart(
    output_path: Path,
    title: str,
    subtitle: str,
    labels: Sequence[str],
    means: Sequence[float],
    ci_lows: Sequence[float],
    ci_highs: Sequence[float],
    x_label: str = "Paired Difference (Δ vs. Baseline, 95% Bootstrap CI)",
) -> str:
    """Render a horizontal forest plot showing paired bootstrap 95% CIs vs. zero."""
    row_h = 40
    pt, pb, pl, pr = 82, 56, 260, 48
    w = 880
    h = pt + pb + row_h * max(1, len(labels))
    pw = w - pl - pr
    xlo = min(min(ci_lows), -0.05) - 0.02
    xhi = max(max(ci_highs), 0.05) + 0.02
    xspan = max(1e-9, xhi - xlo)

    lines = _svg_open(w, h, title, subtitle)
    zx = pl + (0.0 - xlo) / xspan * pw
    lines.append(
        f'<line x1="{zx:.1f}" y1="{pt}" x2="{zx:.1f}" y2="{h - pb}" '
        'stroke="#64748b" stroke-dasharray="5 4" stroke-width="1.5"/>'
    )
    for i in range(6):
        tv = xlo + xspan * i / 5.0
        xx = pl + (tv - xlo) / xspan * pw
        lines.append(
            f'<text x="{xx:.1f}" y="{h - pb + 18}" text-anchor="middle" font-family="{FONT}" '
            f'font-size="10.5" fill="#475569">{tv:+.3f}</text>'
        )
    lines.append(f'<line x1="{pl}" y1="{h - pb}" x2="{w - pr}" y2="{h - pb}" stroke="#334155"/>')
    lines.append(
        f'<text x="{pl + pw / 2:.1f}" y="{h - 14}" text-anchor="middle" font-family="{FONT}" '
        f'font-size="11.5" fill="#334155">{escape(x_label)}</text>'
    )

    for idx, (lab, m, lo, hi) in enumerate(zip(labels, means, ci_lows, ci_highs, strict=True)):
        yy = pt + row_h * (idx + 0.5)
        mx = pl + (m - xlo) / xspan * pw
        lx = pl + (lo - xlo) / xspan * pw
        hx = pl + (hi - xlo) / xspan * pw
        col = "#b91c1c" if hi < 0 else ("#0f766e" if lo > 0 else "#475569")
        lines.append(
            f'<line x1="{pl}" y1="{yy + row_h / 2:.1f}" x2="{w - pr}" y2="{yy + row_h / 2:.1f}" '
            'stroke="#f1f5f9"/>'
        )
        lines.append(
            f'<text x="{pl - 12}" y="{yy + 4:.1f}" text-anchor="end" font-family="{FONT}" '
            f'font-size="10.5" fill="#1e293b">{escape(lab)}</text>'
        )
        lines.append(
            f'<line x1="{lx:.1f}" y1="{yy:.1f}" x2="{hx:.1f}" y2="{yy:.1f}" '
            f'stroke="{col}" stroke-width="2.5"/>'
        )
        lines.append(f'<circle cx="{mx:.1f}" cy="{yy:.1f}" r="5" fill="{col}"/>')
        lines.append(
            f'<text x="{min(w - pr - 2, hx + 8):.1f}" y="{yy + 4:.1f}" font-family="{FONT}" '
            f'font-size="9.5" fill="{col}">{m:+.4f}</text>'
        )
    return _write_svg(output_path, lines)


def render_scatter_pareto_chart(
    output_path: Path,
    title: str,
    subtitle: str,
    points: Sequence[tuple[str, float, float]],
    x_label: str,
    y_label: str,
) -> str:
    """Render a labeled scatter plot comparing efficiency (x) vs. Recall@8 (y)."""
    w, h = 800, 450
    pl, pr, pt, pb = 82, 48, 80, 72
    pw, ph = w - pl - pr, h - pt - pb
    xs = [p[1] for p in points]
    ys = [p[2] for p in points]
    xlo, xhi = 0.0, max(xs) * 1.15
    ylo, yhi = min(ys) - 0.04, min(1.0, max(ys) + 0.04)
    xspan, yspan = max(1e-9, xhi - xlo), max(1e-9, yhi - ylo)

    lines = _svg_open(w, h, title, subtitle)
    for i in range(6):
        tv = ylo + yspan * i / 5.0
        yy = pt + ph - (tv - ylo) / yspan * ph
        lines.append(
            f'<line x1="{pl}" y1="{yy:.1f}" x2="{w - pr}" y2="{yy:.1f}" stroke="#e2e8f0"/>'
        )
        lines.append(
            f'<text x="{pl - 10}" y="{yy + 4:.1f}" text-anchor="end" font-family="{FONT}" '
            f'font-size="11" fill="#475569">{tv:.3f}</text>'
        )
    for i in range(6):
        tx = xlo + xspan * i / 5.0
        xx = pl + (tx - xlo) / xspan * pw
        lines.append(
            f'<text x="{xx:.1f}" y="{pt + ph + 20}" text-anchor="middle" font-family="{FONT}" '
            f'font-size="10.5" fill="#475569">{tx:.0f}</text>'
        )
    lines.append(f'<line x1="{pl}" y1="{pt}" x2="{pl}" y2="{pt + ph}" stroke="#334155"/>')
    lines.append(f'<line x1="{pl}" y1="{pt + ph}" x2="{w - pr}" y2="{pt + ph}" stroke="#334155"/>')
    lines.append(
        f'<text x="{pl + pw / 2:.1f}" y="{h - 20}" text-anchor="middle" font-family="{FONT}" '
        f'font-size="12" fill="#334155">{escape(x_label)}</text>'
    )
    lines.append(
        f'<text x="20" y="{pt + ph / 2:.1f}" transform="rotate(-90 20 {pt + ph / 2:.1f})" '
        f'text-anchor="middle" font-family="{FONT}" font-size="12" fill="#334155">'
        f"{escape(y_label)}</text>"
    )
    for idx, (label, xv, yv) in enumerate(points):
        px = pl + (xv - xlo) / xspan * pw
        py = pt + ph - (yv - ylo) / yspan * ph
        col = PALETTE[idx % len(PALETTE)]
        lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="6.5" fill="{col}" opacity="0.92"/>')
        dx = -8 if px > w - pr - 150 else 9
        anc = "end" if dx < 0 else "start"
        lines.append(
            f'<text x="{px + dx:.1f}" y="{py + 4:.1f}" text-anchor="{anc}" font-family="{FONT}" '
            f'font-size="10.5" font-weight="600" fill="#1e293b">{escape(label)}</text>'
        )
    return _write_svg(output_path, lines)
