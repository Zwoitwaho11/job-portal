"""
Tiny SVG chart helpers for the AI Lab page.
Charts are drawn on the server as SVG, so they work without internet or a JavaScript library.
"""
from html import escape

COLOURS = ["#6c757d", "#198754", "#0d6efd", "#fd7e14"]
FONT = 'font-family="system-ui, Segoe UI, Arial" font-size="12"'


def _legend(names, x, y):
    out, cx = [], x
    for i, name in enumerate(names):
        out.append(f'<rect x="{cx}" y="{y - 9}" width="11" height="11" rx="2" fill="{COLOURS[i % len(COLOURS)]}"/>')
        out.append(f'<text x="{cx + 16}" y="{y}" {FONT} fill="#333">{escape(name)}</text>')
        cx += 30 + len(name) * 6.6
    return "".join(out)


def _y_axis(left, top, h, width, lo, hi, step, suffix="%"):
    out = []
    v = lo
    while v <= hi + 1e-9:
        y = top + h - (v - lo) / (hi - lo) * h
        out.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left + width}" y2="{y:.1f}" stroke="#e5e5e5"/>')
        out.append(f'<text x="{left - 6}" y="{y + 4:.1f}" {FONT} text-anchor="end" fill="#666">{v:g}{suffix}</text>')
        v += step
    return "".join(out)


def grouped_bars(groups, series, lo=70, hi=100, step=10, w=520, h=300):
    """groups: x labels. series: list of (name, [values in %])."""
    left, top, right, bottom = 46, 34, 10, 40
    pw, ph = w - left - right, h - top - bottom
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" xmlns="http://www.w3.org/2000/svg">',
           _legend([s[0] for s in series], left, 16), _y_axis(left, top, ph, pw, lo, hi, step)]
    gw = pw / len(groups)
    bw = gw * 0.75 / len(series)
    for gi, g in enumerate(groups):
        for si, (name, vals) in enumerate(series):
            v = max(lo, min(hi, vals[gi]))
            bh = (v - lo) / (hi - lo) * ph
            x = left + gi * gw + gw * 0.125 + si * bw
            y = top + ph - bh
            out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw - 3:.1f}" height="{bh:.1f}" rx="2" '
                       f'fill="{COLOURS[si % len(COLOURS)]}"><title>{escape(name)}: {vals[gi]:.1f}%</title></rect>')
            out.append(f'<text x="{x + (bw - 3) / 2:.1f}" y="{y - 4:.1f}" font-size="10" font-family="system-ui, Arial" '
                       f'text-anchor="middle" fill="#333">{vals[gi]:.0f}</text>')
        out.append(f'<text x="{left + gi * gw + gw / 2:.1f}" y="{h - 18}" {FONT} text-anchor="middle" fill="#333">{escape(g)}</text>')
    out.append(f'<text x="{left + pw / 2}" y="{h - 3}" font-size="11" font-family="system-ui, Arial" text-anchor="middle" fill="#666">'
               f'Accuracy (%), axis starts at {lo}%</text></svg>')
    return "".join(out)


def line_chart(xs, series, lo=70, hi=100, step=10, w=560, h=280, x_title=""):
    """xs: numeric x values. series: list of (name, [values in %])."""
    left, top, right, bottom = 46, 34, 16, 42
    pw, ph = w - left - right, h - top - bottom
    xmin, xmax = min(xs), max(xs)
    px = lambda x: left + (x - xmin) / (xmax - xmin) * pw
    py = lambda v: top + ph - (max(lo, min(hi, v)) - lo) / (hi - lo) * ph
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" xmlns="http://www.w3.org/2000/svg">',
           _legend([s[0] for s in series], left, 16), _y_axis(left, top, ph, pw, lo, hi, step)]
    for x in xs:
        out.append(f'<text x="{px(x):.1f}" y="{top + ph + 16}" {FONT} text-anchor="middle" fill="#666">{x}</text>')
    for si, (name, vals) in enumerate(series):
        c = COLOURS[si % len(COLOURS)]
        pts = " ".join(f"{px(x):.1f},{py(v):.1f}" for x, v in zip(xs, vals))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{c}" stroke-width="2.5"/>')
        for x, v in zip(xs, vals):
            out.append(f'<circle cx="{px(x):.1f}" cy="{py(v):.1f}" r="3.5" fill="{c}"><title>{escape(name)}: {x} adverts → {v:.1f}%</title></circle>')
    out.append(f'<text x="{left + pw / 2}" y="{h - 4}" font-size="11" font-family="system-ui, Arial" text-anchor="middle" fill="#666">{escape(x_title)}</text></svg>')
    return "".join(out)


def diverging_bars(items, w=640, row=22):
    """items: list of (label, weight). Positive = scam (red, right), negative = genuine (green, left)."""
    label_w, pad = 150, 40
    h = row * len(items) + 30
    maxv = max(abs(v) for _, v in items) or 1
    half = (w - label_w - 2 * pad) / 2  # leave room for the value text on both sides
    mid = label_w + pad + half
    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" xmlns="http://www.w3.org/2000/svg">',
           f'<text x="{mid - 6}" y="14" {FONT} text-anchor="end" fill="#198754" font-weight="bold">← genuine</text>',
           f'<text x="{mid + 6}" y="14" {FONT} fill="#dc3545" font-weight="bold">scam →</text>',
           f'<line x1="{mid}" y1="20" x2="{mid}" y2="{h}" stroke="#999"/>']
    for i, (label, v) in enumerate(items):
        y = 24 + i * row
        bw = abs(v) / maxv * half
        x = mid if v > 0 else mid - bw
        colour = "#dc3545" if v > 0 else "#198754"
        out.append(f'<text x="{label_w - 8}" y="{y + 14}" {FONT} text-anchor="end" fill="#333">{escape(label)}</text>')
        out.append(f'<rect x="{x:.1f}" y="{y + 3}" width="{bw:.1f}" height="{row - 7}" rx="2" fill="{colour}"><title>{escape(label)}: {v:+.2f}</title></rect>')
        tx = x + bw + 4 if v > 0 else x - 4
        anchor = "start" if v > 0 else "end"
        out.append(f'<text x="{tx:.1f}" y="{y + 14}" font-size="10" font-family="system-ui, Arial" text-anchor="{anchor}" fill="#666">{v:+.2f}</text>')
    out.append("</svg>")
    return "".join(out)
