"""Inline SVG charts. Colours come from CSS classes (style.css), so both themes work; every chart has a text
equivalent next to it (a table or the caption), and labels sit on the bars rather than only in a legend."""
from html import escape


def wrap(svg, label):
    return f'<div class="tw chartwrap" tabindex="0" role="region" aria-label="{escape(label)}, scrolls sideways on a narrow screen">{svg}</div>'


def hbar(rows, vmax, unit, label, target=None, target_label="", width=520, fmt=None):
    """Horizontal bars. rows: (label, value, shown text, css class). Optional target line."""
    fmt = fmt or (lambda v: str(v))
    left, right, bh, gap, top = 150, 80, 26, 12, 8
    h = top + len(rows) * (bh + gap) + (30 if target is not None else 6)
    inner = width - left - right
    x = lambda v: left + inner * v / vmax
    s = [f'<svg class="chart" viewBox="0 0 {width} {h}" role="img" aria-label="{escape(label)}">']
    for n, (lab, v, shown, cls) in enumerate(rows):
        y = top + n * (bh + gap)
        s.append(f'<text x="{left - 8}" y="{y + bh / 2 + 5}" text-anchor="end" class="lab">{escape(lab)}</text>')
        s.append(f'<rect x="{left}" y="{y}" width="{max(2, x(v) - left):.1f}" height="{bh}" rx="3" class="bar {cls}"/>')
        s.append(f'<text x="{x(v) + 8:.1f}" y="{y + bh / 2 + 5}" class="val">{escape(shown)}</text>')
    if target is not None:
        tx = x(target)
        s.append(f'<line x1="{tx:.1f}" x2="{tx:.1f}" y1="{top - 4}" y2="{h - 26}" class="tgt"/>')
        s.append(f'<text x="{tx:.1f}" y="{h - 8}" text-anchor="middle" class="lab">{escape(target_label)}</text>')
    s.append("</svg>")
    return wrap("".join(s), label)


def stacked(rows, parts, vmax, label, width=520):
    """Stacked horizontal bars. rows: (label, total text, [values per part]); parts: (name, css class)."""
    left, right, bh, gap, top = 110, 80, 28, 14, 8
    inner = width - left - right
    h = top + len(rows) * (bh + gap) + 4
    x = lambda v: inner * v / vmax
    s = [f'<svg class="chart" viewBox="0 0 {width} {h}" role="img" aria-label="{escape(label)}">']
    for n, (lab, total, vals) in enumerate(rows):
        y = top + n * (bh + gap)
        s.append(f'<text x="{left - 8}" y="{y + bh / 2 + 5}" text-anchor="end" class="lab">{escape(lab)}</text>')
        cx = left
        for (name, cls), v in zip(parts, vals):
            w = x(v)
            if w > 0:
                s.append(f'<rect x="{cx:.1f}" y="{y}" width="{w:.1f}" height="{bh}" class="bar {cls}"><title>{escape(name)} {v} mW</title></rect>')
            cx += w
        s.append(f'<text x="{cx + 8:.1f}" y="{y + bh / 2 + 5}" class="val">{escape(total)}</text>')
    s.append("</svg>")
    return wrap("".join(s), label)


def lines(series, xmax, ymin, ymax, label, hline=None, hline_label="", width=520, height=260, xlab=("0", "127")):
    """Two or more straight lines over x in 0..xmax. series: (name, y at 0, y at xmax, css class, start text, end text)."""
    L, R, T, B = 60, 110, 14, 40
    iw, ih = width - L - R, height - T - B
    X = lambda v: L + iw * v / xmax
    Y = lambda v: T + ih * (1 - (v - ymin) / (ymax - ymin))
    s = [f'<svg class="chart" viewBox="0 0 {width} {height}" role="img" aria-label="{escape(label)}">']
    s.append(f'<line x1="{L}" x2="{L}" y1="{T}" y2="{T + ih}" class="axis"/><line x1="{L}" x2="{L + iw}" y1="{T + ih}" y2="{T + ih}" class="axis"/>')
    s.append(f'<text x="{L}" y="{height - 18}" text-anchor="middle" class="lab">{xlab[0]}</text><text x="{L + iw}" y="{height - 18}" text-anchor="middle" class="lab">{xlab[1]}</text>')
    s.append(f'<text x="{L + iw / 2}" y="{height - 4}" text-anchor="middle" class="lab">position in the sequence</text>')
    if hline is not None:
        s.append(f'<line x1="{L}" x2="{L + iw}" y1="{Y(hline):.1f}" y2="{Y(hline):.1f}" class="tgt"/><text x="{L + iw}" y="{Y(hline) + 16:.1f}" text-anchor="end" class="lab">{escape(hline_label)}</text>')
    for name, y0, y1, cls, t0, t1 in series:
        s.append(f'<line x1="{X(0):.1f}" y1="{Y(y0):.1f}" x2="{X(xmax):.1f}" y2="{Y(y1):.1f}" class="ln {cls}"/>')
        s.append(f'<text x="{X(0) - 6:.1f}" y="{Y(y0) + 4:.1f}" text-anchor="end" class="val">{escape(t0)}</text>')
        s.append(f'<text x="{X(xmax) + 8:.1f}" y="{Y(y1) + 4:.1f}" class="val">{escape(t1)}</text>')
        s.append(f'<text x="{X(xmax) + 8:.1f}" y="{Y(y1) + 20:.1f}" class="lab">{escape(name)}</text>')
    s.append("</svg>")
    return wrap("".join(s), label)
