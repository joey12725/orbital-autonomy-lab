"""A small inline-SVG chart writer with no dependencies.

Charts use a fixed ``viewBox`` and scale to the container width, so they stay legible at
phone width. Colors come from CSS custom properties defined by the page (see
:mod:`oal.report.html`), so one chart serves light and dark schemes. Series identity is
carried by marker shape (points) or dash pattern (lines) as well as color, and every mark has
a ``<title>`` tooltip.

:func:`label_overflow` checks a drawn figure: no text, rotated axis titles and labels at line
ends included, may run outside the box it is drawn in.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from html import escape

SHAPES = ("circle", "square", "triangle", "diamond", "down", "cross", "plus", "star")
MAX_SERIES = 8
# One dash pattern per series, so lines stay apart without colour (grey print, colour-blind
# readers): solid, long dash, dot, dash-dot, short dash, dash-dot-dot, very long dash,
# sparse dot.
DASHES = ("", "8 4", "2 3", "9 3 2 3", "4 3", "10 3 2 3 2 3", "14 4", "1 4")


def series_dash(series: int) -> str:
    """The stroke-dasharray attribute of a series' line ("" for the solid first series)."""
    dash = DASHES[series % len(DASHES)]
    return f' stroke-dasharray="{dash}"' if dash else ""


def line_swatch(series: int) -> str:
    """A short line in a series' colour and dash pattern, for the HTML legend of a line chart
    (a legend of markers would show shapes the lines do not have)."""
    k = series % MAX_SERIES + 1
    return (
        '<svg class="swatch" viewBox="0 0 32 10" width="32" height="10" aria-hidden="true">'
        f'<line class="line s{k}" x1="1" x2="31" y1="5" y2="5" stroke="var(--s{k})" '
        f'stroke-width="2.5"{series_dash(series)}/></svg>'
    )


def nice_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    """Round tick values from at or below ``lo`` to at or above ``hi``, roughly ``count``
    intervals. The first and last ticks make a safe axis domain."""
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError("tick range must be finite")
    if hi < lo:
        lo, hi = hi, lo
    if hi == lo:
        hi = lo + 1.0
    raw = (hi - lo) / max(1, count)
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw * (1 - 1e-12))
    first = math.floor(lo / step + 1e-9)
    last = math.ceil(hi / step - 1e-9)
    return [round(i * step, 12) for i in range(first, last + 1)]


def fmt_number(v: float) -> str:
    if v == 0:
        return "0"
    a = abs(v)
    if a >= 1000:
        return f"{v:,.0f}"
    if a >= 10:
        return f"{v:.0f}" if float(v).is_integer() else f"{v:.1f}"
    if a >= 1:
        return f"{v:g}"
    return f"{v:.3g}"


def _num(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


def marker_path(shape: str, x: float, y: float, r: float = 5.0) -> str:
    """SVG element for a marker of the given shape centered at (x, y)."""
    if shape == "circle":
        return f'<circle cx="{_num(x)}" cy="{_num(y)}" r="{_num(r)}"/>'
    if shape == "square":
        s = r * 0.9
        return f'<rect x="{_num(x - s)}" y="{_num(y - s)}" width="{_num(2 * s)}" height="{_num(2 * s)}"/>'
    if shape in ("triangle", "down"):
        sign = -1 if shape == "triangle" else 1
        pts = [
            (x, y + sign * r * 1.15),
            (x - r * 1.05, y - sign * r * 0.75),
            (x + r * 1.05, y - sign * r * 0.75),
        ]
    elif shape == "diamond":
        pts = [(x, y - r * 1.25), (x + r * 1.05, y), (x, y + r * 1.25), (x - r * 1.05, y)]
    elif shape in ("cross", "plus"):
        w = r * 0.38
        base = [
            (-w, -r),
            (w, -r),
            (w, -w),
            (r, -w),
            (r, w),
            (w, w),
            (w, r),
            (-w, r),
            (-w, w),
            (-r, w),
            (-r, -w),
            (-w, -w),
        ]
        if shape == "cross":
            c = math.cos(math.pi / 4)
            base = [(px * c - py * c, px * c + py * c) for px, py in base]
        pts = [(x + px, y + py) for px, py in base]
    elif shape == "star":
        pts = []
        for i in range(10):
            ang = -math.pi / 2 + i * math.pi / 5
            rr = r * 1.2 if i % 2 == 0 else r * 0.5
            pts.append((x + rr * math.cos(ang), y + rr * math.sin(ang)))
    else:
        raise ValueError(f"unknown shape {shape!r}")
    return '<polygon points="' + " ".join(f"{_num(a)},{_num(b)}" for a, b in pts) + '"/>'


def legend_swatch(series: int, filled: bool = True) -> str:
    """A small inline SVG showing a series marker, for HTML legends."""
    shape = SHAPES[series % len(SHAPES)]
    cls = f"s{series % MAX_SERIES + 1}" + ("" if filled else " hollow")
    return (
        f'<svg class="swatch" viewBox="0 0 16 16" width="16" height="16" aria-hidden="true">'
        f'<g class="mark {cls}">{marker_path(shape, 8, 8, 5)}</g></svg>'
    )


class Chart:
    """One plot area with linear axes. ``x_transform`` maps data to a plotted coordinate
    (for example ``math.sqrt``); tick labels still show data values."""

    def __init__(
        self,
        *,
        x_domain: tuple[float, float],
        y_domain: tuple[float, float],
        x_label: str,
        y_label: str,
        width: int = 420,
        height: int = 300,
        margin: tuple[int, int, int, int] = (14, 18, 48, 54),
        x_transform: Callable[[float], float] | None = None,
        x_pad: float = 0.0,
    ) -> None:
        self.width, self.height = width, height
        self.x_pad = x_pad
        self.top, self.right, self.bottom, self.left = margin
        self.tx = x_transform or (lambda v: v)
        self.x0, self.x1 = self.tx(x_domain[0]), self.tx(x_domain[1])
        if self.x1 == self.x0:
            self.x1 = self.x0 + 1
        self.y0, self.y1 = y_domain
        if self.y1 == self.y0:
            self.y1 = self.y0 + 1
        self.x_label, self.y_label = x_label, y_label
        self.layers: list[str] = []

    @property
    def plot_w(self) -> float:
        return self.width - self.left - self.right

    @property
    def plot_h(self) -> float:
        return self.height - self.top - self.bottom

    def sx(self, v: float) -> float:
        span = self.plot_w - 2 * self.x_pad
        return self.left + self.x_pad + (self.tx(v) - self.x0) / (self.x1 - self.x0) * span

    def sy(self, v: float) -> float:
        return self.top + (1 - (v - self.y0) / (self.y1 - self.y0)) * self.plot_h

    def axes(
        self,
        x_ticks: Sequence[float],
        y_ticks: Sequence[float],
        *,
        x_fmt: Callable[[float], str] = fmt_number,
        y_fmt: Callable[[float], str] = fmt_number,
    ) -> None:
        parts = ['<g class="grid">']
        for t in y_ticks:
            y = self.sy(t)
            parts.append(
                f'<line x1="{self.left}" x2="{_num(self.left + self.plot_w)}" '
                f'y1="{_num(y)}" y2="{_num(y)}"/>'
            )
        parts.append("</g>")
        base_y = self.top + self.plot_h
        parts.append(
            f'<g class="axis"><line x1="{self.left}" x2="{_num(self.left + self.plot_w)}" '
            f'y1="{_num(base_y)}" y2="{_num(base_y)}"/>'
            f'<line x1="{self.left}" x2="{self.left}" y1="{self.top}" y2="{_num(base_y)}"/></g>'
        )
        parts.append('<g class="ticks">')
        for t in y_ticks:
            parts.append(
                f'<text x="{self.left - 6}" y="{_num(self.sy(t) + 4)}" text-anchor="end">'
                f"{escape(y_fmt(t))}</text>"
            )
        for t in x_ticks:
            parts.append(
                f'<text x="{_num(self.sx(t))}" y="{_num(base_y + 16)}" text-anchor="middle">'
                f"{escape(x_fmt(t))}</text>"
            )
        parts.append("</g>")
        parts.append(
            f'<text class="axis-title" x="{_num(self.left + self.plot_w / 2)}" '
            f'y="{self.height - 8}" text-anchor="middle">{escape(self.x_label)}</text>'
            f'<text class="axis-title" transform="rotate(-90)" '
            f'x="{_num(-(self.top + self.plot_h / 2))}" y="14" text-anchor="middle">'
            f"{escape(self.y_label)}</text>"
        )
        self.layers.append("".join(parts))

    def heading(self, s: str) -> None:
        """A short heading above the plot, in the top margin (at least 26 units)."""
        self.layers.append(
            f'<text class="cat heading" x="{self.left}" y="{max(14, self.top - 10)}" '
            f'font-weight="600">{escape(s)}</text>'
        )

    def polyline(self, pts: Sequence[tuple[float, float]], series: int, title: str = "") -> None:
        """A 2px line through data points in a series' colour and dash pattern."""
        path = " ".join(f"{_num(self.sx(x))},{_num(self.sy(y))}" for x, y in pts)
        k = series % MAX_SERIES + 1
        tip = f"<title>{escape(title)}</title>" if title else ""
        self.layers.append(
            f'<g class="line s{k}" tabindex="0">{tip}<polyline points="{path}" fill="none" '
            f'stroke="var(--s{k})" stroke-width="2"{series_dash(series)}/></g>'
        )

    def vband(self, x0: float, x1: float, title: str, cls: str = "band") -> None:
        """A shaded band over the plot height between data values x0 and x1."""
        a, b = self.sx(x0), self.sx(x1)
        self.layers.append(
            f'<g class="{cls}"><title>{escape(title)}</title><rect x="{_num(min(a, b))}" '
            f'y="{_num(self.top)}" width="{_num(abs(b - a))}" height="{_num(self.plot_h)}"/></g>'
        )

    def vline(self, x: float, cls: str = "ref") -> None:
        """A dashed vertical reference line over the plot height at data value x."""
        xx = self.sx(x)
        self.layers.append(
            f'<g class="{cls}"><line x1="{_num(xx)}" x2="{_num(xx)}" y1="{_num(self.top)}" '
            f'y2="{_num(self.top + self.plot_h)}"/></g>'
        )

    def hline(self, y: float, label: str = "", cls: str = "ref") -> None:
        """A dashed reference line with its label in the right margin."""
        yy = self.sy(y)
        text = (
            f'<text x="{_num(self.left + self.plot_w + 4)}" y="{_num(yy + 4)}">'
            f"{escape(label)}</text>"
            if label
            else ""
        )
        self.layers.append(
            f'<g class="{cls}"><line x1="{self.left}" x2="{_num(self.left + self.plot_w)}" '
            f'y1="{_num(yy)}" y2="{_num(yy)}"/>{text}</g>'
        )

    def interval(self, x: float, lo: float, hi: float, series: int, dx: float = 0.0) -> None:
        """A vertical interval with caps at plotted x plus a pixel offset ``dx``."""
        xx = self.sx(x) + dx
        y_lo, y_hi = self.sy(lo), self.sy(hi)
        cap = 4
        self.layers.append(
            f'<g class="ci s{series % MAX_SERIES + 1}">'
            f'<line x1="{_num(xx)}" x2="{_num(xx)}" y1="{_num(y_lo)}" y2="{_num(y_hi)}"/>'
            f'<line x1="{_num(xx - cap)}" x2="{_num(xx + cap)}" y1="{_num(y_lo)}" y2="{_num(y_lo)}"/>'
            f'<line x1="{_num(xx - cap)}" x2="{_num(xx + cap)}" y1="{_num(y_hi)}" y2="{_num(y_hi)}"/>'
            "</g>"
        )

    def marker(
        self,
        x: float,
        y: float,
        series: int,
        *,
        title: str,
        filled: bool = True,
        dx: float = 0.0,
        label: str = "",
    ) -> None:
        shape = SHAPES[series % len(SHAPES)]
        cls = f"s{series % MAX_SERIES + 1}" + ("" if filled else " hollow")
        xx, yy = self.sx(x) + dx, self.sy(y)
        text = (
            f'<text class="direct" x="{_num(xx + 8)}" y="{_num(yy - 7)}">{escape(label)}</text>'
            if label
            else ""
        )
        self.layers.append(
            f'<g class="mark {cls}" tabindex="0"><title>{escape(title)}</title>'
            f'<circle class="hit" cx="{_num(xx)}" cy="{_num(yy)}" r="11"/>'
            f"{marker_path(shape, xx, yy)}</g>{text}"
        )

    def hbar(
        self, y_center: float, value: float, thickness: float, series: int, title: str
    ) -> None:
        """A horizontal bar from x = domain start to ``value`` at plotted y ``y_center``."""
        x_start = self.sx(max(self.x0, 0.0) if self.x0 <= 0 <= self.x1 else self.x0)
        x_end = self.sx(value)
        w = max(0.0, x_end - x_start)
        self.layers.append(
            f'<g class="bar s{series % MAX_SERIES + 1}"><title>{escape(title)}</title>'
            f'<rect x="{_num(x_start)}" y="{_num(y_center - thickness / 2)}" '
            f'width="{_num(w)}" height="{_num(thickness)}" rx="2"/></g>'
        )

    def text(
        self, x_px: float, y_px: float, s: str, anchor: str = "start", cls: str = "note"
    ) -> None:
        self.layers.append(
            f'<text class="{cls}" x="{_num(x_px)}" y="{_num(y_px)}" text-anchor="{anchor}">'
            f"{escape(s)}</text>"
        )

    def render(self, title: str, description: str) -> str:
        return (
            f'<svg class="chart" viewBox="0 0 {self.width} {self.height}" role="img" '
            f'aria-label="{escape(title)}" preserveAspectRatio="xMidYMid meet">'
            f"<title>{escape(title)}</title><desc>{escape(description)}</desc>"
            + "".join(self.layers)
            + "</svg>"
        )


def bar_chart(
    labels: Sequence[str],
    values: Sequence[float],
    series: Sequence[int],
    *,
    x_label: str,
    title: str,
    description: str,
    value_fmt: Callable[[float], str] = fmt_number,
) -> str:
    """Horizontal bars, one per label, with the value written at the bar end."""
    n = len(labels)
    row = 26
    top, bottom = 10, 44
    left = 12 + min(150, 7 * max((len(s) for s in labels), default=4))
    height = top + bottom + row * max(1, n)
    vmax = max([v for v in values if math.isfinite(v)] + [0.0])
    ticks = nice_ticks(0.0, vmax if vmax > 0 else 1.0, 4)
    chart = Chart(
        x_domain=(0.0, ticks[-1]),
        y_domain=(0.0, float(max(1, n))),
        x_label=x_label,
        y_label="",
        height=height,
        margin=(top, 54, bottom, left),
    )
    chart.axes(ticks, [], x_fmt=value_fmt)
    for i, (lab, v, s) in enumerate(zip(labels, values, series, strict=True)):
        yc = top + row * (i + 0.5)
        chart.text(left - 6, yc + 4, lab, anchor="end", cls="cat")
        if not math.isfinite(v):
            chart.text(left + 4, yc + 4, "not recorded", cls="note")
            continue
        chart.hbar(yc, v, row * 0.55, s, f"{lab}: {value_fmt(v)}")
        chart.text(chart.sx(v) + 4, yc + 4, value_fmt(v), cls="value")
    return chart.render(title, description)


# ----------------------------------------------------------------------------- label fit

# Advance widths of Liberation Sans, metric-compatible with Arial and Helvetica (the fonts a
# sans-serif page resolves to), in thousandths of an em. Any other character counts as 0.6 em.
_ADVANCE = dict(
    zip(
        " !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`"
        "abcdefghijklmnopqrstuvwxyz{|}~",
        (
            int(w)
            for w in (
                "278 278 355 556 556 889 667 191 333 333 389 584 278 333 278 278 "
                + "556 " * 10
                + "278 278 584 584 584 556 1015 "
                "667 667 722 722 667 611 778 722 278 500 667 556 833 722 778 667 "
                "778 722 667 611 722 667 944 667 667 611 278 278 278 469 556 333 "
                "556 556 500 556 556 278 556 556 222 222 500 222 833 556 556 556 "
                "556 333 500 278 556 500 722 500 500 500 334 260 334 584"
            ).split()
        ),
        strict=True,
    )
)
# Headroom for a system sans-serif face somewhat wider than Arial.
_WIDER = 1.08
# Font sizes the report's stylesheet gives chart text (oal.report.html.CSS): they override
# the font-size attribute of any text inside an ``svg.chart``.
_CSS_SIZE = 14.0
_CSS_SIZE_CLASSES = {"direct": 13.0, "value": 13.0, "cat": 13.0}


def text_width(s: str, size: float) -> float:
    """An estimate of the advance width of ``s`` set at ``size`` in a sans-serif face."""
    return size * _WIDER * sum(_ADVANCE.get(c, 600) for c in s) / 1000


def _matmul(a: tuple, b: tuple) -> tuple:
    """Compose 2x3 affine matrices (a after b), each as (a, b, c, d, e, f)."""
    return (
        a[0] * b[0] + a[2] * b[1],
        a[1] * b[0] + a[3] * b[1],
        a[0] * b[2] + a[2] * b[3],
        a[1] * b[2] + a[3] * b[3],
        a[0] * b[4] + a[2] * b[5] + a[4],
        a[1] * b[4] + a[3] * b[5] + a[5],
    )


_IDENTITY = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _transform(attr: str | None) -> tuple:
    m = _IDENTITY
    for name, args in re.findall(r"(\w+)\s*\(([^)]*)\)", attr or ""):
        v = [float(x) for x in re.split(r"[\s,]+", args.strip()) if x]
        if name == "translate":
            t = (1.0, 0.0, 0.0, 1.0, v[0], v[1] if len(v) > 1 else 0.0)
        elif name == "scale":
            t = (v[0], 0.0, 0.0, v[1] if len(v) > 1 else v[0], 0.0, 0.0)
        elif name == "rotate":
            a = math.radians(v[0])
            c, s = math.cos(a), math.sin(a)
            t = (c, s, -s, c, 0.0, 0.0)
            if len(v) == 3:
                t = _matmul(
                    _matmul((1.0, 0.0, 0.0, 1.0, v[1], v[2]), t),
                    (1.0, 0.0, 0.0, 1.0, -v[1], -v[2]),
                )
        else:
            raise ValueError(f"unsupported transform {name!r}")
        m = _matmul(m, t)
    return m


def _first(v: str | None) -> float:
    return float(re.split(r"[\s,]+", v.strip())[0]) if v and v.strip() else 0.0


def _size(v: str | None) -> float | None:
    return float(v.removesuffix("px")) if v else None


def _top_level_svgs(markup: str) -> list[str]:
    out, depth, start = [], 0, 0
    for m in re.finditer(r"<svg\b|</svg>", markup):
        if m.group() == "</svg>":
            depth -= 1
            if depth == 0:
                out.append(markup[start : m.end()])
        else:
            if depth == 0:
                start = m.start()
            depth += 1
    return out


def label_overflow(markup: str, tolerance: float = 0.5) -> list[str]:
    """Every text of the SVG figures in ``markup`` (an SVG, or HTML holding SVGs) that runs out
    of the box it is drawn in: its ``<svg>``'s viewBox, which clips it. Rotated axis titles,
    labels at line ends and reference-line labels are checked like any other text, after their
    transforms, with font sizes as the report's stylesheet sets them. Widths are estimated
    from sans-serif advance widths with headroom (:func:`text_width`). Returns one line per
    text that does not fit; an empty list when every text fits."""
    problems: list[str] = []

    def tag(el: ET.Element) -> str:
        return el.tag.rsplit("}", 1)[-1]

    def walk(el, box, m, size, anchor, chart, name):
        t = tag(el)
        if t == "svg":
            vb = el.get("viewBox")
            if vb:
                _, _, w, h = (float(x) for x in re.split(r"[\s,]+", vb.strip()))
            else:
                w, h = _size(el.get("width")) or box[0], _size(el.get("height")) or box[1]
            box, m = (w, h), _IDENTITY
            chart = chart or "chart" in (el.get("class") or "").split()
            title = el.find("./{*}title") if el.find("./{*}title") is not None else el.find("title")
            if title is not None and title.text:
                name = title.text.strip()[:60]
        if t in ("title", "desc", "style"):
            return
        m = _matmul(m, _transform(el.get("transform")))
        size = _size(el.get("font-size")) or size
        anchor = el.get("text-anchor") or anchor
        if t == "text":
            s = "".join(x for x in el.itertext()).strip()
            fs = size
            if chart:
                classes = (el.get("class") or "").split()
                fs = next(
                    (_CSS_SIZE_CLASSES[c] for c in classes if c in _CSS_SIZE_CLASSES), _CSS_SIZE
                )
            w = text_width(s, fs)
            x, y = _first(el.get("x")), _first(el.get("y"))
            x0 = {"middle": x - w / 2, "end": x - w}.get(anchor, x)
            corners = [(a, b) for a in (x0, x0 + w) for b in (y - 0.72 * fs, y + 0.21 * fs)]
            pts = [(m[0] * a + m[2] * b + m[4], m[1] * a + m[3] * b + m[5]) for a, b in corners]
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            out = max(-min(xs), max(xs) - box[0], -min(ys), max(ys) - box[1])
            if s and out > tolerance:
                problems.append(
                    f"{name!r}: text {s!r} runs {out:.1f} units outside its "
                    f"{box[0]:g} x {box[1]:g} box"
                )
            return
        for child in el:
            walk(child, box, m, size, anchor, chart, name)

    for block in _top_level_svgs(markup):
        walk(ET.fromstring(block), (0.0, 0.0), _IDENTITY, 16.0, "start", False, "figure")
    return problems
