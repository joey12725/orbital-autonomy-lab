"""A small inline-SVG chart writer with no dependencies.

Charts use a fixed ``viewBox`` and scale to the container width, so they stay legible at
phone width. Colors come from CSS custom properties defined by the page (see
:mod:`oal.report.html`), so one chart serves light and dark schemes. Series identity is
carried by marker shape as well as color, and every mark has a ``<title>`` tooltip.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from html import escape

SHAPES = ("circle", "square", "triangle", "diamond", "down", "cross", "plus", "star")
MAX_SERIES = 8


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
