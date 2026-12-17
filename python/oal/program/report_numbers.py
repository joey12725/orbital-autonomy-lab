"""Two builds of the report compared number by number, and a report as plain text.

    python -m oal.program.report_numbers compare OLD.html NEW.html
    python -m oal.program.report_numbers text REPORT.html

A report rebuilt after the run by a later commit must keep every estimate, interval, count,
denominator and figure value of the report the frozen code wrote (docs/amendments-after-run.md).
``compare`` lists the numbers, intervals, SVG coordinates and hexadecimal identifiers (hashes,
commits) that one page has and the other lacks, each with how many more times it occurs: first
over the whole page, then per part, splitting each page at its level-two headings. A number
that only moved between parts cancels out over the whole page and is listed in the parts as
removed from one and added to the other. Nothing listed means nothing changed. ``text`` prints
the page as plain text: headings, paragraphs, list items and table rows on their own lines,
figures by their captions.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from collections.abc import Sequence
from html import unescape
from pathlib import Path

# A hexadecimal identifier: a hash or a commit (letters and digits, at least seven long).
_HEX = re.compile(
    r"(?<![0-9A-Za-z])(?=[0-9a-f]*[a-f])(?=[0-9a-f]*[0-9])[0-9a-f]{7,64}(?![0-9A-Za-z])"
)
# An interval: two or three numbers in brackets.
_INTERVAL = re.compile(r"\[\s*[+\-−]?\d[\d,.]*%?(?:\s*,\s*[+\-−]?\d[\d,.]*%?){1,2}\s*\]")
# A number with its sign, thousands separators, decimals, exponent and percent sign.
_NUMBER = re.compile(r"(?<![\w.])[+\-−]?\d(?:[\d,]*\d)?(?:\.\d+)?(?:[eE][+-]?\d+)?%?")
_SVG = re.compile(r"<svg\b.*?</svg>", re.DOTALL)
_TAG = re.compile(r"<(/?)([a-zA-Z][\w:-]*)([^>]*)>")
_ATTR = re.compile(r"""([\w:-]+)\s*=\s*("[^"]*"|'[^']*'|[^\s>]+)""")


def parts(html: str) -> list[tuple[str, str]]:
    """The page split at its level-two headings: ``(heading text, html)`` in page order; the
    part before the first heading is named "opening". Repeated headings are numbered."""
    html = re.sub(r"<style>.*?</style>", " ", html, flags=re.DOTALL)
    cuts = [m.start() for m in re.finditer(r"<h2\b", html)]
    out: list[tuple[str, str]] = []
    seen: Counter[str] = Counter()
    for start, end in zip([0, *cuts], [*cuts, len(html)], strict=True):
        chunk = html[start:end]
        m = re.match(r"<h2\b[^>]*>(.*?)</h2>", chunk, re.DOTALL)
        name = _flat(m.group(1)) if m else "opening"
        seen[name] += 1
        out.append((name if seen[name] == 1 else f"{name} ({seen[name]})", chunk))
    return out


def _flat(html: str) -> str:
    return re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", html))).strip()


def _text_tokens(text: str, kind: str) -> Counter[tuple[str, str]]:
    out: Counter[tuple[str, str]] = Counter()
    for m in _HEX.finditer(text):
        out[("id", m.group())] += 1
    text = _HEX.sub(" ", text)
    for m in _INTERVAL.finditer(text):
        out[(f"{kind} interval", re.sub(r"\s+", " ", m.group()))] += 1
    for m in _NUMBER.finditer(text):
        out[(f"{kind} number", m.group())] += 1
    return out


def tokens(html: str) -> Counter[tuple[str, str]]:
    """Every number of one part, by kind: numbers and intervals of the text, numbers and
    intervals of the figures' text (titles, labels, descriptions), numbers of the figures'
    attributes (coordinates, sizes, paths), and hexadecimal identifiers."""
    out: Counter[tuple[str, str]] = Counter()
    for svg in _SVG.findall(html):
        for m in _TAG.finditer(svg):
            for name, value in _ATTR.findall(m.group(3)):
                if name in ("class", "id", "role", "aria-labelledby"):
                    continue
                v = unescape(value.strip("\"'"))
                for n in _NUMBER.finditer(_HEX.sub(" ", v)):
                    out[("svg coordinate", f"{name}={n.group()}")] += 1
        out += _text_tokens(_flat(svg), "svg text")
    rest = _SVG.sub(" ", html)
    # Attribute values outside figures (anchors, classes) are not page numbers.
    out += _text_tokens(_flat(rest), "text")
    return out


def _listed(name: str, ta: Counter, tb: Counter) -> tuple[list[str], int, int]:
    plus, minus = tb - ta, ta - tb
    lines = [
        (
            f"== {name}: {sum(ta.values())} old, {sum(tb.values())} new; "
            f"{sum(plus.values())} added, {sum(minus.values())} removed"
        )
    ]
    for sign, diff in (("+", plus), ("-", minus)):
        for (kind, value), n in sorted(diff.items()):
            lines.append(f"  {sign} {kind}: {value}" + (f"  (x{n})" if n > 1 else ""))
    return lines, sum(plus.values()), sum(minus.values())


def compare(old: str, new: str) -> list[str]:
    """What the new page adds and removes (:func:`tokens`): first over the whole page, where a
    number that only moved between parts cancels out, then per part of either page. Parts are
    matched by heading; a part only one page has lists all its numbers."""
    a, b = dict(parts(old)), dict(parts(new))
    ta = {k: tokens(v) for k, v in a.items()}
    tb = {k: tokens(v) for k, v in b.items()}
    whole, _, _ = _listed("whole page", sum(ta.values(), Counter()), sum(tb.values(), Counter()))
    lines: list[str] = [*whole, ""]
    added_total = removed_total = 0
    for name in dict.fromkeys([*a, *b]):
        state = "" if name in a and name in b else (" (new part)" if name in b else " (gone)")
        got, plus, minus = _listed(
            f"{name}{state}", ta.get(name, Counter()), tb.get(name, Counter())
        )
        lines += got
        added_total += plus
        removed_total += minus
    lines.append(f"total over parts: {added_total} added, {removed_total} removed")
    return lines


_BLOCK = {
    "p", "div", "section", "header", "table", "thead", "tbody", "ul", "ol", "dl", "details",
    "summary", "figure", "figcaption", "nav", "main", "blockquote",
}  # fmt: skip


def report_text(html: str) -> str:
    """The page as plain text: headings, paragraphs, list items, terms and table rows on their
    own lines (cells joined by `` | ``), figures by their captions and descriptions only."""
    t = re.sub(r"<!DOCTYPE[^>]*>|<head>.*?</head>", " ", html, flags=re.DOTALL | re.IGNORECASE)
    t = re.sub(r"<script>.*?</script>|<svg\b.*?</svg>", " ", t, flags=re.DOTALL)

    def tag(m: re.Match) -> str:
        close, name = m.group(1), m.group(2).lower()
        if re.fullmatch(r"h[1-6]", name):
            return "\n\n" if close else "\n\n" + "#" * int(name[1]) + " "
        if name in ("td", "th"):
            return " | " if close else ""
        if name == "tr":
            return "" if close else "\n| "
        if name == "li":
            return "\n" if close else "\n- "
        if name == "dt":
            return "\n"
        if name == "dd":
            return "\n" if close else "    "
        if name == "br":
            return "\n"
        if name in _BLOCK:
            return "\n"
        return ""

    t = _TAG.sub(tag, t)
    t = unescape(t)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in t.splitlines()]
    out: list[str] = []
    for ln in lines:
        if ln or (out and out[-1]):
            out.append(ln)
    return "\n".join(out).strip() + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare", help="list the numbers one build adds and removes, per part")
    c.add_argument("old", type=Path)
    c.add_argument("new", type=Path)
    t = sub.add_parser("text", help="print a report as plain text")
    t.add_argument("report", type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "text":
        sys.stdout.write(report_text(args.report.read_text(encoding="utf-8")))
        return 0
    old = args.old.read_text(encoding="utf-8")
    new = args.new.read_text(encoding="utf-8")
    print("\n".join(compare(old, new)))
    return 0


if __name__ == "__main__":
    # Run the package module, not this __main__ copy, as every command line of the program does.
    from oal.program import report_numbers as _module  # noqa: PLW0406

    sys.exit(_module.main())
