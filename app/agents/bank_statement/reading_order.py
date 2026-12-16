"""
Phase 3: lines, blocks and reading order from positioned text elements. Coordinates are kept; text is never changed
and never merged across elements, so the cells of a transaction table stay separate.
"""

from __future__ import annotations

from statistics import median


def arrange(elements) -> list[dict]:
    """
    Elements (anything with text, confidence, x0, y0, x1, y1) -> dicts with text, confidence, bounding_box,
    reading_order, line_number and block_number. An element joins a line when it overlaps it vertically by more than
    half the smaller height; a vertical gap over 1.5 line heights starts a new block.
    """
    ordered = sorted(elements, key=lambda e: ((e.y0 + e.y1) / 2, e.x0))
    lines: list[list] = []
    for e in ordered:
        for line in reversed(lines[-3:]):
            top, bottom = min(x.y0 for x in line), max(x.y1 for x in line)
            overlap = min(bottom, e.y1) - max(top, e.y0)
            if overlap > 0.5 * min(bottom - top, e.y1 - e.y0):
                line.append(e)
                break
        else:
            lines.append([e])
    lines.sort(key=lambda line: sum((x.y0 + x.y1) / 2 for x in line) / len(line))
    typical = median([median(x.y1 - x.y0 for x in line) for line in lines]) if lines else 1.0
    out: list[dict] = []
    block, order = 1, 0
    for number, line in enumerate(lines, start=1):
        if number > 1 and min(x.y0 for x in line) - max(x.y1 for x in lines[number - 2]) > 1.5 * typical:
            block += 1
        for e in sorted(line, key=lambda x: x.x0):
            order += 1
            out.append({"text": e.text, "confidence": round(float(e.confidence), 4),
                        "bounding_box": [round(e.x0, 1), round(e.y0, 1), round(e.x1, 1), round(e.y1, 1)],
                        "reading_order": order, "line_number": number, "block_number": block})
    return out


def page_text(blocks: list[dict]) -> str:
    """Lines top to bottom; one line's elements joined by a space, or by a TAB across a wide gap (a column break)."""
    lines: dict[int, list[dict]] = {}
    for b in blocks:
        lines.setdefault(b["line_number"], []).append(b)
    rows = []
    for _, items in sorted(lines.items()):
        parts: list[str] = []
        previous = None
        for b in items:
            if previous is not None:
                height = max(1.0, b["bounding_box"][3] - b["bounding_box"][1])
                parts.append("\t" if b["bounding_box"][0] - previous["bounding_box"][2] > 2 * height else " ")
            parts.append(b["text"])
            previous = b
        rows.append("".join(parts))
    return "\n".join(rows)
