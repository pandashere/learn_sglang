#!/usr/bin/env python3
"""Deterministic SVG diagram generator for the SGLang course.

Every figure in the course is a pre-rendered SVG produced by this tool, so the
chapters never fall back to ASCII art and all figures share one visual language.
Three diagram types are supported:

  flow   actors + ordered steps -> sequence diagram whose packets animate along
         the arrows (SMIL), i.e. an animated picture of how data moves between
         components.
  arch   layered rows of boxes + arrows between named nodes (static).
  tree   a tree with edge labels (static), e.g. an SGLang radix-tree node.

Usage:
    python3 tools/diagram.py spec.json -o lessons/07-scheduler/img/loop.svg
    python3 tools/diagram.py --validate            # parse every **/img/*.svg

Spec examples: docs/diagram-style.md
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------- palette ----
BG = "#0e1118"
PANEL = "#141924"
PANEL_2 = "#1a2130"
BORDER = "#2a3548"
TEXT = "#e4e9f1"
DIM = "#97a3b4"
MUTE = "#5f6b7d"
ACCENT = "#ff7a3c"
ACCENT_2 = "#ffb86b"
BLUE = "#58a6ff"
GREEN = "#3fb950"
PURPLE = "#bc8cff"
YELLOW = "#d29922"

FONT = "-apple-system, 'Segoe UI', system-ui, 'Noto Sans SC', 'Microsoft YaHei', sans-serif"
MONO = "ui-monospace, 'JetBrains Mono', 'Cascadia Code', Consolas, monospace"

NODE_KINDS = {
    "default": (PANEL, BORDER, TEXT),
    "accent": ("#2a1a12", ACCENT, ACCENT_2),
    "blue": ("#0f2233", BLUE, "#9ecbff"),
    "green": ("#12271a", GREEN, "#8ee6a8"),
    "purple": ("#221530", PURPLE, "#ddb6ff"),
    "yellow": ("#2a2410", YELLOW, "#f0d477"),
    "ghost": ("#111722", BORDER, DIM),
}


def esc(text: str) -> str:
    return (
        str(text)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def text_width(text: str, size: float, mono: bool = False) -> float:
    """Approximate rendered width; good enough for layout, no font metrics needed."""
    width = 0.0
    for ch in str(text):
        if unicodedata.east_asian_width(ch) in ("W", "F"):
            width += size * 1.0
        else:
            width += size * (0.60 if mono else 0.54)
    return width


def svg_header(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="{FONT}">',
        f"<title>{esc(title)}</title>",
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="12" fill="{BG}"/>',
        "<defs>",
        f'<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" '
        f'fill="{ACCENT}"/></marker>',
        f'<marker id="arrow-dim" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" '
        f'fill="{DIM}"/></marker>',
        f'<marker id="arrow-blue" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" '
        f'fill="{BLUE}"/></marker>',
        "</defs>",
    ]


def title_block(spec) -> list[str]:
    out = []
    title = spec.get("title")
    subtitle = spec.get("subtitle")
    if title:
        out.append(
            f'<text x="28" y="40" font-size="20" font-weight="650" fill="{TEXT}">'
            f"{esc(title)}</text>"
        )
    if subtitle:
        out.append(
            f'<text x="28" y="64" font-size="12.5" fill="{DIM}">{esc(subtitle)}</text>'
        )
    if title or subtitle:
        out.append(
            f'<line x1="28" y1="78" x2="{spec["width"] - 28}" y2="78" '
            f'stroke="{BORDER}" stroke-width="1"/>'
        )
    return out


def box(x, y, w, h, label, kind="default", size=13, bold=False, mono=False, sub=None):
    fill, stroke, color = NODE_KINDS.get(kind, NODE_KINDS["default"])
    font = MONO if mono else FONT
    weight = "650" if bold else "500"
    ty = y + h / 2 - (6 if sub else 0)
    out = (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="{fill}" '
        f'stroke="{stroke}" stroke-width="1.2"/>'
        f'<text x="{x + w / 2}" y="{ty}" font-size="{size}" font-family="{font}" '
        f'font-weight="{weight}" fill="{color}" text-anchor="middle" '
        f'dominant-baseline="central">{esc(label)}</text>'
    )
    if sub:
        out += (
            f'<text x="{x + w / 2}" y="{y + h / 2 + 10}" font-size="10" '
            f'font-family="{MONO}" fill="{MUTE}" text-anchor="middle" '
            f'dominant-baseline="central">{esc(sub)}</text>'
        )
    return out


# ---------------------------------------------------------------- arch ----
def render_arch(spec) -> str:
    width = int(spec.get("width", 1180))
    pad = 28
    rows = spec["rows"]
    gap = 16

    # pass 1: layout, so the header can carry the final height
    positions, row_meta, y = {}, [], 108
    for row in rows:
        nodes = row.get("nodes", [])
        label = row.get("label")
        row_h = int(row.get("height", 54))
        n = max(1, len(nodes))
        span = width - 2 * pad
        slot = span / n
        widths = [
            min(240, max(104, int(text_width(n["label"], 13, n.get("mono", False)) + 36)))
            for n in nodes
        ]
        if label:
            y += 18
        xs = [pad + slot * (i + 0.5) for i in range(n)]
        for node_spec, w, cx in zip(nodes, widths, xs):
            positions[node_spec["id"]] = (cx - w / 2, y, w, row_h)
        row_meta.append((label, y, row_h, nodes, widths, xs))
        y += row_h + 34

    height = int(y + pad - 20)
    out = svg_header(width, height, spec.get("title", "architecture"))
    out += title_block({"title": spec.get("title"), "subtitle": spec.get("subtitle"),
                        "width": width})

    for label, ry, row_h, nodes, widths, xs in row_meta:
        if label:
            out.append(
                f'<text x="{pad}" y="{ry - 6}" font-size="11.5" font-family="{MONO}" '
                f'letter-spacing="1.4" fill="{MUTE}">{esc(label.upper())}</text>'
            )
        for node_spec, w, cx in zip(nodes, widths, xs):
            out.append(box(
                cx - w / 2, ry, w, row_h, node_spec["label"],
                node_spec.get("kind", "default"), 13,
                node_spec.get("bold", False), node_spec.get("mono", False),
                node_spec.get("sub"),
            ))

    for link in spec.get("links", []):
        a, b = positions.get(link["from"]), positions.get(link["to"])
        if not a or not b:
            continue
        color = {"accent": ACCENT, "blue": BLUE, "green": GREEN,
                 "dim": DIM, "purple": PURPLE}.get(link.get("color", "accent"), ACCENT)
        marker = {"accent": "arrow", "blue": "arrow-blue", "green": "arrow",
                  "dim": "arrow-dim", "purple": "arrow"}.get(link.get("color", "accent"), "arrow")
        dash = ' stroke-dasharray="5 5"' if link.get("dashed") else ""
        if abs(a[1] - b[1]) < 1:
            if a[0] < b[0]:
                x1, x2 = a[0] + a[2], b[0]
            else:
                x1, x2 = a[0], b[0] + b[2]
            y1 = y2 = a[1] + a[3] / 2
            if abs(x2 - x1) > (a[2] + b[2]) / 2 + 40:
                # long same-row hop: arc over the row instead of crossing nodes
                top = min(a[1], b[1]) - 26
                path = f"M{x1},{y1} C{x1},{top} {x2},{top} {x2},{y2}"
            else:
                path = f"M{x1},{y1} L{x2},{y2}"
        else:
            x1, x2 = a[0] + a[2] / 2, b[0] + b[2] / 2
            y1, y2 = a[1] + a[3], b[1]
            mid = (y1 + y2) / 2
            path = f"M{x1},{y1} C{x1},{mid} {x2},{mid} {x2},{y2}"
        out.append(
            f'<path d="{path}" fill="none" stroke="{color}" stroke-width="1.5" '
            f'opacity="0.85"{dash} marker-end="url(#{marker})"/>'
        )
        if link.get("label"):
            lx, ly = (x1 + x2) / 2, (y1 + y2) / 2 - 7
            tw = text_width(link["label"], 11, True) + 12
            out.append(
                f'<rect x="{lx - tw / 2}" y="{ly - 11}" width="{tw}" height="18" rx="9" '
                f'fill="{BG}" stroke="{BORDER}" stroke-width="1"/>'
                f'<text x="{lx}" y="{ly}" font-size="11" font-family="{MONO}" '
                f'fill="{color}" text-anchor="middle" dominant-baseline="central">'
                f'{esc(link["label"])}</text>'
            )

    out.append("</svg>")
    return "\n".join(out)


# ---------------------------------------------------------------- flow ----
def render_flow(spec) -> str:
    width = int(spec.get("width", 1180))
    actors = spec["actors"]
    steps = spec["steps"]
    n = len(steps)
    step_h = int(spec.get("stepHeight", 58))
    head_top = 96
    head_h = 54 if any(a.get("sub") for a in actors) else 40
    lifeline_top = head_top + head_h + 8
    body_top = lifeline_top + 24
    height = body_top + n * step_h + 54

    out = svg_header(width, height, spec.get("title", "data flow"))
    out += title_block({"title": spec.get("title"), "subtitle": spec.get("subtitle"),
                        "width": width})

    pad = 40
    head_w = max(max(104, text_width(a["label"], 12.5) + 28) for a in actors)
    inset = pad + head_w / 2
    span = width - 2 * inset
    xs = {}
    for i, actor in enumerate(actors):
        xs[actor["id"]] = (
            inset + span * i / (len(actors) - 1) if len(actors) > 1 else width / 2
        )

    # lifelines
    for actor in actors:
        xa = xs[actor["id"]]
        out.append(
            f'<line x1="{xa}" y1="{lifeline_top}" x2="{xa}" y2="{height - 40}" '
            f'stroke="{BORDER}" stroke-width="1" stroke-dasharray="3 6"/>'
        )

    # actor heads
    for actor in actors:
        xa = xs[actor["id"]]
        label = actor["label"]
        w = max(104, text_width(label, 12.5) + 28)
        kind = actor.get("kind", "default")
        out.append(box(xa - w / 2, head_top, w, head_h, label, kind, 12.5, True,
                       sub=actor.get("sub")))

    cycle = n * 0.9 + 1.6
    packets = []
    for i, step in enumerate(steps):
        y = body_top + i * step_h
        a, b = xs[step["from"]], xs[step["to"]]
        color = {"accent": ACCENT, "blue": BLUE, "green": GREEN, "dim": DIM}.get(
            step.get("color", "accent"), ACCENT
        )
        marker = {"accent": "arrow", "blue": "arrow-blue", "green": "arrow", "dim": "arrow-dim"}.get(
            step.get("color", "accent"), "arrow"
        )
        dashed = step.get("dashed")
        label = step.get("label", "")
        begin = round(i * 0.9, 2)

        if step["from"] == step["to"]:
            loop_w = 56
            path = (
                f"M{a},{y - 8} C{a + loop_w},{y - 26} {a + loop_w},{y + 18} {a},{y + 6}"
            )
            out.append(
                f'<path d="{path}" fill="none" stroke="{color}" stroke-width="1.6" '
                f'marker-end="url(#{marker})" opacity="0.9"/>'
            )
            out.append(
                f'<text x="{a + loop_w + 8}" y="{y - 4}" font-size="11.5" fill="{TEXT}">'
                f"{esc(label)}</text>"
            )
        else:
            direction = 1 if b > a else -1
            x1 = a + direction * 8
            x2 = b - direction * 8
            dash = ' stroke-dasharray="6 5"' if dashed else ""
            out.append(
                f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="{color}" '
                f'stroke-width="1.6" opacity="0.9"{dash} marker-end="url(#{marker})"/>'
            )
            mid = (x1 + x2) / 2
            tw = text_width(label, 11.5, False) + 18
            out.append(
                f'<rect x="{mid - tw / 2}" y="{y - 25}" width="{tw}" height="19" rx="9" '
                f'fill="{PANEL_2}" stroke="{BORDER}" stroke-width="1"/>'
                f'<text x="{mid}" y="{y - 15.5}" font-size="11.5" fill="{TEXT}" '
                f'text-anchor="middle" dominant-baseline="central">{esc(label)}</text>'
            )
            # animated packet: travels in the first 18% of the cycle, then waits
            if not step.get("noPacket"):
                packets.append(
                    f'<circle r="4.5" fill="{color}" opacity="0.95">'
                    f'<animateMotion dur="{cycle:.2f}s" begin="{begin}s" '
                    f'repeatCount="indefinite" keyPoints="0;1;1" keyTimes="0;0.18;1" '
                    f'calcMode="linear" path="M{x1},{y} L{x2},{y}"/>'
                    f"</circle>"
                )
            # arrow pulse
            out.append(
                f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" stroke="{color}" '
                f'stroke-width="3.2" opacity="0" stroke-linecap="round">'
                f'<animate attributeName="opacity" dur="{cycle:.2f}s" begin="{begin}s" '
                f'repeatCount="indefinite" keyTimes="0;0.06;0.18;1" values="0;0.32;0;0"/>'
                f"</line>"
            )
        if step.get("note"):
            nx = min(a, b) if step["from"] != step["to"] else a
            out.append(
                f'<text x="{xs[step["from"]] + 8}" y="{y + 21}" font-size="10.5" '
                f'font-family="{MONO}" fill="{MUTE}">{esc(step["note"])}</text>'
            )

    out += packets
    if spec.get("legend", True):
        out.append(
            f'<text x="{pad}" y="{height - 16}" font-size="10.5" font-family="{MONO}" '
            f'fill="{MUTE}">每一段箭头就是一次真实的跨组件调用；圆点沿箭头移动 = 数据包。'
            f"（动画每 {cycle:.1f}s 循环一次）</text>"
        )
    out.append("</svg>")
    return "\n".join(out)


# ---------------------------------------------------------------- tree ----
def layout_tree(item, depth, x, widths, dims):
    label = item["label"]
    sub = item.get("sub")
    w = max(76, text_width(label, 12, True) + 30)
    h = 40 if not sub else 50
    children = item.get("children", [])
    if not children:
        cx = x + w / 2
        dims[id(item)] = (x, depth, w, h)
        return x + w + 18, cx
    cursor = x
    centers = []
    for child in children:
        cursor, cc = layout_tree(child, depth + 1, cursor, widths, dims)
        centers.append(cc)
    cx = (centers[0] + centers[-1]) / 2 if centers else x + w / 2
    dims[id(item)] = (cx - w / 2, depth, w, h)
    return cursor + 28, cx


def render_tree(spec) -> str:
    width = int(spec.get("width", 1180))
    root = spec["root"]
    dims = {}
    total_w, _ = layout_tree(root, 0, 40, [], dims)
    row_h = int(spec.get("rowHeight", 96))
    height = 120 + (max(d[1] for d in dims.values()) + 1) * row_h + 30
    out = svg_header(width, height, spec.get("title", "tree"))
    out += title_block({"title": spec.get("title"), "subtitle": spec.get("subtitle"),
                        "width": width})
    y0 = 118

    def draw(item):
        x, depth, w, h = dims[id(item)]
        y = y0 + depth * row_h
        out.append(
            box(x, y, w, h, item["label"], item.get("kind", "default"), 12.5, True, True)
        )
        if item.get("sub"):
            out.append(
                f'<text x="{x + w / 2}" y="{y + h - 10}" font-size="9.5" '
                f'font-family="{MONO}" fill="{MUTE}" text-anchor="middle">'
                f'{esc(item["sub"])}</text>'
            )
        for child in item.get("children", []):
            cx2, cdepth, cw, ch = dims[id(child)]
            px, py = x + w / 2, y + h
            cx, cy = cx2 + cw / 2, y0 + cdepth * row_h
            mid = (py + cy) / 2
            color = {"hit": GREEN, "miss": ACCENT, "accent": ACCENT}.get(
                child.get("edge", ""), BORDER
            )
            out.append(
                f'<path d="M{px},{py} C{px},{mid} {cx},{mid} {cx},{cy}" fill="none" '
                f'stroke="{color}" stroke-width="1.4" opacity="0.9" '
                f'marker-end="url(#{"arrow" if color != BORDER else "arrow-dim"})"/>'
            )
            if child.get("edge_label"):
                lx, ly = (px + cx) / 2, mid
                tw = text_width(child["edge_label"], 10, True) + 10
                out.append(
                    f'<rect x="{lx - tw / 2}" y="{ly - 9}" width="{tw}" height="16" rx="8" '
                    f'fill="{BG}" stroke="{BORDER}"/>'
                    f'<text x="{lx}" y="{ly}" font-size="10" font-family="{MONO}" '
                    f'fill="{DIM}" text-anchor="middle" dominant-baseline="central">'
                    f'{esc(child["edge_label"])}</text>'
                )
            draw(child)

    draw(root)
    out.append("</svg>")
    return "\n".join(out)


# ---------------------------------------------------------------- main ----
def build(spec) -> str:
    kind = spec.get("type", "arch")
    if kind == "flow":
        return render_flow(spec)
    if kind == "tree":
        return render_tree(spec)
    return render_arch(spec)


def validate(paths) -> int:
    bad = 0
    for path in paths:
        if path.name == "preview.svg":
            continue
        try:
            tree = ET.parse(path)
        except ET.ParseError as exc:
            print(f"INVALID {path}: {exc}")
            bad += 1
            continue
        has_anim = path.read_text(encoding="utf-8").find("animateMotion") >= 0
        print(f"ok  {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}"
              f"{'  (animated)' if has_anim else ''}")
    print(f"{len(paths) - bad}/{len(paths)} SVG files parse")
    return 1 if bad else 0


def main(argv) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("spec", nargs="?", help="JSON spec file")
    ap.add_argument("-o", "--out", help="output SVG path")
    ap.add_argument("--validate", action="store_true", help="parse every **/img/*.svg")
    args = ap.parse_args(argv)

    if args.validate:
        return validate(sorted(ROOT.glob("lessons/*/img/*.svg")) + sorted(ROOT.glob("docs/**/*.svg")))
    if not args.spec or not args.out:
        ap.error("need a spec file and -o out.svg")
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    out = build(spec)
    target = Path(args.out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(out + "\n", encoding="utf-8")
    print(f"wrote {target} ({len(out)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
