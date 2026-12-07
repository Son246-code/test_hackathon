"""Render a nesting solution JSON as an SVG with Y-axis properly flipped upward.

Usage:
    python visualize.py input.json output.json output.svg
"""

from __future__ import annotations

import html
import json
import sys
from typing import Any

from checker import check_solution

PALETTE = [
    "#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F",
    "#EDC948", "#B07AA1", "#FF9DA7", "#9C755F", "#BAB0AC",
    "#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD",
    "#8C564B", "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF",
]


def render_svg(input_data: dict[str, Any], output_data: dict[str, Any], svg_path: str) -> None:
    L = float(input_data["L"])
    W = float(input_data["W"])
    res = check_solution(input_data, output_data)
    radii = {p["id"]: float(p["radius"]) for p in input_data.get("pieces", []) if "radius" in p}

    scale = 0.22  # 6000x1500 mm -> 1320x330 px
    pad_top = 48
    pad = 16
    vw = L * scale + 2 * pad
    vh = W * scale + pad_top + pad

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{vw:.1f}" height="{vh:.1f}" viewBox="0 0 {vw:.1f} {vh:.1f}">',
        f'<rect width="100%" height="100%" fill="#f8fafc"/>',
        f'<text x="{pad}" y="28" font-family="Segoe UI, Arial, sans-serif" font-size="16" font-weight="600" fill="#0f172a">'
        f'IT Hackathon 2026 | valid={res["valid"]} | n={res["n"]} | Util={res["utilization"]*100:.2f}% | WA={res["WA"]:,.1f} mm²</text>',
        f'<g transform="translate({pad},{pad_top}) scale({scale:.6f})">',
        f'<rect x="0" y="0" width="{L}" height="{W}" fill="#ffffff" stroke="#1e293b" stroke-width="6"/>',
    ]

    for pl in output_data.get("placements", []):
        sid = int(pl["set_id"])
        pid = str(pl["piece_id"])
        color = PALETTE[(sid - 1) % len(PALETTE)]
        title = html.escape(f"set {sid} - {pid}")
        if "vertices" in pl:
            pts_str = " ".join(f"{x:.3f},{W - y:.3f}" for x, y in pl["vertices"])
            lines.append(
                f'<polygon points="{pts_str}" fill="{color}" fill-opacity="0.72" '
                f'stroke="#0f172a" stroke-width="1.5"><title>{title}</title></polygon>'
            )
        elif "center" in pl:
            cx, cy = pl["center"]
            r = radii[pid]
            lines.append(
                f'<circle cx="{cx:.3f}" cy="{W - cy:.3f}" r="{r:.3f}" fill="{color}" fill-opacity="0.72" '
                f'stroke="#0f172a" stroke-width="1.5"><title>{title}</title></circle>'
            )

    lines.append("</g></svg>")
    with open(svg_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> int:
    if len(sys.argv) != 4:
        print("Usage: python visualize.py <input.json> <output.json> <output.svg>", file=sys.stderr)
        return 2
    with open(sys.argv[1], "r", encoding="utf-8") as f:
        inp = json.load(f)
    with open(sys.argv[2], "r", encoding="utf-8") as f:
        out = json.load(f)
    render_svg(inp, out, sys.argv[3])
    print(f"Saved SVG to {sys.argv[3]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
