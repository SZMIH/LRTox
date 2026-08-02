#!/usr/bin/env python3
"""Rebuild Figure 1a as editable Draw.io elements.

The original panel was embedded as one raster image. This script replaces it
with independent text, vector icons, dashed containers, and connectors while
leaving Figure 1b unchanged.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from urllib.parse import quote
import xml.etree.ElementTree as ET


OLD_PANEL_ID = "2vw0SFg3drhYNi_q_UJF-1"
ID_PREFIX = "fig1a-native-"


def svg_data_uri(svg: str) -> str:
    return "data:image/svg+xml," + quote(svg, safe="")


def fasta_svg() -> str:
    pages = []
    for x, y in ((8, 14), (38, 8), (68, 17), (98, 10)):
        pages.append(
            f"""<g transform="translate({x},{y})">
            <path d="M0 0 H30 L42 12 V58 H0 Z" fill="#ffffff" stroke="#0879d9" stroke-width="4"/>
            <path d="M30 0 V12 H42" fill="#d8ecff" stroke="#0879d9" stroke-width="4"/>
            <path d="M8 23 H31 M8 31 H34 M8 39 H30 M8 47 H25" stroke="#8f9aa6" stroke-width="2"/>
            </g>"""
        )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="150" height="82" viewBox="0 0 150 82">
    {''.join(pages)}
    </svg>"""


def mapping_svg() -> str:
    return """<svg xmlns="http://www.w3.org/2000/svg" width="300" height="92" viewBox="0 0 300 92">
    <defs>
      <marker id="arrow" markerWidth="5" markerHeight="5" refX="4.5" refY="2.5" orient="auto">
        <path d="M0,0 L5,2.5 L0,5 Z" fill="#167ac6"/>
      </marker>
    </defs>
    <g font-family="Times New Roman" font-size="8" font-weight="bold" text-anchor="middle">
      <g transform="translate(1,7)">
        <rect x="0" y="0" width="72" height="22" rx="5" fill="#f5fbff" stroke="#167ac6" stroke-width="1.5"/>
        <path d="M10 11 H62" stroke="#7b9bb2" stroke-width="1.3"/>
        <g transform="translate(12,11)"><circle r="7" fill="#4b9bd3"/><text y="3" fill="#fff">M</text></g>
        <g transform="translate(24,11)"><circle r="7" fill="#73b87f"/><text y="3" fill="#fff">K</text></g>
        <g transform="translate(36,11)"><circle r="7" fill="#e4b44c"/><text y="3" fill="#fff">L</text></g>
        <g transform="translate(48,11)"><circle r="7" fill="#d86d6d"/><text y="3" fill="#fff">C</text></g>
        <g transform="translate(60,11)"><circle r="7" fill="#7a83c5"/><text y="3" fill="#fff">V</text></g>
      </g>
      <g transform="translate(6,35)">
        <rect x="0" y="0" width="72" height="22" rx="5" fill="#ffffff" stroke="#167ac6" stroke-width="1.5"/>
        <path d="M10 11 H62" stroke="#7b9bb2" stroke-width="1.3"/>
        <g transform="translate(12,11)"><circle r="7" fill="#4b9bd3"/><text y="3" fill="#fff">M</text></g>
        <g transform="translate(24,11)"><circle r="7" fill="#73b87f"/><text y="3" fill="#fff">K</text></g>
        <g transform="translate(36,11)"><circle r="7" fill="#e4b44c"/><text y="3" fill="#fff">L</text></g>
        <g transform="translate(48,11)"><circle r="7" fill="#d86d6d"/><text y="3" fill="#fff">C</text></g>
        <g transform="translate(60,11)"><circle r="7" fill="#7a83c5"/><text y="3" fill="#fff">V</text></g>
      </g>
      <g transform="translate(1,63)">
        <rect x="0" y="0" width="72" height="22" rx="5" fill="#f5fbff" stroke="#167ac6" stroke-width="1.5"/>
        <path d="M10 11 H62" stroke="#7b9bb2" stroke-width="1.3"/>
        <g transform="translate(12,11)"><circle r="7" fill="#73b87f"/><text y="3" fill="#fff">G</text></g>
        <g transform="translate(24,11)"><circle r="7" fill="#d86d6d"/><text y="3" fill="#fff">C</text></g>
        <g transform="translate(36,11)"><circle r="7" fill="#4b9bd3"/><text y="3" fill="#fff">S</text></g>
        <g transform="translate(48,11)"><circle r="7" fill="#73b87f"/><text y="3" fill="#fff">K</text></g>
        <g transform="translate(60,11)"><circle r="7" fill="#e4b44c"/><text y="3" fill="#fff">L</text></g>
      </g>
      <g transform="translate(122,17)">
        <rect x="0" y="0" width="72" height="24" rx="6" fill="#e8f5ff" stroke="#0b6fb7" stroke-width="1.8"/>
        <path d="M10 12 H62" stroke="#7b9bb2" stroke-width="1.3"/>
        <g transform="translate(11,12)"><circle r="7" fill="#4b9bd3"/><text y="3" fill="#fff">M</text></g>
        <g transform="translate(24,12)"><circle r="7" fill="#73b87f"/><text y="3" fill="#fff">K</text></g>
        <g transform="translate(37,12)"><circle r="7" fill="#e4b44c"/><text y="3" fill="#fff">L</text></g>
        <g transform="translate(50,12)"><circle r="7" fill="#d86d6d"/><text y="3" fill="#fff">C</text></g>
        <g transform="translate(63,12)"><circle r="7" fill="#7a83c5"/><text y="3" fill="#fff">V</text></g>
      </g>
      <g transform="translate(122,52)">
        <rect x="0" y="0" width="72" height="24" rx="6" fill="#e8f5ff" stroke="#0b6fb7" stroke-width="1.8"/>
        <path d="M10 12 H62" stroke="#7b9bb2" stroke-width="1.3"/>
        <g transform="translate(11,12)"><circle r="7" fill="#73b87f"/><text y="3" fill="#fff">G</text></g>
        <g transform="translate(24,12)"><circle r="7" fill="#d86d6d"/><text y="3" fill="#fff">C</text></g>
        <g transform="translate(37,12)"><circle r="7" fill="#4b9bd3"/><text y="3" fill="#fff">S</text></g>
        <g transform="translate(50,12)"><circle r="7" fill="#73b87f"/><text y="3" fill="#fff">K</text></g>
        <g transform="translate(63,12)"><circle r="7" fill="#e4b44c"/><text y="3" fill="#fff">L</text></g>
      </g>
    </g>
    <path d="M96 46 H115" stroke="#167ac6" stroke-width="1.8" marker-end="url(#arrow)"/>
    <path d="M201 46 H220" stroke="#167ac6" stroke-width="1.8" marker-end="url(#arrow)"/>
    <path d="M80 17 L84 21 L91 12" fill="none" stroke="#26a269" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M81 41 L90 50 M90 41 L81 50" fill="none" stroke="#d45151" stroke-width="2.2" stroke-linecap="round"/>
    <path d="M80 72 L84 76 L91 67" fill="none" stroke="#26a269" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
    <g transform="translate(228,14)">
      <rect x="0" y="0" width="10" height="10" fill="#167ac6" stroke="#0b4d80"/>
      <rect x="0" y="18" width="10" height="10" fill="#6bb6ed" stroke="#0b4d80"/>
      <rect x="0" y="36" width="10" height="10" fill="#167ac6" stroke="#0b4d80"/>
      <rect x="0" y="54" width="10" height="10" fill="#6bb6ed" stroke="#0b4d80"/>
      <path d="M17 5 H49 M17 12 H41 M17 23 H51 M17 30 H43 M17 41 H49 M17 48 H38 M17 59 H50 M17 66 H44" stroke="#505963" stroke-width="2"/>
    </g>
    </svg>"""


def update_model_panel(graph_root: ET.Element) -> None:
    """Synchronize Figure 1b with the final ESM2-650M configuration."""
    replacements = {
        "bCr7iWAkFrQ68WRUvd5o-83": '<font face="Times New Roman" style="font-size: 14px;"><b>LoRA-Adapted ESM2-650M Encoder</b></font>',
        "bCr7iWAkFrQ68WRUvd5o-186": '<font style="font-size: 15px;">ESM2 Tokenization</font>',
        "bCr7iWAkFrQ68WRUvd5o-187": '<font style="font-size: 15px;">RoPE</font>',
        "xByxVFvM3PINXobiDVSx-3": "Self-Attention (20 Heads)",
        "xByxVFvM3PINXobiDVSx-11": "Hidden Dim<div>1280</div>",
        "xByxVFvM3PINXobiDVSx-16": "GELU FFN",
        "xByxVFvM3PINXobiDVSx-38": "LoRA<br>Q/K/V",
        "xByxVFvM3PINXobiDVSx-1": '<font style="font-size: 14px;">33×</font>',
        "Zdp8Lgzgq1iy3-Fyxl2e-1": '<font face="Times New Roman" style="font-size: 14px;"><b>Representation-Space Mixup Module</b></font>',
        "Zdp8Lgzgq1iy3-Fyxl2e-3": "Pairwise Sample Selection",
        "Zdp8Lgzgq1iy3-Fyxl2e-5": "Feature Interpolation",
        "Zdp8Lgzgq1iy3-Fyxl2e-8": "Soft-Label Interpolation",
        "Zdp8Lgzgq1iy3-Fyxl2e-9": "Concatenate Mixed Samples",
        "qfOq2xtfArn2bcyjwvbD-191": "BCE + Soft-Jaccard Loss",
        "2mJSImQixZ6x-cZul_FZ-33": '<font face="Times New Roman" style="font-size: 14px;"><b>Joint Label-Wise and Set-Level Optimization</b></font>',
    }
    found = set()
    for cell in graph_root.findall("mxCell"):
        cell_id = cell.get("id")
        if cell_id in replacements:
            cell.set("value", replacements[cell_id])
            style = cell.get("style", "")
            if "fontFamily=" not in style:
                style += ";fontFamily=Times New Roman"
            cell.set("style", style)
            found.add(cell_id)
    missing = set(replacements) - found
    if missing:
        raise RuntimeError(f"Figure 1b cells not found: {sorted(missing)}")


def json_svg() -> str:
    return """<svg xmlns="http://www.w3.org/2000/svg" width="64" height="78" viewBox="0 0 64 78">
    <path d="M8 3 H43 L57 17 V74 H8 Z" fill="#ffffff" stroke="#111111" stroke-width="3"/>
    <path d="M43 3 V17 H57" fill="#e9eef2" stroke="#111111" stroke-width="3"/>
    <text x="32" y="52" text-anchor="middle" font-family="Times New Roman" font-size="25" font-weight="bold">{ }</text>
    </svg>"""


def pie_svg() -> str:
    values = (72, 18, 10)
    colors = ("#0878c1", "#a9cee9", "#11d6d1")
    labels = ("72%", "18%", "10%")
    cx = cy = 105.0
    radius = 86.0
    angle = -90.0
    paths = []
    texts = []
    for value, color, label in zip(values, colors, labels):
        end = angle + value * 3.6
        x1 = cx + radius * math.cos(math.radians(angle))
        y1 = cy + radius * math.sin(math.radians(angle))
        x2 = cx + radius * math.cos(math.radians(end))
        y2 = cy + radius * math.sin(math.radians(end))
        large_arc = 1 if value > 50 else 0
        paths.append(
            f'<path d="M {cx:.2f} {cy:.2f} L {x1:.2f} {y1:.2f} '
            f'A {radius:.2f} {radius:.2f} 0 {large_arc} 1 {x2:.2f} {y2:.2f} Z" '
            f'fill="{color}" stroke="#ffffff" stroke-width="3"/>'
        )
        mid = math.radians((angle + end) / 2)
        text_radius = 53 if value == 72 else 64
        tx = cx + text_radius * math.cos(mid)
        ty = cy + text_radius * math.sin(mid) + 5
        texts.append(
            f'<text x="{tx:.2f}" y="{ty:.2f}" text-anchor="middle" '
            f'font-family="Times New Roman" font-size="15" font-weight="bold">{label}</text>'
        )
        angle = end
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="210" height="210" viewBox="0 0 210 210">'
        + ''.join(paths)
        + ''.join(texts)
        + '</svg>'
    )


def uniprot_svg() -> str:
    dots = []
    center_x, center_y = 144, 47
    for index, radius in enumerate((4, 5, 6, 7, 8, 9, 10, 9, 8, 6)):
        angle = math.radians(-125 + index * 27)
        x = center_x + 37 * math.cos(angle)
        y = center_y + 37 * math.sin(angle)
        dots.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}" fill="#087bb9"/>')
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="190" height="92" viewBox="0 0 190 92">'
        '<text x="4" y="61" font-family="Times New Roman" font-size="47" font-weight="bold" fill="#087bb9">UniProt</text>'
        + ''.join(dots)
        + '</svg>'
    )


def add_vertex(root: ET.Element, cell_id: str, value: str, style: str, x: float, y: float, w: float, h: float) -> ET.Element:
    cell = ET.SubElement(
        root,
        "mxCell",
        {"id": cell_id, "value": value, "style": style, "vertex": "1", "parent": "1"},
    )
    ET.SubElement(
        cell,
        "mxGeometry",
        {"x": f"{x:.2f}", "y": f"{y:.2f}", "width": f"{w:.2f}", "height": f"{h:.2f}", "as": "geometry"},
    )
    return cell


def add_edge(root: ET.Element, cell_id: str, x1: float, y1: float, x2: float, y2: float, points: list[tuple[float, float]] | None = None) -> None:
    style = (
        "edgeStyle=orthogonalEdgeStyle;rounded=0;orthogonalLoop=1;jettySize=auto;"
        "html=1;endArrow=block;endFill=1;strokeColor=#111111;strokeWidth=1.6;"
    )
    cell = ET.SubElement(root, "mxCell", {"id": cell_id, "style": style, "edge": "1", "parent": "1"})
    geometry = ET.SubElement(cell, "mxGeometry", {"relative": "1", "as": "geometry"})
    ET.SubElement(geometry, "mxPoint", {"x": f"{x1:.2f}", "y": f"{y1:.2f}", "as": "sourcePoint"})
    ET.SubElement(geometry, "mxPoint", {"x": f"{x2:.2f}", "y": f"{y2:.2f}", "as": "targetPoint"})
    if points:
        array = ET.SubElement(geometry, "Array", {"as": "points"})
        for x, y in points:
            ET.SubElement(array, "mxPoint", {"x": f"{x:.2f}", "y": f"{y:.2f}"})


def add_line(root: ET.Element, cell_id: str, x1: float, y1: float, x2: float, y2: float) -> None:
    style = "edgeStyle=none;html=1;endArrow=none;startArrow=none;strokeColor=#555555;strokeWidth=1.2;"
    cell = ET.SubElement(root, "mxCell", {"id": cell_id, "style": style, "edge": "1", "parent": "1"})
    geometry = ET.SubElement(cell, "mxGeometry", {"relative": "1", "as": "geometry"})
    ET.SubElement(geometry, "mxPoint", {"x": f"{x1:.2f}", "y": f"{y1:.2f}", "as": "sourcePoint"})
    ET.SubElement(geometry, "mxPoint", {"x": f"{x2:.2f}", "y": f"{y2:.2f}", "as": "targetPoint"})


def image_style(svg: str) -> str:
    return (
        "shape=image;html=1;verticalLabelPosition=bottom;verticalAlign=top;"
        "imageAspect=0;aspect=fixed;strokeColor=none;fillColor=none;image="
        + svg_data_uri(svg)
        + ";"
    )


def rebuild(source: Path, output: Path, component_dir: Path) -> None:
    component_dir.mkdir(parents=True, exist_ok=True)
    components = {
        "01_UniProt标志.svg": uniprot_svg(),
        "02_FASTA文件组.svg": fasta_svg(),
        "03_序列去重与文本映射.svg": mapping_svg(),
        "04_JSON文件.svg": json_svg(),
        "05_数据集划分饼图.svg": pie_svg(),
    }
    for name, svg in components.items():
        (component_dir / name).write_text(svg, encoding="utf-8")

    tree = ET.parse(source)
    graph_root = tree.getroot().find("diagram/mxGraphModel/root")
    if graph_root is None:
        raise RuntimeError("Invalid Draw.io file: mxGraphModel/root not found")

    for cell in list(graph_root):
        cell_id = cell.get("id", "")
        geometry = cell.find("mxGeometry")
        is_stray_text = (
            (cell.get("value") or "").strip() == "Text"
            and geometry is not None
            and geometry.get("x") == "960"
            and geometry.get("y") == "505"
        )
        if cell_id == OLD_PANEL_ID or cell_id.startswith(ID_PREFIX) or is_stray_text:
            graph_root.remove(cell)

    update_model_panel(graph_root)

    text_base = (
        "text;html=1;strokeColor=none;fillColor=none;align=center;verticalAlign=middle;"
        "whiteSpace=wrap;rounded=0;fontFamily=Times New Roman;fontColor=#111111;spacing=0;"
    )
    dashed_box = (
        "rounded=1;whiteSpace=wrap;html=1;dashed=1;dashPattern=3 3;strokeColor=#808080;"
        "strokeWidth=1.4;fillColor=#ffffff;fillOpacity=0;shadow=0;fontFamily=Times New Roman;"
    )

    add_vertex(graph_root, ID_PREFIX + "left-box", "", dashed_box, 285, 34, 250, 285)
    add_vertex(graph_root, ID_PREFIX + "uniprot", "", image_style(components["01_UniProt标志.svg"]), 324, 41, 172, 72)
    add_edge(graph_root, ID_PREFIX + "arrow-logo", 410, 110, 410, 127)
    add_vertex(graph_root, ID_PREFIX + "swiss-box", "", dashed_box, 315, 127, 190, 69)
    add_vertex(graph_root, ID_PREFIX + "swiss-title", "Swiss-Prot", text_base + "fontSize=17;fontStyle=1;", 327, 131, 166, 23)
    add_vertex(
        graph_root,
        ID_PREFIX + "swiss-desc",
        "High-quality manual retrieval,<br>screening, and filtering",
        text_base + "fontSize=14;",
        324,
        153,
        172,
        37,
    )
    add_edge(graph_root, ID_PREFIX + "arrow-swiss", 410, 196, 410, 213)
    add_vertex(graph_root, ID_PREFIX + "fasta", "", image_style(components["02_FASTA文件组.svg"]), 331, 212, 158, 73)
    add_vertex(
        graph_root,
        ID_PREFIX + "fasta-label",
        "FASTA files for 11<br>toxicity labels",
        text_base + "fontSize=15;fontStyle=1;",
        321,
        282,
        178,
        32,
    )

    add_vertex(graph_root, ID_PREFIX + "mapping-box", "", dashed_box, 565, 34, 305, 162)
    add_vertex(
        graph_root,
        ID_PREFIX + "mapping-title",
        "Deduplication and<br>sequence-to-text description mapping",
        text_base + "fontSize=15;fontStyle=1;",
        580,
        41,
        275,
        38,
    )
    add_vertex(graph_root, ID_PREFIX + "mapping-icon", "", image_style(components["03_序列去重与文本映射.svg"]), 573, 82, 289, 86)
    add_edge(graph_root, ID_PREFIX + "arrow-fasta-mapping", 535, 249, 565, 119, [(550, 249), (550, 119)])
    add_edge(graph_root, ID_PREFIX + "arrow-mapping-json", 718, 196, 718, 224)
    add_vertex(graph_root, ID_PREFIX + "json", "", image_style(components["04_JSON文件.svg"]), 692, 222, 52, 64)
    add_vertex(
        graph_root,
        ID_PREFIX + "json-label",
        "Sequence-text JSON file",
        text_base + "fontSize=15;fontStyle=1;",
        625,
        288,
        186,
        24,
    )

    add_vertex(graph_root, ID_PREFIX + "split-box", "", dashed_box, 900, 34, 337, 285)
    add_vertex(
        graph_root,
        ID_PREFIX + "split-title",
        "Category-balanced data splitting",
        text_base + "fontSize=17;fontStyle=1;",
        923,
        42,
        291,
        28,
    )
    add_vertex(graph_root, ID_PREFIX + "pie", "", image_style(components["05_数据集划分饼图.svg"]), 975, 84, 205, 205)
    add_vertex(graph_root, ID_PREFIX + "test-label", "Test set<br>10%", text_base + "fontSize=15;", 915, 94, 72, 38)
    add_vertex(graph_root, ID_PREFIX + "val-label", "Validation set<br>18%", text_base + "fontSize=15;", 907, 157, 84, 40)
    add_vertex(graph_root, ID_PREFIX + "train-label", "Training set<br>72%", text_base + "fontSize=15;", 1156, 224, 72, 40)
    add_line(graph_root, ID_PREFIX + "leader-test", 983, 114, 1017, 118)
    add_line(graph_root, ID_PREFIX + "leader-val", 987, 176, 1012, 179)
    add_line(graph_root, ID_PREFIX + "leader-train", 1156, 242, 1139, 228)
    add_edge(graph_root, ID_PREFIX + "arrow-json-split", 744, 254, 900, 165, [(880, 254), (880, 165)])

    ET.indent(tree, space="  ")
    tree.write(output, encoding="utf-8", xml_declaration=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("绘图/数据集+模型架构图_TimesNewRoman.drawio"),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--component-dir",
        type=Path,
        default=Path("绘图/图1a_svg组件"),
    )
    args = parser.parse_args()
    output = args.output or args.source
    rebuild(args.source, output, args.component_dir)


if __name__ == "__main__":
    main()
