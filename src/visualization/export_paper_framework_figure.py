"""Rebuild paper Fig. 1 with Times New Roman typography.

The editable lower-panel source is embedded in the draw.io PNG.  This script
extracts that XML, normalizes every draw.io label to Times New Roman, exports
it at high resolution, rebuilds the raster-only dataset panel with editable
Matplotlib text, and combines both panels into the final paper figure.
"""

from __future__ import annotations

import argparse
import io
import os
import re
import struct
import subprocess
import tempfile
import urllib.parse
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image


DEFAULT_DRAWIO_PNG = Path("绘图/数据集+模型架构图.drawio.png")
DEFAULT_DATASET_RASTER = Path("绘图/ChatGPT Image 2026年5月14日 18_54_57.png")
DEFAULT_DRAWIO_SOURCE = Path("绘图/数据集+模型架构图_TimesNewRoman.drawio")
DEFAULT_OUTPUT = Path("论文/img/图 1：LRTox整体框架.png")
DRAWIO_BIN = Path("/Applications/draw.io.app/Contents/MacOS/draw.io")
TIMES_NEW_ROMAN = Path("/System/Library/Fonts/Supplemental/Times New Roman.ttf")


def extract_embedded_drawio_xml(png_path: Path) -> str:
    payload = png_path.read_bytes()
    if payload[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a PNG file: {png_path}")

    offset = 8
    while offset < len(payload):
        length = struct.unpack(">I", payload[offset : offset + 4])[0]
        chunk_type = payload[offset + 4 : offset + 8]
        chunk_data = payload[offset + 8 : offset + 8 + length]
        offset += 12 + length
        if chunk_type == b"tEXt":
            keyword, encoded = chunk_data.split(b"\x00", 1)
            if keyword == b"mxfile":
                return urllib.parse.unquote(encoded.decode("utf-8"))
            continue
        if chunk_type != b"zTXt":
            continue
        keyword, compressed = chunk_data.split(b"\x00", 1)
        if keyword != b"mxfile":
            continue
        if not compressed or compressed[0] != 0:
            raise ValueError("Unsupported draw.io PNG compression method")
        encoded_xml = zlib.decompress(compressed[1:]).decode("utf-8")
        return urllib.parse.unquote(encoded_xml)
    raise ValueError(f"No embedded draw.io XML found in {png_path}")


def normalize_drawio_fonts(xml_text: str) -> str:
    root = ET.fromstring(xml_text)
    for cell in root.iter("mxCell"):
        style = cell.get("style")
        if style is not None:
            parts = [
                part
                for part in style.split(";")
                if part and not part.startswith("fontFamily=")
            ]
            parts.append("fontFamily=Times New Roman")
            cell.set("style", ";".join(parts) + ";")

        value = cell.get("value")
        if not value:
            continue
        value = re.sub(
            r'face=("|\')[^"\']*(\1)',
            'face="Times New Roman"',
            value,
            flags=re.IGNORECASE,
        )
        value = re.sub(
            r"font-family\s*:\s*[^;\"]+",
            "font-family: Times New Roman",
            value,
            flags=re.IGNORECASE,
        )
        cell.set("value", value)

    return ET.tostring(root, encoding="unicode")


def export_drawio(drawio_source: Path, output_png: Path, scale: int) -> None:
    if not DRAWIO_BIN.exists():
        raise FileNotFoundError(f"draw.io executable not found: {DRAWIO_BIN}")
    drawio_source = drawio_source.resolve()
    output_png = output_png.resolve()
    subprocess.run(
        [
            str(DRAWIO_BIN),
            "--no-sandbox",
            "--disable-gpu",
            "--export",
            "--format",
            "png",
            "--crop",
            "--scale",
            str(scale),
            "--output",
            str(output_png),
            str(drawio_source),
        ],
        check=True,
    )


def configure_font() -> str:
    if not TIMES_NEW_ROMAN.exists():
        raise FileNotFoundError(f"Times New Roman not found: {TIMES_NEW_ROMAN}")
    fm.fontManager.addfont(str(TIMES_NEW_ROMAN))
    family = fm.FontProperties(fname=str(TIMES_NEW_ROMAN)).get_name()
    plt.rcParams.update(
        {
            "font.family": family,
            "mathtext.fontset": "stix",
            "figure.facecolor": "white",
        }
    )
    return family


def add_crop(ax: plt.Axes, source: Image.Image, box: tuple[int, int, int, int], extent) -> None:
    crop = source.crop(box)
    ax.imshow(crop, extent=extent, aspect="auto", interpolation="lanczos", zorder=3)


def build_dataset_panel(source_path: Path, width_px: int) -> Image.Image:
    configure_font()
    source = Image.open(source_path).convert("RGBA")
    fig, ax = plt.subplots(figsize=(12.0, 3.7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.7)
    ax.axis("off")

    box_style = dict(boxstyle="round,pad=0.04,rounding_size=0.08")
    ax.text(0.08, 3.52, "a", fontsize=22, fontweight="bold", va="top")

    # Reuse only the non-textual artwork from the original raster panel.  The
    # coordinates below are in the original 2083 x 755 image space.
    add_crop(ax, source, (70, 12, 445, 175), (0.45, 2.55, 3.08, 3.65))
    add_crop(ax, source, (25, 462, 530, 625), (0.28, 3.12, 0.67, 1.48))
    add_crop(ax, source, (650, 150, 1125, 320), (3.92, 6.72, 1.94, 2.92))
    add_crop(ax, source, (820, 472, 945, 625), (4.74, 5.48, 0.66, 1.47))

    swiss = FancyBboxPatch(
        (0.35, 1.70), 2.85, 0.84, **box_style,
        facecolor="#F4F7FA", edgecolor="#333333", linewidth=1.0,
    )
    dedup = FancyBboxPatch(
        (3.68, 1.70), 3.42, 1.72, **box_style,
        facecolor="#E7EEF8", edgecolor="#333333", linewidth=1.0,
    )
    split = FancyBboxPatch(
        (7.48, 0.45), 4.28, 2.97, **box_style,
        facecolor="#FFFFFF", edgecolor="#333333", linewidth=1.0,
    )
    for patch in (swiss, dedup, split):
        ax.add_patch(patch)

    ax.text(1.78, 2.30, "Swiss-Prot", ha="center", va="center", fontsize=15, fontweight="bold")
    ax.text(
        1.78, 1.93,
        "High-quality manually reviewed,\nscreening, and filtering",
        ha="center", va="center", fontsize=11.5,
    )
    ax.text(
        5.39, 3.20,
        "Deduplication and\nsequence-to-text description mapping",
        ha="center", va="center", fontsize=14, fontweight="bold",
    )
    ax.text(1.70, 0.47, "FASTA files of 11\ntoxic proteins", ha="center", va="center", fontsize=13)
    ax.text(5.10, 0.45, "Sequence-text JSON file", ha="center", va="center", fontsize=13)
    ax.text(9.62, 3.20, "Category-balanced data splitting", ha="center", va="center", fontsize=15, fontweight="bold")

    arrow_kwargs = dict(arrowstyle="-|>", mutation_scale=14, linewidth=1.2, color="#111111")
    for start, end in (
        ((1.78, 3.08), (1.78, 2.56)),
        ((1.78, 1.70), (1.78, 1.52)),
        ((3.10, 1.08), (3.64, 2.20)),
        ((5.39, 1.70), (5.18, 1.49)),
        ((5.48, 1.05), (7.44, 2.05)),
        ((7.10, 2.55), (7.44, 2.55)),
    ):
        ax.add_patch(FancyArrowPatch(start, end, **arrow_kwargs))

    pie_ax = ax.inset_axes([0.675, 0.20, 0.235, 0.62])
    pie_ax.pie(
        [72, 18, 10],
        colors=["#1677B8", "#A9CCE6", "#17D4D4"],
        startangle=90,
        counterclock=False,
        explode=[0, 0.06, 0.06],
        wedgeprops={"edgecolor": "#333333", "linewidth": 0.7},
        autopct="%1.0f%%",
        textprops={"fontsize": 11, "fontfamily": "Times New Roman"},
    )
    pie_ax.axis("equal")
    ax.text(10.92, 1.00, "Training Set\n72%", ha="center", va="center", fontsize=11.5)
    ax.text(8.00, 1.58, "Validation Set\n18%", ha="center", va="center", fontsize=11.5)
    ax.text(8.20, 2.36, "Test Set\n10%", ha="center", va="center", fontsize=11.5)

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    buffer.seek(0)
    panel = Image.open(buffer).convert("RGB")
    target_height = round(panel.height * width_px / panel.width)
    return panel.resize((width_px, target_height), Image.Resampling.LANCZOS)


def build_figure(
    drawio_png: Path,
    dataset_raster: Path,
    drawio_source: Path,
    output: Path,
    scale: int,
    dpi: int,
) -> None:
    xml_text = extract_embedded_drawio_xml(drawio_png)
    normalized_xml = normalize_drawio_fonts(xml_text)
    drawio_source.parent.mkdir(parents=True, exist_ok=True)
    drawio_source.write_text(normalized_xml, encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="paper_fig1_") as tmp_dir:
        exported = Path(tmp_dir) / "framework_full.png"
        export_drawio(drawio_source, exported, scale)
        full = Image.open(exported).convert("RGB")

        # The embedded source uses the upper 29% for a raster dataset panel.
        # Retain the editable model panel below it, including the panel label b.
        lower_start = round(full.height * 0.287)
        lower = full.crop((0, lower_start, full.width, full.height))
        upper = build_dataset_panel(dataset_raster, full.width)

        gap = max(8, round(full.width * 0.006))
        canvas = Image.new("RGB", (full.width, upper.height + gap + lower.height), "white")
        canvas.paste(upper, (0, 0))
        canvas.paste(lower, (0, upper.height + gap))

        output.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(output, dpi=(dpi, dpi), optimize=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export paper Fig. 1 with Times New Roman.")
    parser.add_argument("--drawio_png", type=Path, default=DEFAULT_DRAWIO_PNG)
    parser.add_argument("--dataset_raster", type=Path, default=DEFAULT_DATASET_RASTER)
    parser.add_argument("--drawio_source", type=Path, default=DEFAULT_DRAWIO_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--dpi", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_figure(
        args.drawio_png,
        args.dataset_raster,
        args.drawio_source,
        args.output,
        args.scale,
        args.dpi,
    )
    print(f"Saved draw.io source: {args.drawio_source}")
    print(f"Saved figure: {args.output}")


if __name__ == "__main__":
    main()
