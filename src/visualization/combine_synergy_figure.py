"""
Combine the four final label-relation panels used in the paper draft.

The panel images must already be generated from src.visualization.plot_label_synergy.
This script only composes them into a 2x2 figure and does not alter data values.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def load_image(path: Path) -> Image.Image:
    if not path.exists():
        raise FileNotFoundError(f"Missing panel image: {path}")
    return Image.open(path).convert("RGB")


def resize_to_fit(image: Image.Image, max_width: int, max_height: int) -> Image.Image:
    scale = min(max_width / image.width, max_height / image.height)
    size = (round(image.width * scale), round(image.height * scale))
    return image.resize(size, Image.Resampling.LANCZOS)


def resolve_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
    ]
    for candidate in candidates:
        path = Path(candidate)
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def compose(
    panel_paths: list[Path],
    output: Path,
    cell_width: int,
    cell_height: int,
    margin: int,
    gap: int,
    label_font_size: int,
) -> None:
    panels = [load_image(path) for path in panel_paths]
    labels = ["a", "b", "c", "d"]
    font = resolve_font(label_font_size)

    width = margin * 2 + cell_width * 2 + gap
    height = margin * 2 + cell_height * 2 + gap
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)

    for index, (label, panel) in enumerate(zip(labels, panels)):
        row, col = divmod(index, 2)
        x0 = margin + col * (cell_width + gap)
        y0 = margin + row * (cell_height + gap)
        resized = resize_to_fit(panel, cell_width, cell_height)
        x = x0 + (cell_width - resized.width) // 2
        y = y0 + (cell_height - resized.height) // 2
        canvas.paste(resized, (x, y))
        draw.text((x0 + 8, y0 + 8), label, fill=(0, 0, 0), font=font)

    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, quality=95)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compose the final 2x2 label synergy figure.")
    parser.add_argument("--panel_a", type=Path, required=True, help="Symmetric excess self-attention heatmap.")
    parser.add_argument("--panel_b", type=Path, required=True, help="Model symmetric coupling heatmap.")
    parser.add_argument("--panel_c", type=Path, required=True, help="True-label phi correlation heatmap.")
    parser.add_argument("--panel_d", type=Path, required=True, help="Synergy/antagonism network.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cell_width", type=int, default=1450)
    parser.add_argument("--cell_height", type=int, default=1120)
    parser.add_argument("--margin", type=int, default=35)
    parser.add_argument("--gap", type=int, default=35)
    parser.add_argument("--label_font_size", type=int, default=70)
    args = parser.parse_args()

    compose(
        [args.panel_a, args.panel_b, args.panel_c, args.panel_d],
        args.output,
        args.cell_width,
        args.cell_height,
        args.margin,
        args.gap,
        args.label_font_size,
    )
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
