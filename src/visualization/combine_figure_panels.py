"""
Combine separately generated figures into one multi-panel paper figure.

Default layout is a vertical stack because the current panels are all
landscape-oriented and become too small when placed side by side.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def load_image(path: Path) -> Image.Image:
    if not path.exists():
        raise FileNotFoundError(f"Missing panel image: {path}")
    return Image.open(path).convert("RGB")


def resize_to_width(image: Image.Image, width: int) -> Image.Image:
    if image.width == width:
        return image
    height = round(image.height * width / image.width)
    return image.resize((width, height), Image.Resampling.LANCZOS)


def trim_white_border(image: Image.Image, threshold: int = 248, padding: int = 12) -> Image.Image:
    gray = image.convert("L")
    mask = gray.point(lambda value: 0 if value >= threshold else 255)
    bbox = mask.getbbox()
    if bbox is None:
        return image

    left, top, right, bottom = bbox
    left = max(0, left - padding)
    top = max(0, top - padding)
    right = min(image.width, right + padding)
    bottom = min(image.height, bottom + padding)
    return image.crop((left, top, right, bottom))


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


def add_panel_label(image: Image.Image, label: str, font_size: int, inset: int) -> Image.Image:
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    font = resolve_font(font_size)
    draw.text((inset, inset), label, fill=(0, 0, 0), font=font)
    return canvas


def combine_vertical(
    panels: list[tuple[str, Path]],
    output: Path,
    width: int,
    gap: int,
    margin: int,
    label_font_size: int,
    trim: bool,
) -> None:
    rendered = []
    for label, path in panels:
        image = load_image(path)
        if trim:
            image = trim_white_border(image)
        image = resize_to_width(image, width)
        image = add_panel_label(image, label, label_font_size, inset=margin // 2)
        rendered.append(image)

    total_width = width + margin * 2
    total_height = margin * 2 + sum(image.height for image in rendered) + gap * (len(rendered) - 1)
    canvas = Image.new("RGB", (total_width, total_height), "white")

    y = margin
    for image in rendered:
        canvas.paste(image, (margin, y))
        y += image.height + gap

    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output, dpi=(600, 600))
    if output.suffix.lower() != ".pdf":
        canvas.save(output.with_suffix(".pdf"), "PDF", resolution=600.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Combine a/b/c figure panels into one paper figure.")
    parser.add_argument(
        "--panel_a",
        type=Path,
        default=Path("result/picture/per_label_model_comparison.png"),
        help="Path to panel (a), e.g. the external model comparison figure.",
    )
    parser.add_argument(
        "--panel_b",
        type=Path,
        default=Path("result/picture/mixup_delta_f1_panel_b.png"),
        help="Path to panel (b), the Mixup delta F1 figure.",
    )
    parser.add_argument(
        "--panel_c",
        type=Path,
        default=Path("result/picture/消融雷达图.png"),
        help="Path to panel (c), the ablation radar figure.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("result/picture/combined_ablation_figure_abc.png"),
        help="Output combined figure path.",
    )
    parser.add_argument("--width", type=int, default=3600, help="Unified panel width in pixels.")
    parser.add_argument("--gap", type=int, default=120, help="Vertical gap between panels in pixels.")
    parser.add_argument("--margin", type=int, default=120, help="Outer margin in pixels.")
    parser.add_argument("--label_font_size", type=int, default=110, help="Panel label font size.")
    parser.add_argument("--no_trim", action="store_true", help="Disable white-border trimming before composing.")
    args = parser.parse_args()

    combine_vertical(
        panels=[
            ("(a)", args.panel_a),
            ("(b)", args.panel_b),
            ("(c)", args.panel_c),
        ],
        output=args.output,
        width=args.width,
        gap=args.gap,
        margin=args.margin,
        label_font_size=args.label_font_size,
        trim=not args.no_trim,
    )

    print(f"Saved: {args.output}")
    if args.output.suffix.lower() != ".pdf":
        print(f"Saved: {args.output.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
