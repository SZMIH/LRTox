"""Re-embed paper figures at source resolution and disable Word compression.

The operation preserves the document body, styles, page setup, EndNote fields,
and drawing extents.  Only the image binaries and Word image-compression
settings are changed.
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from PIL import Image


DEFAULT_INPUT = Path("/Users/wangzihao/Desktop/论文.docx")
DEFAULT_OUTPUT = Path("论文/论文_高清图片版.docx")
DEFAULT_REPLACEMENTS = {
    "word/media/image1.png": Path("论文/img/图 1：LRTox整体框架.png"),
    "word/media/image2.png": Path("论文/img/图 2：主要毒性标签组合分布.png"),
    "word/media/image3.png": Path("论文/img/图 3：消融实验与标签级性能分析.png"),
    "word/media/image4.png": Path("论文/img/图 4：参考性外部模型逐标签性能对比.png"),
    "word/media/image5.png": Path(
        "data/models/label_query_transformer/"
        "20260623_LoRALightQKV_esm2_loraR4A8_lr5e-6_BCE0.8_SoftJ0.2_"
        "softPairwiseMixup_w0.05-0.3_warm15_noES_ep50_seed3407/"
        "synergy_analysis_final/figs/figure4_label_relation_final.png"
    ),
}


def add_no_compression_settings(settings: bytes, default_dpi: int) -> bytes:
    additions: list[bytes] = []
    if b"<w:doNotCompressPictures" not in settings:
        additions.append(b"<w:doNotCompressPictures/>")
    if b"<w14:defaultImageDpi" not in settings:
        additions.append(
            f'<w14:defaultImageDpi w14:val="{default_dpi}"/>'.encode("ascii")
        )
    if not additions:
        return settings
    closing = b"</w:settings>"
    if closing not in settings:
        raise ValueError("Invalid Word settings.xml: closing tag not found")
    return settings.replace(closing, b"".join(additions) + closing, 1)


def validate_replacements(replacements: dict[str, Path]) -> None:
    for media_name, source in replacements.items():
        if not source.is_file():
            raise FileNotFoundError(f"Missing source for {media_name}: {source}")
        with Image.open(source) as image:
            if image.width < 2500 or image.height < 1500:
                raise ValueError(
                    f"Source figure is too small for high-resolution embedding: "
                    f"{source} ({image.width}x{image.height})"
                )


def upgrade_docx(
    input_docx: Path,
    output_docx: Path,
    replacements: dict[str, Path],
    default_dpi: int,
) -> None:
    validate_replacements(replacements)
    output_docx.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(input_docx, "r") as source_zip:
        names = set(source_zip.namelist())
        missing_media = sorted(set(replacements) - names)
        if missing_media:
            raise ValueError(f"DOCX is missing expected media: {missing_media}")

        with zipfile.ZipFile(output_docx, "w", compression=zipfile.ZIP_DEFLATED) as target_zip:
            for info in source_zip.infolist():
                data = source_zip.read(info.filename)
                if info.filename in replacements:
                    data = replacements[info.filename].read_bytes()
                elif info.filename == "word/settings.xml":
                    data = add_no_compression_settings(data, default_dpi)
                target_zip.writestr(info, data)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Replace compressed DOCX figures with high-resolution sources."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--default_dpi", type=int, default=600)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    upgrade_docx(args.input, args.output, DEFAULT_REPLACEMENTS, args.default_dpi)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
