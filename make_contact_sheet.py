"""Create a labeled input/output overview from infer.py's manifest."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--thumb", type=int, default=192)
    parser.add_argument("--columns", type=int, default=5)
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    records = manifest["records"]
    thumb = args.thumb
    label_h = 30
    pair_w = thumb * 2
    cell_h = thumb + label_h
    cols = max(1, args.columns)
    rows = math.ceil(len(records) / cols)
    sheet = Image.new("RGB", (pair_w * cols, cell_h * rows), "white")
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        font = ImageFont.load_default()

    for index, record in enumerate(records):
        x = (index % cols) * pair_w
        y = (index // cols) * cell_h
        original = Image.open(record["input"]).convert("RGB").resize(
            (thumb, thumb), Image.Resampling.BICUBIC
        )
        generated = Image.open(args.output / record["output"]).convert("RGB").resize(
            (thumb, thumb), Image.Resampling.LANCZOS
        )
        sheet.paste(original, (x, y + label_h))
        sheet.paste(generated, (x + thumb, y + label_h))
        source_name = Path(record["input"]).name
        draw.text((x + 4, y + 5), f"{index + 1:02d} {source_name}", fill="black", font=font)
        draw.text((x + 4, y + label_h - 2), "Input", fill="black", font=font)
        draw.text((x + thumb + 4, y + label_h - 2), "A→B", fill="black", font=font)

    args.dest.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.dest, quality=93, optimize=True)
    print(args.dest)


if __name__ == "__main__":
    main()
