"""Run GANDhani generator inference on a folder of images."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import torch

from models import Generator, GeneratorV2


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def natural_key(path: Path) -> tuple[object, ...]:
    return tuple(int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name))


def prepare_image(path: Path) -> tuple[torch.Tensor, tuple[int, int]]:
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    original_size = image.size
    # The released model was trained and validated on 256 x 256 images.
    image = image.resize((256, 256), Image.Resampling.BICUBIC)
    array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)
    return tensor, original_size


def predict(
    model: torch.nn.Module, batch: torch.Tensor, tta: str, content_preserve: float
) -> torch.Tensor:
    if tta == "none":
        output = model(batch)
    else:
        # The training pipeline already used random horizontal and vertical flips.
        # Undo each flip before averaging so the output stays in the source frame.
        variants = ((), (-1,), (-2,), (-2, -1))
        predictions = []
        for dims in variants:
            transformed = torch.flip(batch, dims=dims) if dims else batch
            output_variant = model(transformed)
            if dims:
                output_variant = torch.flip(output_variant, dims=dims)
            predictions.append(output_variant)
        output = torch.stack(predictions, dim=0).mean(dim=0).clamp(-1.0, 1.0)

    # A small source blend can keep fine motif edges recognizable while retaining
    # most of the learned target-domain color and texture.
    if content_preserve:
        output = output * (1.0 - content_preserve) + batch * content_preserve
    return output.clamp(-1.0, 1.0)


def tensor_to_image(tensor: torch.Tensor) -> Image.Image:
    array = tensor.detach().float().cpu().squeeze(0).permute(1, 2, 0).numpy()
    array = np.clip((array + 1.0) * 127.5, 0, 255).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Image file or folder")
    parser.add_argument("--output", type=Path, required=True, help="Folder for translated images")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Generator A→B checkpoint")
    parser.add_argument("--model", choices=("legacy", "v2"), default="legacy")
    parser.add_argument("--tta", choices=("none", "flip4"), default="flip4")
    parser.add_argument(
        "--content-preserve",
        type=float,
        default=0.15,
        help="Blend this fraction of the source image into the translation (0 disables)",
    )
    parser.add_argument("--limit", type=int, default=40, help="Maximum number of inputs; 0 means all")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--keep-size", action="store_true", help="Resize outputs back to each input's dimensions")
    args = parser.parse_args()

    if args.input.is_file():
        paths = [args.input]
    elif args.input.is_dir():
        paths = sorted(
            (path for path in args.input.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
            key=natural_key,
        )
    else:
        parser.error(f"Input does not exist: {args.input}")
    if args.limit > 0:
        paths = paths[: args.limit]
    if not paths:
        parser.error(f"No supported images found under {args.input}")
    if not 0.0 <= args.content_preserve <= 1.0:
        parser.error("--content-preserve must be between 0 and 1")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Generator() if args.model == "legacy" else GeneratorV2()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    args.output.mkdir(parents=True, exist_ok=True)

    tensors: list[torch.Tensor] = []
    sizes: list[tuple[int, int]] = []
    for path in paths:
        tensor, size = prepare_image(path)
        tensors.append(tensor)
        sizes.append(size)

    records = []
    with torch.inference_mode():
        for start in range(0, len(paths), max(args.batch_size, 1)):
            batch = torch.cat(tensors[start : start + args.batch_size], dim=0).to(device)
            outputs = predict(model, batch, args.tta, args.content_preserve)
            for offset, output in enumerate(outputs):
                index = start + offset
                image = tensor_to_image(output.unsqueeze(0))
                if args.keep_size and sizes[index] != image.size:
                    image = image.resize(sizes[index], Image.Resampling.LANCZOS)
                name = f"{index + 1:03d}_{paths[index].stem}_A2B.png"
                image.save(args.output / name, optimize=True)
                records.append(
                    {
                        "input": str(paths[index].resolve()),
                        "output": name,
                        "input_size": list(sizes[index]),
                        "output_size": list(image.size),
                    }
                )

    manifest = {
        "direction": "Bandhani to contemporary (A→B)",
        "model": args.model,
        "checkpoint": str(args.checkpoint.resolve()),
        "tta": args.tta,
        "content_preserve": args.content_preserve,
        "device": str(device),
        "count": len(records),
        "records": records,
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Generated {len(records)} images with {args.model} on {device}; TTA={args.tta}; output={args.output}")


if __name__ == "__main__":
    main()
