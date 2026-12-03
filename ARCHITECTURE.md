# GANDhani inference and architecture update

## What runs with the released weights

`Generator` mirrors the original 9-residual-block network and loads the published `checkpoint_gen_a_epoch200.pth` exactly. `infer.py` adds optional four-way flip ensembling (`--tta flip4`): it translates the original, horizontal-flipped, vertical-flipped, and double-flipped inputs, restores each result to the original orientation, and averages them. The training notebook used both horizontal and vertical flips, so this is a weight-free inference-time consistency pass. A small `--content-preserve 0.15` blend keeps some source detail in the final image; set it to `0` for the model's unblended output.

Example:

```powershell
python infer.py --input data/val/bandhani --output outputs/bandhani_a2b --checkpoint checkpoint_gen_a_epoch200.pth --model legacy --tta flip4 --content-preserve 0.15 --limit 40
```

Use `--tta none` for a single forward pass. The saved checkpoint translates domain A to B, which the project defines as Bandhani to contemporary style.

## Trainable `GeneratorV2`

`GeneratorV2` keeps the encoder and residual bottleneck, then adds two gated encoder-to-decoder skips so small Bandhani dots and motif edges can survive translation. Channel and spatial attention help select useful features at the bottleneck. Nearest-neighbor resize followed by convolution replaces transposed-convolution upsampling to reduce checkerboard texture.

The published checkpoint does not contain weights for the new attention, skip, or resize-convolution layers. `initialize_v2_from_legacy()` copies only shape-compatible weights and reports which parameters still need training. Use the existing CycleGAN training loop with two `GeneratorV2` instances and train/fine-tune both directions before using V2 for inference. Do not load the old checkpoint with `strict=True` into V2 or treat randomly initialized V2 layers as a trained model.

Notebook initialization example:

```python
from models import GeneratorV2, initialize_v2_from_legacy

generator_a = GeneratorV2().to(device)
generator_b = GeneratorV2().to(device)
state_a = torch.load("checkpoint_gen_a_epoch200.pth", map_location="cpu", weights_only=True)
state_b = torch.load("checkpoint_gen_b_epoch200.pth", map_location="cpu", weights_only=True)
loaded_a, missing_a = initialize_v2_from_legacy(generator_a, state_a)
loaded_b, missing_b = initialize_v2_from_legacy(generator_b, state_b)
print(f"A→B: initialized {len(loaded_a)} tensors; train {len(missing_a)} new tensors")
print(f"B→A: initialized {len(loaded_b)} tensors; train {len(missing_b)} new tensors")
```

Then pass these generators to the notebook's existing CycleGAN training loop. The discriminators and both directions need to train together so the new decoder and attention layers learn from the target domains.

## Evaluation caveat

This is unpaired style transfer, so the validation set has no paired ground-truth target for pixel accuracy. Flip ensembling and source blending are consistency/detail-preservation techniques, not measured accuracy gains. The included comparison sheet shows eight direct, ensembled, and blended examples.
