"""Legacy-compatible and upgraded generators for GANDhani."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn


class ResidualBlock(nn.Module):
    """The original CycleGAN residual block; names match the saved weights."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=0),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=0),
            nn.InstanceNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class Generator(nn.Module):
    """Original 9-block generator, kept compatible with epoch-200 checkpoints."""

    def __init__(self, in_channels: int = 3, out_channels: int = 3, features: int = 64) -> None:
        super().__init__()
        self.g1 = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, features, kernel_size=7, stride=1, padding=0),
            nn.InstanceNorm2d(features),
            nn.ReLU(inplace=True),
        )
        self.g2 = nn.Sequential(
            nn.Conv2d(features, features * 2, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm2d(features * 2),
            nn.ReLU(inplace=True),
        )
        self.g3 = nn.Sequential(
            nn.Conv2d(features * 2, features * 4, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm2d(features * 4),
            nn.ReLU(inplace=True),
        )
        self.res_blocks = nn.Sequential(*(ResidualBlock(features * 4) for _ in range(9)))
        self.g4 = nn.Sequential(
            nn.ConvTranspose2d(features * 4, features * 2, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(features * 2),
            nn.ReLU(inplace=True),
        )
        self.g5 = nn.Sequential(
            nn.ConvTranspose2d(features * 2, features, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.InstanceNorm2d(features),
            nn.ReLU(inplace=True),
        )
        self.g6 = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(features, out_channels, kernel_size=7, stride=1, padding=0),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.g1(x)
        x = self.g2(x)
        x = self.g3(x)
        x = self.res_blocks(x)
        x = self.g4(x)
        x = self.g5(x)
        return self.g6(x)


class ChannelSpatialAttention(nn.Module):
    """Lightweight attention that helps the bottleneck select motif features."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.channel = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.spatial = nn.Sequential(nn.Conv2d(2, 1, kernel_size=7, padding=3), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x * self.channel(x)
        pooled = torch.cat(
            (x.mean(dim=1, keepdim=True), x.amax(dim=1, keepdim=True)), dim=1
        )
        return x * self.spatial(pooled)


class GatedSkip(nn.Module):
    """Fuse encoder details only where the decoder can use them."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(nn.Conv2d(channels * 2, channels, kernel_size=1), nn.Sigmoid())
        self.fuse = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels * 2, channels, kernel_size=3, padding=0),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, decoder: torch.Tensor, encoder: torch.Tensor) -> torch.Tensor:
        joined = torch.cat((decoder, encoder), dim=1)
        gated_encoder = encoder * self.gate(joined)
        return decoder + self.fuse(torch.cat((decoder, gated_encoder), dim=1))


class GeneratorV2(nn.Module):
    """Motif-preserving generator for retraining or fine-tuning.

    Changes from the original: gated multiscale skips retain fine textile detail,
    bottleneck attention selects useful motif structure, and resize-convolution
    decoding avoids the checkerboard artifacts sometimes made by transposed convs.
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 3, features: int = 64) -> None:
        super().__init__()
        self.g1 = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels, features, kernel_size=7, stride=1, padding=0),
            nn.InstanceNorm2d(features),
            nn.ReLU(inplace=True),
        )
        self.g2 = nn.Sequential(
            nn.Conv2d(features, features * 2, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm2d(features * 2),
            nn.ReLU(inplace=True),
        )
        self.g3 = nn.Sequential(
            nn.Conv2d(features * 2, features * 4, kernel_size=3, stride=2, padding=1),
            nn.InstanceNorm2d(features * 4),
            nn.ReLU(inplace=True),
        )
        self.res_blocks = nn.Sequential(*(ResidualBlock(features * 4) for _ in range(9)))
        self.attention = ChannelSpatialAttention(features * 4)
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.ReflectionPad2d(1),
            nn.Conv2d(features * 4, features * 2, kernel_size=3, padding=0),
            nn.InstanceNorm2d(features * 2),
            nn.ReLU(inplace=True),
        )
        self.skip1 = GatedSkip(features * 2)
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.ReflectionPad2d(1),
            nn.Conv2d(features * 2, features, kernel_size=3, padding=0),
            nn.InstanceNorm2d(features),
            nn.ReLU(inplace=True),
        )
        self.skip2 = GatedSkip(features)
        self.g6 = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(features, out_channels, kernel_size=7, stride=1, padding=0),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fine = self.g1(x)
        mid = self.g2(fine)
        x = self.attention(self.res_blocks(self.g3(mid)))
        x = self.skip1(self.up1(x), mid)
        x = self.skip2(self.up2(x), fine)
        return self.g6(x)


def initialize_v2_from_legacy(
    model: GeneratorV2, checkpoint: Mapping[str, torch.Tensor]
) -> tuple[list[str], list[str]]:
    """Copy shape-compatible legacy weights; new attention/decoder layers stay trainable.

    Returns the loaded and still-missing parameter names so the caller can log
    exactly how much of the model was initialized. This is an initialization
    helper, not a claim that the untrained V2 model is ready for inference.
    """
    if "state_dict" in checkpoint and isinstance(checkpoint["state_dict"], Mapping):
        checkpoint = checkpoint["state_dict"]
    target = model.state_dict()
    compatible = {
        name: tensor
        for name, tensor in checkpoint.items()
        if name in target and target[name].shape == tensor.shape
    }
    model.load_state_dict(compatible, strict=False)
    missing = [name for name in target if name not in compatible]
    return sorted(compatible), missing
