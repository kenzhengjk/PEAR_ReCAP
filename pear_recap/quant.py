"""4-bit residual storage for ReCAP (Section 4.2, "Compact residuals").

Each value is centred and scaled per channel, grouped by 32 channels with a shared RMS scale
in bfloat16, and quantized to 16 uniform levels packed two per byte.
"""

from dataclasses import dataclass

import torch

GROUP = 32
LEVELS = 16
CLIP = 2.5  # quantization range, in units of the group RMS


@dataclass
class Packed4bit:
    data: torch.Tensor  # (N, L, D/2) uint8, two 4-bit codes per byte
    group_scale: torch.Tensor  # (N, L, D/32) bf16 RMS of every group of 32 channels
    mean: torch.Tensor  # (N, 1, D) bf16 per-channel centre
    std: torch.Tensor  # (N, 1, D) bf16 per-channel scale

    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in (self.data, self.group_scale, self.mean, self.std))


@torch.no_grad()
def quantize_4bit(x):
    """x: (N, L, D) -> Packed4bit. N is usually the number of heads that keep a residual."""
    N, L, D = x.shape
    assert D % GROUP == 0
    xf = x.float()
    mean = xf.mean(dim=1, keepdim=True)
    std = xf.std(dim=1, keepdim=True).clamp_min(1e-8)
    xf = ((xf - mean) / std).view(N, L, D // GROUP, GROUP)
    scale = xf.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-8).to(torch.bfloat16)
    step = 2 * CLIP / (LEVELS - 1)
    codes = torch.round((xf / scale.float()).clamp(-CLIP, CLIP).add_(CLIP).div_(step)).to(torch.uint8)
    codes = codes.view(N, L, D)
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    return Packed4bit(packed, scale.squeeze(-1), mean.to(torch.bfloat16), std.to(torch.bfloat16))


@torch.no_grad()
def dequantize_4bit(p, dtype=torch.bfloat16, rows=None):
    """Packed4bit -> (N, L, D) (or (N, len(rows), D) if `rows` selects a subset of rows)."""
    data, scale = p.data, p.group_scale
    if rows is not None:
        data, scale = data[:, rows], scale[:, rows]
    N, L, half = data.shape
    D = 2 * half
    codes = torch.stack([data & 0xF, data >> 4], dim=-1).view(N, L, D // GROUP, GROUP)
    step = 2 * CLIP / (LEVELS - 1)
    xf = (codes.float() * step - CLIP) * scale.float().unsqueeze(-1)
    xf = xf.view(N, L, D) * p.std.float() + p.mean.float()
    return xf.to(dtype)
