"""Fused query/key RMSNorm + rotary embedding (Section 4.2, "Compact residuals", last sentence).

Reads one token of the projection output (B, L, H*D), applies RMSNorm (over the full hidden
size for Wan2.1, or per head for HunyuanVideo), rotates consecutive channel pairs with the
rotary embedding for the first `rope_len` tokens, and writes the head-major (B, H, L, D)
layout used by the attention kernels. Both models rotate interleaved pairs
(x[2i], x[2i+1]) by the angle of pair i.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _qk_norm_rope_kernel(
    X,  # (B, L, H*D) contiguous
    W,  # (H*D,) if not PER_HEAD else (D,)
    COS,  # (rope_len, D/2) fp32
    SIN,  # (rope_len, D/2) fp32
    OUT,  # (B, H, L, D) contiguous
    L,
    H,
    rope_len,
    eps,
    D: tl.constexpr,
    HALF: tl.constexpr,
    BLOCK_H: tl.constexpr,
    PER_HEAD: tl.constexpr,
):
    l = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1).to(tl.int64)

    hh = tl.arange(0, BLOCK_H)[:, None]
    jj = tl.arange(0, HALF)[None, :]
    h_mask = hh < H

    x_base = X + (b * L + l) * H * D
    x_even = tl.load(x_base + hh * D + 2 * jj, mask=h_mask, other=0.0).to(tl.float32)
    x_odd = tl.load(x_base + hh * D + 2 * jj + 1, mask=h_mask, other=0.0).to(tl.float32)

    sq = x_even * x_even + x_odd * x_odd
    if PER_HEAD:
        inv = tl.rsqrt(tl.sum(sq, axis=1) / D + eps)[:, None]
        w_even = tl.load(W + 2 * jj).to(tl.float32)
        w_odd = tl.load(W + 2 * jj + 1).to(tl.float32)
    else:
        inv = tl.rsqrt(tl.sum(tl.sum(sq, axis=1), axis=0) / (H * D) + eps)
        w_even = tl.load(W + hh * D + 2 * jj, mask=h_mask, other=0.0).to(tl.float32)
        w_odd = tl.load(W + hh * D + 2 * jj + 1, mask=h_mask, other=0.0).to(tl.float32)

    y_even = x_even * inv * w_even
    y_odd = x_odd * inv * w_odd

    do_rope = l < rope_len
    c = tl.load(COS + l * HALF + jj, mask=do_rope, other=1.0)
    s = tl.load(SIN + l * HALF + jj, mask=do_rope, other=0.0)
    r_even = y_even * c - y_odd * s
    r_odd = y_odd * c + y_even * s

    o_base = OUT + (b * H + hh) * L * D + l * D
    tl.store(o_base + 2 * jj, r_even.to(OUT.dtype.element_ty), mask=h_mask)
    tl.store(o_base + 2 * jj + 1, r_odd.to(OUT.dtype.element_ty), mask=h_mask)


def rope_cos_sin(rotary_emb):
    """Normalize the rotary embedding of either model to (cos, sin) of shape (L_rope, D/2), fp32.

    Accepts a complex tensor (Wan2.1, diffusers), a (real, imag) tuple of shape (L, D/2)
    (Wan2.1 with the Sparse-VideoGen fast kernels), or a (cos, sin) tuple of shape (L, D) with
    each angle repeated twice (HunyuanVideo, diffusers).
    """
    if torch.is_tensor(rotary_emb) and rotary_emb.is_complex():
        f = rotary_emb.reshape(-1, rotary_emb.shape[-1])
        return f.real.float().contiguous(), f.imag.float().contiguous()
    cos, sin = rotary_emb
    cos = cos.reshape(-1, cos.shape[-1])
    sin = sin.reshape(-1, sin.shape[-1])
    return cos.float().contiguous(), sin.float().contiguous()


def qk_norm_rope(x, weight, eps, cos, sin, num_heads, per_head, rope_len=None):
    """(B, L, H*D) projection output -> normalized, rotated (B, H, L, D) tensor.

    Args:
        cos, sin: (L_rope, D/2) or (L_rope, D) (repeated pairs); applied to tokens [0, rope_len).
        per_head: RMSNorm over each head's D channels (HunyuanVideo) instead of all H*D (Wan2.1).
    """
    B, L, HD = x.shape
    D = HD // num_heads
    if cos.shape[-1] == D:  # (L, D) with each angle repeated for both channels of a pair
        cos, sin = cos[:, ::2].contiguous(), sin[:, ::2].contiguous()
    rope_len = cos.shape[0] if rope_len is None else rope_len
    if weight is None:
        weight = torch.ones(D if per_head else HD, device=x.device, dtype=x.dtype)
    x = x.contiguous()
    out = torch.empty((B, num_heads, L, D), device=x.device, dtype=x.dtype)
    _qk_norm_rope_kernel[(L, B)](
        x, weight.contiguous(), cos, sin, out, L, num_heads, rope_len, eps,
        D=D, HALF=D // 2, BLOCK_H=triton.next_power_of_2(num_heads), PER_HEAD=per_head, num_warps=8,
    )
    return out


def qk_norm_rope_reference(x, weight, eps, cos, sin, num_heads, per_head, rope_len=None):
    """PyTorch reference of `qk_norm_rope` (for tests)."""
    B, L, HD = x.shape
    D = HD // num_heads
    if cos.shape[-1] == D:
        cos, sin = cos[:, ::2], sin[:, ::2]
    rope_len = cos.shape[0] if rope_len is None else rope_len
    xf = x.float()
    if per_head:
        xf = xf.view(B, L, num_heads, D)
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        xf = xf * (weight.float() if weight is not None else 1.0)
    else:
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        xf = (xf * (weight.float() if weight is not None else 1.0)).view(B, L, num_heads, D)
    xr = torch.view_as_complex(xf[:, :rope_len].reshape(B, rope_len, num_heads, D // 2, 2).contiguous())
    f = torch.complex(cos[:rope_len].float(), sin[:rope_len].float())[None, :, None, :]
    xf = torch.cat([torch.view_as_real(xr * f).flatten(3), xf[:, rope_len:]], dim=1)
    return xf.transpose(1, 2).contiguous().to(x.dtype)
