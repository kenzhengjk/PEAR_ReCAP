"""Tests of the PEAR router and the ReCAP building blocks (CUDA + PyTorch + Triton only)."""

import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pear_recap.attention import LOG4, attn_lse, merge_lse  # noqa: E402
from pear_recap.pear import coverage_route, probed_block_errors  # noqa: E402
from pear_recap.quant import dequantize_4bit, quantize_4bit  # noqa: E402
from pear_recap.recap import (  # noqa: E402
    ReCAPConfig, ReCAPHunyuan, ReCAPWan, key_scores, morton_halves, ridge_gain_bias, split_top_rest,
    stratified_draw,
)

DEV = "cuda"
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def clustered_problem(S=600, D=16, Ck=12, seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    sizes = torch.randint(10, 80, (Ck,), generator=g)
    sizes = (sizes * S / sizes.sum()).long()
    sizes[0] += S - sizes.sum()
    centers = torch.randn(Ck, D, generator=g)
    kid = torch.repeat_interleave(torch.arange(Ck), sizes)
    k = (centers[kid] + 0.5 * torch.randn(S, D, generator=g)).to(dtype)
    v = (centers[kid] + torch.randn(S, D, generator=g)).to(dtype)
    return k, v, sizes, kid


def test_proposition_1_is_exact():
    """o~ - o = (1/Z) sum_{j in S} [(zhat_j - z_j)(vbar_j - o~) - sum_t w_t (v_t - vbar_j)]."""
    D = 16
    k, v, sizes, kid = clustered_problem(D=D)
    Ck = len(sizes)
    kbar = torch.stack([k[kid == j].mean(0) for j in range(Ck)])
    vbar = torch.stack([v[kid == j].mean(0) for j in range(Ck)])
    q = torch.randn(D, dtype=torch.float64)
    skipped = torch.rand(Ck) < 0.6

    w = torch.exp(k @ q / math.sqrt(D))
    o = (w[:, None] * v).sum(0) / w.sum()
    z = torch.stack([w[kid == j].sum() for j in range(Ck)])
    zhat = sizes.double() * torch.exp(kbar @ q / math.sqrt(D))
    num = sum((w[kid == j, None] * v[kid == j]).sum(0) if not skipped[j] else zhat[j] * vbar[j] for j in range(Ck))
    den = sum(z[j] if not skipped[j] else zhat[j] for j in range(Ck))
    o_tilde = num / den  # Equation (1)

    rhs = sum(
        (zhat[j] - z[j]) * (vbar[j] - o_tilde) - (w[kid == j, None] * (v[kid == j] - vbar[j])).sum(0)
        for j in range(Ck) if skipped[j]
    ) / z.sum()
    torch.testing.assert_close(o_tilde - o, rhs, atol=1e-10, rtol=1e-8)


def test_probed_errors_match_bruteforce():
    """Router scores == Equation (3) evaluated at each query centroid (with o~ -> ohat), / Z."""
    D, Cq = 128, 8
    k, v, sizes, kid = clustered_problem(S=700, D=D, Ck=16, seed=3, dtype=torch.float32)
    Ck = len(sizes)
    kbar = torch.stack([k[kid == j].mean(0) for j in range(Ck)])
    vbar = torch.stack([v[kid == j].mean(0) for j in range(Ck)])
    qc = 0.3 * torch.randn(Cq, D)

    to = lambda x: x.to(DEV, torch.bfloat16)[None]
    err, mass = probed_block_errors(to(qc), to(kbar), to(vbar), to(k), to(v), sizes[None].to(DEV, torch.int32))

    # brute force on the same bf16-rounded inputs, in float64
    qc, kbar, vbar, k, v = (x.to(torch.bfloat16).double() for x in (qc, kbar, vbar, k, v))
    ref = torch.zeros(Cq, Ck, dtype=torch.float64)
    for c in range(Cq):
        w = torch.exp(k @ qc[c] / math.sqrt(D))
        Z = w.sum()
        z = torch.stack([w[kid == j].sum() for j in range(Ck)])
        o_hat = (z[:, None] * vbar).sum(0) / Z
        for j in range(Ck):
            first = (w[kid == j, None] * (v[kid == j] - vbar[j])).sum(0).norm()
            zhat = sizes[j] * torch.exp(kbar[j] @ qc[c] / math.sqrt(D))
            ref[c, j] = (first + (z[j] - zhat).abs() * (vbar[j] - o_hat).norm()) / Z
    torch.testing.assert_close(err[0].double().cpu(), ref, rtol=5e-2, atol=1e-3)
    torch.testing.assert_close(mass[0].sum(-1).cpu(), torch.ones(Cq), rtol=1e-4, atol=1e-4)


def test_coverage_route_properties():
    g = torch.Generator().manual_seed(0)
    BH, Cq, Ck, p = 3, 20, 50, 0.85
    err = torch.rand(BH, Cq, Ck, generator=g).pow(4).to(DEV)
    mass = torch.rand(BH, Cq, Ck, generator=g).to(DEV)
    sizes = torch.randint(0, 100, (BH, Ck), generator=g).to(DEV)
    sizes[:, :3] = 0  # empty clusters
    err = err.masked_fill((sizes == 0)[:, None], 0)
    mask = coverage_route(err, mass, sizes, p, 0.1)

    assert not mask[:, :, :3].any(), "empty clusters are never computed"
    forced = torch.zeros_like(mask).scatter_(-1, mass.topk(5, -1).indices, True) & (sizes > 0)[:, None]
    assert (mask | ~forced).all(), "top-10% mass clusters are always exact"
    covered = (err * mask).sum(-1)
    assert (covered >= p * err.sum(-1) - 1e-6).all(), "kept blocks cover a fraction p of the error"
    # minimality: dropping the last block added in e/n order (if not forced) loses the coverage
    ratio = err / sizes.clamp_min(1)[:, None]
    for b in range(BH):
        for c in range(Cq):
            extra = (mask[b, c] & ~forced[b, c]).nonzero().flatten()
            if len(extra):
                last = extra[ratio[b, c, extra].argmin()]
                assert covered[b, c] - err[b, c, last] < p * err[b, c].sum() + 1e-6


def test_key_scores_bruteforce():
    g = torch.Generator().manual_seed(1)
    H, R, L, D = 2, 7, 300, 128
    q = torch.randn(1, H, R, D, generator=g).to(DEV)
    k = torch.randn(1, H, L, D, generator=g).to(DEV)
    v = torch.randn(1, H, L, D, generator=g).to(DEV)
    s = key_scores(q, k, v, head_chunk=1)
    p = torch.softmax(q[0] @ k[0].transpose(-1, -2) / math.sqrt(D), -1)  # (H, R, L)
    o = p @ v[0]
    sigma2 = ((v[0][:, None, :, :] - o[:, :, None, :]) ** 2).sum(-1) / D  # (H, R, L)
    torch.testing.assert_close(s, (p**2 * sigma2).sum(1), rtol=1e-3, atol=1e-6)


def test_top_and_stratified_sample_partition_keys():
    g = torch.Generator().manual_seed(2)
    H, L = 3, 4096
    scores = torch.rand(H, L, generator=g).to(DEV)
    n_top = L // 16 + (L - L // 16) % 4
    top, rest = split_top_rest(scores, n_top)
    assert torch.equal(top, scores.topk(n_top, -1).indices.sort(-1).values)
    assert (rest.diff(dim=-1) > 0).all(), "rest keeps sequence order"
    s1, n1 = stratified_draw(rest, 4, counter=1, phase=11)
    s2, _ = stratified_draw(rest, 4, counter=2, phase=11)
    allk = torch.cat([top, s1, n1], -1).sort(-1).values
    assert torch.equal(allk, torch.arange(L, device=DEV).expand(H, L)), "top + sample + rest partition the keys"
    assert s1.shape[-1] * 4 == rest.shape[-1]
    assert (s1 != s2).float().mean() > 0.5, "each step samples different keys"
    density = (top.shape[-1] + s1.shape[-1]) / L
    assert abs(density - (1 / 16 + 15 / 16 / 4)) < 0.01  # ~30% of keys


def test_equation_4_is_self_normalized_estimate():
    """o = (1-a) o_top + a o_smp, a = sigmoid(z_smp + log 4 - z_top), equals the softmax over
    top keys (weight 1) and sampled keys (weight 4)."""
    g = torch.Generator().manual_seed(3)
    q = torch.randn(1, 2, 64, 128, generator=g).to(DEV, torch.bfloat16)
    kt, vt, ks, vs = (torch.randn(1, 2, n, 128, generator=g).to(DEV, torch.bfloat16) for n in (40, 40, 90, 90))
    o_top, z_top = attn_lse(q, kt, vt)
    o_smp, z_smp = attn_lse(q, ks, vs)
    o, _ = merge_lse(o_top, z_top, o_smp, z_smp + LOG4)
    logits = torch.cat([q.float() @ kt.float().transpose(-1, -2), q.float() @ ks.float().transpose(-1, -2) ], -1) / math.sqrt(128)
    logits[..., 40:] += LOG4
    ref = torch.softmax(logits, -1) @ torch.cat([vt, vs], 2).float()
    torch.testing.assert_close(o, ref, atol=1e-2, rtol=1e-2)


def test_ridge_recovers_gain_and_bias():
    g = torch.Generator().manual_seed(4)
    x = torch.randn(3, 300, 128, generator=g).to(DEV)
    g_true = (0.5 + 0.5 * torch.rand(3, 1, 128, generator=g)).to(DEV)
    b_true = 0.1 * torch.randn(3, 1, 128, generator=g).to(DEV)
    y = g_true * x + b_true + 0.01 * torch.randn(3, 300, 128, generator=g).to(DEV)
    gg, bb = ridge_gain_bias(x, y, ridge=1e-3, gain_min=-0.3, gain_max=1.5)
    torch.testing.assert_close(gg, g_true, atol=2e-2, rtol=0)
    torch.testing.assert_close(bb, b_true, atol=2e-2, rtol=0)
    g_shrunk, _ = ridge_gain_bias(x, y, ridge=1e3, gain_min=-0.3, gain_max=1.5)
    assert g_shrunk.std(-1).mean() < 0.1 * gg.std(-1).mean(), "strong ridge shrinks toward one global gain"


def test_4bit_residual_roundtrip():
    g = torch.Generator().manual_seed(5)
    x = (torch.randn(4, 1000, 128, generator=g) * torch.rand(1, 1, 128, generator=g) * 3 + 0.5).to(DEV, torch.bfloat16)
    p = quantize_4bit(x)
    assert p.data.dtype == torch.uint8 and p.data.shape == (4, 1000, 64)
    assert p.nbytes() < x.numel() * x.element_size() / 3.5
    y = dequantize_4bit(p, torch.float32)
    rel = (y - x.float()).norm() / (x.float() - x.float().mean(1, keepdim=True)).norm()
    assert rel < 0.15, rel
    rows = torch.tensor([3, 500, 999], device=DEV)
    torch.testing.assert_close(dequantize_4bit(p, torch.float32, rows=rows), y[:, rows])


def test_morton_halves():
    T, Hh, W = 5, 6, 10
    h0, h1 = morton_halves(T, Hh, W, "cpu")
    assert len(h0) == len(h1) == T * Hh * W // 2
    assert torch.equal(torch.cat([h0, h1]).sort().values, torch.arange(T * Hh * W))
    # each half covers the video uniformly: every frame gets half of its tokens
    f0 = torch.bincount(h0 // (Hh * W), minlength=T)
    assert (f0 - Hh * W // 2).abs().max() <= 2


def rand_qkv(H, L, seed, D=128, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    return [(scale * torch.randn(1, H, L, D, generator=g)).to(DEV, torch.bfloat16) for _ in range(3)]


def rel_err(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def test_recap_wan_cfg_pair():
    """Conditional pass of a teach head is exact; the stored residual improves the
    unconditional pass over the plain sparse estimate."""
    H, L = 4, 4096
    cfg = ReCAPConfig(tau_easy=0.0, tau_hard=10.0)  # every head is a teach head
    rec = ReCAPWan(cfg, layer_idx=0)
    q, k, v = rand_qkv(H, L, 0, scale=2.0)
    exact = attn_lse(q, k, v)[0]
    out_cond = rec(q, k, v, t=900.0)
    assert rel_err(out_cond, exact) < 1e-2

    # unconditional branch: nearly the same tokens
    dq, dk, dv = rand_qkv(H, L, 1, scale=0.1)
    q2, k2, v2 = q + dq, k + dk, v + dv
    exact2 = attn_lse(q2, k2, v2)[0]
    plain = ReCAPWan(ReCAPConfig(tau_easy=1e9), layer_idx=0)  # every head easy: sparse only
    plain.counter, plain.last_t = 0, None
    sparse_only = plain(q2, k2, v2, t=900.0)
    out_uncond = rec(q2, k2, v2, t=900.0)
    assert rel_err(out_uncond, exact2) < 0.5 * rel_err(sparse_only, exact2)


def test_recap_hunyuan_anchor_identity():
    """At an anchor the output is exact; with unchanged tokens, one half plus the stored
    residual recovers the exact output up to 4-bit quantization."""
    H, Lv, n_text, n_pad = 4, 4 * 8 * 16, 20, 12
    halves = morton_halves(4, 8, 16, DEV)
    cfg = ReCAPConfig(anchor_stagger=1, approx_min_frac=1.0, approx_max_frac=1.0)  # all heads approximated
    rec = ReCAPHunyuan(cfg, layer_idx=0, halves=halves)
    q, k, v = rand_qkv(H, Lv + n_text + n_pad, 2, scale=2.0)
    Lvalid = Lv + n_text
    exact = torch.cat(
        [attn_lse(q[:, :, :Lvalid], k[:, :, :Lvalid], v[:, :, :Lvalid])[0],
         attn_lse(q[:, :, Lvalid:], k[:, :, Lvalid:], v[:, :, Lvalid:])[0]], 2,
    )
    out_anchor = rec(q, k, v, 900.0, Lv, n_text, n_pad)
    assert rec.t_anchor == 900.0
    assert rel_err(out_anchor, exact) < 1e-2

    for step, t in enumerate([880.0, 860.0]):  # h1, then h0
        out = rec(q, k, v, t, Lv, n_text, n_pad)
        which = (step + 1) % 2
        o_txt, z_txt = attn_lse(q[:, :, :Lv], k[:, :, Lv:Lvalid], v[:, :, Lv:Lvalid])
        half, _ = rec.half_attention(q[:, :, :Lv], k, v, which, o_txt, z_txt)
        assert rel_err(out[:, :, :Lv], exact[:, :, :Lv]) < 0.2 * rel_err(half, exact[:, :, :Lv])
        torch.testing.assert_close(out[:, :, Lv:], exact[:, :, Lv:], atol=1e-2, rtol=1e-2)
