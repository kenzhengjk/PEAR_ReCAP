"""Correctness tests for the Triton kernels against PyTorch references.

Run: python -m pytest tests -q   (needs a CUDA GPU, PyTorch and Triton only)
"""

import math
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pear_recap.kernels.fused_merge import pear_fused_merge  # noqa: E402
from pear_recap.kernels.probe import pear_probe, pear_probe_reference  # noqa: E402
from pear_recap.kernels.qk_norm_rope import qk_norm_rope, qk_norm_rope_reference  # noqa: E402

DEV = "cuda"
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


def random_clusters(BH, S, C, gen, allow_empty=True):
    """Random cluster sizes summing to S, with some empty clusters."""
    sizes = []
    for _ in range(BH):
        w = torch.rand(C, generator=gen) + 0.05
        if allow_empty:
            w[torch.rand(C, generator=gen) < 0.1] = 0
        s = torch.floor(w / w.sum() * S).long()
        s[torch.argmax(w)] += S - s.sum()
        sizes.append(s)
    return torch.stack(sizes).to(DEV)


def test_probe_matches_reference():
    gen = torch.Generator().manual_seed(0)
    BH, S, D, Cq, Ck = 3, 1500, 128, 70, 40
    k = torch.randn(BH, S, D, generator=gen).to(DEV, torch.bfloat16)
    v = torch.randn(BH, S, D, generator=gen).to(DEV, torch.bfloat16)
    qc = (2 * torch.randn(BH, Cq, D, generator=gen)).to(DEV, torch.bfloat16)
    ksz = random_clusters(BH, S, Ck, gen)
    vc = torch.zeros(BH, Ck, D, device=DEV)
    for b in range(BH):
        st = 0
        for j in range(Ck):
            n = int(ksz[b, j])
            if n:
                vc[b, j] = v[b, st : st + n].float().mean(0)
            st += n
    m, z, e = pear_probe(qc, k, v, vc.to(torch.bfloat16), ksz)
    mr, zr, er = pear_probe_reference(qc, k, v, vc.to(torch.bfloat16), ksz)
    nonempty = (ksz > 0)[:, None, :].expand_as(m)
    torch.testing.assert_close(m[nonempty], mr[nonempty], atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(z[nonempty], zr[nonempty], atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(e[nonempty], er[nonempty], atol=5e-2, rtol=3e-2)
    assert torch.all(z[~nonempty] == 0) and torch.all(e[~nonempty] == 0)


def compensated_attention_reference(q, k, v, kc, vc, ksz, qsz, mask, Cq, Ck):
    """Equation (1) of the paper for every query row, in permuted order (fp32)."""
    BH, S, D = q.shape
    out = torch.zeros(BH, S, D, device=DEV)
    for b in range(BH):
        kstart = torch.cat([torch.zeros(1, device=DEV, dtype=torch.long), ksz[b].cumsum(0)])
        qstart = torch.cat([torch.zeros(1, device=DEV, dtype=torch.long), qsz[b].cumsum(0)])
        for c in range(qsz.shape[1]):
            rows = slice(int(qstart[c]), int(qstart[c + 1]))
            if rows.start == rows.stop:
                continue
            qq = q[b, rows].float()
            logits, values = [], []
            for j in range(mask.shape[2]):
                ks = slice(int(kstart[j]), int(kstart[j + 1]))
                if ks.start == ks.stop:
                    continue
                if mask[b, c, j]:
                    logits.append(qq @ k[b, ks].float().T / math.sqrt(D))
                    values.append(v[b, ks].float())
                elif c < Cq and j < Ck:  # compensate with one centroid key of weight n_j
                    logits.append(qq @ kc[b, j : j + 1].float().T / math.sqrt(D) + math.log(ksz[b, j]))
                    values.append(vc[b, j : j + 1].float())
            p = torch.softmax(torch.cat(logits, -1), -1)
            out[b, rows] = p @ torch.cat(values, 0)
    return out


def exact_part_reference(q, k, v, ksz, qsz, mask):
    """Exact block-sparse attention over the kept blocks: output and natural-log LSE."""
    BH, S, D = q.shape
    o = torch.zeros(BH, S, D, device=DEV)
    lse = torch.full((BH, S), -float("inf"), device=DEV)
    for b in range(BH):
        kid = torch.repeat_interleave(torch.arange(ksz.shape[1], device=DEV), ksz[b])
        qid = torch.repeat_interleave(torch.arange(qsz.shape[1], device=DEV), qsz[b])
        allowed = mask[b][qid][:, kid]
        s = (q[b].float() @ k[b].float().T / math.sqrt(D)).masked_fill(~allowed, -float("inf"))
        lse[b] = torch.logsumexp(s, -1)
        o[b] = torch.nan_to_num(torch.softmax(s, -1)) @ v[b].float()
    return o, lse


@pytest.mark.parametrize("extra_blocks", [0, 2])
def test_fused_merge_matches_equation_1(extra_blocks):
    """Exact part + fused compensation/merge/scatter == Equation (1), in original token order.

    extra_blocks=2 mimics HunyuanVideo: one text block and one padding block appended.
    """
    gen = torch.Generator().manual_seed(1)
    H, S_vid, D, Cq, Ck = 2, 900, 128, 30, 25
    n_text, n_pad = (40, 24) if extra_blocks else (0, 0)
    S = S_vid + n_text + n_pad
    q = torch.randn(H, S, D, generator=gen).to(DEV, torch.bfloat16)
    k = torch.randn(H, S, D, generator=gen).to(DEV, torch.bfloat16)
    v = torch.randn(H, S, D, generator=gen).to(DEV, torch.bfloat16)
    qsz = random_clusters(H, S_vid, Cq, gen)
    ksz = random_clusters(H, S_vid, Ck, gen)
    kc = torch.randn(H, Ck, D, generator=gen).to(DEV, torch.bfloat16)
    vc = torch.randn(H, Ck, D, generator=gen).to(DEV, torch.bfloat16)
    mask = torch.rand(H, Cq, Ck, generator=gen).to(DEV) < 0.3
    mask[:, :, 0] = True  # every row keeps at least one exact block
    if extra_blocks:
        mask = torch.nn.functional.pad(mask, (0, 2, 0, 2), value=False)
        mask[:, -2, :-1] = True  # text rows attend to video + text
        mask[:, :-1, -2] = True  # every non-padding row attends to text
        mask[:, -1, -1] = True  # padding attends only to padding
        extra = torch.tensor([n_text, n_pad], device=DEV).expand(H, 2)
        qsz, ksz_all = torch.cat([qsz, extra], 1), torch.cat([ksz, extra], 1)
    else:
        ksz_all = ksz

    sidx = torch.stack([torch.randperm(S, generator=gen) for _ in range(H)]).to(DEV)
    o_s, lse_s = exact_part_reference(q, k, v, ksz_all, qsz, mask)
    out = pear_fused_merge(
        q, o_s.to(torch.bfloat16), lse_s / math.log(2.0), kc, vc, ksz, mask, qsz, sidx,
        num_heads=H, num_q_clusters=Cq, lse_is_log2=True,
    )
    ref_perm = compensated_attention_reference(q, k, v, kc, vc, ksz_all, qsz, mask, Cq, Ck)
    ref = torch.empty_like(ref_perm)
    for h in range(H):
        ref[h, sidx[h]] = ref_perm[h]
    torch.testing.assert_close(out[0].transpose(0, 1).float(), ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("per_head,H,rope_len_frac", [(False, 40, 1.0), (True, 24, 0.8)])
def test_qk_norm_rope(per_head, H, rope_len_frac):
    gen = torch.Generator().manual_seed(2)
    B, L, D = 1, 300, 128
    x = torch.randn(B, L, H * D, generator=gen).to(DEV, torch.bfloat16)
    w = (1 + 0.1 * torch.randn(D if per_head else H * D, generator=gen)).to(DEV, torch.bfloat16)
    rope_len = int(L * rope_len_frac)
    ang = torch.rand(rope_len, D // 2, generator=gen) * 6.28
    cos, sin = ang.cos().to(DEV), ang.sin().to(DEV)
    if per_head:  # HunyuanVideo passes each angle twice
        cos, sin = cos.repeat_interleave(2, -1), sin.repeat_interleave(2, -1)
    out = qk_norm_rope(x, w, 1e-6, cos, sin, H, per_head, rope_len)
    ref = qk_norm_rope_reference(x, w, 1e-6, cos, sin, H, per_head, rope_len)
    torch.testing.assert_close(out.float(), ref.float(), atol=3e-2, rtol=2e-2)
