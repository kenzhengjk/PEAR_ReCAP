"""PEAR fused compensation + merge + inverse permutation (Section 4.1, "One fused pass").

Each program processes one tile of permuted query rows. For every row it loads the
query-cluster id and the mask row of that cluster, attends to all Ck key centroids with
logits shifted by log n_j and masked where the block was computed exactly, and keeps an
online softmax over the centroids. It then merges this compensated part with the exact
block-sparse part through their log-sum-exp,

    o = (exp(l_s) o_s + exp(l_c) o_c) / (exp(l_s) + exp(l_c)),

and writes each row straight to its original token position in a (B, L, H, D) buffer,
which is the layout the output projection consumes.

Rows whose cluster id is >= Cq (the text / padding blocks of HunyuanVideo) receive no
compensation, so padding tokens attend only to themselves and text rows stay exact.
"""

import math

import torch
import triton
import triton.language as tl

NEG_INF: tl.constexpr = -1.0e30
LN2 = math.log(2.0)


@triton.jit
def _pear_fused_merge_kernel(
    Q,  # (BH, S, D) permuted queries
    O_S,  # (BH, S, D) output of the exact block-sparse part
    LSE_S,  # (BH, S) log-sum-exp of the exact part (log2 units if LSE_IS_LOG2)
    KC,  # (BH, Ck, D) key centroids
    VC,  # (BH, Ck, D) value means
    KSZ,  # (BH, Ck) key-cluster sizes
    MASK,  # (BH, R, C) uint8 block mask, 1 = computed exactly
    QID,  # (BH, S) int32 query-cluster id of every permuted row
    SIDX,  # (BH, S) int32 original token position of every permuted row
    OUT,  # (B, L, H, D) output
    S,
    Cq,
    Ck,
    H,
    stride_mask_bh,
    stride_mask_r,
    stride_out_b,
    stride_out_l,
    stride_out_h,
    scale,
    D: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    LSE_IS_LOG2: tl.constexpr,
):
    m_tile = tl.program_id(0)
    bh = tl.program_id(1).to(tl.int64)
    b = bh // H
    h = bh % H

    rows = m_tile * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < S
    offs_d = tl.arange(0, D)

    q = tl.load(Q + bh * S * D + rows[:, None] * D + offs_d[None, :], mask=row_mask[:, None], other=0.0)
    qid = tl.load(QID + bh * S + rows, mask=row_mask, other=Cq)
    comp_row = row_mask & (qid < Cq)

    # Online softmax over the compensated (skipped) key clusters.
    m_c = tl.full([BLOCK_M], NEG_INF, dtype=tl.float32)
    l_c = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, D], dtype=tl.float32)
    mask_rows = MASK + bh * stride_mask_bh + qid * stride_mask_r
    for n0 in range(0, Ck, BLOCK_N):
        cols = n0 + tl.arange(0, BLOCK_N)
        col_mask = cols < Ck
        kc = tl.load(KC + bh * Ck * D + cols[:, None] * D + offs_d[None, :], mask=col_mask[:, None], other=0.0)
        vc = tl.load(VC + bh * Ck * D + cols[:, None] * D + offs_d[None, :], mask=col_mask[:, None], other=0.0)
        n_j = tl.load(KSZ + bh * Ck + cols, mask=col_mask, other=0).to(tl.float32)

        exact = tl.load(mask_rows[:, None] + cols[None, :], mask=comp_row[:, None] & col_mask[None, :], other=1)
        valid = (exact == 0) & comp_row[:, None] & (col_mask & (n_j > 0))[None, :]

        s = tl.dot(q, tl.trans(kc.to(q.dtype))) * scale + tl.log(tl.maximum(n_j, 1.0))[None, :]
        s = tl.where(valid, s, NEG_INF)

        m_new = tl.maximum(m_c, tl.max(s, axis=1))
        alpha = tl.exp(m_c - m_new)
        p = tl.where(valid, tl.exp(s - m_new[:, None]), 0.0)
        l_c = l_c * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(vc.dtype), vc)
        m_c = m_new

    # Merge with the exact part through the log-sum-exp of both.
    lse_s = tl.load(LSE_S + bh * S + rows, mask=row_mask, other=NEG_INF).to(tl.float32)
    if LSE_IS_LOG2:
        lse_s = lse_s * 0.6931471805599453
    lse_s = tl.maximum(lse_s, NEG_INF)  # turns -inf into a finite floor
    o_s = tl.load(O_S + bh * S * D + rows[:, None] * D + offs_d[None, :], mask=row_mask[:, None], other=0.0)
    o_s = o_s.to(tl.float32)

    has_c = l_c > 0
    lse_c = tl.where(has_c, m_c + tl.log(tl.where(has_c, l_c, 1.0)), NEG_INF)
    o_c = acc / tl.where(has_c, l_c, 1.0)[:, None]

    mx = tl.maximum(lse_s, lse_c)
    w_s = tl.exp(lse_s - mx)
    w_c = tl.where(has_c, tl.exp(lse_c - mx), 0.0)
    o = (w_s[:, None] * o_s + w_c[:, None] * o_c) / (w_s + w_c)[:, None]

    # Scatter every row to its original position in the (B, L, H, D) output.
    orig = tl.load(SIDX + bh * S + rows, mask=row_mask, other=0).to(tl.int64)
    out_ptr = OUT + b * stride_out_b + orig[:, None] * stride_out_l + h * stride_out_h + offs_d[None, :]
    tl.store(out_ptr, o.to(OUT.dtype.element_ty), mask=row_mask[:, None])


def query_cluster_ids(q_cluster_sizes, seq_len):
    """Cluster id of every permuted row, from the cluster sizes (no host sync). (BH, R) -> (BH, S) int32."""
    ends = torch.cumsum(q_cluster_sizes.to(torch.int64), dim=-1)
    pos = torch.arange(seq_len, device=q_cluster_sizes.device, dtype=torch.int64)
    pos = pos.unsqueeze(0).expand(ends.shape[0], -1).contiguous()
    return torch.searchsorted(ends, pos, right=True).to(torch.int32)


def pear_fused_merge(
    q_perm, o_exact, lse_exact, k_centroids, v_centroids, k_cluster_sizes, block_mask, q_cluster_sizes,
    q_sorted_indices, num_heads, num_q_clusters=None, lse_is_log2=True, out=None, BLOCK_M=64, BLOCK_N=64,
):
    """Compensate every skipped cluster, merge with the exact part and un-permute.

    Args:
        q_perm: (BH, S, D) permuted queries (all rows, including any extra text rows).
        o_exact, lse_exact: (BH, S, D), (BH, S) output and LSE of the exact block-sparse part.
        k_centroids, v_centroids: (BH, Ck, D) key centroids and value means of the video clusters.
        k_cluster_sizes: (BH, Ck) sizes of the video key clusters.
        block_mask: (BH, R, C) block mask with R >= Cq and C >= Ck; only [:Cq, :Ck] is read.
        q_cluster_sizes: (BH, R) row-block sizes in permuted order (video clusters first).
        q_sorted_indices: (BH, S) original position of each permuted row.
        num_heads: H; BH must equal B * H.
        num_q_clusters: number of video query clusters Cq (default: block_mask.shape[1]). Rows of
            later blocks (HunyuanVideo text and padding) get no compensation.
    Returns:
        (B, L, H, D) attention output in the original token order.
    """
    BH, S, D = q_perm.shape
    Ck = k_centroids.shape[1]
    Cq = int(block_mask.shape[1]) if num_q_clusters is None else int(num_q_clusters)
    B = BH // num_heads
    if out is None:
        out = torch.empty((B, S, num_heads, D), device=q_perm.device, dtype=q_perm.dtype)
    mask_u8 = block_mask.to(torch.uint8).contiguous()
    qid = query_cluster_ids(q_cluster_sizes, S)
    grid = (triton.cdiv(S, BLOCK_M), BH)
    _pear_fused_merge_kernel[grid](
        q_perm.contiguous(), o_exact.contiguous(), lse_exact.contiguous(),
        k_centroids.contiguous(), v_centroids.contiguous(), k_cluster_sizes.contiguous(),
        mask_u8, qid, q_sorted_indices.to(torch.int32).contiguous(), out,
        S, Cq, Ck, num_heads,
        mask_u8.stride(0), mask_u8.stride(1),
        out.stride(0), out.stride(1), out.stride(2),
        D ** -0.5,
        D=D, BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, LSE_IS_LOG2=lse_is_log2, num_warps=4, num_stages=2,
    )
    return out
