"""PEAR probe kernel (Section 4.1, "Probing the true keys").

For every (query centroid c, key cluster j) pair, the kernel streams the real keys and values
of cluster j once and accumulates, in registers,

    z_cj = sum_{t in K_j} w_t            with w_t = exp(q_c . k_t / sqrt(d) - m_cj)
    u_cj = sum_{t in K_j} w_t v_t

and returns the per-block logit max m_cj, the mass z_cj and the norm of the first term of
Proposition 1, || u_cj - z_cj * vbar_j || = || sum_t w_t (v_t - vbar_j) ||.
The caller rescales all blocks of a row to one common offset (the row max of m_cj), so the
scores of different blocks and rows are comparable.

One Triton program handles one key cluster and one tile of query centroids, so K and V are
read once per tile of query centroids: O(Cq * N * d) work.
"""

import torch
import triton
import triton.language as tl

NEG_INF: tl.constexpr = -1.0e30


@triton.jit
def _pear_probe_kernel(
    QC,  # (BH, Cq, D) query centroids
    K,  # (BH, S, D) keys, permuted so that every key cluster is contiguous
    V,  # (BH, S, D) values, same permutation
    VC,  # (BH, Ck, D) value means of each key cluster
    KC_OFF,  # (BH, Ck + 1) int32 start offset of each key cluster
    M_OUT,  # (BH, Cq, Ck) fp32 per-block logit max
    Z_OUT,  # (BH, Cq, Ck) fp32 mass, relative to M_OUT
    E_OUT,  # (BH, Cq, Ck) fp32 || sum_t w_t (v_t - vbar_j) ||, relative to M_OUT
    Cq,
    Ck,
    S,
    scale,
    D: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    kc = tl.program_id(0)
    q_tile = tl.program_id(1)
    bh = tl.program_id(2).to(tl.int64)

    offs_q = q_tile * BLOCK_Q + tl.arange(0, BLOCK_Q)
    q_mask = offs_q < Cq
    offs_d = tl.arange(0, D)

    qc = tl.load(QC + bh * Cq * D + offs_q[:, None] * D + offs_d[None, :], mask=q_mask[:, None], other=0.0)
    qc = qc.to(K.dtype.element_ty)

    start = tl.load(KC_OFF + bh * (Ck + 1) + kc)
    end = tl.load(KC_OFF + bh * (Ck + 1) + kc + 1)

    m_i = tl.full([BLOCK_Q], NEG_INF, dtype=tl.float32)
    z_i = tl.zeros([BLOCK_Q], dtype=tl.float32)
    u_i = tl.zeros([BLOCK_Q, D], dtype=tl.float32)

    k_base = K + bh * S * D
    v_base = V + bh * S * D
    for t0 in range(start, end, BLOCK_K):
        offs_k = t0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < end
        k = tl.load(k_base + offs_k[:, None] * D + offs_d[None, :], mask=k_mask[:, None], other=0.0)
        v = tl.load(v_base + offs_k[:, None] * D + offs_d[None, :], mask=k_mask[:, None], other=0.0)

        s = tl.dot(qc, tl.trans(k)) * scale
        s = tl.where(k_mask[None, :], s, NEG_INF)

        m_new = tl.maximum(m_i, tl.max(s, axis=1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        p = tl.where(k_mask[None, :], p, 0.0)

        z_i = z_i * alpha + tl.sum(p, axis=1)
        u_i = u_i * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    vbar = tl.load(VC + bh * Ck * D + kc * D + offs_d).to(tl.float32)
    diff = u_i - z_i[:, None] * vbar[None, :]
    e1 = tl.sqrt(tl.sum(diff * diff, axis=1))

    out_off = bh * Cq * Ck + offs_q * Ck + kc
    tl.store(M_OUT + out_off, m_i, mask=q_mask)
    tl.store(Z_OUT + out_off, z_i, mask=q_mask)
    tl.store(E_OUT + out_off, e1, mask=q_mask)


def pear_probe(q_centroids, k_perm, v_perm, v_centroids, k_cluster_sizes, BLOCK_Q=64, BLOCK_K=32):
    """Run the probe kernel.

    Args:
        q_centroids: (BH, Cq, D) query centroids.
        k_perm, v_perm: (BH, S, D) keys/values permuted by key cluster.
        v_centroids: (BH, Ck, D) value mean of each key cluster.
        k_cluster_sizes: (BH, Ck) integer size of each key cluster.
    Returns:
        m, z, e1: (BH, Cq, Ck) fp32, all relative to the per-block offset m.
    """
    BH, Cq, D = q_centroids.shape
    S = k_perm.shape[1]
    Ck = v_centroids.shape[1]
    q_centroids = q_centroids.contiguous()
    k_perm, v_perm, v_centroids = k_perm.contiguous(), v_perm.contiguous(), v_centroids.contiguous()

    kc_off = torch.zeros((BH, Ck + 1), device=k_perm.device, dtype=torch.int32)
    kc_off[:, 1:] = torch.cumsum(k_cluster_sizes, dim=-1)

    m = torch.empty((BH, Cq, Ck), device=k_perm.device, dtype=torch.float32)
    z = torch.empty_like(m)
    e1 = torch.empty_like(m)

    grid = (Ck, triton.cdiv(Cq, BLOCK_Q), BH)
    _pear_probe_kernel[grid](
        q_centroids, k_perm, v_perm, v_centroids, kc_off, m, z, e1,
        Cq, Ck, S, D ** -0.5,
        D=D, BLOCK_Q=BLOCK_Q, BLOCK_K=BLOCK_K, num_warps=4, num_stages=2,
    )
    return m, z, e1


def pear_probe_reference(q_centroids, k_perm, v_perm, v_centroids, k_cluster_sizes):
    """PyTorch reference of `pear_probe` (slow; for tests)."""
    BH, Cq, D = q_centroids.shape
    Ck = v_centroids.shape[1]
    scale = D ** -0.5
    m = torch.full((BH, Cq, Ck), -1.0e30, device=q_centroids.device)
    z = torch.zeros((BH, Cq, Ck), device=q_centroids.device)
    e1 = torch.zeros((BH, Cq, Ck), device=q_centroids.device)
    for b in range(BH):
        start = 0
        for j in range(Ck):
            n = int(k_cluster_sizes[b, j])
            if n > 0:
                k = k_perm[b, start : start + n].float()
                v = v_perm[b, start : start + n].float()
                s = q_centroids[b].float() @ k.T * scale
                mj = s.max(dim=-1).values
                w = torch.exp(s - mj[:, None])
                m[b, :, j] = mj
                z[b, :, j] = w.sum(-1)
                e1[b, :, j] = (w @ (v - v_centroids[b, j].float())).norm(dim=-1)
            start += n
    return m, z, e1
