"""PEAR: Probed Error-Aware Routing (Section 4.1).

Per layer and sparse step:
  1. warm-started k-means of queries and keys, then permute so every cluster is contiguous;
  2. probe every (query centroid, key cluster) block against the real keys and values and
     score it by the norm of its term in the exact error decomposition (Proposition 1);
  3. keep blocks in decreasing order of error per key until a fraction p of the row's error
     is covered (plus the 10% of key clusters with the largest probed mass);
  4. run the kept blocks through FlashInfer's variable-block sparse kernel, then one fused
     Triton pass compensates every skipped cluster with its centroid, merges both parts by
     their log-sum-exp and writes each row back to its original position.
"""

import json
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F

from .attention import flashinfer_block_sparse
from .kernels.fused_merge import pear_fused_merge
from .kernels.probe import pear_probe
from .kmeans import lloyd


@dataclass
class PEARConfig:
    num_q_centroids: int = 300  # 400 for HunyuanVideo
    num_k_centroids: int = 1000
    coverage: float = 0.85  # error coverage p: 0.85 for Wan2.1, 0.70 for HunyuanVideo
    min_kc_ratio: float = 0.10  # key clusters with the largest probed mass that are always exact
    kmeans_iter_init: int = 40  # 40 for Wan2.1, 20 for HunyuanVideo
    kmeans_iter_step: int = 1
    router: str = "error"  # "error" = PEAR; "mass" = centroid-mass top-p (Table 2, row A)
    top_p_mass: float = 0.9  # only used by the "mass" router
    logging_file: Optional[str] = None


# ----------------------------------------------------------------------------------------
# Routing
# ----------------------------------------------------------------------------------------
@torch.no_grad()
def probed_block_errors(q_centroids, k_centroids, v_centroids, k_perm, v_perm, k_sizes):
    """Per-block error e_cj / Z_c of Equation (3), evaluated at the query centroid.

    e_cj = || sum_{t in K_j} w_t (v_t - vbar_j) || + |z_cj - zhat_cj| * || vbar_j - ohat_c ||,
    with the true weights w_t of the centroid, zhat_cj = n_j exp(qbar_c . kbar_j / sqrt(d)) and
    ohat_c = sum_j z_cj vbar_j / Z_c in place of the compensated output.

    All inputs are flattened over (batch, head): q_centroids (BH, Cq, D), k/v_centroids (BH, Ck, D),
    k/v_perm (BH, S, D), k_sizes (BH, Ck). Returns (error, probed mass), both (BH, Cq, Ck) fp32.
    """
    D = q_centroids.shape[-1]
    m, z, e1 = pear_probe(q_centroids, k_perm, v_perm, v_centroids, k_sizes)

    # Shift every row by one common offset so that all blocks of a row are comparable.
    offset = m.amax(dim=-1, keepdim=True)
    rescale = torch.exp(m - offset)
    z = z * rescale
    e1 = e1 * rescale
    Z = z.sum(-1, keepdim=True).clamp_min(1e-30)

    n = k_sizes.float().unsqueeze(1)
    centroid_logits = torch.einsum("bqd,bkd->bqk", q_centroids.float(), k_centroids.float()) * D**-0.5
    z_hat = n * torch.exp(centroid_logits - offset)  # centroid logit <= block max, so no overflow

    vc = v_centroids.float()
    o_hat = torch.einsum("bqk,bkd->bqd", z, vc) / Z
    dist2 = (vc**2).sum(-1).unsqueeze(1) + (o_hat**2).sum(-1, keepdim=True) - 2 * torch.einsum("bqd,bkd->bqk", o_hat, vc)
    err = (e1 + (z - z_hat).abs() * dist2.clamp_min(0).sqrt()) / Z
    err = err.masked_fill(n == 0, 0.0)
    return err, z / Z


@torch.no_grad()
def coverage_route(err, mass, k_sizes, coverage, min_kc_ratio):
    """Keep blocks in decreasing order of e_cj / n_j until a fraction `coverage` of the row's
    total error is covered. The `min_kc_ratio` key clusters with the largest probed mass are
    always exact and empty clusters are never computed. Returns a (BH, Cq, Ck) bool mask."""
    BH, Cq, Ck = err.shape
    nonempty = (k_sizes > 0).unsqueeze(1).expand(BH, Cq, Ck)

    forced = torch.zeros_like(nonempty)
    n_forced = max(1, int(min_kc_ratio * Ck))
    forced.scatter_(-1, mass.topk(n_forced, dim=-1).indices, True)
    forced &= nonempty

    candidate = nonempty & ~forced
    ratio = (err / k_sizes.float().clamp_min(1).unsqueeze(1)).masked_fill(~candidate, -1.0)
    order = ratio.argsort(dim=-1, descending=True)
    err_sorted = (err * candidate).gather(-1, order)
    covered = (err * forced).sum(-1, keepdim=True) + err_sorted.cumsum(-1) - err_sorted
    keep_sorted = (covered < coverage * err.sum(-1, keepdim=True)) & candidate.gather(-1, order)

    keep = torch.zeros_like(forced)
    keep.scatter_(-1, order, keep_sorted)
    return forced | keep


@torch.no_grad()
def mass_route(q_centroids, k_centroids, k_sizes, top_p, min_kc_ratio):
    """Top-p routing by centroid attention mass (Sparse VideoGen2); Table 2, row A."""
    D = q_centroids.shape[-1]
    logits = torch.einsum("bqd,bkd->bqk", q_centroids.float(), k_centroids.float()) * D**-0.5
    logits = logits + torch.log(k_sizes.float().clamp_min(1e-6)).unsqueeze(1)
    logits = logits.masked_fill((k_sizes == 0).unsqueeze(1), -float("inf"))
    probs = torch.softmax(logits, dim=-1)
    p_sorted, order = probs.sort(dim=-1, descending=True)
    keep_sorted = (p_sorted.cumsum(-1) - p_sorted) < top_p
    keep_sorted[..., : max(1, int(min_kc_ratio * probs.shape[-1]))] = True
    keep = torch.zeros_like(keep_sorted)
    keep.scatter_(-1, order, keep_sorted)
    return keep & (k_sizes > 0).unsqueeze(1)


# ----------------------------------------------------------------------------------------
# Per-layer sparse attention
# ----------------------------------------------------------------------------------------
class PEARAttention:
    """Sparse attention state of one layer. All clustering state lives on this instance, so a
    freshly built processor never inherits centroids from an earlier generation."""

    def __init__(self, cfg: PEARConfig, layer_idx: int):
        self.cfg = cfg
        self.layer_idx = layer_idx
        self.q_centroids = None
        self.k_centroids = None

    def cluster(self, x, n_clusters, prev):
        iters = self.cfg.kmeans_iter_init if prev is None else self.cfg.kmeans_iter_step
        return lloyd(x, n_clusters, iters, init_centroids=prev)

    @torch.no_grad()
    def __call__(self, q, k, v, num_video=None, n_text=0, n_pad=0, timestep=None):
        """q, k, v: (1, H, L, D) head-major. The first `num_video` tokens are video tokens; for
        HunyuanVideo they are followed by `n_text` text tokens and `n_pad` padding tokens.
        Returns the output in (1, L, H, D) layout."""
        from svg.kernels.triton.permute import permute_tensor_by_labels_triton
        from svg.kmeans_utils import scatter_mean_fused

        cfg = self.cfg
        B, H, L, D = q.shape
        assert B == 1, "batch size 1 (one CFG branch per transformer pass)"
        BH, Lv = B * H, (L if num_video is None else num_video)
        Cq, Ck = cfg.num_q_centroids, cfg.num_k_centroids

        qv, kv, vv = q[:, :, :Lv].contiguous(), k[:, :, :Lv].contiguous(), v[:, :, :Lv].contiguous()

        # 1. Warm-started clustering and permutation.
        q_cent, q_sizes, q_order = self.cluster(qv.view(BH, Lv, D), Cq, self.q_centroids)
        k_cent, k_sizes, k_order = self.cluster(kv.view(BH, Lv, D), Ck, self.k_centroids)
        self.q_centroids, self.k_centroids = q_cent, k_cent

        q_perm, _ = permute_tensor_by_labels_triton(qv, None, 2, sorted_indices=q_order)
        k_perm, _ = permute_tensor_by_labels_triton(kv, None, 2, sorted_indices=k_order)
        v_perm, _ = permute_tensor_by_labels_triton(vv, None, 2, sorted_indices=k_order)
        v_cent = scatter_mean_fused(v_perm, k_sizes.view(B, H, Ck)).view(BH, Ck, D)

        # 2-3. Probe and route.
        if cfg.router == "error":
            err, mass = probed_block_errors(q_cent, k_cent, v_cent, k_perm.view(BH, Lv, D), v_perm.view(BH, Lv, D), k_sizes)
            mask = coverage_route(err, mass, k_sizes, cfg.coverage, cfg.min_kc_ratio)
        else:
            mask = mass_route(q_cent, k_cent, k_sizes, cfg.top_p_mass, cfg.min_kc_ratio)

        # HunyuanVideo: text tokens form one extra query block and one extra key block that are
        # always exact; padding tokens form a last block that attends only to itself.
        q_order_full, q_sizes_full, k_sizes_full = q_order, q_sizes, k_sizes
        if L > Lv:
            q_perm = torch.cat([q_perm, q[:, :, Lv:]], dim=2)
            k_perm = torch.cat([k_perm, k[:, :, Lv:]], dim=2)
            v_perm = torch.cat([v_perm, v[:, :, Lv:]], dim=2)
            extra = [s for s in (n_text, n_pad) if s > 0]
            n_extra = len(extra)
            mask = F.pad(mask, (0, n_extra, 0, n_extra), value=False)
            # Row/column Cq (resp. Ck) is the text block, the last one the padding block.
            mask[:, : Cq + 1, Ck] = True  # video rows and text rows attend to text
            mask[:, Cq, : Ck + 1] = True  # text rows attend to all video clusters and text
            if n_pad > 0:
                mask[:, -1, -1] = True  # padding attends only to padding
            sizes = torch.tensor(extra, device=q.device, dtype=q_sizes.dtype).expand(BH, n_extra)
            q_sizes_full = torch.cat([q_sizes, sizes], dim=1)
            k_sizes_full = torch.cat([k_sizes, sizes], dim=1)
            tail = torch.arange(Lv, L, device=q.device, dtype=q_order.dtype).expand(BH, L - Lv)
            q_order_full = torch.cat([q_order, tail], dim=1)

        # 4. Exact blocks, then one fused compensation / merge / inverse-permutation pass.
        q_flat, k_flat, v_flat = (t.reshape(BH, L, D) for t in (q_perm, k_perm, v_perm))
        o_exact, lse_exact = flashinfer_block_sparse(q_flat, k_flat, v_flat, mask, q_sizes_full, k_sizes_full)
        out = pear_fused_merge(
            q_flat, o_exact, lse_exact, k_cent, v_cent, k_sizes, mask, q_sizes_full, q_order_full,
            num_heads=H, num_q_clusters=Cq, lse_is_log2=True,
        )

        if cfg.logging_file is not None:
            self.log_density(mask[:, :Cq, :Ck], q_sizes, k_sizes, Lv, timestep)
        return out

    def log_density(self, mask, q_sizes, k_sizes, Lv, timestep):
        area = q_sizes.float().unsqueeze(-1) * k_sizes.float().unsqueeze(1)
        density = ((mask * area).sum((-1, -2)) / float(Lv) ** 2).tolist()
        entry = {
            "timestep": None if timestep is None else float(timestep[0]),
            "layer": self.layer_idx,
            "avg_density": sum(density) / len(density),
            "density": density,
        }
        with open(self.cfg.logging_file, "a") as f:
            f.write(json.dumps(entry) + "\n")
