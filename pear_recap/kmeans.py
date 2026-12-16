"""Warm-started Lloyd iterations for PEAR (Section 4.1, "Warm-started clustering").

The first sparse step of a layer runs `iters_init` Lloyd iterations from random points; every
later step starts from the previous centroids and runs `iters_step` iterations. The loop has
no convergence check, so it never synchronizes with the host, and it returns the sort order
of the final assignment, which the permutation reuses instead of sorting again.

Assignment and centroid-update kernels come from Sparse-VideoGen (flash k-means).
"""

import torch
import triton


def _centroid_update_sorted(x, cluster_ids, old_centroids, BLOCK_N=256):
    """Centroid update that also returns the sort order of the assignment."""
    from svg.kmeans_utils import _centroid_update_chunk_kernel

    B, N, D = x.shape
    K = old_centroids.shape[1]
    sorted_ids, sorted_idx = torch.sort(cluster_ids, dim=-1)
    sorted_idx = sorted_idx.to(torch.int32)

    sums = torch.zeros((B, K, D), device=x.device, dtype=torch.float32)
    counts = torch.zeros((B, K), device=x.device, dtype=torch.int32)
    _centroid_update_chunk_kernel[(triton.cdiv(N, BLOCK_N), B)](
        x, sorted_idx, sorted_ids.to(torch.int32), sums, counts, B, N, D, K, BLOCK_N=BLOCK_N
    )
    centroids = sums / counts.unsqueeze(-1).clamp(min=1).float()
    centroids = torch.where((counts == 0).unsqueeze(-1), old_centroids.float(), centroids)
    return centroids.to(x.dtype), counts, sorted_idx


@torch.no_grad()
def lloyd(x, n_clusters, iters, init_centroids=None):
    """Lloyd's k-means on a batch of point sets.

    Args:
        x: (B, N, D) points. init_centroids: (B, K, D) warm start, or None for random points.
    Returns:
        centroids (B, K, D), cluster sizes (B, K) int32, sort order of the assignment (B, N) int32.
    The centroids are the exact means of the returned clusters.
    """
    from svg.kmeans_utils import euclid_assign_triton

    B, N, D = x.shape
    x_sq = (x.float() ** 2).sum(-1)
    if init_centroids is None:
        idx = torch.randint(0, N, (B, n_clusters), device=x.device)
        centroids = torch.gather(x, 1, idx[..., None].expand(-1, -1, D))
    else:
        centroids = init_centroids
    sizes = sorted_idx = None
    for _ in range(max(1, iters)):
        ids = euclid_assign_triton(x, centroids, x_sq)
        centroids, sizes, sorted_idx = _centroid_update_sorted(x, ids, centroids)
    return centroids, sizes, sorted_idx
