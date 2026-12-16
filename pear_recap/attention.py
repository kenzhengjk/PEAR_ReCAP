"""Shared attention helpers: exact attention with log-sum-exp, LSE merges, FlashInfer wrappers."""

import math

import torch

LOG2 = math.log(2.0)
LOG4 = math.log(4.0)


try:
    import flashinfer as _flashinfer
except ImportError:  # PyTorch fallback (used by the unit tests when FlashInfer is not installed)
    _flashinfer = None


def attn_lse(q, k, v):
    """Exact attention that also returns the natural-log log-sum-exp of every row.

    q: (1, H, Lq, D), k/v: (1, H, Lk, D), bf16/fp16. Returns o (1, H, Lq, D) and lse (1, H, Lq) fp32.
    Runs FlashInfer's prefill kernel (FlashAttention-3 backend on Hopper) when available, and
    PyTorch's FlashAttention-2 kernel otherwise.
    """
    if _flashinfer is None:
        out = torch.ops.aten._scaled_dot_product_flash_attention(q, k, v, 0.0, False, False)
        return out[0], out[1]
    assert q.shape[0] == 1
    # FlashInfer takes (L, H, D) tensors and returns the LSE in log2 units.
    qn, kn, vn = (x[0].transpose(0, 1).contiguous() for x in (q, k, v))
    o, lse = _flashinfer.single_prefill_with_kv_cache(qn, kn, vn, return_lse=True)
    return o.transpose(0, 1).unsqueeze(0), (lse.transpose(0, 1) * LOG2).unsqueeze(0)


def merge_lse(o1, z1, o2, z2):
    """Merge two partial attentions over disjoint key sets through their log-sum-exp."""
    w = torch.sigmoid(z2 - z1).unsqueeze(-1)
    o = o1.float() * (1 - w) + o2.float() * w
    return o, torch.logaddexp(z1, z2)


def gather_keys(x, idx):
    """x: (B, H, L, D), idx: (H, n) per-head key indices -> (B, H, n, D)."""
    B, H, L, D = x.shape
    return torch.gather(x, 2, idx.view(1, H, -1, 1).expand(B, H, idx.shape[-1], D))


# ----------------------------------------------------------------------------------------
# FlashInfer variable-block sparse attention (used by PEAR for exact blocks and dense steps).
# ----------------------------------------------------------------------------------------
_FI_STATE = {}


def _flashinfer_wrapper(device):
    """One wrapper with persistent workspace buffers, re-planned for every call."""
    import flashinfer

    if device not in _FI_STATE:
        float_ws = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
        wrapper = flashinfer.sparse.VariableBlockSparseAttentionWrapper(float_ws, backend="auto")
        # The patched planner expands every block into per-token KV indices; reserve room for them.
        indices_buf = torch.empty(1024 * 1024 * 1024, dtype=torch.int32, device=device)
        wrapper.reset_workspace_buffer(
            float_workspace_buffer=wrapper._float_workspace_buffer,
            int_workspace_buffer=wrapper._int_workspace_buffer,
            vector_sparse_indices_buffer=indices_buf,
            vector_sparse_indptr_buffer=wrapper._vector_sparse_indptr_buffer,
        )
        _FI_STATE[device] = wrapper
    return _FI_STATE[device]


def flashinfer_block_sparse(q, k, v, block_mask, row_sizes, col_sizes, return_lse=True):
    """Exact attention over the kept blocks of a variable-size block mask.

    q, k, v: (BH, S, D); block_mask: (BH, R, C) bool; row_sizes: (BH, R); col_sizes: (BH, C).
    Returns o (BH, S, D) and, if requested, the LSE (BH, S) in FlashInfer's log2 units.
    """
    from svg.flashinfer_patch import flashinfer_patch_enabled

    BH, S, D = q.shape
    wrapper = _flashinfer_wrapper(q.device)
    with flashinfer_patch_enabled():
        wrapper.plan(
            block_mask_map=block_mask,
            block_row_sz=row_sizes,
            block_col_sz=col_sizes,
            num_qo_heads=BH,
            num_kv_heads=BH,
            head_dim=D,
            q_data_type=q.dtype,
            kv_data_type=k.dtype,
        )
    return wrapper.run(q, k, v, return_lse=return_lse)


def flashinfer_dense(q, k, v, segment_sizes=None):
    """Full attention through the same FlashInfer kernel, with one block covering the sequence.

    q, k, v: (B, H, L, D). `segment_sizes` splits the sequence into independent diagonal
    segments (HunyuanVideo: valid tokens, then padding tokens that attend only to themselves).
    """
    B, H, L, D = q.shape
    BH = B * H
    sizes = [L] if segment_sizes is None else [s for s in segment_sizes if s > 0]
    n = len(sizes)
    row = torch.tensor(sizes, device=q.device, dtype=torch.int32).expand(BH, n).contiguous()
    mask = torch.eye(n, device=q.device, dtype=torch.bool).expand(BH, n, n).contiguous()
    o = flashinfer_block_sparse(q.reshape(BH, L, D), k.reshape(BH, L, D), v.reshape(BH, L, D), mask, row, row, False)
    return o.view(B, H, L, D)
