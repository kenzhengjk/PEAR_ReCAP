"""Wan2.1 self-attention processors for PEAR and ReCAP."""

import os

import torch

from ..attention import attn_lse, flashinfer_dense
from ..kernels.qk_norm_rope import qk_norm_rope, rope_cos_sin
from ..pear import PEARAttention, PEARConfig
from ..recap import ReCAPConfig, ReCAPWan


class WanSparseProcessor:
    """Dense attention in the first layers and the early high-noise steps, sparse otherwise."""

    def __init__(self, layer_idx, first_layers_fp, first_times_fp):
        self.layer_idx = layer_idx
        self.first_layers_fp = first_layers_fp  # number of leading dense layers
        self.first_times_fp = first_times_fp  # steps with timestep > this value are dense

    def is_dense(self, timestep):
        return self.layer_idx < self.first_layers_fp or float(timestep[0]) > self.first_times_fp

    def qkv(self, attn, x, rotary_emb):
        H = attn.heads
        cos, sin = rope_cos_sin(rotary_emb)
        q = qk_norm_rope(attn.to_q(x), attn.norm_q.weight, attn.norm_q.eps or 1e-6, cos, sin, H, per_head=False)
        k = qk_norm_rope(attn.to_k(x), attn.norm_k.weight, attn.norm_k.eps or 1e-6, cos, sin, H, per_head=False)
        v = attn.to_v(x).unflatten(2, (H, -1)).transpose(1, 2).contiguous()
        return q, k, v

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, rotary_emb=None, timestep=None):
        assert encoder_hidden_states is None and timestep is not None, "only replaces the self-attention (attn1)"
        q, k, v = self.qkv(attn, hidden_states, rotary_emb)
        o = self.attention(q, k, v, timestep)  # (B, H, L, D), possibly a transposed view of (B, L, H, D)
        o = o.transpose(1, 2).flatten(2, 3).type_as(hidden_states)
        o = attn.to_out[0](o)
        return attn.to_out[1](o)

    def attention(self, q, k, v, timestep):
        raise NotImplementedError


class WanPEARProcessor(WanSparseProcessor):
    def __init__(self, layer_idx, first_layers_fp, first_times_fp, cfg: PEARConfig):
        super().__init__(layer_idx, first_layers_fp, first_times_fp)
        self.pear = PEARAttention(cfg, layer_idx)

    def attention(self, q, k, v, timestep):
        if self.is_dense(timestep):
            return flashinfer_dense(q, k, v)  # same FlashInfer kernel, one block covering the sequence
        return self.pear(q, k, v, timestep=timestep).transpose(1, 2)


class WanReCAPProcessor(WanSparseProcessor):
    def __init__(self, layer_idx, first_layers_fp, first_times_fp, cfg: ReCAPConfig):
        super().__init__(layer_idx, first_layers_fp, first_times_fp)
        self.recap = ReCAPWan(cfg, layer_idx)

    def attention(self, q, k, v, timestep):
        if self.is_dense(timestep):
            return attn_lse(q, k, v)[0]
        return self.recap(q, k, v, float(timestep[0]))


def install_wan(pipe, method, first_layers_fp, first_times_fp, pear_cfg=None, recap_cfg=None):
    """Replace the self-attention processor of every Wan2.1 block with a fresh PEAR / ReCAP processor."""
    from svg.models.wan.custom_models import replace_sparse_forward

    replace_sparse_forward()  # block forward that passes the timestep to the attention processor
    for cfg in (pear_cfg, recap_cfg):  # start a fresh log for this generation
        if cfg is not None and cfg.logging_file:
            os.makedirs(os.path.dirname(cfg.logging_file) or ".", exist_ok=True)
            open(cfg.logging_file, "w").close()
    for i, block in enumerate(pipe.transformer.blocks):
        if method == "PEAR":
            proc = WanPEARProcessor(i, first_layers_fp, first_times_fp, pear_cfg)
        elif method == "ReCAP":
            proc = WanReCAPProcessor(i, first_layers_fp, first_times_fp, recap_cfg)
        else:
            raise ValueError(method)
        block.attn1.set_processor(proc)
