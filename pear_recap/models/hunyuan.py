"""HunyuanVideo attention processors for PEAR and ReCAP.

The joint sequence is [video tokens | text tokens | text padding]; padding attends only to
itself, exactly as in the dense varlen attention of Sparse-VideoGen.
"""

import os

import torch

from ..attention import attn_lse, flashinfer_dense
from ..kernels.qk_norm_rope import qk_norm_rope, rope_cos_sin
from ..pear import PEARAttention, PEARConfig
from ..recap import ReCAPConfig, ReCAPHunyuan, morton_halves


class HunyuanSparseProcessor:
    def __init__(self, layer_idx, first_layers_fp, first_times_fp, num_video, prompt_length, context_length=256):
        self.layer_idx = layer_idx
        self.first_layers_fp = first_layers_fp
        self.first_times_fp = first_times_fp
        self.num_video = num_video
        self.n_text = prompt_length
        self.n_pad = context_length - prompt_length

    def is_dense(self, timestep):
        return self.layer_idx < self.first_layers_fp or float(timestep[0]) > self.first_times_fp

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, image_rotary_emb=None, timestep=None):
        H = attn.heads
        single_block = attn.add_q_proj is None and encoder_hidden_states is not None
        if single_block:
            hidden_states = torch.cat([hidden_states, encoder_hidden_states], dim=1)

        # Fused RMSNorm + RoPE (RoPE on the video tokens only), head-major output.
        cos, sin = rope_cos_sin(image_rotary_emb)
        Lv = self.num_video
        q = qk_norm_rope(attn.to_q(hidden_states), attn.norm_q.weight, attn.norm_q.eps, cos, sin, H, True, Lv)
        k = qk_norm_rope(attn.to_k(hidden_states), attn.norm_k.weight, attn.norm_k.eps, cos, sin, H, True, Lv)
        v = attn.to_v(hidden_states).unflatten(2, (H, -1)).transpose(1, 2).contiguous()

        if attn.add_q_proj is not None and encoder_hidden_states is not None:  # double-stream block
            eq = attn.add_q_proj(encoder_hidden_states).unflatten(2, (H, -1)).transpose(1, 2)
            ek = attn.add_k_proj(encoder_hidden_states).unflatten(2, (H, -1)).transpose(1, 2)
            ev = attn.add_v_proj(encoder_hidden_states).unflatten(2, (H, -1)).transpose(1, 2)
            if attn.norm_added_q is not None:
                eq = attn.norm_added_q(eq)
            if attn.norm_added_k is not None:
                ek = attn.norm_added_k(ek)
            q = torch.cat([q, eq.to(q.dtype)], dim=2)
            k = torch.cat([k, ek.to(k.dtype)], dim=2)
            v = torch.cat([v, ev], dim=2)

        o = self.attention(q, k, v, timestep)
        o = o.transpose(1, 2).flatten(2, 3).to(q.dtype)

        encoder_out = None
        if encoder_hidden_states is not None:
            n_enc = encoder_hidden_states.shape[1]
            o, encoder_out = o[:, :-n_enc], o[:, -n_enc:]
            if getattr(attn, "to_out", None) is not None:
                o = attn.to_out[1](attn.to_out[0](o))
            if getattr(attn, "to_add_out", None) is not None:
                encoder_out = attn.to_add_out(encoder_out)
        return o, encoder_out

    def attention(self, q, k, v, timestep):
        raise NotImplementedError


class HunyuanPEARProcessor(HunyuanSparseProcessor):
    def __init__(self, *args, cfg: PEARConfig, **kwargs):
        super().__init__(*args, **kwargs)
        self.pear = PEARAttention(cfg, self.layer_idx)

    def attention(self, q, k, v, timestep):
        if self.is_dense(timestep):
            return flashinfer_dense(q, k, v, [self.num_video + self.n_text, self.n_pad])
        out = self.pear(q, k, v, self.num_video, self.n_text, self.n_pad, timestep=timestep)
        return out.transpose(1, 2)


class HunyuanReCAPProcessor(HunyuanSparseProcessor):
    def __init__(self, *args, cfg: ReCAPConfig, halves, **kwargs):
        super().__init__(*args, **kwargs)
        self.recap = ReCAPHunyuan(cfg, self.layer_idx, halves)

    def attention(self, q, k, v, timestep):
        if self.is_dense(timestep):
            Lvalid = self.num_video + self.n_text
            out = torch.empty_like(q)
            out[:, :, :Lvalid] = attn_lse(q[:, :, :Lvalid], k[:, :, :Lvalid], v[:, :, :Lvalid])[0]
            if self.n_pad > 0:
                out[:, :, Lvalid:] = attn_lse(q[:, :, Lvalid:], k[:, :, Lvalid:], v[:, :, Lvalid:])[0]
            return out
        return self.recap(q, k, v, float(timestep[0]), self.num_video, self.n_text, self.n_pad)


def install_hunyuan(
    pipe, method, height, width, num_frames, prompt_length, first_layers_fp, first_times_fp,
    pear_cfg=None, recap_cfg=None,
):
    """Replace the attention processor of every HunyuanVideo block with a fresh PEAR / ReCAP processor."""
    from svg.models.hyvideo.custom_models import replace_sparse_forward

    replace_sparse_forward()  # block forwards that pass the timestep to the attention processor
    latent_frames = 1 + (num_frames - 1) // pipe.vae_scale_factor_temporal
    p = pipe.transformer.config.patch_size
    lat_h, lat_w = height // pipe.vae_scale_factor_spatial // p, width // pipe.vae_scale_factor_spatial // p
    num_video = latent_frames * lat_h * lat_w
    halves = morton_halves(latent_frames, lat_h, lat_w, pipe.device) if method == "ReCAP" else None
    for cfg in (pear_cfg, recap_cfg):  # start a fresh log for this generation
        if cfg is not None and cfg.logging_file:
            os.makedirs(os.path.dirname(cfg.logging_file) or ".", exist_ok=True)
            open(cfg.logging_file, "w").close()

    blocks = list(pipe.transformer.transformer_blocks) + list(pipe.transformer.single_transformer_blocks)
    for i, block in enumerate(blocks):
        common = (i, first_layers_fp, first_times_fp, num_video, prompt_length)
        if method == "PEAR":
            block.attn.processor = HunyuanPEARProcessor(*common, cfg=pear_cfg)
        elif method == "ReCAP":
            block.attn.processor = HunyuanReCAPProcessor(*common, cfg=recap_cfg, halves=halves)
        else:
            raise ValueError(method)
