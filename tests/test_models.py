"""End-to-end checks of the attention processors inside small, randomly initialized diffusers
Wan2.1 and HunyuanVideo transformers (no checkpoints needed).

Needs the full environment: diffusers 0.34, FlashInfer 0.2.10 and Sparse-VideoGen (`svg`).
"""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import flashinfer  # noqa: F401
    import svg  # noqa: F401
    from diffusers import HunyuanVideoTransformer3DModel, WanTransformer3DModel
except Exception as e:  # pragma: no cover
    pytest.skip(f"full environment not available: {e}", allow_module_level=True)

import pear_recap  # noqa: E402,F401
from pear_recap.models.hunyuan import HunyuanPEARProcessor, HunyuanReCAPProcessor  # noqa: E402
from pear_recap.models.wan import WanPEARProcessor, WanReCAPProcessor  # noqa: E402
from pear_recap.pear import PEARConfig  # noqa: E402
from pear_recap.recap import ReCAPConfig, morton_halves  # noqa: E402

DEV = "cuda"
ALWAYS_DENSE, NEVER_DENSE = -1.0, 2000.0  # timestep thresholds


def rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


# ------------------------------------------------------------------------------------------------
# Wan2.1
# ------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def wan():
    torch.manual_seed(0)
    model = WanTransformer3DModel(
        patch_size=(1, 2, 2), num_attention_heads=4, attention_head_dim=128, in_channels=16, out_channels=16,
        text_dim=64, freq_dim=32, ffn_dim=512, num_layers=3, cross_attn_norm=True,
        qk_norm="rms_norm_across_heads", eps=1e-6, rope_max_seq_len=1024,
    ).to(DEV, torch.bfloat16).eval()
    g = torch.Generator().manual_seed(1)
    x = torch.randn(1, 16, 6, 40, 48, generator=g).to(DEV, torch.bfloat16)  # 6 * 20 * 24 = 2880 tokens
    enc = torch.randn(1, 32, 64, generator=g).to(DEV, torch.bfloat16)
    t = torch.tensor([500], device=DEV)
    with torch.no_grad():
        ref = model(x, t, enc, return_dict=False)[0]

    from svg.models.wan.custom_models import replace_sparse_forward

    replace_sparse_forward()
    return model, x, enc, t, ref


def run_wan(model, x, enc, t, make_proc, passes=1):
    for i, block in enumerate(model.blocks):
        block.attn1.set_processor(make_proc(i))
    with torch.no_grad():
        outs = [model(x, t, enc, return_dict=False)[0] for _ in range(passes)]
    return outs


def test_wan_dense_path_matches_diffusers(wan):
    model, x, enc, t, ref = wan
    pear_cfg = PEARConfig(num_q_centroids=32, num_k_centroids=64)
    (out,) = run_wan(model, x, enc, t, lambda i: WanPEARProcessor(i, 0, ALWAYS_DENSE, pear_cfg))
    assert rel(out, ref) < 2e-2
    (out,) = run_wan(model, x, enc, t, lambda i: WanReCAPProcessor(i, 0, ALWAYS_DENSE, ReCAPConfig()))
    assert rel(out, ref) < 2e-2


@pytest.mark.parametrize("coverage,router,tol", [(0.999, "error", 0.05), (0.7, "error", 0.25), (0.9, "mass", 0.25)])
def test_wan_pear(wan, coverage, router, tol):
    model, x, enc, t, ref = wan
    cfg = PEARConfig(num_q_centroids=32, num_k_centroids=64, coverage=coverage, router=router,
                     kmeans_iter_init=10, kmeans_iter_step=1)
    procs = {}
    outs = run_wan(model, x, enc, t, lambda i: procs.setdefault(i, WanPEARProcessor(i, 0, NEVER_DENSE, cfg)), passes=2)
    for out in outs:  # second pass: warm-started clustering
        assert torch.isfinite(out).all()
        assert rel(out, ref) < tol, rel(out, ref)


def test_wan_recap_cfg_pair(wan):
    model, x, enc, t, ref = wan
    cfg = ReCAPConfig(tau_easy=0.0)  # all heads teach: conditional pass is exact
    cond, uncond = run_wan(model, x, enc, t, lambda i: WanReCAPProcessor(i, 0, NEVER_DENSE, cfg), passes=2)
    assert rel(cond, ref) < 2e-2
    assert rel(uncond, ref) < 0.1
    (sparse_only,) = run_wan(model, x, enc, t, lambda i: WanReCAPProcessor(i, 0, NEVER_DENSE, ReCAPConfig(tau_easy=1e9)))
    assert rel(uncond, ref) < rel(sparse_only, ref)


# ------------------------------------------------------------------------------------------------
# HunyuanVideo
# ------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def hunyuan():
    torch.manual_seed(0)
    model = HunyuanVideoTransformer3DModel(
        in_channels=16, out_channels=16, num_attention_heads=4, attention_head_dim=128, num_layers=1,
        num_single_layers=2, num_refiner_layers=1, mlp_ratio=2.0, patch_size=2, patch_size_t=1,
        qk_norm="rms_norm", guidance_embeds=True, text_embed_dim=64, pooled_projection_dim=32,
        rope_theta=256.0, rope_axes_dim=(16, 56, 56),
    ).to(DEV, torch.bfloat16).eval()
    g = torch.Generator().manual_seed(1)
    T, H, W, n_text = 6, 40, 48, 37
    x = torch.randn(1, 16, T, H, W, generator=g).to(DEV, torch.bfloat16)
    enc = torch.randn(1, 256, 64, generator=g).to(DEV, torch.bfloat16)
    enc_mask = torch.zeros(1, 256, device=DEV, dtype=torch.bool)
    enc_mask[:, :n_text] = True
    pooled = torch.randn(1, 32, generator=g).to(DEV, torch.bfloat16)
    t = torch.tensor([500], device=DEV)
    guidance = torch.tensor([6000.0], device=DEV, dtype=torch.bfloat16)
    inputs = (x, t, enc, enc_mask, pooled, guidance)
    with torch.no_grad():
        ref = model(*inputs, return_dict=False)[0]

    from svg.models.hyvideo.custom_models import replace_sparse_forward

    replace_sparse_forward()
    num_video = T * (H // 2) * (W // 2)
    return model, inputs, ref, num_video, n_text, (T, H // 2, W // 2)


def run_hunyuan(model, inputs, make_proc, passes=1):
    blocks = list(model.transformer_blocks) + list(model.single_transformer_blocks)
    for i, block in enumerate(blocks):
        block.attn.processor = make_proc(i)
    with torch.no_grad():
        return [model(*inputs, return_dict=False)[0] for _ in range(passes)]


def test_hunyuan_dense_path_matches_diffusers(hunyuan):
    model, inputs, ref, Lv, n_text, _ = hunyuan
    cfg = PEARConfig(num_q_centroids=32, num_k_centroids=64)
    (out,) = run_hunyuan(model, inputs, lambda i: HunyuanPEARProcessor(i, 0, ALWAYS_DENSE, Lv, n_text, cfg=cfg))
    assert rel(out, ref) < 2e-2
    halves = morton_halves(*hunyuan[5], DEV)
    (out,) = run_hunyuan(
        model, inputs, lambda i: HunyuanReCAPProcessor(i, 0, ALWAYS_DENSE, Lv, n_text, cfg=ReCAPConfig(), halves=halves)
    )
    assert rel(out, ref) < 2e-2


def test_hunyuan_pear(hunyuan):
    model, inputs, ref, Lv, n_text, _ = hunyuan
    for coverage, tol in [(0.999, 0.05), (0.7, 0.25)]:
        cfg = PEARConfig(num_q_centroids=32, num_k_centroids=64, coverage=coverage, kmeans_iter_init=10)
        procs = {}
        outs = run_hunyuan(
            model, inputs, lambda i: procs.setdefault(i, HunyuanPEARProcessor(i, 0, NEVER_DENSE, Lv, n_text, cfg=cfg)), 2
        )
        for out in outs:
            assert torch.isfinite(out).all() and rel(out, ref) < tol, (coverage, rel(out, ref))


def test_hunyuan_recap_anchor_then_reuse(hunyuan):
    model, inputs, ref, Lv, n_text, dims = hunyuan
    halves = morton_halves(*dims, DEV)
    cfg = ReCAPConfig(anchor_stagger=1)
    procs = {}
    make = lambda i: procs.setdefault(i, HunyuanReCAPProcessor(i, 0, NEVER_DENSE, Lv, n_text, cfg=cfg, halves=halves))
    # Three steps on the same inputs (every call is one denoising step for ReCAP-Hunyuan):
    # an anchor, then h1 + residual, then h0 + residual.
    outs = run_hunyuan(model, inputs, make, passes=3)
    assert rel(outs[0], ref) < 2e-2  # anchor step: exact
    for out in outs[1:]:  # same tokens, one half + residual
        assert rel(out, ref) < 0.05, rel(out, ref)
