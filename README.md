# PEAR and ReCAP

Code for **"Measure the Error, Then Spend Compute: Probed Routing and Residual Reuse for Sparse Video Attention"**.

Blog post: [kenzhengjk.github.io/PEAR_ReCAP](https://kenzhengjk.github.io/PEAR_ReCAP/) (source in `docs/`).

Two training-free sparse attention methods for video diffusion transformers (Wan2.1-T2V-14B and
HunyuanVideo-T2V-13B), compared against SVG-EAR:

- **PEAR** (Probed Error-Aware Routing) keeps SVG-EAR's clustered block layout with centroid compensation,
  but routes blocks by an exact per-block decomposition of the output error (Proposition 1), probed against the
  real keys and values of every key cluster. It keeps blocks in decreasing order of error per key until a fraction
  *p* of each row's error is covered, and runs compensation, log-sum-exp merge and inverse permutation in one fused pass.
- **ReCAP** (Residual Caching for Approximate Attention) drops clustering. It computes the keys that dominate the
  sampling error exactly, samples the rest with stratification, and stores the residual between exact and sparse
  attention in 4 bits to correct the next classifier-free-guidance branch (Wan2.1) or the following denoising
  steps (HunyuanVideo).

## Layout

```
pear_recap/
  pear.py                  PEAR: probed error scores (Eq. 3), coverage routing, per-layer sparse attention
  recap.py                 ReCAP: key ranking, stratified sampling, head gate, ridge fit (Wan2.1);
                           Morton halves and residual anchors (HunyuanVideo)
  kmeans.py                warm-started Lloyd iterations (no host sync, returns the sort order)
  quant.py                 4-bit residual storage (groups of 32 channels, bf16 RMS scales)
  attention.py             exact attention with log-sum-exp (FlashInfer), LSE merges, block-sparse wrapper
  kernels/probe.py         Triton probe kernel: true mass and value-error term of every block
  kernels/fused_merge.py   Triton fused centroid compensation + LSE merge + scatter to (B, L, H, D)
  kernels/qk_norm_rope.py  Triton fused QK RMSNorm + RoPE writing the head-major layout
  models/wan.py            Wan2.1 attention processors
  models/hunyuan.py        HunyuanVideo attention processors
wan_t2v_inference.py       generate one Wan2.1 clip (dense / EAR / PEAR / ReCAP) and time it
hyvideo_t2v_inference.py   generate one HunyuanVideo clip and time it
evaluate.py                PSNR / SSIM / LPIPS against the dense video of the same prompt and seed
summarize.py               per-clip table (Table 4) and means (Table 1)
scripts/                   wan.sh, hunyuan.sh (per-method settings), run_main.sh, run_ablation_pear.sh
prompts/                   1-4: the four evaluation prompts (Appendix D); dev_1, dev_2: development clips
tests/                     kernel, algorithm and model-level tests
docs/                      blog post (GitHub Pages site: index.md, layout, figures)
```

## Installation

The code builds on [Sparse-VideoGen](https://github.com/svg-project/Sparse-VideoGen), which provides the SVG-EAR
baseline, the k-means and permutation kernels, the FlashInfer variable-block-size patch and the model forward
patches. Our experiments used PyTorch 2.6, CUDA 12.4, FlashInfer 0.2.10, Triton 3.2 and diffusers 0.34 on H100 GPUs.

```bash
conda create -n pear python==3.12.9 && conda activate pear
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# 1. Sparse-VideoGen (SVG-EAR baseline and shared kernels); follow its README for the CUDA kernels
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/svg-project/Sparse-VideoGen.git
cd Sparse-VideoGen
pip install -e .
pip install flash-attn --no-build-isolation               # dense / SVG-EAR HunyuanVideo attention
git submodule update --init --recursive
(cd svg/kernels && bash setup.sh)                         # optional fast RoPE / norm kernels used by SVG-EAR
pip install cuvs-cu12 --extra-index-url=https://pypi.nvidia.com
cd ..

# 2. FlashInfer 0.2.10 (Sparse-VideoGen patches its variable-block sparse planner at import time)
pip install flashinfer-python==0.2.10

# 3. This repository needs no installation; run everything from its root.
cd PEAR_ReCAP_Code
```

## Generating videos

```bash
# One clip: bash scripts/{wan,hunyuan}.sh {dense|EAR|PEAR|ReCAP} PROMPT SEED
bash scripts/wan.sh PEAR 1 0          # Wan2.1, prompt 1, seed 0 (clip W1)
bash scripts/hunyuan.sh ReCAP 3 0     # HunyuanVideo, prompt 3 (clip H3)
```

Each run writes `results/<model>/<method>/p<prompt>_s<seed>.mp4` and a `.json` with the measured latency:
the synchronized 50-step pipeline call after a two-step warm-up with freshly built attention processors
(model loading, video export and metrics are excluded).

## Settings (Appendix B, Table 3)

| | SVG-EAR | PEAR | ReCAP |
|---|---|---|---|
| Dense steps | first 20% (Wan), 10% (Hunyuan) | same | same |
| Dense layers | first 3% of layers | same | first layer (= first 3% on both models) |
| Token layout | k-means, 300/400 q, 1,000 k clusters | same | sequence order (Wan); 3D Morton order (Hunyuan) |
| Clustering | 50 iterations, then 2 per step | 40/20 iterations, then 1 per step, warm start | none |
| Selection | top-p 0.9 of estimated error | error coverage p = 0.85 (Wan), 0.70 (Hunyuan) | top L/16 keys by sum_r p_rt^2 sigma_rt^2 + 1-in-4 sample (Wan); one Morton half with weight 2 (Hunyuan) |
| Minimum exact | 10% of key clusters by mass | same | - |
| Skipped part | centroid compensation | centroid compensation (fused, LSE merge) | stratified sample; stored residual |
| Head policy | all heads sparse | all heads sparse | easy / teach / hard (Wan); 43-72% approximated (Hunyuan) |
| Reuse | - | warm-started centroids | residual across CFG pair (Wan); anchors every 4/6/8 steps (Hunyuan) |
| Refresh | every step | every step | key ranking every 88 timestep units; head split every 260 |
| Residual storage | - | - | 4-bit, groups of 32 channels, bf16 scales |
| Text tokens (Hunyuan) | exact | exact (one extra block) | exact |

## Tests

```bash
python -m pytest tests -q
```

`tests/test_kernels.py` and `tests/test_algorithms.py` need only PyTorch, Triton and a CUDA GPU. They check the Triton
kernels against PyTorch references, Proposition 1, the probed error scores against a brute-force evaluation of
Equation (3), the coverage router, and the ReCAP estimators, residual storage and residual reuse.
`tests/test_models.py` runs the processors inside small randomly initialized diffusers Wan2.1 and HunyuanVideo
transformers (needs the full environment; no checkpoints).
