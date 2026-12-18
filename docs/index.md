---
title: "Measure the Error, Then Spend Compute: Making AI Video Generation Faster Without Retraining"
description: "PEAR and ReCAP: two training-free sparse attention methods that speed up Wan2.1 and HunyuanVideo by measuring the error that reaches the output."
---

# Measure the Error, Then Spend Compute: Making AI Video Generation Faster Without Retraining

*Qiuyang Mang\*, Ken Zheng\*, Jiaxin Wen\*, Zhanhui Zhou\* (\*equal contribution)*

**Paper:** [arXiv link coming soon] · **Code:** [github.com/kenzhengjk/PEAR_ReCAP](https://github.com/kenzhengjk/PEAR_ReCAP)

---

Open video generators such as Wan2.1 and HunyuanVideo can now turn a sentence into a convincing 720p clip. They
are also slow. On a single H100 GPU, Wan2.1-14B takes about **31 minutes** to generate one 81-frame 720p video,
and HunyuanVideo-13B takes about **13 minutes**. Most of that time goes into one operation: **attention**.

This post explains where that time goes, how *sparse attention* cuts it down, and the two methods we built,
**PEAR** and **ReCAP**. Both are drop-in replacements for the attention layers of an existing model: no
retraining and no change to the model weights. On Wan2.1, PEAR makes generation **1.89× faster** than full
attention. On HunyuanVideo, ReCAP produces videos that stay much closer to the full-attention video than the
best previous method does.

![Example frames generated with full attention](figures/fig9_example_frames.png)
*Frames from the videos we generated with full attention, from four prompts: a cat in a VR headset, a golden
dragon before a temple, a woman in a misty courtyard, and a portrait in an Art Deco interior. These full-attention
videos are the reference every faster method is compared against.*

## Why video generation is slow

A video diffusion transformer cuts a video into small patches called **tokens**. For a 720p clip of 81 frames,
that is **75,600 tokens**. At every layer and every denoising step, attention lets each token look at every other
token and decide how much each one matters to it. That is 75,600 × 75,600, about 5.7 billion, token pairs per
attention head, recomputed in every layer at every one of 50 denoising steps. The cost grows with the *square* of the
number of tokens, so longer or sharper videos get expensive fast.

The saving grace is that most of those pairs barely matter. A token in the sky does not need to look closely at
every token on the ground. **Sparse attention** exploits this: compute the important parts of the attention map
exactly and skip or approximate the rest. The hard question is *which* parts are important.

## The starting point: cluster, compensate, route

The strongest method we build on, **SVG-EAR**, answers in three steps:

1. **Cluster.** Group similar tokens together (with k-means), so the attention map breaks into blocks: "this group
   of tokens looking at that group of tokens."
2. **Compensate.** For a block you skip, don't just drop it. Replace the whole group of tokens with its average
   (its *centroid*), which is cheap to attend to. This recovers much of what was skipped.
3. **Route.** Once skipped blocks are compensated, the question is no longer "which blocks have the most
   attention?" but "which blocks are approximated *worst* by their average?" SVG-EAR estimates that error for every
   block and computes the worst blocks exactly.

This was a key insight. But we noticed the error *estimate* leaves accuracy and speed on the table, in two places.

**What is estimated.** SVG-EAR adds up, entry by entry, how much each individual weight differs from the
centroid's weight. But the model's output never sees individual entries. It sees each block only through two
totals: how much total weight the block gets, and the weighted average of its contents. Individual mistakes that
cancel out in those totals cost nothing. And getting a block's total weight slightly wrong only matters if that
block's contents differ from what the output already is. It's like a poll: misjudging the size of a group barely
matters if that group votes like everyone else.

**How often it is estimated.** At every step, SVG-EAR re-clusters the tokens from scratch and re-estimates every
block, even though two consecutive steps see nearly the same attention.

Our guiding principle: **measure the error that actually reaches the output, then spend exact computation where
that error lives.** We built two methods on it.

## PEAR: route by the error that reaches the output

![Overview of PEAR](figures/fig2_pear_overview.png)
*PEAR. (a) Tokens are clustered into blocks. (b) A probe measures the true error of approximating each block.
(c) The blocks with the most error are computed exactly. (d) One fused GPU pass merges the exact and approximated
parts.*

**PEAR** (Probed Error-Aware Routing) keeps SVG-EAR's clustered layout but replaces the routing decision.

- **An exact formula for the error.** We show that the output error of centroid compensation splits *exactly*
  into one term per skipped block. Each term has two parts: the error from averaging a block's contents, and the
  error from misjudging its total weight, scaled by how far its contents are from the output. No approximation is
  involved in the split itself.
- **Probing the real tokens.** PEAR evaluates that formula against the block's actual tokens, not only its
  average, using a custom GPU kernel. Its cost is of the same order as SVG-EAR's estimate.
- **Cover the error, not the attention.** PEAR sorts blocks by error per token and keeps computing blocks
  exactly until a fixed share of the total error is covered (85% on Wan2.1, 70% on HunyuanVideo). Groups of
  tokens whose error is concentrated in a few blocks get few exact blocks; groups where it is spread out get more.
- **Less overhead.** The clustering is warm-started from the previous step and needs only one refinement pass
  per step instead of a rebuild. A single fused kernel handles the approximated blocks, merges them with the exact
  ones, and writes the result straight back in the order the model expects.

The result: on both models, **PEAR is faster than SVG-EAR on every clip we tested**.

## ReCAP: compute the important keys, sample the rest, remember the difference

![Overview of ReCAP](figures/fig3_recap_overview.png)
*ReCAP. (a) The keys that dominate the error are computed exactly and the rest are sampled. (b) Each attention head
is classified as easy, teachable, or hard. (c) The difference between exact and fast attention is measured once
and reused to correct later passes.*

**ReCAP** (Residual Caching for Approximate Attention) drops clustering altogether, built on two observations.

**Error is concentrated.** When we measured where approximate attention goes wrong, the error was far from
uniform. In HunyuanVideo, the worst attention head in each group of four accounts for about 63% of that group's
error. Within a head, a handful of tokens carry most of the error. So ReCAP:

- **Ranks tokens by how much error they would cause if approximated** and computes the top 1/16 exactly.
- **Samples the rest like a well-designed survey.** Instead of a purely random sample, it takes one token out of
  every group of four neighbors and counts it four times, so every region of the video is represented. In total,
  each fast pass reads about 30% of the tokens.
- **Triages attention heads.** A few test queries measure each head's error. *Easy* heads use the fast
  approximation, *hard* heads get full attention, and the ones in between get the correction below.

**Consecutive computations are nearly identical, so the error can be remembered.** ReCAP computes the exact answer
once, stores the *difference* between the exact and fast answers (the "residual"), compressed to 4 bits per number,
and adds it back to later fast computations.

- **On Wan2.1**, every denoising step runs the model twice: once following the text prompt and once without it.
  This is *classifier-free guidance*, and the final output steers away from the unprompted version. The two passes
  look at almost the same video at the same moment. ReCAP computes the teachable heads exactly in the first pass,
  stores the residual, and uses it to correct the fast second pass.
- **On HunyuanVideo**, there is only one pass per step, so ReCAP reuses the residual *across* steps. Every 4 to 8
  steps it takes an exact "anchor" measurement. In between, it attends to only half of the video tokens (two
  interleaved halves that each cover the whole video evenly) and adds back the stored correction. It spaces anchors
  further apart when the residual turns out to be stable and closer together when it isn't.

Unlike caching methods that reuse an old *output* and lose whatever changed since, ReCAP reuses a *correction*
on top of a fast output that is recomputed every time. Only the correction has to stay stable, not the video itself.

## Results

We tested both methods on twelve 720p, 81-frame clips (eight from Wan2.1-T2V-14B, four from HunyuanVideo-T2V-13B),
against full attention and against SVG-EAR. Speed is the full 50-step generation time on one H100 GPU. Fidelity
compares each fast video to the full-attention video of the same prompt and seed. For PSNR, higher means closer
to the full-attention video; each extra 3 dB roughly halves the mean squared pixel error.

![Fidelity versus speed](figures/fig1_fidelity_speed.png)
*Each small marker is one clip, and lines connect SVG-EAR's result on a clip to PEAR's (blue) or ReCAP's
(orange) result on the same clip. Right is faster; up is closer to the full-attention video.*

**Wan2.1-T2V-14B**

| Method | Time | Speedup | PSNR |
|---|---|---|---|
| Full attention | 1,890 s | 1.00× | — |
| SVG-EAR | 1,116 s | 1.69× | 19.87 dB |
| **PEAR** | **998 s** | **1.89×** | 19.43 dB |
| **ReCAP** | 1,079 s | 1.75× | **20.91 dB** |

**HunyuanVideo-T2V-13B**

| Method | Time | Speedup | PSNR |
|---|---|---|---|
| Full attention | 802 s | 1.00× | — |
| SVG-EAR | 442 s | 1.82× | 25.27 dB |
| **PEAR** | **415 s** | **1.93×** | 25.75 dB |
| **ReCAP** | 488 s | 1.64× | **30.14 dB** |

The two methods sit at different ends of the speed–quality trade-off:

- **PEAR is the fast option.** It cuts SVG-EAR's generation time by 10.5% on Wan2.1 and 6.0% on HunyuanVideo.
  On HunyuanVideo it is also closer to the full-attention video; on Wan2.1 it gives up 0.45 dB for the extra speed.
  On the sparse steps alone, a PEAR step is about 2× faster than a full-attention step.
- **ReCAP is the faithful option.** It raises PSNR by about 1 dB on Wan2.1 while still running 3.3% faster than
  SVG-EAR. On HunyuanVideo, it raises PSNR by 4.9 dB at 10.5% more time than SVG-EAR (still 1.64× faster than full
  attention). Its biggest gains, up to 7.6 dB on a single clip, come on the misty-courtyard prompt.
- **Measuring beats estimating.** In a controlled ablation on HunyuanVideo, simply switching from routing by
  attention weight to routing by PEAR's measured error raised PSNR by 0.72 dB *at the same speed*.

Each method also has a single knob for that trade-off: PEAR's error coverage and ReCAP's anchor spacing.

## Limitations

Our evaluation is small: twelve clips from four prompts, at one resolution and video length, on two models. We
measure how close each fast video stays to the full-attention video, not how good it looks to a human viewer. We
did not run reference-free quality metrics or user studies. ReCAP's quality gains on HunyuanVideo also cost speed
relative to SVG-EAR. A natural next step is to combine the two ideas: PEAR's measured routing with ReCAP's residual
memory.

## Try it

Both methods are training-free and plug into the standard
[diffusers](https://github.com/huggingface/diffusers) pipelines for Wan2.1 and HunyuanVideo. They build on
[Sparse-VideoGen](https://github.com/svg-project/Sparse-VideoGen). The code release includes the GPU kernels,
scripts that run every experiment in the paper, and tests that check each kernel against a reference implementation.

```bash
# Generate the first evaluation clip with PEAR on Wan2.1
bash scripts/wan.sh PEAR 1 0
```

- **Code:** [github.com/kenzhengjk/PEAR_ReCAP](https://github.com/kenzhengjk/PEAR_ReCAP)
- **Paper:** *Measure the Error, Then Spend Compute: Probed Routing and Residual Reuse for Sparse Video Attention*
