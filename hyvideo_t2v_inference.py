"""HunyuanVideo-T2V-13B text-to-video generation with dense attention, SVG-EAR, PEAR or ReCAP.

Same latency protocol as wan_t2v_inference.py (two-step warm-up with freshly built processors,
then a synchronized 50-step pipeline call).
"""

import argparse
import json
import math
import os
import time
from copy import deepcopy

import torch

import pear_recap  # noqa: F401  (locates the compiled Sparse-VideoGen kernels)
from pear_recap.models.hunyuan import install_hunyuan
from pear_recap.pear import PEARConfig
from pear_recap.recap import ReCAPConfig

NEGATIVE_PROMPT = (
    "Aerial view, aerial view, overexposed, low quality, deformation, a poor composition, bad hands, bad teeth, "
    "bad eyes, bad limbs, distortion"
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model_id", default="tencent/HunyuanVideo")
    p.add_argument("--prompt", required=True)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--num_frames", type=int, default=81)
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--guidance_scale", type=float, default=6.0, help="embedded guidance")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output_file", default="output.mp4")
    p.add_argument("--logging_file", default=None)
    p.add_argument("--warmup_steps", type=int, default=2)
    p.add_argument("--pattern", default="dense", choices=["dense", "EAR", "PEAR", "ReCAP"])
    p.add_argument("--first_times_fp", type=float, default=0.1)
    p.add_argument("--first_layers_fp", type=float, default=0.03)
    # SVG-EAR / PEAR
    p.add_argument("--num_q_centroids", type=int, default=400)
    p.add_argument("--num_k_centroids", type=int, default=1000)
    p.add_argument("--top_p_kmeans", type=float, default=0.9)
    p.add_argument("--min_kc_ratio", type=float, default=0.10)
    p.add_argument("--kmeans_iter_init", type=int, default=20)
    p.add_argument("--kmeans_iter_step", type=int, default=1)
    p.add_argument("--zero_step_kmeans_init", action="store_true", help="SVG-EAR: initialize k-means in dense steps")
    p.add_argument("--coverage", type=float, default=0.70)
    p.add_argument("--router", default="error", choices=["error", "mass"])
    # ReCAP
    p.add_argument("--recap_anchor_stagger", type=int, default=ReCAPConfig.anchor_stagger)
    return p.parse_args()


def build_processors(pipe, args, t_thr, n_fp_layers, prompt_length):
    if args.pattern in ("dense", "EAR"):
        from svg.models.hyvideo.inference import replace_hyvideo_attention, replace_hyvideo_flashattention

        replace_hyvideo_flashattention(pipe)  # dense attention: FlashAttention varlen, as in Sparse-VideoGen
    if args.pattern == "dense":
        return
    if args.pattern == "EAR":
        from svg.models.hyvideo.attention import Hunyuan_SAPAttn_Processor2_0 as SAP

        # SVG-EAR keeps its centroids in class-level dicts; clear them so a new run starts fresh.
        SAP.centroids_init, SAP.q_centroids, SAP.k_centroids = {}, {}, {}
        replace_hyvideo_attention(
            pipe, args.height, args.width, args.num_frames, prompt_length, first_layers_fp=n_fp_layers,
            first_times_fp=t_thr, pattern="EAR", num_q_centroids=args.num_q_centroids,
            num_k_centroids=args.num_k_centroids, top_p_kmeans=args.top_p_kmeans, min_kc_ratio=args.min_kc_ratio,
            logging_file=args.logging_file, kmeans_iter_init=args.kmeans_iter_init,
            kmeans_iter_step=args.kmeans_iter_step, zero_step_kmeans_init=args.zero_step_kmeans_init,
        )
    elif args.pattern == "PEAR":
        cfg = PEARConfig(
            num_q_centroids=args.num_q_centroids, num_k_centroids=args.num_k_centroids, coverage=args.coverage,
            min_kc_ratio=args.min_kc_ratio, kmeans_iter_init=args.kmeans_iter_init,
            kmeans_iter_step=args.kmeans_iter_step, router=args.router, top_p_mass=args.top_p_kmeans,
            logging_file=args.logging_file,
        )
        install_hunyuan(pipe, "PEAR", args.height, args.width, args.num_frames, prompt_length, n_fp_layers, t_thr, pear_cfg=cfg)
    elif args.pattern == "ReCAP":
        cfg = ReCAPConfig(anchor_stagger=args.recap_anchor_stagger, logging_file=args.logging_file)
        install_hunyuan(pipe, "ReCAP", args.height, args.width, args.num_frames, prompt_length, n_fp_layers, t_thr, recap_cfg=cfg)


def main():
    args = parse_args()
    from diffusers import FlowMatchEulerDiscreteScheduler, HunyuanVideoPipeline, HunyuanVideoTransformer3DModel
    from diffusers.utils import export_to_video
    from svg.utils.seed import seed_everything
    from svg.models.hyvideo.utils import get_prompt_length

    torch.backends.cuda.preferred_linalg_library(backend="magma")
    transformer = HunyuanVideoTransformer3DModel.from_pretrained(
        args.model_id, subfolder="transformer", torch_dtype=torch.bfloat16, revision="refs/pr/18"
    )
    pipe = HunyuanVideoPipeline.from_pretrained(
        args.model_id, transformer=transformer, scheduler=FlowMatchEulerDiscreteScheduler(shift=7.0),
        revision="refs/pr/18", torch_dtype=torch.bfloat16,
    )
    pipe.vae.enable_tiling()
    pipe.to("cuda")
    prompt_length = get_prompt_length(pipe, args.prompt)

    def generate(num_steps, seed):
        seed_everything(seed)  # also makes the k-means initialization deterministic
        return pipe(
            prompt=args.prompt, negative_prompt=NEGATIVE_PROMPT, height=args.height, width=args.width,
            num_frames=args.num_frames, guidance_scale=args.guidance_scale, num_inference_steps=num_steps,
            generator=torch.Generator("cuda").manual_seed(seed),
        ).frames[0]

    def thresholds(num_steps):
        sched = deepcopy(pipe.scheduler)
        sched.set_timesteps(num_steps)
        return [float(t) for t in sched.timesteps]

    ts = thresholds(args.num_inference_steps)
    n_fp_steps = math.floor(args.first_times_fp * args.num_inference_steps)
    t_thr = ts[n_fp_steps - 1] - 1 if n_fp_steps > 0 else 1001.0
    cfg = pipe.transformer.config
    n_fp_layers = math.floor(args.first_layers_fp * (cfg.num_layers + cfg.num_single_layers))

    if args.warmup_steps > 0:
        wts = thresholds(args.warmup_steps)
        build_processors(pipe, args, (wts[0] + wts[1]) / 2 if len(wts) > 1 else t_thr, n_fp_layers, prompt_length)
        generate(args.warmup_steps, args.seed)

    build_processors(pipe, args, t_thr, n_fp_layers, prompt_length)
    torch.cuda.synchronize()
    start = time.perf_counter()
    frames = generate(args.num_inference_steps, args.seed)
    torch.cuda.synchronize()
    latency = time.perf_counter() - start
    print(f"[{args.pattern}] 50-step latency: {latency:.1f} s")

    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
    export_to_video(frames, args.output_file, fps=24)
    with open(os.path.splitext(args.output_file)[0] + ".json", "w") as f:
        json.dump({"method": args.pattern, "seed": args.seed, "latency_s": latency, "args": vars(args)}, f, indent=1)


if __name__ == "__main__":
    main()
