"""Wan2.1-T2V-14B text-to-video generation with dense attention, SVG-EAR, PEAR or ReCAP.

Latency (Section 5, "Metrics"): the synchronized 50-step pipeline call on one GPU, after a
two-step warm-up with freshly built attention processors. Model loading, video export and
metric computation are excluded. The result is written next to the video as <name>.json.
"""

import argparse
import json
import math
import os
import time
from copy import deepcopy

import torch

import pear_recap  # noqa: F401  (locates the compiled Sparse-VideoGen kernels)
from pear_recap.models.wan import install_wan
from pear_recap.pear import PEARConfig
from pear_recap.recap import ReCAPConfig

NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, "
    "overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly "
    "drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy "
    "background, three legs, many people in the background, walking backwards"
)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model_id", default="Wan-AI/Wan2.1-T2V-14B-Diffusers")
    p.add_argument("--prompt", required=True)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--num_frames", type=int, default=81)
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--guidance_scale", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output_file", default="output.mp4")
    p.add_argument("--logging_file", default=None, help="optional log: per-layer density (SVG-EAR / PEAR) or head splits (ReCAP)")
    p.add_argument("--warmup_steps", type=int, default=2, help="0 disables the warm-up run")
    p.add_argument("--pattern", default="dense", choices=["dense", "EAR", "PEAR", "ReCAP"])
    p.add_argument("--first_times_fp", type=float, default=0.2, help="fraction of leading dense steps")
    p.add_argument("--first_layers_fp", type=float, default=0.03, help="fraction of leading dense layers")
    # SVG-EAR / PEAR (clustered layout)
    p.add_argument("--num_q_centroids", type=int, default=300)
    p.add_argument("--num_k_centroids", type=int, default=1000)
    p.add_argument("--top_p_kmeans", type=float, default=0.9, help="SVG-EAR top-p; PEAR mass router top-p")
    p.add_argument("--min_kc_ratio", type=float, default=0.10)
    p.add_argument("--kmeans_iter_init", type=int, default=40)
    p.add_argument("--kmeans_iter_step", type=int, default=1)
    p.add_argument("--coverage", type=float, default=0.85, help="PEAR error coverage p")
    p.add_argument("--router", default="error", choices=["error", "mass"], help="PEAR router (mass = Table 2 row A)")
    # ReCAP
    p.add_argument("--recap_tau_easy", type=float, default=ReCAPConfig.tau_easy)
    p.add_argument("--recap_tau_hard", type=float, default=ReCAPConfig.tau_hard)
    p.add_argument("--recap_ridge", type=float, default=ReCAPConfig.ridge)
    return p.parse_args()


def dense_thresholds(pipe, args, num_steps):
    """Translate the fractions of dense steps / layers into a timestep threshold and a layer count,
    as Sparse-VideoGen does: steps whose timestep exceeds the threshold run dense attention."""
    sched = deepcopy(pipe.scheduler)
    sched.set_timesteps(num_steps)
    n_fp_steps = math.floor(args.first_times_fp * num_steps)
    t_thr = float(sched.timesteps[n_fp_steps - 1]) - 1 if n_fp_steps > 0 else 1001.0
    n_fp_layers = math.floor(args.first_layers_fp * pipe.transformer.config.num_layers)
    return t_thr, n_fp_layers


def build_processors(pipe, args, t_thr, n_fp_layers):
    """Install freshly built attention processors (no state carried over between runs)."""
    if args.pattern == "dense":
        return
    if args.pattern == "EAR":
        from svg.models.wan.inference import replace_wan_attention

        replace_wan_attention(
            pipe, args.height, args.width, args.num_frames, first_layers_fp=n_fp_layers, first_times_fp=t_thr,
            pattern="EAR", num_q_centroids=args.num_q_centroids, num_k_centroids=args.num_k_centroids,
            top_p_kmeans=args.top_p_kmeans, min_kc_ratio=args.min_kc_ratio, logging_file=args.logging_file,
            kmeans_iter_init=args.kmeans_iter_init, kmeans_iter_step=args.kmeans_iter_step,
        )
    elif args.pattern == "PEAR":
        cfg = PEARConfig(
            num_q_centroids=args.num_q_centroids, num_k_centroids=args.num_k_centroids, coverage=args.coverage,
            min_kc_ratio=args.min_kc_ratio, kmeans_iter_init=args.kmeans_iter_init,
            kmeans_iter_step=args.kmeans_iter_step, router=args.router, top_p_mass=args.top_p_kmeans,
            logging_file=args.logging_file,
        )
        install_wan(pipe, "PEAR", n_fp_layers, t_thr, pear_cfg=cfg)
    elif args.pattern == "ReCAP":
        cfg = ReCAPConfig(
            tau_easy=args.recap_tau_easy, tau_hard=args.recap_tau_hard, ridge=args.recap_ridge,
            logging_file=args.logging_file,
        )
        install_wan(pipe, "ReCAP", n_fp_layers, t_thr, recap_cfg=cfg)


def main():
    args = parse_args()
    from diffusers import AutoencoderKLWan, WanPipeline
    from diffusers.schedulers.scheduling_unipc_multistep import UniPCMultistepScheduler
    from diffusers.utils import export_to_video
    from svg.utils.seed import seed_everything

    torch.backends.cuda.preferred_linalg_library(backend="magma")
    vae = AutoencoderKLWan.from_pretrained(args.model_id, subfolder="vae", torch_dtype=torch.float32)
    pipe = WanPipeline.from_pretrained(args.model_id, vae=vae, torch_dtype=torch.bfloat16)
    pipe.scheduler = UniPCMultistepScheduler(
        prediction_type="flow_prediction", use_flow_sigmas=True, num_train_timesteps=1000, flow_shift=5.0
    )
    pipe.to("cuda")

    def generate(num_steps, seed):
        seed_everything(seed)  # also makes the k-means initialization deterministic
        return pipe(
            prompt=args.prompt, negative_prompt=NEGATIVE_PROMPT, height=args.height, width=args.width,
            num_frames=args.num_frames, guidance_scale=args.guidance_scale, num_inference_steps=num_steps,
            generator=torch.Generator("cuda").manual_seed(seed),
        ).frames[0]

    t_thr, n_fp_layers = dense_thresholds(pipe, args, args.num_inference_steps)

    # Warm-up: a short run with freshly built processors whose dense threshold lies between
    # the two warm-up timesteps, so both the dense and the sparse kernels are compiled.
    if args.warmup_steps > 0:
        sched = deepcopy(pipe.scheduler)
        sched.set_timesteps(args.warmup_steps)
        ts = [float(t) for t in sched.timesteps]
        warm_thr = (ts[0] + ts[1]) / 2 if len(ts) > 1 else t_thr
        build_processors(pipe, args, warm_thr, n_fp_layers)
        generate(args.warmup_steps, args.seed)

    build_processors(pipe, args, t_thr, n_fp_layers)
    torch.cuda.synchronize()
    start = time.perf_counter()
    frames = generate(args.num_inference_steps, args.seed)
    torch.cuda.synchronize()
    latency = time.perf_counter() - start
    print(f"[{args.pattern}] 50-step latency: {latency:.1f} s")

    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)
    export_to_video(frames, args.output_file, fps=16)
    with open(os.path.splitext(args.output_file)[0] + ".json", "w") as f:
        json.dump({"method": args.pattern, "seed": args.seed, "latency_s": latency, "args": vars(args)}, f, indent=1)


if __name__ == "__main__":
    main()
