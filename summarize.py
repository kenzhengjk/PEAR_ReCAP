"""Collect fidelity and latency into the tables of the paper.

Per-clip table (Table 4) and per-model means (Table 1). Speedup is the dense latency of the
same clip divided by the measured latency. Writes <results>/summary.md.

Usage: python summarize.py [--results results]
"""

import argparse
import glob
import json
import os
from collections import defaultdict

CLIP_NAMES = {
    "wan": {f"p{p}_s{s}": f"W{p + 4 * s}" for p in range(1, 5) for s in range(2)},
    "hunyuan": {f"p{p}_s0": f"H{p}" for p in range(1, 5)},
}
METHOD_ORDER = ["EAR", "PEAR", "ReCAP"]
METHOD_NAMES = {"EAR": "SVG-EAR"}


def latency(root, method, clip):
    path = os.path.join(root, method, clip + ".json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)["latency_s"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    args = parser.parse_args()

    lines = []
    for model in ["wan", "hunyuan"]:
        root = os.path.join(args.results, model)
        metrics_path = os.path.join(root, "metrics.jsonl")
        if not os.path.exists(metrics_path):
            continue
        with open(metrics_path) as f:
            rows = [json.loads(line) for line in f]
        methods = sorted({r["method"] for r in rows}, key=lambda m: (METHOD_ORDER + [m]).index(m))
        names = CLIP_NAMES[model]

        lines += [f"## {model}: per clip", "", "| Clip | Method | PSNR | SSIM | LPIPS | Latency (s) | Speedup | Dense (s) |",
                  "|---|---|---|---|---|---|---|---|"]
        means = defaultdict(lambda: defaultdict(list))
        for r in sorted(rows, key=lambda r: (r["clip"], methods.index(r["method"]))):
            lat, dense = latency(root, r["method"], r["clip"]), latency(root, "dense", r["clip"])
            speed = dense / lat if lat and dense else None
            for key, val in [("PSNR", r["PSNR"]), ("SSIM", r["SSIM"]), ("LPIPS", r["LPIPS"]),
                             ("Latency", lat)]:
                if val is not None:
                    means[r["method"]][key].append(val)
            fmt = lambda x, f: "-" if x is None else format(x, f)
            lines.append(
                f"| {names.get(r['clip'], r['clip'])} | {METHOD_NAMES.get(r['method'], r['method'])} | {r['PSNR']:.2f} "
                f"| {r['SSIM']:.3f} | {r['LPIPS']:.3f} | {fmt(lat, '.1f')} | {fmt(speed, '.2f')}x | {fmt(dense, '.1f')} |"
            )

        lines += ["", f"## {model}: mean over clips", "", "| Method | PSNR | SSIM | LPIPS | Latency (s) | Speedup |",
                  "|---|---|---|---|---|---|"]
        avg = lambda xs: sum(xs) / len(xs) if xs else float("nan")
        dense_by_clip = {r["clip"]: latency(root, "dense", r["clip"]) for r in rows}
        dense_mean = avg([d for d in dense_by_clip.values() if d is not None])
        lines.append(f"| dense | - | - | - | {dense_mean:.0f} | 1.00x |")
        for m in methods:
            v = means[m]
            # Table 1 reports the mean dense latency divided by the mean latency of the method.
            lines.append(
                f"| {METHOD_NAMES.get(m, m)} | {avg(v['PSNR']):.2f} | {avg(v['SSIM']):.3f} | {avg(v['LPIPS']):.3f} "
                f"| {avg(v['Latency']):.0f} | {dense_mean / avg(v['Latency']):.2f}x |"
            )
        lines.append("")

    text = "\n".join(lines)
    print(text)
    with open(os.path.join(args.results, "summary.md"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
