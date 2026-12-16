"""Fidelity against the dense-attention video of the same prompt and seed (Section 5, "Metrics").

PSNR, SSIM and LPIPS (VGG), averaged over all frames on [0, 1] pixels, computed with the metric
code of Sparse-VideoGen. Writes <results>/<model>/metrics.jsonl (one line per clip and method).

Usage: python evaluate.py --model wan [--results results]
"""

import argparse
import glob
import json
import os

import pear_recap  # noqa: F401


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["wan", "hunyuan"])
    parser.add_argument("--results", default="results")
    args = parser.parse_args()

    from svg.utils.metric import compute_quantization_error, load_video

    root = os.path.join(args.results, args.model)
    out_path = os.path.join(root, "metrics.jsonl")
    rows = []
    for method_dir in sorted(glob.glob(os.path.join(root, "*"))):
        method = os.path.basename(method_dir)
        if method == "dense" or not os.path.isdir(method_dir):
            continue
        for video in sorted(glob.glob(os.path.join(method_dir, "*.mp4"))):
            clip = os.path.basename(video)
            ref = os.path.join(root, "dense", clip)
            if not os.path.exists(ref):
                print(f"skip {video}: no dense reference {ref}")
                continue
            metrics = compute_quantization_error(load_video(ref).cuda(), load_video(video).cuda())
            row = {"method": method, "clip": os.path.splitext(clip)[0], **metrics}
            print(json.dumps(row))
            rows.append(row)
    with open(out_path, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
