#!/usr/bin/env bash
# Generate one Wan2.1-T2V-14B clip (720p, 81 frames, 50 steps, CFG 5.0).
# Usage: bash scripts/wan.sh {dense|EAR|PEAR|ReCAP} PROMPT SEED [extra args...]
#   PROMPT is a name under prompts/ (e.g. 1 for prompts/1.txt).
set -euo pipefail
cd "$(dirname "$0")/.."

method=$1; prompt=$2; seed=$3; shift 3
out=${OUT_DIR:-results}/wan/${method}/p${prompt}_s${seed}.mp4
[[ -f "$out" && -z "${OVERWRITE:-}" ]] && { echo "exists: $out"; exit 0; }

# Dense attention in the first 20% of steps for every method. The first 3% of layers is
# layer 0 of Wan2.1's 40 layers, i.e. the "first layer" of ReCAP as well.
common=(--first_times_fp 0.2 --first_layers_fp 0.03)
case $method in
  dense) cfg=(--pattern dense) ;;
  # SVG-EAR, released configuration
  EAR)   cfg=(--pattern EAR --num_q_centroids 300 --num_k_centroids 1000 --top_p_kmeans 0.9
                --min_kc_ratio 0.10 --kmeans_iter_init 50 --kmeans_iter_step 2) ;;
  # PEAR: same centroid counts, error coverage p = 0.85, k-means 40 then 1 (warm start)
  PEAR)  cfg=(--pattern PEAR --num_q_centroids 300 --num_k_centroids 1000 --coverage 0.85
                --min_kc_ratio 0.10 --kmeans_iter_init 40 --kmeans_iter_step 1) ;;
  # ReCAP: top L/16 + 1-in-4 sample, easy/teach/hard heads, residual across the CFG pair
  ReCAP) cfg=(--pattern ReCAP) ;;
  *) echo "unknown method $method"; exit 1 ;;
esac

python wan_t2v_inference.py --prompt "$(cat prompts/${prompt}.txt)" --seed "$seed" \
  "${common[@]}" "${cfg[@]}" --output_file "$out" "$@"
