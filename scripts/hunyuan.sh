#!/usr/bin/env bash
# Generate one HunyuanVideo-T2V-13B clip (720p, 81 frames, 50 steps, embedded guidance 6.0,
# flow-matching Euler with shift 7.0).
# Usage: bash scripts/hunyuan.sh {dense|EAR|PEAR|ReCAP} PROMPT SEED [extra args...]
set -euo pipefail
cd "$(dirname "$0")/.."

method=$1; prompt=$2; seed=$3; shift 3
out=${OUT_DIR:-results}/hunyuan/${method}/p${prompt}_s${seed}.mp4
[[ -f "$out" && -z "${OVERWRITE:-}" ]] && { echo "exists: $out"; exit 0; }

# Dense attention in the first 10% of steps. The first 3% of the 60 layers is layer 0,
# i.e. the "first layer" of ReCAP as well.
common=(--first_times_fp 0.1 --first_layers_fp 0.03)
case $method in
  dense) cfg=(--pattern dense) ;;
  # SVG-EAR, released configuration (400 query centroids for HunyuanVideo)
  EAR)   cfg=(--pattern EAR --num_q_centroids 400 --num_k_centroids 1000 --top_p_kmeans 0.9
                --min_kc_ratio 0.10 --kmeans_iter_init 50 --kmeans_iter_step 2 --zero_step_kmeans_init) ;;
  # PEAR: error coverage p = 0.70, k-means 20 then 1 (warm start)
  PEAR)  cfg=(--pattern PEAR --num_q_centroids 400 --num_k_centroids 1000 --coverage 0.70
                --min_kc_ratio 0.10 --kmeans_iter_init 20 --kmeans_iter_step 1) ;;
  # ReCAP: Morton halves, 43-72% of heads approximated, residual anchors every 4/6/8 steps
  ReCAP) cfg=(--pattern ReCAP) ;;
  *) echo "unknown method $method"; exit 1 ;;
esac

python hyvideo_t2v_inference.py --prompt "$(cat prompts/${prompt}.txt)" --seed "$seed" \
  "${common[@]}" "${cfg[@]}" --output_file "$out" "$@"
