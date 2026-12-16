#!/usr/bin/env bash
# Table 2 / Figure 7: PEAR ablation on two development clips per model, disjoint from the
# evaluation clips. Each row adds one change to the row above.
#   A: mass-ranked top-p routing (p = 0.9) + fused compensation, SVG-EAR clustering schedule (50/2)
#   B: + probed error routing (Equation 3), warm-started k-means, fused dense path   (p = 0.9, 50/2)
#   C: + HunyuanVideo p = 0.80, k-means 25 then 1                                    (Wan2.1 = B)
#   D: PEAR: HunyuanVideo p = 0.70 (20 then 1); Wan2.1 p = 0.85 (40 then 1)
# The development prompts default to prompts/dev_1.txt and prompts/dev_2.txt.
# Usage: NGPU=8 bash scripts/run_ablation_pear.sh
set -uo pipefail
cd "$(dirname "$0")/.."
NGPU=${NGPU:-8}
DEV_PROMPTS=${DEV_PROMPTS:-"dev_1 dev_2"}
export OUT_DIR=${OUT_DIR:-results_ablation}
mkdir -p logs

declare -A WAN=(
  [A]="--router mass --top_p_kmeans 0.9 --kmeans_iter_init 50 --kmeans_iter_step 2"
  [B]="--coverage 0.90 --kmeans_iter_init 50 --kmeans_iter_step 2"
  [C]="--coverage 0.90 --kmeans_iter_init 50 --kmeans_iter_step 2"
  [D]="--coverage 0.85 --kmeans_iter_init 40 --kmeans_iter_step 1"
)
declare -A HUN=(
  [A]="--router mass --top_p_kmeans 0.9 --kmeans_iter_init 50 --kmeans_iter_step 2"
  [B]="--coverage 0.90 --kmeans_iter_init 50 --kmeans_iter_step 2"
  [C]="--coverage 0.80 --kmeans_iter_init 25 --kmeans_iter_step 1"
  [D]="--coverage 0.70 --kmeans_iter_init 20 --kmeans_iter_step 1"
)

jobs=()
for p in $DEV_PROMPTS; do
  for m in dense EAR; do jobs+=("wan|$m|$p|"); jobs+=("hunyuan|$m|$p|"); done
  for row in A B C D; do
    jobs+=("wan|PEAR|$p|${WAN[$row]} --output_file $OUT_DIR/wan/PEAR_$row/p${p}_s0.mp4")
    jobs+=("hunyuan|PEAR|$p|${HUN[$row]} --output_file $OUT_DIR/hunyuan/PEAR_$row/p${p}_s0.mp4")
  done
done

for ((g = 0; g < NGPU; g++)); do
  (
    for ((i = g; i < ${#jobs[@]}; i += NGPU)); do
      IFS='|' read -r model method prompt extra <<< "${jobs[i]}"
      tag=$(echo "$extra" | grep -o 'PEAR_[A-D]' || echo "$method")
      log=logs/ablation_${model}_${tag}_p${prompt}.log
      echo "[gpu $g] $model $tag prompt $prompt"
      # shellcheck disable=SC2086
      CUDA_VISIBLE_DEVICES=$g OVERWRITE=1 bash scripts/${model}.sh "$method" "$prompt" 0 $extra > "$log" 2>&1 \
        || echo "[gpu $g] FAILED: see $log"
    done
  ) &
done
wait

python evaluate.py --model wan --results "$OUT_DIR"
python evaluate.py --model hunyuan --results "$OUT_DIR"
python summarize.py --results "$OUT_DIR"
