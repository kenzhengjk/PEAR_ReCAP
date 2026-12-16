#!/usr/bin/env bash
# Table 1 / Figure 1 / Table 4: twelve 720p clips x {dense, SVG-EAR, PEAR, ReCAP}.
#   Wan2.1:      prompts 1-4, seeds 0 and 1  -> W1-W4 (seed 0), W5-W8 (seed 1)
#   HunyuanVideo: prompts 1-4, seed 0         -> H1-H4
# Every clip is generated on its own GPU. Usage: NGPU=8 bash scripts/run_main.sh
set -uo pipefail
cd "$(dirname "$0")/.."
NGPU=${NGPU:-8}
mkdir -p logs

jobs=()
for seed in 0 1; do for p in 1 2 3 4; do for m in dense EAR PEAR ReCAP; do jobs+=("wan $m $p $seed"); done; done; done
for p in 1 2 3 4; do for m in dense EAR PEAR ReCAP; do jobs+=("hunyuan $m $p 0"); done; done

for ((g = 0; g < NGPU; g++)); do
  (
    for ((i = g; i < ${#jobs[@]}; i += NGPU)); do
      read -r model method prompt seed <<< "${jobs[i]}"
      log=logs/${model}_${method}_p${prompt}_s${seed}.log
      echo "[gpu $g] $model $method prompt $prompt seed $seed"
      CUDA_VISIBLE_DEVICES=$g bash scripts/${model}.sh "$method" "$prompt" "$seed" > "$log" 2>&1 \
        || echo "[gpu $g] FAILED: see $log"
    done
  ) &
done
wait

python evaluate.py --model wan
python evaluate.py --model hunyuan
python summarize.py
