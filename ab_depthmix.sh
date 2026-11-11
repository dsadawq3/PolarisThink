#!/usr/bin/env bash
# Paired A/B: plain residual chain vs learned depth mixing (attention over previous
# layer outputs). Same --seed gives identical init and identical batch order in both
# arms, so each seed yields a PAIRED difference instead of two independent samples.
set -u
cd "C:/Users/PC MOD/PolarisThink"

SEEDS="${1:-3}"
STEPS="${2:-4000}"

COMMON="train --data-file data_train_lit2048.bin --bpe-assets bpe_assets_2048.json \
  --hidden-dim 192 --intermediate-dim 512 --num-layers 6 --num-heads 6 \
  --seq-len 256 --batch-size 16 --steps ${STEPS} --lr 2e-3 --lr-min 1e-4 --warmup-steps 100 \
  --log-every 250 --save-every 999999 --checkpoint-dir checkpoints_ab \
  --eval-every 500 --eval-batches 4 --eval-file data_val_2048.bin"

BIN="./target/release/PolarisThink.exe"

run_arm() {
  local arm="$1" seed="$2" flag="$3"
  if grep -q "Training Loop Successfully Completed" "ab_${arm}_s${seed}.log" 2>/dev/null; then
    echo "=== $arm seed=$seed already finished, skipping"
    return 0
  fi
  echo "=== $arm seed=$seed  $(date +%H:%M:%S)"
  $BIN $COMMON --seed "$seed" $flag --metrics-file "ab_${arm}_s${seed}.jsonl" > "ab_${arm}_s${seed}.log" 2>&1
  if grep -q "Training Loop Successfully Completed" "ab_${arm}_s${seed}.log"; then
    grep -E "EVAL" "ab_${arm}_s${seed}.log" | sed "s/^/[$arm s$seed] /"
  else
    echo "--- $arm seed=$seed FAILED"
    tail -3 "ab_${arm}_s${seed}.log"
  fi
}

seed=1
while [ "$seed" -le "$SEEDS" ]; do
  run_arm base "$seed" ""
  run_arm mix  "$seed" "--depth-mix"
  seed=$((seed + 1))
done

echo
echo "=== REPORT"
python ab_report.py
