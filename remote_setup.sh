#!/usr/bin/env bash
# One-time setup on a rented Linux GPU box (Vast.ai / RunPod / anything Ubuntu + NVIDIA).
# PolarisThink is a headless Vulkan compute engine written in Rust, so it needs a Vulkan
# ICD and a Rust toolchain, and nothing else.
set -euo pipefail

echo "=== 1. Vulkan runtime + build deps"
if command -v apt-get >/dev/null 2>&1; then
  sudo apt-get update -qq
  sudo apt-get install -y -qq libvulkan1 vulkan-tools build-essential pkg-config python3
fi

echo "=== 2. Vulkan devices visible"
vulkaninfo --summary 2>/dev/null | grep -E "deviceName|apiVersion|driverName" || echo "vulkaninfo missing or no ICD"

echo "=== 3. Rust toolchain"
if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
  . "$HOME/.cargo/env"
fi
cargo --version

echo "=== 4. Build"
cargo build --release

echo "=== 5. Smoke test (40 steps, no eval)"
./target/release/PolarisThink train \
  --data-file data_train_lit2048.bin --bpe-assets bpe_assets_2048.json \
  --hidden-dim 192 --intermediate-dim 512 --num-layers 6 --num-heads 6 \
  --seq-len 256 --batch-size 16 --steps 40 --lr 2e-3 --warmup-steps 8 \
  --log-every 10 --save-every 999999 --checkpoint-dir checkpoints_ab --eval-every 0 \
  --seed 1 --metrics-file smoke.jsonl

echo "=== setup done"
