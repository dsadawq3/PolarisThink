# Depth-mixing A/B bundle

PolarisThink with one added mechanism: every block reads a learned weighted sum of all
previous block outputs (the DenseFormer / Block-AttnRes family) instead of only the block
right below it. `--depth-mix` lets those weights train; without it they stay frozen at
identity, which is exactly the plain residual chain.

The point of this bundle is a **paired** comparison: same `--seed` gives identical weight
init and identical batch order in both arms, so each seed produces one paired difference
instead of two independent samples.

## Requirements

Linux + NVIDIA (any card with a Vulkan ICD, >= 6 GB VRAM for this size), Rust, python3.
A Vast.ai / RunPod Ubuntu image with the NVIDIA driver already has everything except Rust.

## Run

```bash
tar xzf polaristhink_depthmix.tar.gz
cd polaristhink_depthmix
chmod +x remote_setup.sh run_ab.sh
./remote_setup.sh          # apt deps, rustup, cargo build --release, 40-step smoke test
./run_ab.sh 3 5000 4       # 3 seeds x 2 arms, 5000 steps each, 4 held-out batches
```

`run_ab.sh` is resumable: an arm whose log already says
`Training Loop Successfully Completed` is skipped.

In this repository both root scripts are now thin front ends: `run_ab.sh` runs the `depthmix`
preset through `experiments/run.sh`, and `ab_report.py` delegates to `experiments/report.py`.
The command lines above keep working; new paired runs land in `experiments/runs/`.

## What you get

`ab_report.py` prints, for every evaluation step, the per-seed paired difference
`mix - base` in nats, the mean, the relative percentage, the between-seed scatter, the
standard error, and a verdict against a 2-sigma band. Plus throughput for both arms,
because a loss win that costs 20% wall clock is not a win.

Also printed: whether the model still beats the baseline at **equal tokens** (the paired
diff column) and whether the gap widens or shrinks along the curve.

## Model under test

d=192, 6 layers, 6 heads, inter=512, seq=256, batch=16 = 3.44M parameters,
2048-token BPE over a 10.2M-token Russian literary corpus, 95/5 train/held-out split.

## Files

- `data_train_lit2048.bin` — 9.72M tokens, u32 LE
- `data_val_2048.bin` — 512k held-out tokens, never trained on
- `bpe_assets_2048.json` — tokenizer assets (vocab 2048)
- `src/rng.rs` — seeded deterministic RNG shared by weight init and batch sampling
- `src/nn/mod.rs` — `alpha` parameter, `mix`/`d_mix` buffers, mix dispatch helpers
- `src/kernels/mod.rs` — `MIX_AXPBY_WGSL`, `MIX_DOT_WGSL`

## If the smoke test fails

`vulkaninfo --summary` must list a device. If it prints nothing, install the ICD:

```bash
sudo apt-get install -y libvulkan1
# NVIDIA: the ICD ships with the driver; check /usr/share/vulkan/icd.d/nvidia_icd.json
```
