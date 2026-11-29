"""The looped-depth A/B: read every arm's metrics JSONL and its log, print the comparison.

    python experiments/loop_ab_report.py [--dir experiments/loop_ab]

For every arm it prints the parameter count, the block applications per token, the held-out
loss at the end, the paired difference against the dense arm with one block (`D1`, the same
parameters) and against the dense arm with four (`D4`, the same block applications), the gate
trajectory of every pass, and the loss read at each pass's own output.

The paired differences are legitimate because every arm ran the same seed: `D1` and `L4` report
a *bit-identical* step-1 loss and gradient norm, so the two runs started from the same weights
on the same batch and any difference after that is the graph.

Held-out loss is read from the `EVAL step=... held_out_loss=...` lines the trainer prints; the
gates and the per-pass losses are the `loop_metrics` object of each metrics row.
"""

import argparse
import json
import pathlib
import re
import statistics

ARMS = ["D1", "D2", "D4", "L2", "L3", "L4", "L4_no_inject", "L4_no_gates", "L4_no_boundary"]

# blocks, T, parameters: from experiments/loop_ab_configs.py, which prints the same three numbers
SHAPE = {
    "D1": (1, 1, 4568),
    "D2": (2, 1, 5032),
    "D4": (4, 1, 5960),
    "L2": (1, 2, 4571),
    "L3": (1, 3, 4573),
    "L4": (1, 4, 4575),
    "L4_no_inject": (1, 4, 4574),
    "L4_no_gates": (1, 4, 4569),
    "L4_no_boundary": (1, 4, 4575),
}

EVAL_RE = re.compile(r"EVAL step=(\d+) held_out_loss=([0-9.]+)")


def load(directory: pathlib.Path, arm: str):
    rows = [json.loads(line) for line in (directory / f"{arm}.jsonl").read_text().splitlines() if line.strip()]
    evals = [(int(m.group(1)), float(m.group(2))) for m in EVAL_RE.finditer((directory / f"{arm}.log").read_text())]
    return rows, dict(evals)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="experiments/loop_ab")
    args = ap.parse_args()
    directory = pathlib.Path(args.dir)
    if not directory.exists():
        directory = pathlib.Path(__file__).resolve().parent / "loop_ab"

    data = {arm: load(directory, arm) for arm in ARMS}

    def final_eval(arm):
        rows, evals = data[arm]
        return evals[max(evals)]

    print("arm              blocks  T  apps  params  held-out   train    vs D1     vs D4    wall(s)")
    print("-" * 92)
    for arm in ARMS:
        rows, evals = data[arm]
        steps = sorted(evals)
        d1 = [evals[s] - data["D1"][1][s] for s in steps[-5:]]
        d4 = [evals[s] - data["D4"][1][s] for s in steps[-5:]]
        blocks, passes, params = SHAPE[arm]
        print(
            f"{arm:16s} {blocks:^6d} {passes:>2d} {blocks * passes:^5d} {params:^7d} "
            f"{final_eval(arm):.5f}   {rows[-1]['loss']:.5f}  "
            f"{statistics.mean(d1):+.5f}  {statistics.mean(d4):+.5f}   {rows[-1]['elapsed_seconds']:6.1f}"
        )

    gap = final_eval("D1") - final_eval("D4")
    got = final_eval("D1") - final_eval("L4")
    print()
    print(
        f"depth bought by four applications: dense D4 {gap:+.5f} nats better than D1; "
        f"loop L4 {got:+.5f}. Recovered: {100.0 * got / gap:+.0f}% of the dense-4 gap."
    )

    print()
    print("paired per-eval differences against D1 (same parameters) and D4 (same applications):")
    print("arm              " + " ".join(f"{s:>8d}" for s in sorted(data['D1'][1])))
    for arm in ARMS:
        evals = data[arm][1]
        cells = " ".join(f"{evals[s] - data['D1'][1][s]:+8.4f}" for s in sorted(evals))
        print(f"{arm:16s} {cells}")

    print()
    print("loop arms only: gates and per-pass loss")
    for arm in ARMS:
        rows, _ = data[arm]
        looped = [(r["step"], r["loop_metrics"]) for r in rows if r.get("loop_metrics")]
        if not looped:
            continue
        passes = looped[-1][1]["passes"]
        print(f"\n  {arm}: T = {passes}")
        print("    step      " + " ".join(f"a_attn[{p}] a_ff[{p}]" for p in range(1, passes + 1)) + "   w     min")
        for step, row in looped[:: max(1, len(looped) // 8)] + [looped[-1]]:
            gates = row["gates"]
            cells = " ".join(f"{g['alpha_attn']:9.3f} {g['alpha_ff']:8.3f}" for g in gates)
            # `w = 1.0` with the injection off is the "no blend" value, not an injection weight.
            w = f"{gates[0]['w']:.4f}" if gates[0]["w"] < 1.0 else "   --"
            print(f"    {step:6d}{cells} {w} {row['min_gate']:.3f}")
        print("    per-pass loss at the last row: " + " ".join(f"{v:.4f}" for v in looped[-1][1]["pass_loss"]))

    collapse = {}
    for arm in ARMS:
        gates = [r["loop_metrics"]["min_gate"] for r in data[arm][0] if r.get("loop_metrics")]
        if gates:
            collapse[arm] = min(gates)
    bad = {arm: value for arm, value in collapse.items() if value < 0.3}
    print()
    print("gate collapse (smallest gate anywhere in a run, floor 0.3):")
    for arm, value in collapse.items():
        print(f"  {arm:16s} {value:.3f}  {'COLLAPSED' if value < 0.3 else 'ok'}")
    if bad:
        print(f"  !! {len(bad)} arm(s) dropped below 0.3: {', '.join(bad)}")


if __name__ == "__main__":
    main()
