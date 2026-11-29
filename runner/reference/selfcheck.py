"""Sanity gates + evidence for the rope convention.  CPU only, no deps.

Run:  python selfcheck.py --model ../models/stories15M-q4_0.gguf

Gates
  1. dequantised token_embd.weight row 0 is finite with a plausible std
     (0.01..0.1); also checks rows spread over the vocab, the Q8_0 lm head,
     and every F32 norm vector (a norm weight near 0 would silently kill a
     stream).
  2. logits for the fixed sequence are finite and the top-10 are distinct ids.
  3. two separate processes produce byte-identical JSON.

Evidence
  4. greedy decode from BOS under both rope pairings; the wrong convention
     produces non-English, the right one produces a story.
  5. teacher-forced NLL on a hand-built natural sentence under both pairings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gguf_ref import GGUF                      # noqa: E402
from llama_ref import LlamaRef, rms_norm       # noqa: E402

FIXED = [1, 15043, 29892, 756, 349, 486]
FAILS: list[str] = []


def gate(name: str, ok: bool, detail: str) -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILS.append(name)


def check_weights(g: GGUF, ref: LlamaRef) -> None:
    emb = g.tensor("token_embd.weight")
    row0 = emb[0]
    mn, mx = float(row0.min()), float(row0.max())
    mean, std = float(row0.mean()), float(row0.std())
    gate("embd row0 finite", bool(np.all(np.isfinite(row0))),
         f"min={mn:.6f} max={mx:.6f} mean={mean:.6f} std={std:.6f}")
    gate("embd row0 std in 0.01..0.1", 0.01 <= std <= 0.1, f"std={std:.6f}")

    idx = [0, 1, 2, 100, 1000, 15043, 20000, 31999]
    stats = []
    for i in idx:
        r = emb[i]
        stats.append((i, float(r.std()), float(r.min()), float(r.max())))
    all_finite = all(np.all(np.isfinite(emb[i])) for i in idx)
    gate("embd sample rows finite", all_finite,
         " ".join(f"[{i}]std={s:.4f}" for i, s, _, _ in stats))
    gate("embd whole tensor finite", bool(np.all(np.isfinite(emb))),
         f"shape={emb.shape} global std={float(emb.std()):.6f}")

    out = g.tensor("output.weight")
    gate("output.weight (Q8_0) finite", bool(np.all(np.isfinite(out))),
         f"shape={out.shape} std={float(out.std()):.6f}")

    worst = 1e9
    for i in range(ref.n_layer):
        for k in ("attn_norm", "ffn_norm"):
            w = ref.layers[i][k]
            worst = min(worst, float(np.abs(w).mean()))
    gate("norm weights not degenerate", worst > 0.05,
         f"min mean|w| over all norms = {worst:.4f}")
    gate("output_norm not degenerate", float(np.abs(ref.w_out_norm).mean()) > 0.05,
         f"mean|w| = {float(np.abs(ref.w_out_norm).mean()):.4f}")


def greedy(ref: LlamaRef, n: int = 24, start: int = 1) -> str:
    toks = [start]
    for _ in range(n):
        logits, _ = ref.forward(toks, keep_intermediates=False)
        toks.append(int(np.argmax(logits[-1])))
    return "".join(ref.vocab[t] for t in toks[1:]).replace("\u2581", " ")


def find_ids(ref: LlamaRef, words: list[str]) -> list[int] | None:
    """Exact vocab lookup for a probe sentence: each word as one '▁word' token."""
    table: dict[str, int] = {}
    for i, t in enumerate(ref.vocab):
        table.setdefault(t, i)
    ids: list[int] = []
    for w in words:
        for cand in ("\u2581" + w, w):
            if cand in table:
                ids.append(table[cand])
                break
        else:
            print(f"  [debug] no vocab entry for {w!r}")
            return None
    return ids


def nll(ref: LlamaRef, ids: list[int]) -> float:
    logits, _ = ref.forward(ids, keep_intermediates=False)
    lp = logits[:-1] - np.max(logits[:-1], axis=-1, keepdims=True)
    lp = lp - np.log(np.sum(np.exp(lp), axis=-1, keepdims=True))
    tgt = np.asarray(ids[1:])
    return float(-np.mean(lp[np.arange(len(tgt)), tgt]))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--skip-determinism", action="store_true")
    args = ap.parse_args(argv[1:])

    g = GGUF(args.model)
    ref = LlamaRef(args.model, "norm")

    print("== gate 1: dequantised weights ==")
    check_weights(g, ref)

    print("\n== gate 2: logits for the fixed sequence ==")
    logits, diag = ref.forward(FIXED)
    last = logits[-1]
    top = np.argsort(-last, kind="stable")[:10]
    gate("logits finite", bool(np.all(np.isfinite(logits))),
         f"absmax={float(np.max(np.abs(last))):.4f} "
         f"mean={float(np.mean(last)):.4f}")
    gate("top10 ids distinct", len(set(int(t) for t in top)) == 10,
         "ids=" + ",".join(str(int(t)) for t in top))

    print("\n== gate 3: determinism ==")
    if args.skip_determinism:
        print("[SKIP] determinism (--skip-determinism)")
    else:
        outs = []
        for k in range(2):
            p = os.path.join(os.environ.get("TEMP", "."), f"ref_det_{k}.json")
            cmd = [sys.executable, os.path.join(HERE, "run_reference.py"),
                   "--model", args.model, "--tokens", ",".join(map(str, FIXED)),
                   "--out", p, "--print-top", "0"]
            subprocess.run(cmd, check=True)
            outs.append(p)
        a = open(outs[0], "rb").read()
        b = open(outs[1], "rb").read()
        gate("two runs byte-identical", a == b,
             f"sha256={hashlib.sha256(a).hexdigest()[:16]} len={len(a)}")

    print("\n== gate 4: causal prefix invariance ==")
    full, _ = ref.forward(FIXED, keep_intermediates=False)
    worst = 0.0
    for cut in range(1, len(FIXED)):
        part, _ = ref.forward(FIXED[:cut], keep_intermediates=False)
        worst = max(worst, float(np.max(np.abs(part[-1] - full[cut - 1]))))
    gate("logits of a prefix match the full run", worst < 1e-3,
         f"max|diff| over {len(FIXED) - 1} prefixes = {worst:.3e}")

    print("\n== evidence: rope convention ==")
    ref_neox = LlamaRef(args.model, "neox")
    txt_norm = greedy(ref, 24)
    txt_neox = greedy(ref_neox, 24)
    print(f"  norm (llama.cpp LLAMA): {txt_norm!r}")
    print(f"  neox (rotate-half)    : {txt_neox!r}")

    words = ["Once", "upon", "a", "time", ",", "there", "was", "a", "little",
             "girl", "who", "lived", "with", "her", "mother", "and", "father",
             "in", "a", "small", "house", "near", "the", "forest", "."]
    ids = find_ids(ref, words)
    if ids is None:
        print("  [SKIP] sentence NLL: could not encode the probe sentence")
    else:
        ln, lx = nll(ref, ids), nll(ref_neox, ids)
        print(f"  sentence ids: {ids}")
        print(f"  NLL norm={ln:.4f}  neox={lx:.4f}  (uniform=10.3735)")
        gate("rope norm beats neox on NLL", ln < lx - 0.5,
             f"delta={lx - ln:+.4f} nats")
        gate("rope norm is coherent (NLL < 6)", ln < 6.0, f"NLL={ln:.4f}")

    print()
    if FAILS:
        print(f"FAILED GATES: {FAILS}")
        return 1
    print("ALL GATES PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
