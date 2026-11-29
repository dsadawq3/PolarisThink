"""CLI: run the numpy reference forward pass and emit a bisectable JSON.

    python run_reference.py --model MODEL.gguf --tokens "1,15043,29892" --out out.json

The `intermediates` block exists so the GPU implementation can find the first
number that diverges instead of comparing 32000 logits.  Each layer reports the
L2 norm of the last position after every stage, plus full vectors for layer 0
(the first place a mistake shows up).  All floats are rounded to 6 decimals.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gguf_ref import GGUF  # noqa: E402
from llama_ref import LlamaRef  # noqa: E402

DEFAULT_TOKENS = [1, 15043, 29892, 756, 349, 486]
ND = 6


def r(x):
    """Round a python float (or numpy scalar) to ND decimals."""
    return round(float(x), ND)


def rvec(a) -> list:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    return [round(float(v), ND) for v in a]


def rmat(a) -> list:
    a = np.asarray(a, dtype=np.float64)
    return [[round(float(v), ND) for v in row] for row in a]


def build_report(model_path: str, tokens: list[int], rope: str = "norm") -> dict:
    ref = LlamaRef(model_path, rope_convention=rope)
    logits, diag = ref.forward(tokens, keep_intermediates=True)
    last = logits[-1]
    order = np.argsort(-last, kind="stable")[:10]

    layers = []
    for i, d in enumerate(diag["layers"]):
        layers.append({
            "layer": i,
            "attn_norm_l2": r(d["attn_norm_l2"]),
            "q_l2": r(d["q_l2"]),
            "k_l2": r(d["k_l2"]),
            "v_l2": r(d["v_l2"]),
            "attn_scores_max": r(d["attn_scores_max"]),
            "attn_out_l2": r(d["attn_out_l2"]),
            "attn_proj_l2": r(d["attn_proj_l2"]),
            "x_mid_l2": r(d["x_mid_l2"]),
            "ffn_norm_l2": r(d["ffn_norm_l2"]),
            "gate_l2": r(d["gate_l2"]),
            "up_l2": r(d["up_l2"]),
            "swiglu_l2": r(d["swiglu_l2"]),
            "ffn_down_l2": r(d["ffn_down_l2"]),
            "x_out_l2": r(d["x_out_l2"]),
            "x_out_absmax": r(d["x_out_absmax"]),
        })

    l0 = diag["layers"][0]
    reps = {
        "model": {
            "path": os.path.basename(model_path),
            "arch": ref.g.arch(),
            "n_embd": ref.n_embd,
            "n_layer": ref.n_layer,
            "n_head": ref.n_head,
            "n_head_kv": ref.n_head_kv,
            "head_dim": ref.head_dim,
            "n_ff": ref.n_ff,
            "n_ctx": ref.n_ctx,
            "n_vocab": ref.n_vocab,
            "rope_dims": ref.rope_dims,
            "rope_freq_base": ref.freq_base,
            "rope_convention": ref.rope_convention,
            "rms_eps": r(ref.eps),
            "lm_head_tied": False,
            "attn_scaling": "1/sqrt(head_dim) = %.9f" % (1.0 / np.sqrt(ref.head_dim)),
        },
        "tokens": list(tokens),
        "tokens_decoded": [ref.vocab[t] if t < len(ref.vocab) else None for t in tokens],
        "logits_last": rvec(last),
        "top10": [{"id": int(t), "logit": r(last[t]),
                   "text": ref.vocab[int(t)] if int(t) < len(ref.vocab) else None}
                  for t in order],
        "intermediates": {
            "embd_l2_first": r(diag["embd_l2_first"]),
            "embd_l2_last": r(diag["embd_l2_last"]),
            # aliases matching the names the Rust side was told to expect
            "layer0_hidden_norm": rvec(diag["layers"][0]["attn_norm_vec"]),
            "layer0_q_l2": r(diag["layers"][0]["q_l2"]),
            "layers": layers,
            "layer0": {
                "attn_in_last": rvec(l0["x_in_last"]),
                "attn_norm_last": rvec(l0["attn_norm_vec"]),
                "q_head0_last": rvec(l0["q_head0_last"]),
                "k_head0_last": rvec(l0["k_head0_last"]),
                "attn_probs_last": rmat(l0["attn_probs_last"]),
                "attn_out_last": rvec(l0["attn_out_last"]),
            },
            "final_norm_l2": r(diag["final_norm_l2"]),
            "final_norm_absmax": r(diag["final_norm_absmax"]),
            "logits_absmax": r(diag["logits_absmax"]),
            "logits_mean": r(diag["logits_mean"]),
        },
    }
    return reps


def write_json(path: str, obj: dict) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def parse_tokens(s: str) -> list[int]:
    toks = [int(t) for t in s.replace(" ", "").split(",") if t != ""]
    if not toks:
        raise argparse.ArgumentTypeError("empty token list")
    return toks


def main(argv: list[str]) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    ap = argparse.ArgumentParser(description="numpy llama reference forward pass")
    ap.add_argument("--model", required=True, help="path to the .gguf file")
    ap.add_argument("--tokens", default=",".join(str(t) for t in DEFAULT_TOKENS),
                    help='comma separated token ids, default "%s"'
                         % ",".join(str(t) for t in DEFAULT_TOKENS))
    ap.add_argument("--out", default="-", help="output JSON path, - for stdout")
    ap.add_argument("--rope", choices=("norm", "neox"), default="norm",
                    help="rope pairing: norm (llama.cpp LLAMA) or neox (wrong on GGUF)")
    ap.add_argument("--print-top", type=int, default=10,
                    help="also print this many top logits to stderr")
    args = ap.parse_args(argv[1:])

    tokens = parse_tokens(args.tokens)
    rep = build_report(args.model, tokens, args.rope)

    if args.out == "-":
        json.dump(rep, sys.stdout, indent=1, ensure_ascii=False, allow_nan=False)
        sys.stdout.write("\n")
    else:
        write_json(args.out, rep)
        print(f"wrote {args.out} ({os.path.getsize(args.out)} bytes)", file=sys.stderr)

    if args.print_top:
        print(f"tokens {tokens} -> {rep['tokens_decoded']}", file=sys.stderr)
        for e in rep["top10"][:args.print_top]:
            print(f"  {e['id']:6d} {e['logit']:12.6f}  {e['text']!r}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
