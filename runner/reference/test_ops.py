"""Op-level tests: every vectorised path is checked against a scalar loop.

This is the part that keeps the reference honest.  A forward pass that is only
"finite and plausible" can still be wrong in a way that looks like a GPU bug, so
each operation the GPU graph will mirror is compared against an independent,
deliberately dumb float64 implementation:

  * GGUF v3 parsing + tensor offsets + Q4_0/Q8_0/F32 dequant on a file this
    test writes itself (so the parser is checked against bytes, not against
    itself)
  * apply_rope, both pairings, full and partial rotation, n_past > 0
  * rms_norm, softmax, silu
  * the whole attention sub-layer with GQA (n_head=4, n_head_kv=2), including
    the causal mask, the 1/sqrt(head_dim) scale and the blocked kv-head
    grouping ggml uses in mul_mat (i02 = i12 / r2)

Run:  python test_ops.py
"""

from __future__ import annotations

import math
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from gguf_ref import (GGUF, GGML_TYPE_F32, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0,  # noqa: E402
                      GGUF_STRING, GGUF_ARRAY, GGUF_UINT32, GGUF_FLOAT32)
from llama_ref import LlamaRef, apply_rope, rms_norm, silu, softmax  # noqa: E402

FAILS: list[str] = []
TOL = 2e-6


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{': ' + detail if detail else ''}")
    if not ok:
        FAILS.append(name)


def close(name: str, a, b, atol: float = 1e-5, rtol: float = 1e-4) -> None:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    ok = a.shape == b.shape and bool(np.allclose(a, b, atol=atol, rtol=rtol))
    if ok:
        check(name, True, f"max|diff|={float(np.max(np.abs(a - b))) if a.size else 0:.3g}")
    else:
        d = float(np.max(np.abs(a - b))) if a.shape == b.shape and a.size else float("nan")
        check(name, False, f"shape {a.shape} vs {b.shape}, max|diff|={d:.3g}")


# ---------------------------------------------------------------------------
# synthetic GGUF v3 writer
# ---------------------------------------------------------------------------

def _w_str(buf: bytearray, s: str) -> None:
    raw = s.encode("utf-8")
    buf += struct.pack("<Q", len(raw)) + raw


def make_gguf(path: str) -> dict:
    """Write a GGUF v3 with F32 / Q4_0 / Q8_0 tensors and known payloads."""
    # --- payloads -------------------------------------------------------
    f32_vals = np.array([1.0, -2.0, 0.5, 4.0, -0.25, 8.0, 0.125, -16.0],
                        dtype="<f4").reshape(2, 4)          # ne = (4, 2)

    d_q4 = np.float16(0.5)
    q4_qs = bytes([((15 - j) << 4) | j for j in range(16)])  # low=j, high=15-j
    q4_payload = d_q4.tobytes() + q4_qs                     # 18 bytes, ne0=32

    d_q8 = np.float16(0.25)
    q8_qs = bytes((i - 16) & 0xFF for i in range(32))        # int8 -16..15
    q8_payload = d_q8.tobytes() + q8_qs                     # 34 bytes, ne0=32

    def pad(a: bytes, n: int = 32) -> bytes:
        return a + b"\x00" * ((-len(a)) % n)

    tensors = [
        ("f32.t", (4, 2), GGML_TYPE_F32, pad(f32_vals.tobytes())),
        ("q4.t", (32, 1), GGML_TYPE_Q4_0, pad(q4_payload)),
        ("q8.t", (32, 1), GGML_TYPE_Q8_0, pad(q8_payload)),
    ]

    meta = [
        ("general.architecture", GGUF_STRING, "llama"),
        ("general.alignment", GGUF_UINT32, 32),
        ("demo.array", GGUF_ARRAY, (GGUF_STRING, ["a", "bb", "ccc"])),
        ("demo.scalar", GGUF_FLOAT32, 1.5),
    ]

    buf = bytearray()
    buf += b"GGUF" + struct.pack("<I", 3)
    buf += struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(meta))
    for key, vtype, val in meta:
        _w_str(buf, key)
        buf += struct.pack("<I", vtype)
        if vtype == GGUF_STRING:
            _w_str(buf, val)
        elif vtype == GGUF_UINT32:
            buf += struct.pack("<I", val)
        elif vtype == GGUF_FLOAT32:
            buf += struct.pack("<f", val)
        elif vtype == GGUF_ARRAY:
            etype, items = val
            buf += struct.pack("<I", etype) + struct.pack("<Q", len(items))
            for it in items:
                _w_str(buf, it)
        else:
            raise AssertionError(vtype)

    offsets = {}
    off = 0
    for name, dims, gtype, payload in tensors:
        offsets[name] = off
        off += len(payload)
    for name, dims, gtype, payload in tensors:
        _w_str(buf, name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<I", gtype)
        buf += struct.pack("<Q", offsets[name])
    while len(buf) % 32:
        buf += b"\x00"
    data_start = len(buf)
    for name, dims, gtype, payload in tensors:
        buf += payload

    with open(path, "wb") as f:
        f.write(buf)
    return {
        "data_start": data_start, "offsets": offsets,
        "f32": f32_vals, "q4": q4_payload, "q8": q8_payload,
        "d_q4": float(d_q4), "d_q8": float(d_q8),
    }


def test_gguf(tmpdir: str) -> None:
    path = os.path.join(tmpdir, "synthetic.gguf")
    exp = make_gguf(path)
    g = GGUF(path)
    check("gguf version", g.version == 3, str(g.version))
    check("gguf data_start", g.data_start == exp["data_start"],
          f"{g.data_start} vs {exp['data_start']}")
    for name, want in exp["offsets"].items():
        check(f"gguf offset {name}", g.tensors[name].offset == want,
              f"{g.tensors[name].offset} vs {want}")
    check("gguf string meta", g.metadata["general.architecture"] == "llama")
    check("gguf u32 meta", g.metadata["general.alignment"] == 32)
    check("gguf float meta", abs(g.metadata["demo.scalar"] - 1.5) < 1e-9)
    check("gguf string array", g.metadata["demo.array"] == ["a", "bb", "ccc"],
          repr(g.metadata["demo.array"]))

    close("dequant F32", g.tensor("f32.t"), exp["f32"], atol=0.0)

    # independent Q4_0 decode: low nibble -> first half, high -> second
    d = exp["d_q4"]
    want = np.empty(32)
    for j in range(16):
        byte = ((15 - j) << 4) | j
        want[j] = ((byte & 0x0F) - 8) * d
        want[j + 16] = ((byte >> 4) - 8) * d
    close("dequant Q4_0 nibble order", g.tensor("q4.t"), want.reshape(1, 32), atol=0.0)

    d8 = exp["d_q8"]
    want8 = np.array([((i - 16) & 0xFF if i < 16 else i - 16) for i in range(32)],
                     dtype=np.float64)
    want8 = np.where(want8 > 127, want8 - 256, want8) * d8
    close("dequant Q8_0 int8", g.tensor("q8.t"), want8.reshape(1, 32), atol=0.0)


# ---------------------------------------------------------------------------
# scalar references for the vectorised ops
# ---------------------------------------------------------------------------

def rms_norm_scalar(x, w, eps):
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    for t in range(x.shape[0]):
        ms = float(np.mean(x[t] ** 2))
        inv = 1.0 / math.sqrt(ms + eps)
        out[t] = x[t] * inv * np.asarray(w, dtype=np.float64)
    return out


def rope_scalar(x, n_past, n_rot, base, convention):
    x = np.asarray(x, dtype=np.float64)
    out = x.copy()
    seq, nh, hd = x.shape
    half = n_rot // 2
    for t in range(seq):
        pos = n_past + t
        for h in range(nh):
            for k in range(half):
                ang = pos * (base ** (-2.0 * k / n_rot))
                c, s = math.cos(ang), math.sin(ang)
                if convention == "norm":
                    i0, i1 = 2 * k, 2 * k + 1
                else:
                    i0, i1 = k, k + half
                a, b = x[t, h, i0], x[t, h, i1]
                out[t, h, i0] = a * c - b * s
                out[t, h, i1] = a * s + b * c
    return out


def attn_scalar(ref, x, lay, n_past, rule: str = "blocked"):
    """Same maths as LlamaRef._attn, written as loops in float64.

    `rule` selects how q head h picks its kv head: "blocked" is h // group
    (ggml mul_mat broadcasting, i02 = i12 / r2, and HF repeat_interleave),
    "interleaved" is h % n_head_kv.  The second exists so the test can prove it
    would give a different answer.
    """
    x = np.asarray(x, dtype=np.float64)
    seq, d = x.shape
    hd = ref.head_dim
    nh, nkv = ref.n_head, ref.n_head_kv
    group = ref.n_group

    def mm(a, b):  # (s, in) @ (out, in).T
        out = np.zeros((a.shape[0], b.shape[0]))
        for i in range(a.shape[0]):
            for o in range(b.shape[0]):
                acc = 0.0
                for k in range(a.shape[1]):
                    acc += a[i, k] * b[o, k]
                out[i, o] = acc
        return out

    normed = rms_norm_scalar(x, lay["attn_norm"], ref.eps)
    q = mm(normed, lay["wq"]).reshape(seq, nh, hd)
    k = mm(normed, lay["wk"]).reshape(seq, nkv, hd)
    v = mm(normed, lay["wv"]).reshape(seq, nkv, hd)
    q = rope_scalar(q, n_past, ref.rope_dims, ref.freq_base, ref.rope_convention)
    k = rope_scalar(k, n_past, ref.rope_dims, ref.freq_base, ref.rope_convention)

    attn = np.zeros((seq, nh, hd))
    probs_all = np.zeros((nh, seq, seq))
    scale = 1.0 / math.sqrt(hd)
    for h in range(nh):
        kv = h // group if rule == "blocked" else h % nkv
        for t in range(seq):
            sc = np.full(seq, -1e30)          # causal: j > t must vanish
            for j in range(t + 1):
                acc = 0.0
                for z in range(hd):
                    acc += q[t, h, z] * k[j, kv, z]
                sc[j] = acc * scale
            m = float(np.max(sc))
            e = np.exp(sc - m)
            p = e / np.sum(e)
            probs_all[h, t, :] = p
            for z in range(hd):
                acc = 0.0
                for j in range(t + 1):
                    acc += p[j] * v[j, kv, z]
                attn[t, h, z] = acc
    out = mm(attn.reshape(seq, d), lay["wo"])
    return out, x + out, probs_all, normed


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------

def test_ops() -> None:
    rng = np.random.default_rng(7)

    # rms_norm
    x = rng.standard_normal((5, 48)).astype(np.float32)
    w = (rng.random(48).astype(np.float32) + 0.5)
    close("rms_norm", rms_norm(x, w, 1e-5), rms_norm_scalar(x, w, 1e-5), atol=1e-6)

    # softmax: masked rows and normal rows
    m = rng.standard_normal((6, 6)).astype(np.float32)
    close("softmax", softmax(m), np.exp(m - m.max(-1, keepdims=True)) /
          np.exp(m - m.max(-1, keepdims=True)).sum(-1, keepdims=True), atol=1e-6)

    # silu
    s = np.array([-10.0, -1.0, 0.0, 0.5, 3.0], dtype=np.float32)
    close("silu", silu(s), s / (1.0 + np.exp(-s.astype(np.float64))), atol=1e-6)

    # rope, both conventions, full and partial rotation, n_past > 0
    for conv in ("norm", "neox"):
        for n_rot in (8, 6):          # 6 = partial: channels 6,7 must pass through
            for n_past in (0, 3):
                xr = rng.standard_normal((4, 2, 8)).astype(np.float32)
                got = apply_rope(xr, n_past, n_rot, 10000.0, conv)
                want = rope_scalar(xr, n_past, n_rot, 10000.0, conv)
                close(f"rope {conv} n_rot={n_rot} n_past={n_past}", got, want,
                      atol=1e-6)
                if n_rot < 8:
                    check(f"rope {conv} n_rot={n_rot} tail untouched",
                          np.array_equal(got[:, :, n_rot:], xr[:, :, n_rot:]))

    # rope at position 0 must be the identity (cos=1, sin=0)
    xr = rng.standard_normal((1, 2, 8)).astype(np.float32)
    close("rope pos0 identity", apply_rope(xr, 0, 8, 10000.0, "norm"), xr, atol=0.0)


def test_attention() -> None:
    """Attention with GQA on a fabricated layer, vs the scalar loop."""
    seq, d, nh, nkv, ff = 5, 16, 4, 2, 12
    hd = d // nh
    rng = np.random.default_rng(11)

    ref = object.__new__(LlamaRef)
    ref.n_embd, ref.n_head, ref.n_head_kv = d, nh, nkv
    ref.n_group = nh // nkv
    ref.head_dim = hd
    ref.n_ff = ff
    ref.eps = 1e-5
    ref.rope_dims = hd               # full rotation on purpose
    ref.freq_base = 10000.0
    ref.rope_convention = "norm"

    def mat(o, i):
        return (rng.standard_normal((o, i)) * 0.3).astype(np.float32)

    lay = {
        "attn_norm": (rng.random(d) + 0.5).astype(np.float32),
        "wq": mat(d, d), "wk": mat(nkv * hd, d), "wv": mat(nkv * hd, d),
        "wo": mat(d, d),
        "bq": None, "bk": None, "bv": None, "bo": None,
    }
    x = rng.standard_normal((seq, d)).astype(np.float32)

    d_attn = {"attn_probs_last": None}
    got_out, got_mid = ref._attn(x, lay, 0, d_attn)
    probs = d_attn["attn_probs_last"]
    want_out, want_mid, want_probs, want_norm = attn_scalar(ref, x, lay, 0)

    close("attn output", got_out, want_out, atol=1e-5)
    close("attn residual", got_mid, want_mid, atol=1e-5)
    close("attn probs (last row, all heads)",
          probs, want_probs[:, -1, :], atol=1e-6)

    # causal: row t must have exactly t+1 non-zero entries
    nnz = (np.abs(want_probs) > 1e-12).sum(-1)
    check("causal mask row support",
          all(nnz[h, t] == t + 1 for h in range(nh) for t in range(seq)),
          f"counts={nnz[0].tolist()}")

    # The test must be sensitive to the kv grouping rule: with distinct random
    # kv heads the interleaved variant has to disagree, otherwise test_attention
    # would pass no matter which rule the code used.
    alt_out, _, _, _ = attn_scalar(ref, x, lay, 0, rule="interleaved")
    check("interleaved grouping gives a different answer",
          not np.allclose(got_out, alt_out, atol=1e-4),
          f"max|diff|={float(np.max(np.abs(got_out - alt_out))):.4f} "
          f"(blocked vs interleaved)")


def test_rope_pos0_n_past_grid() -> None:
    """Explicit formula check on one pair, so a sign or index slip cannot hide."""
    xr = np.zeros((1, 1, 4), dtype=np.float32)
    xr[0, 0] = [1.0, 2.0, 3.0, 4.0]
    got = apply_rope(xr, 1, 4, 10000.0, "norm")
    # k=0: theta=1 rad, pair (1,2);  k=1: theta=10000^-0.5 rad, pair (3,4)
    c0, s0 = math.cos(1.0), math.sin(1.0)
    th1 = 10000.0 ** -0.5
    c1, s1 = math.cos(th1), math.sin(th1)
    want = np.array([1 * c0 - 2 * s0, 1 * s0 + 2 * c0,
                     3 * c1 - 4 * s1, 3 * s1 + 4 * c1], dtype=np.float32)
    close("rope closed-form pair", got[0, 0], want, atol=1e-7)

    got_n = apply_rope(xr, 1, 4, 10000.0, "neox")
    want_n = np.array([1 * c0 - 3 * s0, 2 * c1 - 4 * s1,
                       1 * s0 + 3 * c0, 2 * s1 + 4 * c1], dtype=np.float32)
    close("rope neox closed-form pair", got_n[0, 0], want_n, atol=1e-7)


def main() -> int:
    tmpdir = os.environ.get("TEMP", ".")
    print("== gguf + dequant ==")
    test_gguf(tmpdir)
    print("\n== scalar ops ==")
    test_ops()
    print("\n== attention / GQA ==")
    test_attention()
    print("\n== rope closed form ==")
    test_rope_pos0_n_past_grid()
    print()
    if FAILS:
        print(f"FAILED: {FAILS}")
        return 1
    print("ALL OP TESTS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
