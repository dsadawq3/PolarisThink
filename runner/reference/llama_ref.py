"""Independent float32 numpy forward pass for GGUF llama models.

Semantics are llama.cpp's, not HuggingFace's, because the file stores GGUF
weights (Q/K already permuted by the converter).  Every choice below is written
down in SPEC.md; the two that people get wrong most often are marked here:

1. RoPE convention.  llama.cpp maps LLM_ARCH_LLAMA to GGML_ROPE_TYPE_NORM
   (`llama_model_rope_type`), and rope_norm rotates *pairs of consecutive*
   head values, not the two halves:

       for k in 0 .. n_rot/2-1:
           theta = pos * freq_base ** (-2k / n_rot)
           (x[2k], x[2k+1]) -> ( x[2k]*cos - x[2k+1]*sin,
                                 x[2k]*sin + x[2k+1]*cos )

   HuggingFace's LlamaRotaryEmbedding does the rotate-half variant on the
   *unpermuted* HF weights; the GGUF converter applies
   `LlamaModel.permute()` to q_proj/k_proj, which turns one into the other.
   Using rotate-half on GGUF weights is therefore wrong, which is why `neox`
   exists here only as a switch to demonstrate that it is wrong.

2. eps goes *inside* the sqrt: x / sqrt(mean(x^2) + eps), not + eps outside.

Anything not needed by the llama architecture (bias tensors, MoE, GQA>1 in this
file, partial rope) is still implemented where the architecture allows it, so
the GPU side has a reference for the general case too.
"""

from __future__ import annotations

import math

import numpy as np

from gguf_ref import GGUF


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    """llama.cpp ggml_rms_norm_f32, rows along the last axis, fp32."""
    x = x.astype(np.float32, copy=False)
    ms = np.mean(x * x, axis=-1, keepdims=True)          # fp32 accumulate
    inv = np.float32(1.0) / np.sqrt(ms + np.float32(eps))
    return (x * inv) * weight.astype(np.float32, copy=False)


def softmax(x: np.ndarray) -> np.ndarray:
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=-1, keepdims=True)


def silu(x: np.ndarray) -> np.ndarray:
    """ggml_silu_f32 == x / (1 + exp(-x)), computed in fp32."""
    return x / (np.float32(1.0) + np.exp(-x.astype(np.float32)))


def rope_freqs(n_rot: int, base: float) -> np.ndarray:
    """theta_i multipliers: base ** (-2k/n_rot), k = 0 .. n_rot/2-1."""
    k = np.arange(0, n_rot, 2, dtype=np.float64)
    return (1.0 / np.power(float(base), k / float(n_rot))).astype(np.float32)


def apply_rope(x: np.ndarray, n_past: int, n_rot: int, base: float,
               convention: str) -> np.ndarray:
    """Rotate the leading `n_rot` channels of every head of x.

    x: (seq, n_head, head_dim) fp32.  Positions are absolute: token i of the
    chunk sits at position n_past + i.  Channels >= n_rot are copied through,
    which is the partial-rotation path the Rust side needs.
    """
    seq, n_head, head_dim = x.shape
    if n_rot > head_dim:
        raise ValueError(f"rope dims {n_rot} > head_dim {head_dim}")
    if n_rot == 0:
        return x
    out = x.copy()
    freqs = rope_freqs(n_rot, base)                       # (n_rot/2,)
    pos = np.arange(n_past, n_past + seq, dtype=np.float32)  # (seq,)
    ang = pos[:, None] * freqs[None, :]                   # (seq, n_rot/2)
    cos = np.cos(ang).astype(np.float32)[:, None, :]      # (seq, 1, n_rot/2)
    sin = np.sin(ang).astype(np.float32)[:, None, :]

    if convention == "norm":
        # rope_norm: pairs (2k, 2k+1), i.e. GPT-J interleaved.  This is what
        # llama.cpp uses for LLM_ARCH_LLAMA and what GGUF weights expect.
        xr = x[:, :, 0:n_rot:2]                           # (seq, nh, n_rot/2)
        xi = x[:, :, 1:n_rot:2]
        out[:, :, 0:n_rot:2] = xr * cos - xi * sin
        out[:, :, 1:n_rot:2] = xr * sin + xi * cos
    elif convention == "neox":
        # rope_neox: pairs (k, k + n_rot/2), i.e. rotate-half.  Kept only to
        # prove it is the wrong branch for a GGUF llama file.
        h = n_rot // 2
        xr = x[:, :, 0:h]
        xi = x[:, :, h:n_rot]
        out[:, :, 0:h] = xr * cos - xi * sin
        out[:, :, h:n_rot] = xr * sin + xi * cos
    else:
        raise ValueError(f"unknown rope convention {convention!r}")
    return out


class LlamaRef:
    """Everything the graph needs, dequantised once to fp32 at load time."""

    def __init__(self, path: str, rope_convention: str = "norm"):
        self.path = path
        self.g = GGUF(path)
        arch = self.g.arch()
        if arch != "llama":
            raise ValueError(f"this reference only implements arch llama, file says {arch!r}")
        h = self.g.hparam

        self.n_embd = int(h("embedding_length"))
        self.n_layer = int(h("block_count"))
        self.n_head = int(h("attention.head_count"))
        self.n_ff = int(h("feed_forward_length"))
        self.n_ctx = int(h("context_length", 0)) or 0
        eps = h("attention.layer_norm_rms_epsilon", 1e-5)
        self.eps = float(eps)
        self.rope_dims = int(h("rope.dimension_count", self.n_embd // self.n_head))
        self.freq_base = float(h("rope.freq_base", 10000.0))
        # no head_count_kv in this file -> llama.cpp falls back to n_head
        self.n_head_kv = int(h("attention.head_count_kv", self.n_head))
        if self.n_head % self.n_head_kv:
            raise ValueError(f"n_head {self.n_head} not divisible by n_head_kv {self.n_head_kv}")
        self.n_group = self.n_head // self.n_head_kv
        self.head_dim = self.n_embd // self.n_head
        if self.head_dim * self.n_head != self.n_embd:
            raise ValueError(f"n_embd {self.n_embd} not divisible by n_head {self.n_head}")
        if self.rope_dims > self.head_dim:
            raise ValueError(f"rope.dimension_count {self.rope_dims} > head_dim {self.head_dim}")
        self.rope_convention = rope_convention
        self.vocab = self.g.vocab()
        self.n_vocab = len(self.vocab) or self.g.tensor("token_embd.weight").shape[0]

        t = self.g.tensor
        self.w_embd = t("token_embd.weight")              # (n_vocab, n_embd)
        self.w_out = t("output.weight")                   # (n_vocab, n_embd), NOT tied
        self.w_out_norm = t("output_norm.weight").astype(np.float32)   # (n_embd,)
        self.layers = []
        for i in range(self.n_layer):
            p = f"blk.{i}."
            lay = {
                "attn_norm": t(p + "attn_norm.weight").astype(np.float32),
                "wq": t(p + "attn_q.weight"),             # (n_embd, n_embd)
                "wk": t(p + "attn_k.weight"),             # (n_head_kv*hd, n_embd)
                "wv": t(p + "attn_v.weight"),
                "wo": t(p + "attn_output.weight"),
                "ffn_norm": t(p + "ffn_norm.weight").astype(np.float32),
                "w_gate": t(p + "ffn_gate.weight"),       # (n_ff, n_embd)
                "w_up": t(p + "ffn_up.weight"),
                "w_down": t(p + "ffn_down.weight"),       # (n_embd, n_ff)
            }
            # optional bias tensors: absent in this file, supported anyway
            for src, dst in (("attn_q.bias", "bq"), ("attn_k.bias", "bk"),
                             ("attn_v.bias", "bv"), ("attn_output.bias", "bo"),
                             ("ffn_gate.bias", "b_gate"), ("ffn_up.bias", "b_up"),
                             ("ffn_down.bias", "b_down")):
                key = p + src
                lay[dst] = (self.g.tensor(key).astype(np.float32)
                            if key in self.g.tensors else None)
            self._check_shapes(i, lay)
            self.layers.append(lay)

    # ------------------------------------------------------------------

    def _check_shapes(self, i: int, lay: dict) -> None:
        d, hd, ff = self.n_embd, self.n_head_kv * self.head_dim, self.n_ff
        want = {
            "attn_norm": (d,), "wq": (d, d), "wk": (hd, d), "wv": (hd, d),
            "wo": (d, d), "ffn_norm": (d,), "w_gate": (ff, d), "w_up": (ff, d),
            "w_down": (d, ff),
        }
        for k, shape in want.items():
            got = lay[k].shape
            if tuple(got) != shape:
                raise ValueError(f"blk.{i}.{k}: numpy shape {got}, expected {shape}")

    # ------------------------------------------------------------------

    def _attn(self, x: np.ndarray, lay: dict, n_past: int, diag: dict | None):
        """One attention sub-layer on x (seq, n_embd).  Returns (out, x_mid)."""
        seq = x.shape[0]
        d, hd = self.n_embd, self.head_dim

        normed = rms_norm(x, lay["attn_norm"], self.eps)
        q = normed @ lay["wq"].T
        k = normed @ lay["wk"].T
        v = normed @ lay["wv"].T
        if lay["bq"] is not None:
            q += lay["bq"]
        if lay["bk"] is not None:
            k += lay["bk"]
        if lay["bv"] is not None:
            v += lay["bv"]

        q = q.reshape(seq, self.n_head, hd)
        k = k.reshape(seq, self.n_head_kv, hd)
        v = v.reshape(seq, self.n_head_kv, hd)

        q = apply_rope(q, n_past, self.rope_dims, self.freq_base, self.rope_convention)
        k = apply_rope(k, n_past, self.rope_dims, self.freq_base, self.rope_convention)

        # GQA: q head h reads kv head h // n_group
        if self.n_group > 1:
            k = np.repeat(k, self.n_group, axis=1)
            v = np.repeat(v, self.n_group, axis=1)

        scale = np.float32(1.0 / math.sqrt(hd))
        qh = q.transpose(1, 0, 2)                          # (nh, seq, hd)
        kh = k.transpose(1, 0, 2)
        vh = v.transpose(1, 0, 2)
        scores = np.matmul(qh, kh.transpose(0, 2, 1)) * scale   # (nh, seq, seq)

        mask = np.triu(np.ones((seq, seq), dtype=bool), k=1)
        scores = np.where(mask[None, :, :], np.float32(-np.inf), scores)
        probs = softmax(scores)

        attn = np.matmul(probs, vh)                        # (nh, seq, hd)
        attn = attn.transpose(1, 0, 2).reshape(seq, d)
        out = attn @ lay["wo"].T
        if lay["bo"] is not None:
            out += lay["bo"]
        x_mid = x + out

        if diag is not None:
            last = seq - 1
            diag["attn_norm_vec"] = normed[last].copy()
            diag["q_head0_last"] = q[last, 0, :].copy()
            diag["k_head0_last"] = k[last, 0, :].copy()
            diag["attn_out_last"] = attn[last].copy()
            diag["attn_norm_l2"] = float(np.linalg.norm(normed[last]))
            diag["q_l2"] = float(np.linalg.norm(q[last]))
            diag["k_l2"] = float(np.linalg.norm(k[last]))
            diag["v_l2"] = float(np.linalg.norm(v[last]))
            diag["attn_scores_max"] = float(np.max(scores[:, last, :]))
            diag["attn_probs_last"] = probs[:, last, :].astype(np.float32)
            diag["attn_out_l2"] = float(np.linalg.norm(attn[last]))
            diag["attn_proj_l2"] = float(np.linalg.norm(out[last]))
            diag["x_mid_l2"] = float(np.linalg.norm(x_mid[last]))
        return out, x_mid

    def forward(self, tokens: list[int], keep_intermediates: bool = True):
        """Run a full causal pass.  Returns (logits (seq, n_vocab), diag dict)."""
        toks = np.asarray(tokens, dtype=np.int64)
        if toks.ndim != 1 or toks.size == 0:
            raise ValueError("tokens must be a non-empty 1-D sequence")
        if toks.min() < 0 or toks.max() >= self.n_vocab:
            raise ValueError(f"token id out of range 0..{self.n_vocab - 1}: "
                             f"{int(toks.min())}..{int(toks.max())}")
        if self.n_ctx and toks.size > self.n_ctx:
            raise ValueError(f"{toks.size} tokens exceed n_ctx {self.n_ctx}")
        seq = int(toks.size)

        x = self.w_embd[toks]                              # (seq, n_embd)
        diag: dict = {"n_tokens": seq}
        layer_diags = []

        for i, lay in enumerate(self.layers):
            d_attn = {} if keep_intermediates else None
            if keep_intermediates and i == 0:
                d_attn["x_in_last"] = x[-1].copy()
            attn_out, x_mid = self._attn(x, lay, 0, d_attn)
            x = x_mid

            normed = rms_norm(x, lay["ffn_norm"], self.eps)
            gate = normed @ lay["w_gate"].T
            up = normed @ lay["w_up"].T
            if lay["b_gate"] is not None:
                gate += lay["b_gate"]
            if lay["b_up"] is not None:
                up += lay["b_up"]
            act = silu(gate) * up
            down = act @ lay["w_down"].T
            if lay["b_down"] is not None:
                down += lay["b_down"]
            x = x + down

            if d_attn is not None:
                last = seq - 1
                d_attn["ffn_norm_l2"] = float(np.linalg.norm(normed[last]))
                d_attn["gate_l2"] = float(np.linalg.norm(gate[last]))
                d_attn["up_l2"] = float(np.linalg.norm(up[last]))
                d_attn["swiglu_l2"] = float(np.linalg.norm(act[last]))
                d_attn["ffn_down_l2"] = float(np.linalg.norm(down[last]))
                d_attn["x_out_l2"] = float(np.linalg.norm(x[last]))
                d_attn["x_out_absmax"] = float(np.max(np.abs(x[last])))
                layer_diags.append(d_attn)

        final = rms_norm(x, self.w_out_norm, self.eps)
        logits = final @ self.w_out.T                      # (seq, n_vocab)

        if keep_intermediates:
            diag["embd_l2_first"] = float(np.linalg.norm(self.w_embd[toks[0]]))
            diag["embd_l2_last"] = float(np.linalg.norm(self.w_embd[toks[-1]]))
            diag["layers"] = layer_diags
            diag["final_norm_l2"] = float(np.linalg.norm(final[-1]))
            diag["final_norm_absmax"] = float(np.max(np.abs(final[-1])))
            diag["logits_absmax"] = float(np.max(np.abs(logits[-1])))
            diag["logits_mean"] = float(np.mean(logits[-1]))
        return logits.astype(np.float32), diag
