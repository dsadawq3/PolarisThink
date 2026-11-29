# Reference semantics for `stories15M-q4_0.gguf`

Everything the GPU graph must reproduce, written so that a disagreement can be
resolved by looking at one number instead of guessing. Produced by an
independent numpy implementation (`gguf_ref.py`, `llama_ref.py`) that shares no
code with the Rust reader in `runner/src/gguf`; when the two disagree, the
disagreement is the finding.

## 1. Model as read from metadata

```
general.architecture                     llama
general.alignment                        32
general.quantization_version             2
general.file_type                        2            (mostly Q4_0)
llama.context_length                     128
llama.embedding_length                   288          n_embd
llama.feed_forward_length                768          n_ff
llama.block_count                        6
llama.attention.head_count               6            n_head
llama.attention.head_count_kv            (absent)     -> n_head, so no GQA here
llama.attention.layer_norm_rms_epsilon   9.999999747378752e-06   (f32 nearest to 1e-5)
llama.rope.dimension_count               48
llama.rope.freq_base                     (absent)     -> 10000.0 (llama.cpp default for llama)
tokenizer.ggml.model                     llama        (sentencepiece; "▁" is U+2581)
tokenizer.ggml.bos_token_id              1
tokenizer.ggml.eos_token_id              2
```

Derived: `head_dim = n_embd / n_head = 48`, which equals
`rope.dimension_count`, so this file uses full width rotation. The loader keeps
partial rotation (dim < head_dim) as a first class case because the Rust graph
will meet it on other models.

Container facts, for diffing against the Rust reader (both must agree to the
byte):

```
file size              0x12318e0   19077344 bytes
tensor data start      0xb1860     727136 bytes, 32 byte aligned
header (metadata + tensor table) ends at byte 727132, so there are exactly
                       4 bytes of zero padding before the payloads
tensor payloads        21, contiguous, no gaps, last ends at EOF
```

## 2. Tensor inventory

GGML dim order is ne0 first, and ne0 is the contiguous (fastest) axis. Every
2-D weight is stored as `ne1` rows of `ne0` values, so the numpy view is
`payload.reshape(ne1, ne0)` and the matmul is `x @ W.T` with `x` of length ne0.
For every weight matrix ne0 is the input dimension and ne1 the output dimension;
for the embedding ne1 is the vocabulary.

```
name                        ggml dims      type    numpy shape     bytes     payload offset
token_embd.weight           (288, 32000)   Q4_0    (32000, 288)   5184000   0x00000000
output_norm.weight          (288,)         F32     (288,)            1152   0x004f1a00
output.weight               (288, 32000)   Q8_0    (32000, 288)   9792000   0x004f1e80
blk.i.attn_q.weight         (288, 288)     Q4_0    (288, 288)       46656   0x00e48880 (i=0, see the list below)
blk.i.attn_k.weight         (288, 288)     Q4_0    (288, 288)       46656
blk.i.attn_v.weight         (288, 288)     Q4_0    (288, 288)       46656
blk.i.attn_output.weight    (288, 288)     Q4_0    (288, 288)       46656
blk.i.attn_norm.weight      (288,)         F32     (288,)            1152
blk.i.ffn_gate.weight       (288, 768)     Q4_0    (768, 288)      124416
blk.i.ffn_down.weight       (768, 288)     Q4_0    (288, 768)      124416
blk.i.ffn_up.weight         (288, 768)     Q4_0    (768, 288)      124416
blk.i.ffn_norm.weight       (288,)         F32     (288,)            1152
```

Note the asymmetry that breaks naive loaders: `ffn_gate` and `ffn_up` have
ggml dims (288, 768) while `ffn_down` has (768, 288). In both cases ne0 is the
reduction dimension (288 = n_embd for gate/up, 768 = n_ff for down), so the
numpy view is (out, in) every time. There are no bias tensors at all, and no
`blk.*.attn_k.weight` shrinkage from GQA.

Per layer payload offsets in file order, from the parser (use these to check
the Rust tensor table without re-deriving anything):

```
blk.0.attn_q 0x00e48880   blk.0.attn_k 0x00e53ec0   blk.0.attn_v 0x00e5f500
blk.0.attn_output 0x00e6ab40   blk.0.attn_norm 0x00e76180
blk.0.ffn_gate 0x00e76600      blk.0.ffn_down 0x00e94c00   blk.0.ffn_up 0x00eb3200
blk.0.ffn_norm 0x00ed1800
blk.1.attn_q 0x00ed1c80   blk.1.attn_k 0x00edd2c0   blk.1.attn_v 0x00ee8900
blk.1.attn_output 0x00ef3f40   blk.1.attn_norm 0x00eff580
blk.1.ffn_gate 0x00effa00      blk.1.ffn_down 0x00f1e000   blk.1.ffn_up 0x00f3c600
blk.1.ffn_norm 0x00f5ac00
blk.2.attn_q 0x00f5b080   blk.2.attn_k 0x00f666c0   blk.2.attn_v 0x00f71d00
blk.2.attn_output 0x00f7d340   blk.2.attn_norm 0x00f88980
blk.2.ffn_gate 0x00f88e00      blk.2.ffn_down 0x00fa7400   blk.2.ffn_up 0x00fc5a00
blk.2.ffn_norm 0x00fe4000
blk.3.attn_q 0x00fe4480   blk.3.attn_k 0x00fefac0   blk.3.attn_v 0x00ffb100
blk.3.attn_output 0x01006740   blk.3.attn_norm 0x01011d80
blk.3.ffn_gate 0x01012200      blk.3.ffn_down 0x01030800   blk.3.ffn_up 0x0104ee00
blk.3.ffn_norm 0x0106d400
blk.4.attn_q 0x0106d880   blk.4.attn_k 0x01078ec0   blk.4.attn_v 0x01084500
blk.4.attn_output 0x0108fb40   blk.4.attn_norm 0x0109b180
blk.4.ffn_gate 0x0109b600      blk.4.ffn_down 0x010b9c00   blk.4.ffn_up 0x010d8200
blk.4.ffn_norm 0x010f6800
blk.5.attn_q 0x010f6c80   blk.5.attn_k 0x011022c0   blk.5.attn_v 0x0110d900
blk.5.attn_output 0x01118f40   blk.5.attn_norm 0x01124580
blk.5.ffn_gate 0x01124a00      blk.5.ffn_down 0x01143000   blk.5.ffn_up 0x01161600
blk.5.ffn_norm 0x0117fc00
```

## 3. Dequantisation

`Q4_0` block is 18 bytes holding 32 weights: fp16 `d`, then 16 bytes of packed
nibbles. The low nibble of `qs[j]` is weight `j`, the high nibble is weight
`j + 16`:

```
y[j]      = ((qs[j] & 0x0F) - 8) * d
y[j + 16] = ((qs[j] >>   4) - 8) * d
```

`Q8_0` block is 34 bytes: fp16 `d`, then 32 int8 values, `y[j] = qs[j] * d`.
`F32` is plain little-endian float32. fp16 to fp32 is exact, and quant
dequantisation involves no accumulation, so dequantised values are bit exact
everywhere. A mismatch in `token_embd.weight[0]` is therefore always a bug, not
a tolerance question. Every row length here is a multiple of 32 (288, 768,
32000), so no padding inside rows.

## 4. Forward pass, in the order the graph must execute it

Positions are absolute and start at 0 for the first token of the sequence.

```
x = token_embd.weight[token]                        # (seq, 288), fp32

for i in 0 .. 5:
    h  = rms_norm(x, blk.i.attn_norm.weight)        # pre-norm
    q  = h @ blk.i.attn_q.weight.T                  # (seq, 288)
    k  = h @ blk.i.attn_k.weight.T
    v  = h @ blk.i.attn_v.weight.T
    q, k = rope(q, rope(k))                         # 48 of 48 channels per head
    a  = causal_softmax_attention(q, k, v)          # per head, (seq, 48) each
    x  = x + a @ blk.i.attn_output.weight.T         # residual

    h  = rms_norm(x, blk.i.ffn_norm.weight)
    g  = h @ blk.i.ffn_gate.weight.T                # (seq, 768)
    u  = h @ blk.i.ffn_up.weight.T
    x  = x + (silu(g) * u) @ blk.i.ffn_down.weight.T   # residual

xn     = rms_norm(x, output_norm.weight)
logits = xn @ output.weight.T                       # (seq, 32000)
```

Norm placement is pre-norm: one norm before attention, one before the FFN, and
one final norm before the LM head. Nothing is normalised after a residual add.

RMSNorm, with eps added inside the square root and applied per token vector:

```
rms_norm(x, w) = x / sqrt(mean(x*x) + eps) * w      # mean over the 288 channels
```

FFN activation is SwiGLU with `silu(g) * u`, where `silu(z) = z / (1 + exp(-z))`;
the gate branch is the one that gets the activation, `up` is linear.

Attention, per head `hd = 48` channels:

```
score[t][j] = (q[t] . k[j]) * 1 / sqrt(48)          # 0.14433756729740643
score[t][j] = -inf                                  # for j > t (causal)
p[t]        = softmax_fp32(score[t])
attn[t]     = sum_j p[t][j] * v[j]
```

Softmax is fp32 with the max subtracted. Masked positions are excluded, not
merely zeroed after the fact (exp(0) inside a softmax is 1, which silently
leaks future tokens; `test_ops.py` has a test for exactly this).

GQA, not used by this file but required by the Rust path: q head `h` reads kv
head `h / (n_head / n_head_kv)` (integer division, blocked grouping). That is
what ggml does in `mul_mat` when `ne12 % ne02 == 0` (`i02 = i12 / r2`) and what
HF does with `repeat_interleave`. It is not `h % n_head_kv`. The two rules give
measurably different logits and `test_ops.py` asserts the implementation uses
the blocked one.

## 5. RoPE, the exact formula and the convention

For pair index `k = 0 .. n_rot/2 - 1`, with `n_rot = rope.dimension_count = 48`,
`base = 10000`, and `pos` the absolute token position:

```
theta_k = pos * base ^ (-2k / n_rot)

x0 = x[2k]        x1 = x[2k+1]                 # norm / interleaved pairing
x0' = x0*cos(theta_k) - x1*sin(theta_k)
x1' = x0*sin(theta_k) + x1*cos(theta_k)
```

Channels `>= n_rot` are copied through untouched, which is the partial
rotation path (`n_rot = 6` of a head_dim of 8 is covered by tests).

Convention used: interleaved pairs of consecutive channels, which llama.cpp
calls `GGML_ROPE_TYPE_NORM` and selects for `LLM_ARCH_LLAMA`
(`rope_neox == false`, the `rope_norm` kernel, `ggml_compute_forward_rope_f32`
non-neox branch). It is NOT the rotate-half form
`[-x2, x1]`/`(k, k + n_rot/2)` that HuggingFace's Llama applies to its own
weights. Both statements are true because `convert_hf_to_gguf.py` permutes
`q_proj` and `k_proj` (`LlamaModel.permute`) when writing the GGUF, and
interleaved-on-permuted-weights is algebraically the same function as
rotate-half-on-HF-weights. The file on disk is GGUF, so interleaved is correct
for it, and rotate-half applied to GGUF weights is wrong.

Evidence, not authority. `selfcheck.py` builds a 25 token natural sentence
(`Once upon a time, there was a little girl who lived with her mother and
father in a small house near the forest .`, ids
`9038,2501,263,931,1919,727,471,263,2217,7826,1058,10600,411,902,5637,322,4783,297,263,2319,3699,2978,278,13569,869`)
and measures teacher forced NLL under both pairings:

```
interleaved (norm)  NLL 3.0216
rotate-half (neox)  NLL 4.5372      (+1.5156 nats, 4.6x perplexity)
uniform baseline    NLL 10.3735
```

Greedy 24 token continuations from BOS agree: `norm` gives
`" Once upon a time, there was a little girl named Lily. She loved to play outside and explore the world around"`,
`neox` gives
`" Once upon a time, there was a big bear named Benny was a very big bear who was a happy. He"`,
which is broken English. Both conventions still produce word-like text because
this 15M model is heavily memorised, so coherence alone is not the evidence;
the NLL gap is.

## 6. LM head

Not tied. `output.weight` exists as its own Q8_0 tensor (32000, 288) with
different bytes from `token_embd.weight` (Q4_0), and there is a separate
`output_norm.weight`. `token_embd.weightT @ xn` is not a valid substitution and
will not match this reference.

## 7. Reference run and how to compare

```
python run_reference.py --model ../models/stories15M-q4_0.gguf \
    --tokens "1,15043,29892,756,349,486" --out expected.json
```

Sequence: `<s> ▁Hello , ▁has ▁P xt`, every id below 32000 (`15043` is `▁Hello`,
`29892` is `,`, `756` is `▁has`, `349` is `▁P`, `486` is `xt`, so the sequence
reads "Hello, has Pxt"). It is a deliberately arbitrary prefix; it exercises
6 positions, 6 layers and the full 32000 wide head, and it is short enough to
keep `expected.json` at 432301 bytes. Nothing about the result depends on the
text making sense.

`expected.json` carries `logits_last` for position 5, `top10` with token text,
and `intermediates`: per layer the L2 norm of the last position after every
stage (`attn_norm_l2`, `q_l2`, `k_l2`, `v_l2`, `attn_scores_max`,
`attn_out_l2`, `attn_proj_l2`, `x_mid_l2`, `ffn_norm_l2`, `gate_l2`, `up_l2`,
`swiglu_l2`, `ffn_down_l2`, `x_out_l2`, `x_out_absmax`), plus the full layer 0
vectors (`attn_in_last`, `attn_norm_last`, `q_head0_last`, `k_head0_last`,
`attn_out_last`, 288 or 48 floats each, and the 6x6 `attn_probs_last`). Bisect
in that order: the first stage whose L2 diverges is the broken kernel. All
floats are rounded to 6 decimals; two runs are byte identical
(sha256 of `expected.json` = `5953b905f002fac84df6dad36f5f148519da488a9a912f1b4b384dacfd97b04c`,
printed by `selfcheck.py` on every run), so a byte diff against the file is a
valid check on its own.

Tolerances for GPU comparison, given fp32 accumulation order differences:

```
dequantised weights      bit exact            any difference is a bug
layer L2 norms           rel 1e-3
logits                   abs 5e-3 on values up to 10.6
top10 ids                must match exactly, in order
causal prefix invariance max |diff| 2.5e-05     (measured, fp32 matmul reorder)
```

`expected.json` records the reference values for these vectors:
`layer0.attn_norm_last` l2 = 19.356798, `layer0.attn_probs_last` row 5 is the
distribution over 6 positions, `final_norm_l2` = 115.080467,
`logits_absmax` = 10.594180, `logits_mean` = -2.322504.

## 8. Judgement calls and quirks

`head_count_kv` is absent from the metadata and llama.cpp falls back to
`n_head`, so kv head count 6 is an inference from a default, not a value in the
file. If a future file has the key, the loader must use it.

`rope.freq_base` is also absent, so 10000.0 is llama.cpp's default for arch
llama rather than a stored number. Values other than 10000 will change logits
immediately, which makes this an easy thing to get silently wrong on other
models.

`output.weight` rows 2, 3 and 4 are byte identical in this file (norm
0.7890545), and several other logits land on the same value; 15048 distinct
values across 32000 logits. That is the model, not a dequant bug: with
`output.weight` rows equal, their logits must be equal.

The tokenizer's `scores` array contains `-1000000000` at one position; it is
irrelevant to inference and only matters for the sampling/tokenizer layer.
