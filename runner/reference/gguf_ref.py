"""Minimal, dependency-free GGUF v2/v3 reader (struct + numpy only).

This is a deliberately independent implementation of the container format: it
shares no code with the Rust reader in `runner/src/gguf`, so a disagreement in
tensor offsets here is a real finding, not a shared bug.

What is implemented
-------------------
* header: magic "GGUF", version, tensor_count, metadata_kv_count
* metadata: every GGUF value type, including arrays of any element type
* tensor table: name, n_dims, dims (in GGML order, ne[0] first), ggml_type,
  absolute file offset of the payload
* dequantisation to float32: F32, F16, Q4_0, Q8_0 (the three types this model
  uses are F32/Q4_0/Q8_0; F16 is cheap and on the same code path)

Deliberately NOT implemented: quants the model does not use (Q4_1..Q6_K, iq*),
mmap, and any tokenizer logic beyond reading the vocab array. Anything unknown
raises instead of silently returning garbage.

GGML type ids (ggml.h):
    0 F32    1 F16    2 Q4_0   3 Q4_1   6 Q5_0   7 Q5_1   8 Q8_0   9 Q8_1
    10 Q2_K 11 Q3_K 12 Q4_K  13 Q5_K  14 Q6_K  15 Q8_K  ...  30 BF16

Block layouts (ggml-quants.h), all little-endian:
    Q4_0: fp16 d, uint8 qs[16]   -> 18 bytes / 32 weights
          y[j]      = ((qs[j] & 0x0F) - 8) * d      for j <  16
          y[j + 16] = ((qs[j] >>   4) - 8) * d      for j <  16
    Q8_0: fp16 d, int8  qs[32]   -> 34 bytes / 32 weights
          y[j] = qs[j] * d
"""

from __future__ import annotations

import struct
import sys

import numpy as np

GGUF_MAGIC = 0x46554747  # b"GGUF" read as little-endian u32

# ggml_tensor_type
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q4_1 = 3
GGML_TYPE_Q5_0 = 6
GGML_TYPE_Q5_1 = 7
GGML_TYPE_Q8_0 = 8

TYPE_NAMES = {
    GGML_TYPE_F32: "F32",
    GGML_TYPE_F16: "F16",
    GGML_TYPE_Q4_0: "Q4_0",
    GGML_TYPE_Q4_1: "Q4_1",
    GGML_TYPE_Q5_0: "Q5_0",
    GGML_TYPE_Q5_1: "Q5_1",
    GGML_TYPE_Q8_0: "Q8_0",
}

# bytes occupied by one block of 32 weights, or 0 when unsupported here
BLOCK_BYTES = {
    GGML_TYPE_F32: 4 * 32,
    GGML_TYPE_F16: 2 * 32,
    GGML_TYPE_Q4_0: 18,
    GGML_TYPE_Q8_0: 34,
}

# metadata value type ids (enum gguf_meta_value_type)
(GGUF_UINT8, GGUF_INT8, GGUF_UINT16, GGUF_INT16, GGUF_UINT32, GGUF_INT32,
 GGUF_FLOAT32, GGUF_BOOL, GGUF_STRING, GGUF_ARRAY, GGUF_UINT64, GGUF_INT64,
 GGUF_FLOAT64) = range(13)

_SCALAR_FMT = {
    GGUF_UINT8: "<B",
    GGUF_INT8: "<b",
    GGUF_UINT16: "<H",
    GGUF_INT16: "<h",
    GGUF_UINT32: "<I",
    GGUF_INT32: "<i",
    GGUF_FLOAT32: "<f",
    GGUF_BOOL: "<B",
    GGUF_UINT64: "<Q",
    GGUF_INT64: "<q",
    GGUF_FLOAT64: "<d",
}


class GGUFError(RuntimeError):
    pass


class TensorInfo:
    __slots__ = ("name", "dims", "ggml_type", "offset", "size_bytes")

    def __init__(self, name: str, dims: tuple[int, ...], ggml_type: int, offset: int):
        self.name = name
        self.dims = dims
        self.ggml_type = ggml_type
        self.offset = offset
        self.size_bytes = 0

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n

    @property
    def type_name(self) -> str:
        return TYPE_NAMES.get(self.ggml_type, f"type{self.ggml_type}")

    def shape(self) -> tuple[int, ...]:
        """numpy shape: GGML dims reversed (ne[0] is the fastest-varying axis)."""
        return tuple(reversed(self.dims))

    def __repr__(self) -> str:
        return (f"TensorInfo({self.name}, dims={self.dims}, type={self.type_name}, "
                f"offset={self.offset}, bytes={self.size_bytes})")


class GGUF:
    def __init__(self, path: str):
        self.path = path
        with open(path, "rb") as f:
            self._buf = f.read()
        self._buf_len = len(self._buf)
        self.metadata: dict[str, object] = {}
        self.tensors: dict[str, TensorInfo] = {}
        self.version = 0
        self.alignment = 32
        self.data_start = 0
        self._parse()

    # ---- low level -------------------------------------------------------

    def _take(self, n: int, what: str) -> bytes:
        off = self._pos
        if off + n > self._buf_len:
            raise GGUFError(f"truncated file reading {what}: need {n} bytes at {off}, "
                            f"file is {self._buf_len}")
        self._pos = off + n
        return self._buf[off:off + n]

    def _u32(self, what="u32") -> int:
        return struct.unpack("<I", self._take(4, what))[0]

    def _u64(self, what="u64") -> int:
        return struct.unpack("<Q", self._take(8, what))[0]

    def _str(self, what="string") -> str:
        n = self._u64(f"{what} length")
        # gguf_str is not NUL terminated
        return self._take(n, what).decode("utf-8", errors="surrogateescape")

    # ---- parsing ---------------------------------------------------------

    def _parse(self) -> None:
        self._pos = 0
        magic = self._u32("magic")
        if magic != GGUF_MAGIC:
            raise GGUFError(f"bad magic 0x{magic:08x}, expected 0x{GGUF_MAGIC:08x} (GGUF)")
        self.version = self._u32("version")
        if self.version not in (2, 3):
            raise GGUFError(f"unsupported GGUF version {self.version} (want 2 or 3)")
        n_tensors = self._u64("tensor_count")
        n_kv = self._u64("metadata_kv_count")

        for _ in range(n_kv):
            key = self._str("metadata key")
            vtype = self._u32("metadata value type")
            self.metadata[key] = self._read_value(vtype, key)

        raw = {}
        for _ in range(n_tensors):
            name = self._str("tensor name")
            n_dims = self._u32("tensor n_dims")
            if n_dims > 8:
                raise GGUFError(f"tensor {name}: absurd n_dims={n_dims}")
            dims = tuple(self._u64(f"tensor {name} dim {i}") for i in range(n_dims))
            gtype = self._u32("tensor ggml_type")
            off = self._u64("tensor offset")
            if name in raw:
                raise GGUFError(f"duplicate tensor name {name!r}")
            raw[name] = TensorInfo(name, dims, gtype, off)

        align = self.metadata.get("general.alignment", 32)
        if not isinstance(align, int) or align <= 0 or (align & (align - 1)):
            raise GGUFError(f"general.alignment is not a power of two: {align!r}")
        self.alignment = align

        # tensor payload section starts at the aligned end of the tensor infos
        self.data_start = (self._pos + align - 1) // align * align

        for info in raw.values():
            info.size_bytes = self._payload_size(info)
            if self.data_start + info.offset + info.size_bytes > self._buf_len:
                raise GGUFError(
                    f"tensor {info.name}: payload 0x{info.offset:x}+{info.size_bytes} "
                    f"runs past EOF (data_start=0x{self.data_start:x}, "
                    f"file=0x{self._buf_len:x})")
        # no two tensors may overlap; a coarse but decisive cross-check of the
        # tensor table against itself
        spans = sorted((i.offset, i.offset + i.size_bytes, i.name) for i in raw.values())
        for (a0, a1, an), (b0, b1, bn) in zip(spans, spans[1:]):
            if a1 > b0:
                raise GGUFError(f"tensor payload overlap: {an} [0x{a0:x},0x{a1:x}) "
                                f"and {bn} [0x{b0:x},0x{b1:x})")
        self.tensors = raw
        self.tensor_order = list(raw.keys())

    def _payload_size(self, info: TensorInfo) -> int:
        if info.ggml_type not in BLOCK_BYTES:
            raise GGUFError(f"tensor {info.name}: ggml_type {info.ggml_type} not supported "
                            f"by this reference reader")
        block = BLOCK_BYTES[info.ggml_type]
        n = info.n_elements
        if info.ggml_type in (GGML_TYPE_Q4_0, GGML_TYPE_Q8_0):
            if n % 32:
                raise GGUFError(f"tensor {info.name}: {info.type_name} row needs a "
                                f"multiple of 32 elements, got {n}")
            return n // 32 * block
        return n * block // 32

    def _read_value(self, vtype: int, key: str):
        if vtype in _SCALAR_FMT:
            fmt = _SCALAR_FMT[vtype]
            raw = self._take(struct.calcsize(fmt), f"value of {key}")
            v = struct.unpack(fmt, raw)[0]
            if vtype == GGUF_BOOL:
                return bool(v)
            return v
        if vtype == GGUF_STRING:
            return self._str(f"value of {key}")
        if vtype == GGUF_ARRAY:
            etype = self._u32(f"{key} array element type")
            count = self._u64(f"{key} array length")
            if count > self._buf_len:
                raise GGUFError(f"{key}: array length {count} exceeds file size")
            # scalar arrays are contiguous, so decode them in one shot
            if etype in _SCALAR_FMT:
                fmt = _SCALAR_FMT[etype]
                size = struct.calcsize(fmt) * count
                raw = self._take(size, f"{key} array body")
                vals = list(struct.unpack(f"<{count}{fmt[1:]}", raw)) if count else []
                if etype == GGUF_BOOL:
                    vals = [bool(v) for v in vals]
                return vals
            if etype == GGUF_STRING:
                return [self._str(f"{key}[{i}]") for i in range(count)]
            if etype == GGUF_ARRAY:
                raise GGUFError(f"{key}: nested arrays are not part of GGUF")
            raise GGUFError(f"{key}: unknown array element type {etype}")
        raise GGUFError(f"{key}: unknown metadata value type {vtype}")

    # ---- payload access --------------------------------------------------

    def raw_bytes(self, name: str) -> np.ndarray:
        info = self.tensors[name]
        start = self.data_start + info.offset
        buf = np.frombuffer(self._buf, dtype=np.uint8, count=info.size_bytes, offset=start)
        return buf

    def tensor(self, name: str) -> np.ndarray:
        """Dequantised float32 array with numpy shape (ne1, ne0, ...)."""
        info = self.tensors[name]
        raw = self.raw_bytes(name)
        t = info.ggml_type

        if t == GGML_TYPE_F32:
            out = raw.view("<f4").astype(np.float32)
        elif t == GGML_TYPE_F16:
            out = raw.view("<f2").astype(np.float32)
        elif t == GGML_TYPE_Q4_0:
            blocks = raw.reshape(-1, 18)
            d = blocks[:, 0:2].copy().view("<f2").reshape(-1).astype(np.float32)
            qs = blocks[:, 2:18]                    # (nb, 16) uint8
            lo = (qs & 0x0F).astype(np.float32) - 8.0
            hi = (qs >> 4).astype(np.float32) - 8.0
            vals = np.empty((blocks.shape[0], 32), dtype=np.float32)
            vals[:, 0:16] = lo
            vals[:, 16:32] = hi
            out = vals * d[:, None]
            out = out.reshape(-1)
        elif t == GGML_TYPE_Q8_0:
            blocks = raw.reshape(-1, 34)
            d = blocks[:, 0:2].copy().view("<f2").reshape(-1).astype(np.float32)
            qs = blocks[:, 2:34].copy().view(np.int8).astype(np.float32)  # (nb, 32)
            out = qs * d[:, None]
            out = out.reshape(-1)
        else:  # pragma: no cover - guarded in _payload_size
            raise GGUFError(f"{name}: dequant of {info.type_name} not implemented")

        if out.size != info.n_elements:
            raise GGUFError(f"{name}: dequantised {out.size} values, table says "
                            f"{info.n_elements}")
        return out.reshape(info.shape())

    # ---- metadata helpers ------------------------------------------------

    def get(self, key: str, default=None):
        return self.metadata.get(key, default)

    def req(self, key: str):
        if key not in self.metadata:
            raise GGUFError(f"required metadata key {key!r} is missing")
        return self.metadata[key]

    def arch(self) -> str:
        return self.req("general.architecture")

    def hparam(self, name: str, default=None):
        return self.metadata.get(f"{self.arch()}.{name}", default)

    def vocab(self) -> list[str]:
        toks = self.metadata.get("tokenizer.ggml.tokens")
        return list(toks) if toks else []

    # ---- human dump ------------------------------------------------------

    def summary(self, show_vocab: bool = False) -> str:
        lines = [
            f"file        {self.path}",
            f"size        {self._buf_len} bytes",
            f"version     {self.version}",
            f"alignment   {self.alignment}",
            f"tensors     {len(self.tensors)}",
            f"kv pairs    {len(self.metadata)}",
            f"data_start  0x{self.data_start:x}",
            "metadata:",
        ]
        for k in self.metadata:
            v = self.metadata[k]
            if k == "tokenizer.ggml.tokens":
                vs = f"<{len(v)} strings>"
            elif k in ("tokenizer.ggml.merges", "tokenizer.ggml.scores"):
                vs = f"<{len(v)} values>"
            elif k == "tokenizer.ggml.token_type":
                vs = f"<{len(v)} ints>"
            elif isinstance(v, str):
                vs = repr(v)
            else:
                vs = str(v)
            lines.append(f"  {k} = {vs}")
        lines.append("tensors (name, ggml dims [ne0 first], type, bytes, payload offset):")
        for name in self.tensor_order:
            t = self.tensors[name]
            lines.append(f"  {name:32s} dims={str(t.dims):20s} {t.type_name:5s} "
                         f"{t.size_bytes:9d}B @0x{t.offset:08x}")
        return "\n".join(lines)


def main(argv: list[str]) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    if len(argv) < 2:
        print("usage: gguf_ref.py MODEL.gguf [--tensor NAME ...] [--vocab ID ...]",
              file=sys.stderr)
        return 2
    g = GGUF(argv[1])
    print(g.summary())
    i = 2
    while i < len(argv):
        if argv[i] == "--tensor" and i + 1 < len(argv):
            arr = g.tensor(argv[i + 1])
            print(f"\n{argv[i + 1]}: shape={arr.shape} dtype={arr.dtype} "
                  f"min={arr.min():.6f} max={arr.max():.6f} "
                  f"mean={arr.mean():.6f} std={arr.std():.6f}")
            i += 2
        elif argv[i] == "--vocab" and i + 1 < len(argv):
            toks = g.vocab()
            for tid in (int(x) for x in argv[i + 1].split(",")):
                print(f"token {tid}: {toks[tid]!r}")
            i += 2
        else:
            print(f"unknown argument {argv[i]!r}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
