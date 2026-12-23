#!/usr/bin/env python3
"""Generate Q4_K GGUF fixtures under tests/data/gguf/.

Outputs:
  q4_k_tensor.gguf          - minimal file with 1D/2D Q4_K tensors
  q4_k_bad_block.gguf       - Q4_K tensor with element count not divisible by 256
  q4_k_tiny_model.gguf      - tiny Qwen2 model with Q4_K linear weights (dim=256)
  q4_k_bad_row_model.gguf   - Q4_K model whose row size is not a multiple of 256

Run from the repository root: python3 scripts/make_q4_k_fixtures.py
"""

import struct
from pathlib import Path

OUT = Path("tests/data/gguf")

def s(x):
    b = x.encode("utf-8") if isinstance(x, str) else x
    return struct.pack("<Q", len(b)) + b

def kv_str(key, val):
    return s(key) + struct.pack("<I", 8) + s(val)

def kv_u32(key, val):
    return s(key) + struct.pack("<I", 4) + struct.pack("<I", val)

def kv_f32(key, val):
    return s(key) + struct.pack("<I", 6) + struct.pack("<f", val)

def kv_str_array(key, vals):
    out = s(key) + struct.pack("<I", 9) + struct.pack("<I", 8) + struct.pack("<Q", len(vals))
    for v in vals:
        out += s(v)
    return out

def tensor_info(name, dims, ggml_type, offset):
    out = s(name) + struct.pack("<I", len(dims))
    for d in dims:
        out += struct.pack("<Q", d)
    out += struct.pack("<I", ggml_type) + struct.pack("<Q", offset)
    return out

def build_gguf(path, kvs, tensors, data_blob, alignment=32):
    """tensors: list of (name, dims, ggml_type, offset); data_blob: bytes placed at data start"""
    buf = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(kvs))
    for kv in kvs:
        buf += kv
    for t in tensors:
        buf += tensor_info(*t)
    rem = len(buf) % alignment
    if rem:
        buf += b"\x00" * (alignment - rem)
    buf += data_blob
    with open(path, "wb") as f:
        f.write(buf)
    print("wrote", path, len(buf), "bytes")

# Q4_K block: d(fp16) dmin(fp16) scales[12] qs[128] = 144 bytes
def q4k_block(d=0x3C00, dmin=0, scales=None, qs_byte=0x11):
    if scales is None:
        scales = bytes([1,1,1,1, 0,0,0,0, 1,1,1,1])  # 8 sub-blocks: sc=1, m=0
    return struct.pack("<HH", d, dmin) + bytes(scales) + bytes([qs_byte] * 128)

def q4k_tensor_bytes(n_elements, d=0x3C00):
    assert n_elements % 256 == 0
    blocks = n_elements // 256
    return q4k_block(d=d) * blocks

# 1) q4_k_tensor.gguf: minimal file with 2 Q4_K tensors
kvs = [
    kv_str("general.architecture", "qwen2"),
    kv_u32("general.alignment", 32),
]
a = q4k_tensor_bytes(256)
b = q4k_tensor_bytes(1024)
off_a = 0
off_b = 160  # 144 aligned up to 32
data = bytearray(off_b + len(b))
data[off_a:off_a+len(a)] = a
data[off_b:off_b+len(b)] = b
build_gguf(str(OUT / "q4_k_tensor.gguf"),
           kvs,
           [("a.weight", [256], 12, off_a),
            ("b.weight", [512, 2], 12, off_b)],
           bytes(data))

# 2) q4_k_bad_block.gguf: element count 200 not divisible by 256
kvs = [
    kv_str("general.architecture", "qwen2"),
    kv_u32("general.alignment", 32),
]
data = q4k_block() * 1  # 144 bytes
build_gguf(str(OUT / "q4_k_bad_block.gguf"),
           kvs,
           [("a.weight", [200], 12, 0)],
           data)

def tiny_model_kvs(dim, hidden, n_layers, n_heads, n_kv_heads, vocab, context=64):
    return [
        kv_str("general.architecture", "qwen2"),
        kv_u32("qwen2.embedding_length", dim),
        kv_u32("qwen2.feed_forward_length", hidden),
        kv_u32("qwen2.block_count", n_layers),
        kv_u32("qwen2.attention.head_count", n_heads),
        kv_u32("qwen2.attention.head_count_kv", n_kv_heads),
        kv_f32("qwen2.attention.layer_norm_rms_epsilon", 1e-6),
        kv_f32("qwen2.rope.freq_base", 10000.0),
        kv_u32("qwen2.context_length", context),
        kv_str_array("tokenizer.ggml.tokens", [f"t{i}" for i in range(vocab)]),
        kv_u32("general.alignment", 32),
    ]

def build_model(path, dim, hidden, n_layers, n_heads, n_kv_heads, vocab,
                context=64, q4k_d=0x1C00):
    """All linear weights Q4_K (d = 2^-8 so matmul sums stay ~O(1)), norms F32=1.0"""
    head_dim = dim // n_heads
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim

    specs = []  # (name, project_shape [out, in], type)
    specs.append(("token_embd.weight", [vocab, dim], 12))
    specs.append(("output_norm.weight", [dim], 0))
    for l in range(n_layers):
        p = f"blk.{l}."
        specs.append((p + "attn_norm.weight", [dim], 0))
        specs.append((p + "attn_q.weight", [q_dim, dim], 12))
        specs.append((p + "attn_k.weight", [kv_dim, dim], 12))
        specs.append((p + "attn_v.weight", [kv_dim, dim], 12))
        specs.append((p + "attn_output.weight", [dim, q_dim], 12))
        specs.append((p + "ffn_norm.weight", [dim], 0))
        specs.append((p + "ffn_gate.weight", [hidden, dim], 12))
        specs.append((p + "ffn_up.weight", [hidden, dim], 12))
        specs.append((p + "ffn_down.weight", [dim, hidden], 12))

    infos = []
    data = bytearray()
    for name, shape, typ in specs:
        if typ == 12:
            numel = 1
            for d in shape: numel *= d
            blob = q4k_tensor_bytes(numel, d=q4k_d)
        else:
            numel = 1
            for d in shape: numel *= d
            blob = struct.pack("<%df" % numel, *([1.0] * numel))
        off = len(data)
        assert off % 32 == 0
        data += blob
        # GGUF dims are reversed (ne[0] = in)
        dims = list(reversed(shape))
        infos.append((name, dims, typ, off))

    kvs = tiny_model_kvs(dim, hidden, n_layers, n_heads, n_kv_heads, vocab, context)
    build_gguf(path, kvs, infos, bytes(data))

# 3) valid tiny Q4_K model: dim=256 (multiple of 256), hidden=256, vocab=256, 1 layer
build_model(str(OUT / "q4_k_tiny_model.gguf"),
            dim=256, hidden=256, n_layers=1, n_heads=2, n_kv_heads=2, vocab=256)

# 4) bad row model: dim=128 (not multiple of 256) but all element counts divisible by 256
build_model(str(OUT / "q4_k_bad_row_model.gguf"),
            dim=128, hidden=256, n_layers=1, n_heads=1, n_kv_heads=1, vocab=256)
