#!/usr/bin/env python3
"""Generate tests/data/gguf/tiny_model.gguf for loader/forward smoke tests.

The fixture is a tiny Qwen2-style model:
  vocab=128, dim=32, hidden=86, layers=2, heads=4, kv_heads=4, head_dim=8.
All tensor data is zero-filled; it is only used to verify config mapping,
tensor lookup/shape checks and that LoadGgufModel() enters ForwardToken().
"""

import struct
from pathlib import Path

OUT = Path("tests/data/gguf/tiny_model.gguf")
ALIGNMENT = 32

F32 = 0
STRING = 8
U32 = 4
FLOAT32 = 6
ARRAY = 9

VOCAB = 128
DIM = 32
HIDDEN = 86
LAYERS = 2
HEADS = 4
KV_HEADS = 4
HEAD_DIM = 8
MAX_SEQ = 128


def u32(f, v):
    f.write(struct.pack("<I", v))


def u64(f, v):
    f.write(struct.pack("<Q", v))


def f32(f, v):
    f.write(struct.pack("<f", v))


def gguf_string(f, s):
    data = s.encode("utf-8")
    u64(f, len(data))
    f.write(data)


def metadata_string(f, key, value):
    gguf_string(f, key)
    u32(f, STRING)
    gguf_string(f, value)


def metadata_u32(f, key, value):
    gguf_string(f, key)
    u32(f, U32)
    u32(f, value)


def metadata_f32(f, key, value):
    gguf_string(f, key)
    u32(f, FLOAT32)
    f32(f, value)


def metadata_string_array(f, key, values):
    gguf_string(f, key)
    u32(f, ARRAY)
    u32(f, STRING)
    u64(f, len(values))
    for value in values:
        gguf_string(f, value)


def aligned(n):
    return (n + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def tensor_list():
    tensors = [
        ("token_embd.weight", [DIM, VOCAB]),
        ("output_norm.weight", [DIM]),
    ]
    for layer in range(LAYERS):
        p = f"blk.{layer}."
        tensors += [
            (p + "attn_norm.weight", [DIM]),
            (p + "attn_q.weight", [DIM, HEADS * HEAD_DIM]),
            (p + "attn_k.weight", [DIM, KV_HEADS * HEAD_DIM]),
            (p + "attn_v.weight", [DIM, KV_HEADS * HEAD_DIM]),
            (p + "attn_output.weight", [HEADS * HEAD_DIM, DIM]),
            (p + "ffn_norm.weight", [DIM]),
            (p + "ffn_gate.weight", [DIM, HIDDEN]),
            (p + "ffn_up.weight", [DIM, HIDDEN]),
            (p + "ffn_down.weight", [HIDDEN, DIM]),
        ]
    return tensors


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)

    tensors = tensor_list()
    offsets = []
    cursor = 0
    for _, dims in tensors:
        offsets.append(cursor)
        numel = 1
        for d in dims:
            numel *= d
        cursor += aligned(numel * 4)

    metadata_count = 10
    with open(OUT, "wb") as f:
        f.write(b"GGUF")
        u32(f, 3)
        u64(f, len(tensors))
        u64(f, metadata_count)

        metadata_string(f, "general.architecture", "qwen2")
        metadata_u32(f, "qwen2.embedding_length", DIM)
        metadata_u32(f, "qwen2.feed_forward_length", HIDDEN)
        metadata_u32(f, "qwen2.block_count", LAYERS)
        metadata_u32(f, "qwen2.attention.head_count", HEADS)
        metadata_u32(f, "qwen2.attention.head_count_kv", KV_HEADS)
        metadata_f32(f, "qwen2.attention.layer_norm_rms_epsilon", 1e-5)
        metadata_f32(f, "qwen2.rope.freq_base", 10000.0)
        metadata_u32(f, "qwen2.context_length", MAX_SEQ)

        tokens = ["<unk>"] + [f"t{i}" for i in range(1, VOCAB)]
        metadata_string_array(f, "tokenizer.ggml.tokens", tokens)

        for (name, dims), offset in zip(tensors, offsets):
            gguf_string(f, name)
            u32(f, len(dims))
            for d in dims:
                u64(f, d)
            u32(f, F32)
            u64(f, offset)

        # pad header/metadata/tensor_info to alignment
        f.write(b"\x00" * ((-f.tell()) % ALIGNMENT))

        for (name, dims), offset in zip(tensors, offsets):
            numel = 1
            for d in dims:
                numel *= d
            f.write(struct.pack("<f", 0.0) * numel)
            f.write(b"\x00" * (aligned(numel * 4) - numel * 4))

    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
