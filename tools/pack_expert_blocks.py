#!/usr/bin/env python3
"""Pack the routed MoE experts of a Qwen4Exp BNB-NF4 model into a 4 KiB block image.

Output (all next to each other, sharing one stem, e.g. `<stem>.bin/.idx/.json`):

  blocks.bin   expert slots back to back, every slot padded up to whole 4 KiB blocks
  blocks.idx   binary table read by DirectBlockFileExpertReader (one entry per slot)
  blocks.json  human-readable copy of the same table plus the run metadata

The layout mirrors MFlashKV's IoLink block ABI (one block = 4 KiB,
block_id = byte offset / 4096) because the reader addresses the image exactly
that way:

  blocks.idx (little endian)
    magic    char[8]  "AILABLKI"
    version  u32      1
    block_sz u32      4096
    slot_b   u64      slot_bytes
    blocks_p u32      blocks_per_slot
    layers   u32      num_layers
    experts  u32      num_experts
    entries  u32      num_layers * num_experts
    reserved u64      0
    entries  { u32 first_block; u32 block_count; }[layers * experts]
             first_block == 0xFFFFFFFF marks an absent slot

A slot is the four byte ranges of the ExpertSlotGeometry, in order:
gate_up packed, gate_up absmax, down packed, down absmax.

Example:
  python tools/pack_expert_blocks.py --model D:/QwenModels/Qwen4-35B-A3B-NF4 \
      --out D:/QwenModels/Qwen4-35B-A3B-NF4/blocks
"""

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

BLOCK_SIZE = 4096
INDEX_MAGIC = b"AILABLKI"
INDEX_VERSION = 1
ABSENT_BLOCK = 0xFFFFFFFF

DEFAULT_PREFIX = "model.language_model.layers."


def read_safetensors_header(path: Path):
    """Returns {tensor name: (dtype, shape, abs_offset_of_data, nbytes)} for one shard."""
    with open(path, "rb") as handle:
        header_len = struct.unpack("<Q", handle.read(8))[0]
        header = json.loads(handle.read(header_len).decode("utf-8"))
        base = 8 + header_len
    tensors = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        begin, end = meta["data_offsets"]
        tensors[name] = (meta["dtype"], meta["shape"], base + begin, end - begin)
    return tensors


def collect_shards(model_dir: Path):
    """Maps every tensor name to (shard path, absolute offset, byte length)."""
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"no *.safetensors shard under {model_dir}")
    catalog = {}
    for shard in shards:
        for name, (_dtype, _shape, offset, nbytes) in read_safetensors_header(shard).items():
            if name in catalog:
                raise SystemExit(f"tensor {name!r} appears in more than one shard")
            catalog[name] = (shard, offset, nbytes)
    return catalog


def pick(catalog, candidates, what):
    for name in candidates:
        if name in catalog:
            return name
    raise SystemExit(f"cannot find {what}; looked for: {', '.join(candidates)}")


def expert_tensor(catalog, layer, kind, prefix, num_experts):
    """Resolves one stacked expert tensor and the per-expert byte slice."""
    base = f"{prefix}{layer}.mlp.experts.{kind}"
    packed = pick(catalog, [base, f"{base}.weight"], f"layer {layer} {kind} weights")
    absmax = pick(
        catalog,
        [f"{packed}.absmax", f"{base}.absmax", f"{base}.weight.absmax"],
        f"layer {layer} {kind} absmax",
    )
    shard, packed_off, packed_bytes = catalog[packed]
    abs_shard, abs_off, abs_bytes = catalog[absmax]
    if packed_bytes % num_experts or abs_bytes % num_experts:
        raise SystemExit(
            f"layer {layer} {kind}: {packed_bytes} / {abs_bytes} bytes are not a multiple "
            f"of num_experts ({num_experts})"
        )
    return (
        (shard, packed_off, packed_bytes // num_experts),
        (abs_shard, abs_off, abs_bytes // num_experts),
    )


def copy_range(out, shard_path: Path, offset: int, length: int, cache):
    """Copies `length` bytes at `offset` of a shard into `out` through a per-shard handle."""
    handle = cache.get(shard_path)
    if handle is None:
        handle = open(shard_path, "rb")
        cache[shard_path] = handle
    handle.seek(offset)
    remaining = length
    while remaining:
        chunk = handle.read(min(remaining, 1 << 22))
        if not chunk:
            raise SystemExit(f"{shard_path} ended before {offset + length} bytes")
        out.write(chunk)
        remaining -= len(chunk)


def discover_geometry(catalog, prefix, num_layers, num_experts):
    """Per-expert byte sizes and slot size from the first layer that has experts."""
    for layer in range(num_layers):
        base = f"{prefix}{layer}.mlp.experts.gate_up_proj"
        if base in catalog or f"{base}.weight" in catalog:
            gu_packed, gu_absmax = expert_tensor(catalog, layer, "gate_up_proj", prefix, num_experts)
            dn_packed, dn_absmax = expert_tensor(catalog, layer, "down_proj", prefix, num_experts)
            return {
                "gu_packed_bytes": gu_packed[2],
                "gu_absmax_bytes": gu_absmax[2],
                "dn_packed_bytes": dn_packed[2],
                "dn_absmax_bytes": dn_absmax[2],
            }
    raise SystemExit(f"no expert tensors found under prefix {prefix!r}")


def write_index(index_path: Path, slot_bytes, blocks_per_slot, num_layers, num_experts, table):
    entries = num_layers * num_experts
    with open(index_path, "wb") as handle:
        handle.write(INDEX_MAGIC)
        handle.write(
            struct.pack(
                "<IIQIIIIQ",
                INDEX_VERSION,
                BLOCK_SIZE,
                slot_bytes,
                blocks_per_slot,
                num_layers,
                num_experts,
                entries,
                0,
            )
        )
        for first_block, block_count in table:
            handle.write(struct.pack("<II", first_block, block_count))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="model directory with *.safetensors shards")
    parser.add_argument("--out", default="", help="output stem (default: <model>/blocks)")
    parser.add_argument("--layers", type=int, default=48, help="number of decoder layers")
    parser.add_argument("--experts", type=int, default=256, help="routed experts per layer")
    parser.add_argument("--layer-prefix", default=DEFAULT_PREFIX, help="safetensors layer prefix")
    args = parser.parse_args()

    model_dir = Path(args.model)
    stem = Path(args.out) if args.out else model_dir / "blocks"
    image_path = stem.with_suffix(".bin")
    index_path = stem.with_suffix(".idx")
    meta_path = stem.with_suffix(".json")

    catalog = collect_shards(model_dir)
    geometry = discover_geometry(catalog, args.layer_prefix, args.layers, args.experts)
    slot_bytes = sum(geometry.values())
    blocks_per_slot = (slot_bytes + BLOCK_SIZE - 1) // BLOCK_SIZE
    padded_slot = blocks_per_slot * BLOCK_SIZE
    padding = bytes(padded_slot - slot_bytes)
    print(
        f"slot_bytes={slot_bytes} blocks_per_slot={blocks_per_slot} "
        f"layers={args.layers} experts={args.experts}"
    )

    # Slot order matches ExpertSlotGeometry offsets in the reader.
    order = ("gate_up_proj packed", "gate_up_proj absmax", "down_proj packed", "down_proj absmax")

    table = []
    digest = hashlib.sha256()
    written_slots = 0
    max_slot = args.layers * args.experts
    table.extend([(ABSENT_BLOCK, 0)] * max_slot)
    handles = {}
    try:
        with open(image_path, "wb") as out:
            for layer in range(args.layers):
                gu_packed, gu_absmax = expert_tensor(
                    catalog, layer, "gate_up_proj", args.layer_prefix, args.experts
                )
                dn_packed, dn_absmax = expert_tensor(
                    catalog, layer, "down_proj", args.layer_prefix, args.experts
                )
                parts = (gu_packed, gu_absmax, dn_packed, dn_absmax)
                expected = (
                    geometry["gu_packed_bytes"],
                    geometry["gu_absmax_bytes"],
                    geometry["dn_packed_bytes"],
                    geometry["dn_absmax_bytes"],
                )
                for (name, part), want in zip(zip(order, parts), expected):
                    if part[2] != want:
                        raise SystemExit(
                            f"layer {layer} {name}: {part[2]} bytes per expert, "
                            f"the first layer has {want}"
                        )
                for expert in range(args.experts):
                    first_block = out.tell() // BLOCK_SIZE
                    for shard, offset, per_expert in parts:
                        copy_range(out, shard, offset + expert * per_expert, per_expert, handles)
                    if padding:
                        out.write(padding)
                    table[layer * args.experts + expert] = (first_block, blocks_per_slot)
                    written_slots += 1
                print(f"  layer {layer}: {args.experts} slots packed", flush=True)
    finally:
        for handle in handles.values():
            handle.close()

    write_index(index_path, slot_bytes, blocks_per_slot, args.layers, args.experts, table)

    with open(image_path, "rb") as image:
        while True:
            chunk = image.read(1 << 24)
            if not chunk:
                break
            digest.update(chunk)

    meta = {
        "format": "aila-expert-block-image",
        "version": INDEX_VERSION,
        "block_size": BLOCK_SIZE,
        "slot_bytes": slot_bytes,
        "blocks_per_slot": blocks_per_slot,
        "num_layers": args.layers,
        "num_experts": args.experts,
        "slots_written": written_slots,
        "geometry": geometry,
        "image": image_path.name,
        "image_bytes": image_path.stat().st_size,
        "image_sha256": digest.hexdigest(),
        "index": index_path.name,
        "slots": [
            {"layer": i // args.experts, "expert": i % args.experts,
             "first_block": first, "block_count": count}
            for i, (first, count) in enumerate(table)
            if first != ABSENT_BLOCK
        ],
    }
    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump(meta, handle, indent=1)
    print(f"wrote {image_path} ({meta['image_bytes']} B), {index_path}, {meta_path}")


if __name__ == "__main__":
    sys.exit(main())
