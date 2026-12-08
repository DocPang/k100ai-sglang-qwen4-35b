#!/usr/bin/env python3
"""Offline GPU per-row INT8 quantizer for Qwen4-35B-A3B shared PLE embedding table.

Quantizes the 38.15 GiB BF16 PLE table (160,003,584 x 128) into:
  - <out_dir>/ple_int8_160003584_128.bin      (19.07 GiB, int8)
  - <out_dir>/ple_scale_160003584_bf16.bin    (305 MiB, bfloat16 per-row scale)

Supports two input sources:
  1. Direct from HuggingFace/safetensors checkpoint directory (--model-dir)
  2. Direct from an existing BF16 /dev/shm memmap (--bf16-memmap)

Usage (inside DTK 26.10 container with GPU 0 visible):
    python3 /work/scripts/quantize_ple_int8.py \
        --model-dir /data/models/Qwen4-35B-A3B-EXPERTS-INT8 \
        --out-dir /dev/shm/qwen4_ple_int8_shared
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch

PLE_ROWS = 160_003_584
PLE_DIM = 128


def quantize_chunk(x_bf16_cpu: torch.Tensor, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    x = x_bf16_cpu.to(device=device, dtype=torch.bfloat16, non_blocking=False).float()
    amax = x.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    scale = amax / 127.0
    q = torch.round(x / scale).clamp(-127, 127).to(torch.int8)
    s_u16 = scale.squeeze(1).to(torch.bfloat16).view(torch.uint16)
    return q.cpu().numpy(), s_u16.cpu().numpy()


def from_bf16_memmap(bf16_path: Path, i8_mm: np.memmap, sc_mm: np.memmap, device: torch.device, chunk: int) -> None:
    bf = np.memmap(str(bf16_path), dtype=np.uint16, mode="r", shape=(PLE_ROWS, PLE_DIM))
    t0 = time.time()
    for s in range(0, PLE_ROWS, chunk):
        e = min(s + chunk, PLE_ROWS)
        x = torch.from_numpy(np.array(bf[s:e])).view(torch.bfloat16)
        q_np, s_np = quantize_chunk(x, device)
        i8_mm[s:e] = q_np
        sc_mm[s:e] = s_np
    i8_mm.flush()
    sc_mm.flush()
    print(f"[OK] Quantized from BF16 memmap in {time.time() - t0:.1f}s", flush=True)
    for r in [0, 100, 1_000_000, 50_000_000, 150_000_000]:
        a = torch.from_numpy(np.array(bf[r])).view(torch.bfloat16).float()
        b = torch.from_numpy(np.array(i8_mm[r])).float() * torch.from_numpy(np.array(sc_mm[r : r + 1])).view(torch.bfloat16).float()
        cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
        print(f"  Verify row {r:>9d}: cos={cos:.6f}", flush=True)


def from_model_dir(model_dir: Path, i8_mm: np.memmap, sc_mm: np.memmap, device: torch.device, chunk: int) -> None:
    from safetensors import safe_open

    index_path = model_dir / "model.safetensors.index.json"
    cfg_path = model_dir / "config.json"
    idx = json.loads(index_path.read_text())
    cfg = json.loads(cfg_path.read_text())
    text_cfg = cfg.get("text_config", cfg)
    num_shards = int(text_cfg.get("split_ngram_parts", 512))
    shard_size = (PLE_ROWS + num_shards - 1) // num_shards

    pat = re.compile(r"\.ngram_embedding\.shard_(\d+)\.weight$")
    by_file: dict[str, list[tuple[int, str]]] = {}
    for k, fname in idx["weight_map"].items():
        m = pat.search(k)
        if m:
            by_file.setdefault(fname, []).append((int(m.group(1)), k))

    total_shards = sum(len(v) for v in by_file.values())
    if total_shards == 0:
        raise RuntimeError(f"No .ngram_embedding.shard_*.weight tensors found in {index_path}")

    print(f"[INFO] Found {total_shards} PLE shards across {len(by_file)} safetensors files (shard_size={shard_size})", flush=True)
    t0 = time.time()
    sample_ref = {}
    done = 0
    for fname, items in sorted(by_file.items()):
        items.sort(key=lambda x: x[0])
        with safe_open(str(model_dir / fname), framework="pt", device="cpu") as f:
            for shard_idx, key in items:
                w = f.get_tensor(key)
                if w.ndim != 2 or w.shape[1] != PLE_DIM:
                    w = w.reshape(-1, PLE_DIM)
                start = shard_idx * shard_size
                end = min(start + w.shape[0], PLE_ROWS)
                n_rows = end - start
                if n_rows <= 0:
                    continue
                if start == 0 and 0 not in sample_ref:
                    sample_ref[0] = w[0].float().clone()
                for off in range(0, n_rows, chunk):
                    sub_e = min(off + chunk, n_rows)
                    q_np, s_np = quantize_chunk(w[off:sub_e], device)
                    i8_mm[start + off : start + sub_e] = q_np
                    sc_mm[start + off : start + sub_e] = s_np
                done += 1
                if done % 16 == 0 or done == total_shards:
                    print(f"  [{done}/{total_shards}] elapsed={time.time() - t0:.1f}s", flush=True)

    i8_mm.flush()
    sc_mm.flush()
    print(f"[OK] Quantized {total_shards} PLE shards in {time.time() - t0:.1f}s", flush=True)
    if 0 in sample_ref:
        a = sample_ref[0]
        b = torch.from_numpy(np.array(i8_mm[0])).float() * torch.from_numpy(np.array(sc_mm[0:1])).view(torch.bfloat16).float()
        cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
        print(f"  Verify row 0: cos={cos:.6f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Quantize Qwen4-35B-A3B PLE table to shared per-row INT8")
    ap.add_argument("--model-dir", type=Path, default=None, help="Path to Qwen4-35B-A3B safetensors model directory")
    ap.add_argument("--bf16-memmap", type=Path, default=None, help="Optional existing BF16 PLE memmap file")
    ap.add_argument("--out-dir", type=Path, default=Path("/dev/shm/qwen4_ple_int8_shared"), help="Output directory")
    ap.add_argument("--chunk-rows", type=int, default=2_000_000, help="GPU quantization batch size in rows")
    args = ap.parse_args()

    if args.model_dir is None and args.bf16_memmap is None:
        ap.error("Specify either --model-dir or --bf16-memmap")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    w_path = args.out_dir / "ple_int8_160003584_128.bin"
    s_path = args.out_dir / "ple_scale_160003584_bf16.bin"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device={device}, Output={args.out_dir} (~19.37 GiB)", flush=True)

    i8_mm = np.memmap(str(w_path), dtype=np.int8, mode="w+", shape=(PLE_ROWS, PLE_DIM))
    sc_mm = np.memmap(str(s_path), dtype=np.uint16, mode="w+", shape=(PLE_ROWS,))

    if args.bf16_memmap is not None:
        from_bf16_memmap(args.bf16_memmap, i8_mm, sc_mm, device, args.chunk_rows)
    else:
        from_model_dir(args.model_dir, i8_mm, sc_mm, device, args.chunk_rows)


if __name__ == "__main__":
    main()
