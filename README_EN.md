# Qwen4-35B-A3B on Hygon K100AI (`gfx928`) — SGLang R37 + HiCache

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE_SCOPE.md)


<p align="center">
  <a href="./README.md">简体中文</a> | <b>English</b>
</p>

> **Production lossless inference stack for `Qwen4-35B-A3B-EXPERTS-INT8` + `DFlash2` on Hygon K100AI (64 GB HBM, `gfx928`), built on DTK 26.10 and SGLang 0.5.22. R37 integrates 27 native `gfx928` HIP kernels, DFlash2 `block_size=6` with `BF16` Draft KV, 3-tier HiCache KV offload, and native multimodal Vision (VL) support—achieving `95.9 tok/s` 6-task single-stream mean (`+22.8%` vs. R35, peak `139.0 tok/s`), `217.0 / 221.3 tok/s` at `C=4 / C=8`, `17.7×` 70K warm-cache TTFT speedup, and 100% NIAH recall at 64K / 128K / 256K.**

---

## Key Features

- **27 Native Lossless `gfx928` HIP Kernels (No 4-bit Quantization)**: R37 adds `gfx928_gdn_verify_r37` (multi-step GDN verify), `gfx928_hc_sw16_r37` (sub-warp 16 HyperConnection), and `gfx928_int8_linear_r37` (Split-K INT8 linear) atop the 24 R5–R25 kernels, verified with **109/109 edge-shape unit tests passing (zero NaN/Inf)**.
- **DFlash2 `block_size=6` + `BF16` Draft KV**: Controlled A/B ablation confirms switching `--speculative-draft-kv-cache-dtype` from `fp8_e4m3` to `bf16` raises `spec_accept_length` from `3.126` to **`3.825` (`+22.4%`)**, lifting 6-task `C=1` mean decode speed from `78.1` (R35) to **`95.9 tok/s` (`+22.8%`)**.
- **3-Tier HiCache KV Offload & Cross-Process Shared INT8 PLE**: Combines GPU L1 (`474,176` tokens, `8.48 GB` post-graph headroom), Host RAM L2 (`948,416` target / `948,480` draft tokens, `16.19 GB` host RAM at `hicache-ratio=2.0`), and `/dev/shm` L3 file backend (`write_through_selective`, `20 GiB` default cap per card), accelerating 70K warm-cache TTFT from `25.30 s` to **`1.43 s` (`17.7×` speedup, `99.07%` hit rate)**. Shared-memory INT8 PLE (`hcu_ple_shm_r32.py`) keeps multi-card PLE footprint at `19.37 GiB` total.
- **Long-Context Stability & Multimodal Vision (VL)**: Uses `--mem-fraction-static 0.76` to eliminate ~105K temporary-buffer OOMs seen at `0.81`, achieving **100% NIAH recall across 64K / 128K / 256K** while adopting `--mm-attention-backend triton_attn` ($O(N)$ memory, verified on 4K single-image and 2K+4K multi-image stress tests with zero OOM), `--reasoning-parser qwen4` (`#56330` fix), full 8-level OpenAI `reasoning_effort` normalization (`protocol_r37.py` + `serving_chat_r37.py`), `--tool-call-parser qwen3_coder`, and native `gfx928` Triton structured-output bitmasks (`bitmask_ops_gfx928.py`, dual-mounted to both `sglang/srt/constrained/bitmask_ops.py` and `sglang/kernels/ops/grammar/bitmask_ops.py` because SGLang 0.5.22 imports the grammar path for xgrammar structured output, preventing Wave64 `OutOfResources: threads 2048 > 1024`).

---

## Benchmarks (Single Card Hygon K100AI 64 GB, `TP=1`)

### 1. Single-Stream Decode Speed (`DFlash2 bs=6, draft-kv=bf16, temperature=0.0, 384 tokens`)

| Workload | Thinking | R35 Baseline (`C=1`) | R37 + HiCache (`C=1`) | Delta | Regime |
|---|---|---:|---:|---:|---|
| **Fixed JSON Array (15 Cities)** | `False` | 96.1 tok/s | **139.0 tok/s** | **+44.6%** | High-predictability upper tail |
| **Competition Math Proof** | `True` | 83.2 tok/s | **133.3 tok/s** | **+60.2%** | Reasoning core distribution |
| **Algorithmic Code (Python RB-Tree)** | `False` | 76.6 tok/s | **94.0 tok/s** | **+22.7%** | Coding core distribution |
| **Dataclass Boilerplate (10 classes)** | `False` | 86.8 tok/s | **88.4 tok/s** | **+1.8%** | Structured code completion |
| **Technical QA (GPU/DCU Architecture)** | `False` | 73.1 tok/s | **78.3 tok/s** | **+7.1%** | General technical QA |
| **Chinese Prose Writing** | `False` | 40.9 tok/s | **42.1 tok/s** | **+2.9%** | High-entropy open generation |
| **6-Task Mean (`AVG`)** | — | **78.1 tok/s** | **95.9 tok/s** | **+22.8%** | **R37 Peak Baseline** |

### 2. Draft KV Precision Ablation (`bs=6`, R37 Kernels)

| Draft KV Dtype | Mean Accept Length (`spec_accept_length`) | 6-Task `C=1` Mean | Aggregate `C=4` | Observation |
|---|---:|---:|---:|---|
| `fp8_e4m3` | 3.126 / 6 | 90.0 tok/s | 207.1 tok/s | FP8 quantization noise degrades draft acceptance |
| **`bf16` (R37 Default)** | **3.825 / 6 (+22.4%)** | **94.5–95.9 tok/s** | **217.0–224.2 tok/s** | Only `+1.13 GB` VRAM for lossless speedup across all regimes |

### 3. Single-Card Concurrency Scaling

| Mode | Concurrency (`C`) | Aggregate Throughput | Per-Request Rate | Positioning |
|---|---:|---:|---:|---|
| **R37 + HiCache (`bs=6, bf16`)** | **C=1** | **95.9 tok/s** | 95.9 tok/s | Minimum single-stream latency |
| **R37 + HiCache (`bs=6, bf16`)** | **C=4** | **217.0 tok/s** | 54.2 tok/s | Low-concurrency interactive (`4.72 s`) |
| **R37 + HiCache (`bs=6, bf16`)** | **C=8** | **221.3 tok/s** | 27.7 tok/s | **R37 interactive peak (`9.26 s`)** |
| **R37 Streaming SSE Stress** | **C=24** | **212.5 tok/s** | 8.9 tok/s | `24/24 OK`, zero dropped streams |
| **Adaptive MTP (`C>=8` disables spec, R23)** | **C=24** | **389.7 tok/s** | 16.2 tok/s | High-concurrency balanced throughput |
| **No-Speculation Decode (R15 Baseline)** | **C=24** | **398.7 tok/s** | 16.6 tok/s | Single-card pure-decode ceiling (~400 tok/s) |

### 4. HiCache Offload, Prefill Throughput & Long-Context NIAH

| Benchmark | Input Length | TTFT | Throughput / Speedup | Verification |
|---|---:|---:|---:|---|
| **21K Standard Prefill** | 21,040 tok | 6.72 s | **3,131 tok/s** | `chunked-prefill-size=2048` |
| **70K HiCache Cold (Write-Through L2/L3)** | 70,285 tok | 25.30 s | **2,778 tok/s** | Exact recall `HICACHE-5908-OK`; L3 `229 MiB / 523 files` |
| **70K HiCache Warm Hit (L2/L3 Reload)** | 70,286 tok | **1.43 s** | **`17.7×` speedup** | `cache_hit_rate = 99.07%`, exact recall `HICACHE-5908-OK` |
| **64K NIAH (`mem=0.76`)** | 65,838 tok | 23.39 s | **2,814 tok/s** | **100% recall** (`ROBO-1350-WPMB`) |
| **128K NIAH (`mem=0.76`)** | 135,181 tok | 52.73 s | **2,564 tok/s** | **100% recall** (`ROBO-1864-FUQD`) |
| **256K NIAH (`mem=0.76`)** | 270,308 tok | 166.96 s | **1,619 tok/s** | **100% recall** (`ROBO-1400-OJIU`) |
| **R35 1M Single-Card Prefill (Reference)** | 952,910 tok | 425.4 s | **2,240 tok/s** | Standalone ~1M L1 KV prefill without HiCache |

---

## Reproduction & Quick Start

### 1. Base Container Image & Weights

```bash
docker pull harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b075-20261203-2255

# Download official BF16 base model (~106 GB) and RadixArk DFlash2 draft model (~754 MB):
modelscope download --model Qwen/Qwen4-35B-A3B --local_dir /data/models/Qwen4-35B-A3B
modelscope download --model RadixArk/Qwen4-35B-A3B-Dflash2 --local_dir /data/models/Qwen4-35B-A3B-Dflash2

# Run offline W8A8 INT8 quantization (lm_head, vision, PLE, HC, GDN, and indexer remain BF16):
docker run --rm --ipc=host --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
  -v "$(pwd)":/work -v /data/models:/data/models \
  harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b075-20261203-2255 \
  python3 /work/scripts/quantize_qwen4_w8a8_int8.py \
    --src /data/models/Qwen4-35B-A3B \
    --dst /data/models/Qwen4-35B-A3B-EXPERTS-INT8
```

### 2. Build All 27 Native `gfx928` HIP Extensions & Launch

```bash
# Build all 27 native gfx928 HIP extensions (8 parallel workers by default)
docker run --rm --ipc=host --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
  -v /opt/hyhal:/opt/hyhal -v "$(pwd)":/work \
  harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b075-20261203-2255 \
  python3 /work/scripts/build_kernels.py

# Launch R37 Fast + 3-Tier HiCache + Vision VL Profile (Recommended: GPU 0, Port 18420, bs=6)
bash scripts/launch_r37_fast_hicache.sh 0 18420 6

# Run full functional, streaming, NIAH, and Vision (VL) regression suite
python3 scripts/test_r37_full_suite.py --port 18420
```

> Full technical report: [`docs/2026-12-16-r37-gfx928-kernels-and-hicache.md`](./docs/2026-12-16-r37-gfx928-kernels-and-hicache.md).

---

## License

Original work copyrighted by DocPang and eligible for relicensing is licensed under [MIT + NO CLAUDE (MITNC-1.0)](LICENSE), excluding Anthropic and the parties defined by that license. Third-party code, upstream-derived material, models, firmware and runtimes retain their respective licenses. See [LICENSE_SCOPE.md](LICENSE_SCOPE.md) for scope.
