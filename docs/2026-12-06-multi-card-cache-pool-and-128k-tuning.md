# 2026-12-06 Engineering Log: Multi-Card 3-Tier Cache Pool, Native `gfx928` QSA MQA & 128K High-Concurrency Tuning

Date: `2026-12-06`  
Hardware: `8× Hygon K100AI (gfx928, 64 GB HBM/card, 502 GiB Host RAM, 11 TB SSD RAID)`  
Stack: `SGLang 0.5.22 + DTK 26.10 + Qwen4-35B-A3B (Experts-Only W8A8 INT8, Adaptive MTP=3)`

---

## 1. Native `gfx928` QSA MQA Decode & INT8 KV Cache Kernels

### Root Cause
- On `gfx928`, `TileLang` fails with `LDS bank count is not defined for HCU architecture: gfx928`, forcing `qsa_mqa_decode` onto `torch_qsa_mqa_decode`.
- At 1M context, the PyTorch fallback materialized `1.07 GB` BF16 + `2.14 GB` FP32 temporary tensors per layer (`43.34 ms` per 10 layers at 1M, `4.75 ms` even at 64K), causing severe decode slowdown (`56.3 → 24.9 tok/s`) and `7.15 GB` CUDA Graph OOM.

### Fix & Verification (`gfx928_int8_kv.hip` + `mqa_gfx928.py`)
- Implemented 4 native HIP kernels for `gfx928`: `int8_kv_store`, `int8_kv_gather_compact`, `int8_kv_pack_prefill`, and `gfx928_qsa_mqa_decode`.
- **Microbenchmark (10 QSA layers @ 1M context)**:
  - `torch_qsa_mqa_decode`: `43.337 ms` (`3.21 GB` temp VRAM/layer)
  - `gfx928_qsa_mqa_decode`: **`0.075 ms`** (**578× faster**, `0` temp VRAM, `max_diff = 3e-6`)
  - `int8_kv_store` (4 tok, 10 layers): `0.062 ms`, `cos_k = 0.999973`, `cos_v = 0.999974`
- **Single-Card 1.14M INT8 KV Verification (`1,139,776` tokens, MTP=3)**:
  - `55.0 tok/s` cold / `61.1 tok/s` cached E2E (`66.9–83.4 tok/s` pure Decode).
  - **100% needle-in-a-haystack recall** verified at both **35,296 tokens** (`17.01 s`) and **108,895 tokens** (`51.28 s`).

---

## 2. 4-Card Commercial 3-Tier Cache Pool (`4×TP=1` + `sglang_router`)

### Key Patches
1. **Shared `/dev/shm` BF16 PLE Table (`hcu_ple_shm.py`)**:
   - Intercepted `hcu_sglang/models/qwen/ple.py` so all `TP=1` workers map a single `38.15 GiB` BF16 PLE table in `/dev/shm/qwen4_ple_shared`.
   - Saves **`114.5 GiB` RAM** across 4 cards (`267 GiB` across 8 cards); additional cards consume only `~25.5 GiB` RAM each including L2 HiCache.
2. **Cross-Card L3 Shared KV Cache (`kvcacheio_gfx928.py`)**:
   - Added a PyTorch fallback for missing `torch.ops.sgl_kernel.transfer_kv_per_layer_mla_pf_lf` on HCU, enabling `--enable-hierarchical-cache --hicache-storage-backend file` over `/dev/shm/qwen4_kv_l3` (`80 GiB` cap).
   - Verified **99.0% cross-card L3 cache hit** (`Card 0 write → Card 2 cold read`: `3,520 / 3,555` cached tokens).
3. **Throughput Bottleneck Fixes**:
   - Expanded `--cuda-graph-bs-decode` from `1 2 4 8` → **`1 2 4 8 12 16`** (eliminating the `bs > 8` eager-mode cliff).
   - Tightened `sglang_router` (`--policy cache_aware`) thresholds from `--balance-abs-threshold 4 --balance-rel-threshold 1.2` → **`--balance-abs-threshold 2 --balance-rel-threshold 1.1`**.

### Measured Scaling Benchmark (`1,191` prompt / `150` output tokens, 4 tenants, `temperature=0.0`)

| Setup | Concurrency | Pre-Fix Agg Throughput | Post-Fix Agg Throughput | Post-Fix Per-Req Avg | 4-Card Distribution | Scaling vs 4× 1-Card |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1-Card (`TP=1`) | C=1 | 52.4 tok/s | **54.0 tok/s** | 54.0 tok/s | — | Baseline |
| 1-Card (`TP=1`) | C=8 | 191.5 tok/s | **186.0 tok/s** | 24.0 tok/s | — | Baseline |
| 1-Card (`TP=1`) | C=16 | 100.3 tok/s | **215.5 tok/s** (+114.9%) | 13.5 tok/s | — | Baseline |
| 4-Card Pool | C=4 | 115.9 tok/s | **160.1 tok/s** (+38.1%) | 43.4 tok/s | `0 / 2 / 0 / 2` | 74.1% |
| 4-Card Pool | C=32 | 395.0 tok/s | **513.6 tok/s** (+30.0%) | 23.3 tok/s | `6 / 9 / 8 / 9` | 69.0% |
| 4-Card Pool | C=64 | 349.6 tok/s | **701.6 tok/s** (+100.7%) | 14.4 tok/s | `15 / 18 / 15 / 16` | **81.4%** |

---

## 3. Single-Card 128K High-Concurrency Profile (`C=24` Verified)

- **Bottleneck Identified**: `max_running_requests` was capped at `16` by Mamba/GDN state slots (`83 slots ÷ 5 slots/req = 16` under MTP=3), not by KV VRAM.
- **Re-balanced Config**: `--context-length 131072 --mamba-full-memory-ratio 1.20 --mem-fraction-static 0.91 --chunked-prefill-size 4096 --cuda-graph-bs-decode 1 2 4 8 12 16 24 32`.
- **Verified Results (Card 0)**:
  - `max_running_requests = 24` (`124` Mamba slots), `bs=[1, 2, 4, 8, 12, 16, 24]` CUDA Graphs captured cleanly, **`5.12 GB` HBM still free**.
  - L1 HBM KV: `540,864` tokens + L2 RAM KV: `540,928` tokens (`6.09 GB` host RAM).
  - Measured throughput: **`203.4 tok/s @ C=16`** (`12.7 tok/s/req`), **`230.1 tok/s @ C=24`** (`9.6 tok/s/req`, zero queueing).
  - Projected 8-card capacity: **`192` concurrent running requests**, **`~1,500 tok/s`** aggregate throughput.

---

## 4. Target 8-Card Production Architecture Notes

- **Prefer `8×TP=1` over `TP=4` on slow-P2P K100AI**: Avoids ~80 cross-card AllReduce syncs per token, preserves 4×–8× full-speed concurrent lanes and per-card fault isolation.
- **7+1 Tiered Dual-Pool**:
  - **7× High-Concurrency Pool** (`128K` cap, `24` concurrent/card, `chunked_prefill=4096`) for everyday 64K/128K traffic with zero long-tail head-of-line blocking.
  - **1× Long-Context Pool** (`512K–1M`, INT8 KV, `4–8` concurrent) sharing the same `/dev/shm` L3 pool for seamless cache handoff on long documents.
- **Cache Hit-Rate Roadmap**: 4-tier storage pool (`HBM → RAM L2 → /dev/shm L3 → SSD L4` where `1 TB SSD ≈ 90M FP8 KV tokens`) + gateway-level prompt canonicalization (static prefixes first, deterministic RAG chunk ordering, sorted tool schemas).
