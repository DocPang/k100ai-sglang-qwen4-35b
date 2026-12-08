# 2026-12-08 Engineering Log: R20 4-in-1 Optimization (Sub-warp INT8 HC, Mamba Slot Slimming, Shared INT8 PLE & Adaptive MTP BS=8 Fix)

- **Date**: `2026-12-08`
- **Hardware**: `Hygon K100AI (gfx928, 64 GB HBM, 120 CUs, Wave64)`
- **Stack**: `SGLang 0.5.22 + DTK 26.10 + Qwen4-35B-A3B (Experts-Only W8A8 INT8, TP=1, 128K context, Adaptive MTP)`
- **Comparison**: `R20` (`TP=1`, 128K, `mamba-full-memory-ratio=0.80`, shared INT8 PLE) vs `R19` baseline (`TP=1`, 128K, `mamba-full-memory-ratio=1.20`, shared BF16 PLE)

---

## 1. Summary of 4 Optimizations Landed in R20

### 1.1 Item 1 — 16-Lane Sub-warp INT8 `sdot4` HyperConnection Kernel (`gfx928_hc_sw16_r20.so`)
- **Motivation**: Profiling R18 `C=1` decode (`57.73 ms`, `5,630` launches) identified `hc_mix_up_fuse_kernel<4>` as the #1 GPU hotspot (`15.76 ms`, **27.3%** of total GPU time).
- **Implementation**: Replaced the 4-kernel prototype (which regressed to `0.92×` at `M=1` due to extra launch/allocation overhead) with a 3-kernel 16-lane sub-warp `int4` + `sdot4` fused HyperConnection mix kernel (`gfx928_hc_sw16_r20.hip` + `hyperconnection_r20.py`).
- **Microbenchmark (K100AI, `gfx928`, 80 HC sites)**:
  - `M=1`: `27.7 → 20.3 μs` (**1.37×**)
  - `M=4`: `48.1 → 34.6 μs` (**1.39×**)
  - `M=8`: `81.7 → 55.7 μs` (**1.47×**)
  - Numerical accuracy: `cos = 0.999999` across all tested batch sizes.

### 1.2 Item 2 — Mamba/GDN Recurrent State Slot Slimming (`5 → 3` slots/req)
- **Finding**: `--mamba-radix-cache-strategy no_buffer` is incompatible with QSA compressed addressing (`AssertionError: no_buffer only supports page_size=1`, whereas QSA requires `page_size=64`).
- **Solution**: Enabled `--mamba-radix-cache-strategy extra_buffer_lazy` together with `SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1`, reducing Mamba state slot usage from **`5 → 3` slots per request** under MTP=3.
- **Impact**:
  - At `--mamba-full-memory-ratio 0.80` (`82` Mamba slots), `max_running_requests` rises to **`27`** (previously required `ratio=1.20` for `24`).
  - HBM FP8 KV cache capacity increases from `540,864` → **`679,936` tokens (+139,072 / +25.7%)**, with `4.56 GB` HBM still free.

### 1.3 Item 3 — `lm_head` INT8 Batch Threshold & QSA MTP Index Sharing Verification
- **Microbenchmark (`248,320 × 2,048` `lm_head`, INT8 `sdot4` vs BF16 `matmul`)**:
  - `M=1`: `1.84 → 0.67 ms` (**2.75×**)
  - `M=4`: `1.59 → 0.70 ms` (**2.29×**)
  - `M=8`: `1.60 → 1.33 ms` (**1.20×**)
  - `M=12`: `1.66 → 2.41 ms` (`0.69×`, crossover)
- Confirmed the `M <= 8` threshold in `logits_processor_r9.py` is already optimal for both target and MTP draft `lm_head`, and verified R19 QSA MTP index sharing (`eagle_worker_v2_r19.py`) is active.

### 1.4 Item 4 — Shared Per-Row INT8 PLE Table + Adaptive MTP `BS=8` Dip Fix
- **Shared Per-Row INT8 PLE (`/dev/shm/qwen4_ple_int8_shared/`)**:
  - Quantized the `160,003,584 × 128` BF16 PLE table (`38.15 GiB`) offline on GPU into per-row INT8 weights (`19.07 GiB`) + BF16 per-row scales (`305 MiB`) = **`19.37 GiB`**, saving **`18.78 GiB` (-49.2%)** host RAM and halving PCIe UVA gather bandwidth.
  - **Key Bug Fix (`hcu_qwen4_exp_r20.py`)**: During weight loading, `hcu_sglang/models/qwen/qwen4_exp.py` intercepted `.ngram_embedding.shard_N.weight` and copied BF16 shards directly into the pre-quantized INT8 mmap (`target.copy_(source.to(dtype=int8))`), truncating sub-1.0 values to `0/±1`. Skipping those 128 shards when `_r20_prequant_int8` is set both preserves full precision and cuts model weight load time from **`60.2 s → 25.37 s` (2.37× faster cold start)**.
  - **Post-boot Integrity Verification** (against BF16 reference): `row 0: cos=0.999986`, `row 100: cos=0.999981`, `row 1M: cos=0.999981`, `row 50M: cos=0.999977`.
- **Adaptive MTP `BS=8` Dip Fix (`adaptive_mtp_k100ai_r20.json`)**:
  - Updated adaptive speculative thresholds to `{"1": [3], "4": [0, 1, 3], "8": [0]}` (disabling speculative steps at `BS >= 8`), eliminating the `C=8` throughput dip and TTFT spike.

---

## 2. Single-Card Streaming Benchmark: R20 vs R19 (`TP=1`, 128K)

Test profile: 4 distinct long-context prompts (~1K tokens each), `200` output tokens, `temperature=0.0`, `enable_thinking=False`, streaming SSE.

| Concurrency | R19 E2E Agg | R20 E2E Agg | E2E Delta | R19 Decode Agg / Per-Req | R20 Decode Agg / Per-Req | R19 TTFT | R20 TTFT |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C=1` | 62.9 tok/s | **63.5 tok/s** | +1.0% | 69.0 / 69.0 tok/s | **69.1 / 69.1 tok/s** | 294 ms | **269 ms** (-8.5%) |
| `C=4` | 132.0 tok/s | **132.3 tok/s** | +0.2% | 142.3 / 35.6 tok/s | **148.2 / 37.0 tok/s** (+4.1%) | 250 ms | 528 ms |
| `C=8` | 114.1 tok/s | **173.4 tok/s** | **+52.0%** | 194.2 / 24.3 tok/s | 184.7 / 23.1 tok/s | 1,453 ms | **605 ms** (-58.4%) |
| `C=16` | 270.8 tok/s | **275.2 tok/s** | +1.6% | 285.2 / 17.8 tok/s | **290.6 / 18.2 tok/s** (+1.9%) | 647 ms | 664 ms |
| `C=24` | 328.2 tok/s | **347.2 tok/s** | **+5.8%** | 353.9 / 14.7 tok/s | **359.9 / 15.0 tok/s** (+1.7%) | 1,119 ms | **546 ms** (-51.2%) |

- Peak single-card decode step throughput at `C=24` reached **`376.28 tok/s`** with Mamba cache usage at `52/82` (63%).
- Weight load time reduced from `60.2 s` → **`25.37 s`** (`-57.9%`); shared host PLE footprint reduced from `38.15 GiB` → **`19.37 GiB`** (`-49.2%`).

---

## 3. Reusable Launch Configuration

Key R20 flags (encapsulated in `launch_r20_card.sh`):

```bash
-e QWEN4_PLE_INT8_SHM_DIR=/dev/shm/qwen4_ple_int8_shared \
-e SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1 \
--mamba-full-memory-ratio 0.80 \
--mamba-radix-cache-strategy extra_buffer_lazy \
--speculative-adaptive \
--speculative-adaptive-config /work/adaptive_mtp_k100ai_r20.json \
--cuda-graph-bs-decode 1 2 4 8 12 16 24
```
