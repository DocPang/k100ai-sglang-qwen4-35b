# R41 Technical Report: 2.84× L1 GPU KV Expansion (`1.35M / Card`), 32 Native `gfx928` HIP Kernels & 64 GB HBM Physical Ceiling Sweep

Date: 2026-12-24  
Platform: Hygon K100AI (`gfx928`, 64 GB / `65,520 MiB` HBM, DTK 26.10, SGLang 0.5.22)  
Models: `Qwen4-35B-A3B-EXPERTS-INT8` + `Qwen4-35B-A3B-Dflash2` (`block_size=6`, `BF16` Draft KV)

## 1. Motivation & Hard Constraints

In `v3.7.0-r37`, a single 64 GB K100AI card running `Qwen4-35B-A3B-EXPERTS-INT8` + `DFlash2 (bs=6, bf16)` + 3-tier HiCache was capped at `MEM_FRAC=0.76` (`474,176` L1 GPU KV tokens). Pushing higher triggered OOMs on long-context prefill or multi-image 4K Vision (VL) workloads because:

1. **Draft KV Pool Mirroring**: SGLang allocated the DFlash2 Draft KV pool 1:1 with the target L1 KV pool (`~4.46 GB` HBM + `~14.4 GB` Host RAM), even though DFlash2 only attends over `draft_window_size=2048`.
2. **Remaining BF16 Linear / HC / LM Head Weights**: Unquantized linear layers, HyperConnection projections, and `lm_head` occupied `~8.3 GB` of HBM in BF16.
3. **QSA Prefill Logits Peak & Unbounded Vision Concurrency**: QSA prefill allocated a large temporary logits workspace, and concurrent 4K vision requests stacked multi-gigabyte activation spikes on top of long-context KV.

R41 was engineered under **five strict non-negotiable constraints**:
- Zero drop in DFlash2 draft acceptance rate (preserve `BF16` Draft KV and `BF16` `embed_tokens`).
- Zero drop in single-concurrency (`C=1`) decode or prefill speed (zero GTT host-RAM paging).
- Support up to `--max-running-requests 8` (`--max-mamba-cache-size 24`, `--cuda-graph-bs-decode 1 2 4 8`).
- Strictly serialize Vision (VL) to single concurrency per card (`QWEN4_VL_MAX_CONCURRENCY=1`) and donate all saved HBM to L1 GPU KV.
- Empirically prove the exact physical `MEM_FRAC` ceiling on 64 GB HBM under 1M NIAH + 4K VL + `C=8` mixed stress.

## 2. Engineering Changes (R37 → R39 → R41)

### 2.1 R39 4-Kernel Rewrite (Included in R41, 27 → 31 Kernels)
- `kernels/gfx928_int8_moe_v4_r39.hip`: Adaptive dual-path INT8 MoE v4.
- `kernels/gfx928_hc_r39.hip`: Fused HyperConnection Mix + CombineNorm.
- `kernels/r39_gdnmono_gfx928.hip`: 512-block GDN fused pre/post kernel.
- `kernels/gfx928_bf16_lm_head_mmac_r39.hip`: Coalesced BF16 MMAC LM Head for `M=9..64`.

### 2.2 R41-A: Compact Ring BF16 Draft KV (`-4.14 GB` HBM, `-14.11 GB` Host RAM)
- Files: `patches/sglang/r41_pool_configurator.py`, `patches/sglang/r41_kv_cache_configurator.py`, `patches/sglang/r41_dflash_worker_v2.py`, `patches/sglang/r36_dflash2_model.py`.
- Decouples the DFlash2 Draft KV pool size from the target L1 KV pool into a compact ring (`req_pool_size=27 × ring_cap=2560 = 69,120` tokens = `0.32 GB` BF16).
- Preserves full BF16 precision in Draft KV so `spec_accept_length` stays lossless.

### 2.3 R41-B: W8A16 MMAC (`M=1..64`) + Zero-Alloc HIP Dequant (`-4.15 GB` HBM, 31 → 32 Kernels)
- Files: `kernels/r41_w8a16_mmac.hip` (`ext_build_w8a16_r41`), `patches/sglang/r37_unquant.py`, `patches/sglang/r37_hyperconnection.py`, `patches/sglang/logits_processor_r9.py`.
- Quantizes `unquant` linear weights, HyperConnection projections, and `ParallelLMHead` in-place to per-channel INT8 after loading, dispatching `M=1..64` directly to native `r41_w8a16_mmac.hip` and reusing a single pre-allocated scratch buffer (`_R41_DEQUANT_BUF`) for larger prefill batches.
- Locks `QWEN4_VRAM_OPT_EMBED_I8=0` so `embed_tokens` stays BF16.

### 2.4 R41-C: QSA Logits Peak Budget + Single-Concurrency Vision Gate
- Files: `patches/sglang/r41_qsa_indexer.py`, `patches/sglang/r41_mqa_gfx928.py`, `patches/sglang/serving_chat_r37.py`.
- Sets `QWEN4_QSA_PREFILL_LOGITS_BUDGET_MB=128` (`-384 MiB` peak workspace).
- Enforces `QWEN4_VL_MAX_CONCURRENCY=1` via `asyncio.Semaphore(1)` across both streaming and non-streaming OpenAI chat completion paths in `serving_chat_r37.py`.

## 3. Empirical 64 GB HBM Ceiling Sweep (`hcu1`, `QWEN4_VL_MAX_CONCURRENCY=1`)

| `MEM_FRAC` | L1 GPU KV | `avail` (post-graph) | Peak HBM (`65,520 MiB`) | Verdict |
|---|---:|---:|---:|---|
| **`0.86`** | **`1,346,496` (`1.284M`)** | `5.58 GB` | **`64,490 MiB`** (`1,030 MiB` free) | **PASS — Exact physical ceiling, 0 OOM, 0 GTT paging** |
| `0.87` | `1,408,704` (`1.343M`) | `4.96 GB` | `65,456 MiB` (`64 MiB` free) | **FAIL** — HTTP 500 `torch.OutOfMemoryError` (`96 MiB`) on 2nd 4K VL after 200K NIAH |
| `0.88` | `1,470,912` (`1.403M`) | `4.29 GB` | `65,313 MiB` | **FAIL** — GTT paging after 200K NIAH (`4K VL` `8.7s → 66.74s`) |
| `0.89` | `1,533,120` (`1.462M`) | `3.67 GB` | `65,456 MiB` | **FAIL** — Severe GTT paging (`2.5×` text slowdown: `MATH C=1 48.2 tok/s`) |

## 4. Production Verification (`hcu2` Stress Suite & `hcu4–7` Zero-Downtime Rollout)

### 4.1 Single-Concurrency (`C=1`) on `hcu2` (`MEM_FRAC=0.86`)
- `MATH C=1`: `116.2 tok/s` cold / **`139.2 tok/s` post-1M warm**.
- Standard `C=1`: `84.7 tok/s` E2E / `90.2 tok/s` decode (`TTFT 184 ms`, `spec_accept_length = 3.217`).
- 1M NIAH (`1,000,138` tokens): `642.70 s` cold prefill (`1,556.1 tok/s`), **exact recall `GAMMA-8421-DELTA`**.
- Post-1M 4K VL (`3840×2160`, `C=1`): **`8.75 s`**, exact recognition (`BLUE`).

### 4.2 Multi-Concurrency (`C=4 / 8 / 16 / 24`) on `hcu2` (`MEM_FRAC=0.86`)
- `C=4`: `160.2` E2E / `203.7` decode tok/s.
- `C=8`: **`230.7`** E2E / **`287.8`** decode tok/s.
- `C=16`: **`234.3`** E2E / **`539.2`** decode tok/s.
- `C=24`: **`228.0`** E2E / **`780.6`** decode tok/s.
- Mixed Stress (`C=8` text + `2×` 4K VL): `TXT=8/8`, `VL=2/2` (`RED 18.82s`, `GREEN 27.74s`), `wall=28.22s`, peak `63,760 MiB`, zero OOM.
- Full-suite peak HBM: **`64,716 / 65,520 MiB`** (`804 MiB` free), zero OOM / retraction / Traceback.

### 4.3 4-Card Production Rollout (`hcu4–7`, `scripts/launch_r41_agent_prod.sh`)
- Rolled out in two waves (`hcu4 + hcu5`, then `hcu6 + hcu7`) behind `qwen4-35b-router-4to7` with zero downtime.
- Total L1 GPU KV across 4 cards: **`5,385,984` tokens (`5.39M`)**, `--hicache-ratio 1.5`, host RAM `110 GiB` available, `/dev/shm` `181 GiB` available, `0` error logs across all 4 workers.
