# R22 Release Notes: Persistent FFN Monokernel + MTP=0 Zero-Copy In-Place GDN State Update

**Date:** 2026-12-08  
**Target Hardware:** Hygon K100AI (`gfx928`, 120 CUs, 64 GB HBM, 8 MB L2)  
**Stack:** DTK 26.10 · SGLang 0.5.22 · Qwen4-35B-A3B (`Experts-Only W8A8 INT8`)

## 1. Persistent FFN Monokernel (`gfx928_ffn_monokernel_r22.hip`)

### Motivation
On `gfx928`, each decoder layer's FFN stage (`M = 1..8`) previously launched **19 separate HIP kernels** (GroupedGemmaRMSNorm, HyperConnection down/reduce/quant/up+mix, Router GEMV/reduce/TopK, Shared Expert gate/W13/SiLU/quant/W2/fused-add, Routed MoE quant/bucket/W13/quant/W2/reduce, HyperConnection combine). Across 40 target layers + 1 MTP draft layer, this generated ~780 launches per MTP step with ~5–7 ms of dispatch/drain bubbles and repeated activation HBM traffic.

### Design
- **240 persistent threadblocks** (`2 blocks/CU`, `256 threads/block` = `960 Wave64s`, `__launch_bounds__(256, 2)` for 128 VGPRs/thread and zero scratch spill).
- **Sense-reversing global atomic barrier (`grid_barrier`)** inside a standard `hipLaunchKernel`: verified 100% deadlock-free inside `HIP Graph` capture/replay at **`1.268 µs` per barrier**.
- **8-Phase Single-Launch Pipeline** (`~380 KB` L2-resident static workspace):
  1. `Phase 0`: `GroupedGemmaRMSNorm` (`4 × 2048`)
  2. `Phase 1`: `HC Down-Proj (256 × 8192 BF16)` overlapped with `HC Inject Gate (4 × 8192 BF16)`
  3. `Phase 2`: In-LDS `mid_q` quantization + 16-lane sub-warp `INT8 sdot4` `HC Up-Proj + Sigmoid + Mean-4 Mix`
  4. `Phase 3`: `Router GEMV (256 × 2048)` + `Shared Gate (1 × 2048)` + 2-pass L2 `quant_x_2048` in parallel
  5. `Phase 4`: Pure-register `Wave64` Softmax + Top-8 + Renorm + Wave64 parallel bucketer (Block 0) **overlapped** with `Shared Expert W13 + SiLU` (Blocks 1..239)
  6. `Phase 5`: Expert-grouped `Routed Experts W13 + SiLU` (`sdot4`) + Shared Expert `s_mid` quantization
  7. `Phase 6`: `Routed Experts moe_mid` quantization
  8. `Phase 7`: Balanced 16-lane sub-warp `2× int4` (`128-bit`) `Routed W2 + Shared W2 * sgate + HC Combine` directly in registers (**zero `atomicAdd`**, zero `ffn_out` HBM round-trip)

### Microbenchmark (`HIP Graph` replay, lossless `cos = 0.999993–0.999996`)
- `M=1 (U=8)`: **`112.6 µs`** (vs R21 19-kernel `~189 µs`, **1.68×**)
- `M=2 (U=11)`: **`144.9 µs`**
- `M=4 (U=16)`: **`227.3 µs`** (saves `~70–100 µs/layer`)
- `M=8 (U=18)`: **`367.4 µs`**

## 2. MTP=0 Zero-Copy In-Place GDN State Update (`gfx928_gdn_verify_r22.hip`)

### Motivation
When Adaptive MTP switches to `steps=0` (`C ≥ 8`, `draft_token_num == 1`), there are no speculative drafts to roll back. Yet `GDNAttnBackend` still wrote the 30-layer BF16 SSM state (`1.44 GB` at `C=24`) to `intermediate_ssm`, and `update_mamba_state_after_mtp_verify` copied that `1.44 GB` back into `ssm_states` (`4.86 ms/step` = `38.7%` of visible GPU time at `C=24`).

### Design
- `gfx928_gdn_verify_r22.hip`: when `cache_steps == 1`, writes updated `(s0, s1)` directly in-place to `ssm_states[h0_indices[b]]` (zero writes to `intermediate_ssm`).
- `hcu_speculative_kda_r22.py` + `hcu_kda_backend_r22.py` + `spec_utils_r22.py` + `hybrid_linear_attn_backend_r22.py`: passes `batch.spec_info.draft_token_num` into `update_mamba_state_after_mtp_verify`; when `draft_token_num == 1`, skips the `intermediate_ssm → ssm_states` scatter entirely, while preserving `conv` window updates and lazy radix page-boundary tracking (`mamba_track_indices`, copied from `ssm_states.unsqueeze(2)` with R21's `8.4 µs` empty-track early-exit).

## 3. Single-Card End-to-End Benchmarks (`TP=1`, 128K ctx, `mamba_ratio=0.80`)

| Concurrency | R20 (`dec_sum` / per-req) | **R22 (`dec_sum` / per-req)** | **R22 Peak Step** | Gain vs R20 |
| :--- | :---: | :---: | :---: | :---: |
| **`C=1`** | `69.1 / 69.1 tok/s` | **`73.7 / 73.7 tok/s`** (TTFT `247ms`, math **`81.2 tok/s`**) | **`79.04 tok/s`** | **+6.7%** |
| **`C=4`** | `148.2 / 37.0 tok/s` | **`173.3 / 43.3 tok/s`** | **`183.62 tok/s`** | **+16.9%** |
| **`C=8`** | `184.7 / 23.1 tok/s` | **`205.6 / 25.7 tok/s`** | **`209.53 tok/s`** | **+11.3%** |
| **`C=16`** | `290.6 / 18.2 tok/s` | **`330.4 / 20.6 tok/s`** | **`335.16 tok/s`** | **+13.7%** |
| **`C=24`** | `359.9 / 15.0 tok/s` | **`397.2 / 16.6 tok/s`** | **`414.90 tok/s`** | **+10.4%** |
