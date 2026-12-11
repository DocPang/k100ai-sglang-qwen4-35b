# R24 → R35 + Bitmask Engineering Log: 1M-Context Prefill Scaling, Qwen4 Reasoning Parser (#56330), and gfx928 Triton Structured Outputs

**Date**: 2026-12-11  
**Target Hardware**: Hygon K100AI (`gfx928`, 64 GB HBM, `TP=1` per card, 4-card production cluster)  
**Runtime Stack**: DTK 26.10 + SGLang 0.5.22 + `Qwen4-35B-A3B-EXPERTS-INT8` + `Qwen4-35B-A3B-Dflash2` (`block_size=4`, `fp8_e4m3` draft KV)

---

## 1. Motivation

Following the R23 release (which focused on DFlash2 speculative decoding and barrier-free GDN decode fusion), three production bottlenecks remained for enterprise Agent & Long-Context workloads:

1. **Long-Context Prefill Throughput (32K → 1M tokens)**: At >64K context lengths, QSA Indexer logits tiling, MQA scratch reallocations, unsorted sparse Top-K blocks, and Triton 3.7.0 MoE configs throttled single-card prefill speed.
2. **Qwen4 Thinking & Tool-Call Reliability**: Literal `</think>` tokens inside reasoning traces could prematurely terminate thinking blocks (SGLang `#56330`), and `qwen4` reasoning parser + `qwen3_coder` tool calling needed clean streaming/non-streaming separation.
3. **Structured Output (JSON Schema / Grammar)**: `xgrammar` / SGLang grammar bitmask application lacked a native `gfx928` Triton in-place kernel (`bitmask_ops.py`).

---

## 2. Round-by-Round Engineering Summary (R24 → R35 + Bitmask)

| Round | Files Added / Updated | Key Engineering Change |
|---|---|---|
| **R24** | `kernels/gfx928_int8_moe_v3_fb_r24.hip`, `patches/sglang/w8a8_int8_r24.py` | Wave64-bucket INT8 MoE v3 fallback kernel & clean W8A8 dispatch routing. |
| **R25** | `kernels/gfx928_prefill_r25.hip`, `patches/sglang/causal_conv1d_r25.py`, `patches/sglang/gfx928_prefill_r25_reg.py` | Native `gfx928` HIP kernels for `causal_conv1d_varlen_fwd` (`W<=4`, BF16) and LDS+Wave64 fused QSA MQA Prefill (`d=128`). |
| **R26–R27** | `configs/moe_configs_r26/*.json`, `patches/sglang/chunk_o_r26.py`, `patches/sglang/wy_fast_r27.py` | Re-tuned Triton 3.7.0 W8A8 MoE configs (`N=256/512`) and FLA Gated Delta Rule (`chunk_o`, `wy_fast`) prefill tile tuning for `gfx928`. |
| **R29** | `patches/sglang/hyperconnection_r29.py` | Updated HyperConnection mix/combine fusion path for prefill + decode stability. |
| **R30** | `patches/sglang/alignment_r30.py`, `patches/sglang/sgl_kernel_moe_r30.py` | Optimized MoE block alignment and `sgl_kernel` routing ops (`32K` warm prefill `2,926 → 3,182 tok/s`). |
| **R31** | `patches/sglang/sparse_attn_r31.py`, `patches/sglang/qwen_sparse_attn_backend_r31.py` | Descending-sort sparse Top-K indices (pushing `-1` padding to the tail for early exit) + `64 KiB` LDS guard (`block_n <= 32, stages = 1`) on `gfx928`. |
| **R32–R33** | `patches/sglang/qsa_prefill_r32.py`, `patches/sglang/hcu_ple_shm_r32.py` | Pre-sorted QSA block expansion avoiding redundant sorts + shared-memory INT8 PLE offload (`32K` warm prefill jumps `3,272 → 3,929 tok/s`, **+20.1%**). |
| **R34** | `patches/sglang/reasoning_parser_r34.py`, `patches/sglang/serving_chat_r34.py` | Dedicated `qwen4` reasoning parser splitting on the last `</think>` in non-streaming mode (`#56330` fix) + verified multi-turn thinking and `qwen3_coder` tool calling. |
| **R35** | `patches/sglang/qsa_indexer_r35.py`, `patches/sglang/mqa_gfx928_r35.py`, `patches/sglang/fast_topk_r35.py` | Raised QSA prefill logits budget (`128 MiB → 512 MiB`), 512 MiB persistent FP32 MQA scratch + optimal `64×128`/`64×256` tile routing, and lowered `fast_topk` (`topk=512`) threshold from `batch >= 512` to `batch >= 128` with persistent scratch. |
| **Bitmask** | `patches/sglang/bitmask_ops_gfx928.py` | Native `gfx928` Triton in-place `apply_token_bitmask_inplace_kernel` enabling zero-fallback JSON Schema / structured output decoding. |

---

## 3. Verified Benchmarks (Single Card Hygon K100AI 64 GB, `TP=1`)

### 3.1 Warm Prefill Progression (R28 → R33)

| Revision | 4K Prefill | 8K Prefill | 16K Prefill | 32K Prefill | Decode (`C=1`) |
|---|---:|---:|---:|---:|---:|
| **R28** | — | 2,807.2 tok/s (8.5K) | 3,155.2 tok/s | 2,866.4 tok/s (30K) | 70.0 tok/s |
| **R29** | 2,629.5 tok/s | 3,814.7 tok/s | 3,131.3 tok/s | 2,926.3 tok/s | 61.5 tok/s |
| **R30** | 4,264.2 tok/s | 4,051.4 tok/s | 3,620.5 tok/s | 3,181.5 tok/s | — |
| **R31** | 4,297.5 tok/s | 4,103.5 tok/s | 3,696.8 tok/s | 3,272.3 tok/s | 63.8 tok/s |
| **R32** | **4,316.2 tok/s** | 4,167.9 tok/s | 4,042.6 tok/s | **3,928.7 tok/s** | 65.1 tok/s |
| **R33** | 4,301.9 tok/s | **4,179.5 tok/s** | **4,044.9 tok/s** | 3,912.1 tok/s | 66.7 tok/s |

### 3.2 R35 Production Verification Suite (1M Context + DFlash2 `bs=4` FP8 Draft KV)

- **Single-Stream Decode (`C=1`)**: **`73.4 tok/s`** (`128` tokens in `1.743 s`)
- **2-Way Concurrent Decode (`bs=2` CUDA Graph)**: **`104.6 tok/s` aggregate** (`256` tokens in `2.448 s`)
- **Long-Context Fresh Prefill Scaling (Single 64 GB K100AI)**:

| Input Length (tokens) | Elapsed Time | Fresh Prefill Throughput | Needle-in-a-Haystack (NIH) |
|---:|---:|---:|---|
| 5,569 | 1.72 s | **3,239.0 tok/s** | — |
| 11,134 | 3.10 s | **3,593.1 tok/s** | — |
| 22,668 | 6.34 s | **3,574.5 tok/s** | — |
| 45,280 | 12.59 s | **3,596.6 tok/s** | — |
| 86,967 (64K NIH) | 24.97 s | **3,482.7 tok/s** | PASS (100% exact recall) |
| 263,909 (180K) | 86.57 s | **3,048.4 tok/s** | — |
| 392,345 (256K NIH) | 144.33 s | **2,718.3 tok/s** | PASS (100% exact recall) |
| 542,457 (370K) | 206.67 s | **2,624.8 tok/s** | — |
| 820,969 (560K) | 346.03 s | **2,372.5 tok/s** | — |
| **952,910 (~1M)** | **425.40 s** | **2,240.0 tok/s** | Single-card OOM-free completion |

### 3.3 Reasoning, Tool-Call & Structured Output Regression Suite

All 6 production feature gates verified `PASS`:
- `think=True` non-streaming arithmetic (`17 × 23 = 391`)
- `think=True` SSE streaming
- `think=False` zero-reasoning-leak (`reasoning_content` length `0`)
- SGLang `#56330` literal `</think>` inside reasoning trace (clean separation, zero leak into final `content`)
- Multi-turn thinking preservation
- `qwen3_coder` OpenAI tool calling + `bitmask_ops_gfx928` structured JSON output
