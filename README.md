# Qwen4-35B-A3B on Hygon K100AI (`gfx928`) — SGLang R35 + Bitmask

> **Production-ready 1M-context single-card & 4-card inference stack for `Qwen4-35B-A3B-EXPERTS-INT8` + `DFlash2` on Hygon K100AI (64 GB HBM, `gfx928`) with DTK 26.10 & SGLang 0.5.22.**

![Qwen4-35B-A3B R35 + Bitmask Performance on Hygon K100AI](./assets/r35_performance.svg)

---

## Highlights (`v3.5.0-r35`)

- **Single-Card ~1M Context Fresh Prefill**: Sustained **`2,240.0 tok/s`** at **`952,910` tokens** (`425.4 s` end-to-end, OOM-free on a single 64 GB K100AI), with **100% exact Needle-in-a-Haystack (NIH)** recall verified at **64K (`3,482.7 tok/s`)** and **256K (`2,718.3 tok/s`)**.
- **R28 → R35 Prefill Acceleration (+37% at 32K)**: Warm prefill reaches **`4,316.2 tok/s`** (4K) and **`3,928.7 tok/s`** (32K) via native `gfx928` `causal_conv1d_varlen` + QSA MQA HIP kernels, re-tuned Triton 3.7.0 MoE configs, pre-sorted QSA block expansion, `64 KiB` LDS guards, and **512 MiB** persistent QSA Indexer / MQA scratch buffers.
- **High-Speed DFlash2 Speculative Decode**: **`73.4 tok/s`** single-stream (`C=1`, `block_size=4`, `fp8_e4m3` draft KV) and **`104.6 tok/s`** aggregate at `C=2` (`bs=2` CUDA Graph), built atop 24 native `gfx928` HIP extensions (`sdot4` INT8 MoE, barrier-free GDN fusion, fused HyperConnection, INT8 LM Head).
- **Native `gfx928` Triton Structured Output (Bitmask)**: New `patches/sglang/bitmask_ops_gfx928.py` implements in-place bitwise logits masking in Triton for zero-fallback JSON Schema / xgrammar constrained decoding.
- **Qwen4 Reasoning Parser (`#56330` Fix) + Tool Calling**: Dedicated `--reasoning-parser qwen4` (`reasoning_parser_r34.py` + `serving_chat_r34.py`) splits on the last `</think>` in non-streaming mode so literal `</think>` strings inside reasoning traces never leak into `content`, paired with verified `--tool-call-parser qwen3_coder`.
- **3-Tier HiCache + Shared INT8 PLE**: GPU L1 FP8 KV + Host L2 + `80 GiB` `/dev/shm` L3 file backend (`write_through_selective`), plus cross-card shared-memory INT8 PLE offloading (`hcu_ple_shm_r32.py`).

---

## Verified Benchmarks (Single Card Hygon K100AI 64 GB, `TP=1`)

### 1. R35 Long-Context Fresh Prefill Curve (5.5K → 953K Tokens)

Measured with `Qwen4-35B-A3B-EXPERTS-INT8` + `DFlash2` (`block_size=4`, `fp8_e4m3` target & draft KV, `--context-length 1048576`, `--mem-fraction-static 0.81`, `--chunked-prefill-size 2048`):

| Context Length (tokens) | Elapsed Time | Fresh Prefill Speed | Verification |
|---:|---:|---:|---|
| 5,569 | 1.72 s | **3,239.0 tok/s** | Warmup / Short |
| 11,134 | 3.10 s | **3,593.1 tok/s** | Short |
| 22,668 | 6.34 s | **3,574.5 tok/s** | Mid |
| 45,280 | 12.59 s | **3,596.6 tok/s** | Mid |
| 86,967 (64K NIH) | 24.97 s | **3,482.7 tok/s** | NIH **100% PASS** |
| 263,909 (180K) | 86.57 s | **3,048.4 tok/s** | Long |
| 392,345 (256K NIH) | 144.33 s | **2,718.3 tok/s** | NIH **100% PASS** |
| 542,457 (370K) | 206.67 s | **2,624.8 tok/s** | Ultra-Long |
| 820,969 (560K) | 346.03 s | **2,372.5 tok/s** | Ultra-Long |
| **952,910 (~1M)** | **425.40 s** | **2,240.0 tok/s** | **Single-Card ~1M PASS** |

### 2. R28 → R35 Prefill Optimization Progression (Warm Prefill, `TP=1`)

| Revision | 4K Prefill | 8K Prefill | 16K Prefill | 32K Prefill | Key Changes |
|---|---:|---:|---:|---:|---|
| **R28** | — | 2,807.2 tok/s (8.5K) | 3,155.2 tok/s | 2,866.4 tok/s (30K) | Baseline post-R27 FLA tuning |
| **R29** | 2,629.5 tok/s | 3,814.7 tok/s | 3,131.3 tok/s | 2,926.3 tok/s | HyperConnection R29 fusion |
| **R30** | 4,264.2 tok/s | 4,051.4 tok/s | 3,620.5 tok/s | 3,181.5 tok/s | MoE alignment & `sgl_kernel` routing |
| **R31** | 4,297.5 tok/s | 4,103.5 tok/s | 3,696.8 tok/s | 3,272.3 tok/s | QSA descending sort + 64 KiB LDS guard |
| **R32** | **4,316.2 tok/s** | 4,167.9 tok/s | 4,042.6 tok/s | **3,928.7 tok/s** | Pre-sorted QSA blocks + INT8 PLE SHM |
| **R33** | 4,301.9 tok/s | **4,179.5 tok/s** | **4,044.9 tok/s** | 3,912.1 tok/s | Long-context stability & warm-cache verify |
| **R35** | 3,239.0 (fresh 5.5K) | 3,593.1 (fresh 11K) | 3,574.5 (fresh 22K) | 3,596.6 (fresh 45K) | **512 MiB QSA/MQA scratch + Fast TopK-512 + Bitmask + `#56330`** |

### 3. Decode & Feature Verification (`R35 + Bitmask`)

- **Decode (`C=1`, DFlash2 `bs=4`)**: **`73.4 tok/s`** (`128` tokens in `1.743 s`)
- **Concurrent Decode (`C=2`, `bs=2` CUDA Graph)**: **`104.6 tok/s`** aggregate (`256` tokens in `2.448 s`)
- **Regression Suite (6/6 PASS)**:
  - `think=True` non-streaming & SSE streaming
  - `think=False` zero-leak (`reasoning_content` empty)
  - SGLang `#56330` literal `</think>` handling inside reasoning traces
  - Multi-turn thinking continuity
  - `qwen3_coder` OpenAI tool calling & `bitmask_ops_gfx928` structured JSON output

---

## Repository Layout

```text
.
├── assets/
│   ├── r35_performance.svg                # Latest R35 + Bitmask 1M-context & prefill chart
│   ├── r23_performance.svg                # Historical R23 DFlash2 chart
│   ├── r22_performance.svg                # Historical R22 chart
│   └── r20_performance.svg                # Historical R20 chart
├── configs/
│   ├── qwen4-35b-int8-tp1.yaml            # HCU SGLang TP=1 launch config
│   ├── moe_configs_r26/                   # R26 tuned Triton 3.7.0 W8A8 MoE configs (N=256/512)
│   ├── moe_configs/                       # Baseline Triton MoE configs
│   └── adaptive_mtp_k100ai_r20.json       # Adaptive MTP threshold config
├── docs/
│   ├── 2026-12-11-r35-1m-longctx-prefill-and-bitmask.md  # R24–R35 + Bitmask engineering log
│   ├── 2026-12-08-r23-dflash2-gdn-fusion.md
│   ├── 2026-12-08-r22-monokernel-mtp0-inplace.md
│   ├── 2026-12-08-r20-4in1-optimization.md
│   └── 2026-12-06-multi-card-cache-pool-and-128k-tuning.md
├── kernels/                               # 24 native Hygon K100AI (gfx928) HIP kernels
│   ├── gfx928_int8_moe_v3_fb_r24.hip      # [NEW R24] Wave64-bucket INT8 MoE v3 fallback
│   ├── gfx928_prefill_r25.hip             # [NEW R25] Native causal_conv1d_varlen + QSA MQA prefill
│   ├── r23_gdnmono_gfx928.hip             # [R23] Barrier-free GDN fused pre/post
│   ├── r23_replayssm_gfx928.hip           # [R23] Native HIP ReplaySSM
│   └── ... (20 R5–R22 HIP kernels)
├── patches/sglang/                        # Mount-in SGLang 0.5.22 / hcu_sglang patches
│   ├── bitmask_ops_gfx928.py              # [NEW] gfx928 Triton in-place token bitmask (JSON/grammar)
│   ├── qsa_indexer_r35.py                 # [NEW R35] 512 MiB QSA prefill logits budget
│   ├── mqa_gfx928_r35.py                  # [NEW R35] 512 MiB persistent scratch + 64x128/64x256 tiles
│   ├── fast_topk_r35.py                   # [NEW R35] fast_topk (topk=512, batch>=128) + scratch
│   ├── reasoning_parser_r34.py            # [NEW R34] Qwen4 reasoning parser (#56330 fix)
│   ├── serving_chat_r34.py                # [NEW R34] OpenAI serving_chat reasoning/tool-call support
│   ├── qsa_prefill_r32.py                 # [NEW R32] Pre-sorted QSA block expansion
│   ├── hcu_ple_shm_r32.py                 # [NEW R32] Shared-memory INT8 PLE offload
│   ├── sparse_attn_r31.py                 # [NEW R31] Descending Top-K sort + 64KiB LDS guard
│   ├── qwen_sparse_attn_backend_r31.py    # [NEW R31] QSA backend prefill optimization
│   ├── alignment_r30.py / sgl_kernel_moe_r30.py
│   ├── hyperconnection_r29.py / wy_fast_r27.py / chunk_o_r26.py
│   ├── causal_conv1d_r25.py / gfx928_prefill_r25_reg.py / w8a8_int8_r24.py
│   ├── r23_combo_qwen4_exp.py / r23_dflash2_*.py
│   └── ... (R9–R22 patches)
└── scripts/
    ├── build_kernels.py                   # Builds all 24 gfx928 HIP extensions
    ├── launch_prod_r35_4to7.sh            # Production R35 + Bitmask launcher (single/multi-card)
    ├── launch_prod_r23_4to7.sh            # Legacy R23 launcher
    ├── quantize_qwen4_w8a8_int8.py        # Offline per-channel W8A8 INT8 MoE quantization
    └── quantize_ple_int8.py               # Offline INT8 PLE shared-memory quantization
```

---

## Quick Start (Reproduce R35 + Bitmask on Hygon K100AI)

### Prerequisites
- **Hardware**: 1× to 4× Hygon K100AI (64 GB HBM, `gfx928`), ≥ 128 GB host RAM, `/dev/shm` ≥ 128 GB (for shared INT8 PLE + 80 GiB L3 HiCache).
- **Container Image**: `harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b075-20261203-2255`
- **Models**:
  - Target: `/data/models/Qwen4-35B-A3B-EXPERTS-INT8` (quantized via `scripts/quantize_qwen4_w8a8_int8.py`)
  - Draft: `/data/models/Qwen4-35B-A3B-Dflash2`

### Step 1 — Clone & Quantize (if starting from BF16)

```bash
git clone https://github.com/DocPang/k100ai-sglang-qwen4-35b.git
cd k100ai-sglang-qwen4-35b

# Optional: offline W8A8 INT8 MoE quantization & shared INT8 PLE preparation
python3 scripts/quantize_qwen4_w8a8_int8.py --help
python3 scripts/quantize_ple_int8.py --help
```

### Step 2 — Build All 24 Native `gfx928` HIP Extensions

Run inside the DTK 26.10 + SGLang 0.5.22 container with this repo mounted at `/work`:

```bash
docker run --rm --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri   --group-add video -v /opt/hyhal:/opt/hyhal -v "$PWD:/work"   harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b075-20261203-2255   python3 /work/scripts/build_kernels.py
```

### Step 3 — Launch Production R35 + Bitmask Instance(s)

```bash
# Single card (e.g. HCU 4 -> 127.0.0.1:18424)
./scripts/launch_prod_r35_4to7.sh 4

# Or launch a 4-card cluster (HCU 4–7 -> ports 18424–18427)
for card in 4 5 6 7; do
  ./scripts/launch_prod_r35_4to7.sh "$card"
done
```

### Step 4 — Verify Reasoning (`#56330`), Tool Calls & Structured JSON Output

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:18424/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": 'Compute 17 * 23 and return JSON {"answer": int}.'}],
    response_format={
        "type": "json_schema",
        "json_schema": {
            "name": "math_result",
            "schema": {
                "type": "object",
                "properties": {"answer": {"type": "integer"}},
                "required": ["answer"],
            },
        },
    },
)
print(resp.choices[0].message)
```

---

## Release History

| Release | Date | Highlights |
|---|---|---|
| **[`v3.5.0-r35`](https://github.com/DocPang/k100ai-sglang-qwen4-35b/releases/tag/v3.5.0-r35)** | 2026-12-11 | **1M-context single-card prefill (`2,240 tok/s` @ 953K, `4,316 tok/s` warm 4K)**, 512 MiB QSA/MQA scratch, Fast TopK-512, Qwen4 `#56330` reasoning parser, `gfx928` Triton Bitmask structured outputs |
| [`v2.3.0-r23`](https://github.com/DocPang/k100ai-sglang-qwen4-35b/releases/tag/v2.3.0-r23) | 2026-12-08 | DFlash2 (`bs=4`) + Barrier-Free GDN Fusion + Production Plan B (`3.18M` 4-card KV) |
| [`v2.2.0-r22`](https://github.com/DocPang/k100ai-sglang-qwen4-35b/releases/tag/v2.2.0-r22) | 2026-12-08 | Persistent FFN Monokernel + MTP=0 In-Place GDN |
| [`v2.0.0-r20`](https://github.com/DocPang/k100ai-sglang-qwen4-35b/releases/tag/v2.0.0-r20) | 2026-12-08 | 4-in-1 Optimization (INT8 KV, Sub-warp HC, Shared INT8 PLE, Adaptive MTP) |
| [`v1.0.0-r15`](https://github.com/DocPang/k100ai-sglang-qwen4-35b/releases/tag/v1.0.0-r15) | 2026-12-05 | Initial `gfx928` W8A8 INT8 MoE & SGLang 0.5.22 port |

---

## License

Apache-2.0 — see [LICENSE](./LICENSE).
