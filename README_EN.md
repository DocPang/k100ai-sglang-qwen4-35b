# Qwen4-35B-A3B on Hygon K100AI (`gfx928`) — SGLang R37 + HiCache

<p align="center">
  <a href="./README.md">简体中文</a> | <b>English</b>
</p>

> **Production-ready `Qwen4-35B-A3B-EXPERTS-INT8` + `DFlash2` inference stack on Hygon K100AI (64 GB HBM, `gfx928`) with DTK 26.10 and SGLang 0.5.22, supporting single-card 1M context and native constrained decoding.**

![Qwen4-35B-A3B R35 + Bitmask Performance on Hygon K100AI](./assets/r35_performance.svg)

---

## Key Features

- **R37 Lossless `gfx928` Kernels & 3-Tier HiCache Fast Profile (New)**: Introduces three lossless HIP kernels (`gfx928_gdn_verify_r37`, `gfx928_hc_sw16_r37`, `gfx928_int8_linear_r37`), DFlash2 `block_size=6` with `BF16` Draft KV (`spec_accept_length` `3.126 -> 3.825`, `+22.4%`), and 3-tier HiCache KV offload (GPU L1 `474K` + Host L2 `948K` + `/dev/shm` L3 `20 GiB`), achieving **`95.9 tok/s`** 6-task `C=1` average (**`+22.8%`** vs. R35), **`217.0 / 221.3 tok/s`** at `C=4 / C=8`, **`17.7×`** 70K warm-cache TTFT speedup (`25.30 s -> 1.43 s`), and verified multimodal Vision (VL) support (`--mm-attention-backend sdpa`).
- **Single-Card 1M Context Inference**: Combines `FP8 E4M3` KV cache, `512 MiB` persistent QSA/MQA scratch, and shared-memory INT8 PLE to allocate **~1M KV tokens** on a single 64 GB card. Sustains **`2,240.0 tok/s`** prefill at `952,910` tokens (**+29.5%** vs R34) with **100% Needle-in-a-Haystack (NIH)** recall at 64K and 256K.
- **Dual-Profile Launch**: Supports `PROFILE=1m` (default, ~1M KV) and `PROFILE=fast-prefill` (~576K KV, **4K `4,316 tok/s` / 32K `3,929 tok/s`** prefill) to trade between context capacity and short-context prefill throughput.
- **DFlash2 Speculative Decoding & Concurrency Scaling**: Typical single-stream decode speed averages **`~75 tok/s`** (**`65–85 tok/s`** across QA, coding, and math). Single-card interactive concurrency reaches **`212.9 tok/s`** at `C=8`; high-concurrency pure-decode / Adaptive-MTP mode scales up to **`398.7 tok/s`** at `C=24`.
- **Native `gfx928` Triton Structured Outputs**: `bitmask_ops_gfx928.py` performs zero-fallback in-place bitwise logits masking for JSON Schema / xgrammar constrained decoding.
- **Qwen4 Reasoning Parser (`#56330` Fix) & Tool Calling**: `--reasoning-parser qwen4` splits on the final `</think>` in non-streaming mode to prevent literal `</think>` tokens inside reasoning traces from leaking into `content`, paired with `--tool-call-parser qwen3_coder`.

---

## Benchmarks (Single Card Hygon K100AI 64 GB, `TP=1`)

### 0. R37 + 3-Tier HiCache Fast Profile (`bs=6`, `draft-kv=bf16`, `mem=0.76`)

Evaluated on a single Hygon K100AI (64 GB HBM) using `scripts/launch_r37_fast_hicache.sh` (`temperature=0.0`, `384 tokens`):

| Benchmark Dimension | R35 Baseline (`bs=4, fp8`) | R37 + HiCache (`bs=6, bf16`) | Delta / Verification |
|---|---:|---:|---|
| **6-Task `C=1` Mean Decode** | 78.1 tok/s | **95.9 tok/s** | **+22.8%** (JSON `139.0` / Math `133.3` / RB-Tree `94.0` / Code `88.4` / Arch `78.3` / CN `42.1`) |
| **Aggregate Throughput (`C=4` / `C=8`)** | 178.8 / 212.9 tok/s | **217.0 / 221.3 tok/s** | `C=4` **+21.4%**, `C=8` **221.3 tok/s** |
| **21K Prefill Throughput** | — | **3,131 tok/s (`6.72 s`)** | `chunked-prefill-size=2048` |
| **70K HiCache Cold -> Warm** | — | **`25.30 s -> 1.43 s`** | **`17.7×` speedup** (`cache_hit_rate=99.07%`, L3 `/dev/shm` `229 MiB / 523 files`) |
| **64K / 128K / 256K NIAH Recall** | 64K & 256K 100% | **64K / 128K / 256K 100%** | `2,814 / 2,564 / 1,619 tok/s`, `8.48 GB` post-graph VRAM headroom |
| **Kernel Unit Tests & Vision (VL)** | — | **109/109 PASS & VL HTTP 200** | Zero NaN/Inf across all edge shapes; end-to-end 128×128 PNG color recognition passed |

> Full engineering report: [`docs/2026-12-16-r37-gfx928-kernels-and-hicache.md`](./docs/2026-12-16-r37-gfx928-kernels-and-hicache.md).

### 1. Single-Stream Decode Speed Distribution (R35 Baseline, DFlash2 `block_size=4`)

![Qwen4-35B-A3B R35 Decode Speed Distribution & Concurrency Ceilings](./assets/r35_decode_distribution.svg)

Speculative decoding throughput scales with the draft model's average acceptance length (`avg_accept_len` in `[1, 4]`). Six representative workloads measured on a single K100AI (`fp8_e4m3` Draft KV, `temperature=0.0`, `384 tokens`):

| Workload | Thinking Mode | Avg Accept Len (`bs=4`) | Latency (`384 tok`) | Decode Speed (`C=1`) | Distribution Zone |
|---|---|---:|---:|---:|---|
| **Rigid JSON Array Template (15 Cities)** | `think=False` | **3.80** / 4 | 4.00 s | **96.1 tok/s** | Right tail (near theoretical ceiling) |
| **Boilerplate Code Completion (10 Dataclasses)** | `think=False` | **3.83** / 4 | 4.42 s | **86.8 tok/s** | High-predictability boilerplate |
| **Math Reasoning (Proof)** | `think=True` | **3.45** / 4 | 4.62 s | **83.2 tok/s** | Main distribution band (reasoning) |
| **Code Generation (Python RB-Tree)** | `think=False` | **3.00** / 4 | 5.01 s | **76.6 tok/s** | Main distribution band (coding) |
| **Technical QA (GPU/DCU Arch)** | `think=False` | **2.92** / 4 | 5.25 s | **73.1 tok/s** | Main distribution band (QA) |
| **Creative Chinese Prose (Low Predictability)** | `think=False` | **1.48** / 4 | 9.39 s | **40.9 tok/s** | Low-predictability band (open prose / high-temp) |

- **Distribution & Theoretical Ceiling**: With DFlash2 `block_size=4`, each verification step takes ~39–41 ms and emits at most 4.0 tokens, yielding a ~98 tok/s theoretical ceiling. Sustained 95+ tok/s requires `accept_len >= 3.80` (>95% draft accuracy), which occurs primarily in rigid JSON or repetitive boilerplate. Standard QA, coding, and reasoning cluster within `65–85 tok/s` (~75 tok/s typical), while open-ended creative text or higher sampling temperatures (`temperature=0.6–0.8`) increase output entropy and settle in the `40–55 tok/s` band.
- **Reporting Methodology**: Following Artificial Analysis, vLLM, and SGLang conventions, typical values, distribution bands, extreme bounds, `accept_len`, and `temperature` are reported jointly, with TTFT, per-request speed, and aggregate throughput separated.

### 2. Single-Card Concurrency Scaling: Interactive vs. High-Throughput Modes

R35 targets **1M context and low-concurrency interactive latency (`C <= 8`)**, retaining DFlash2 with `bs=1/2/4/8` CUDA Graphs to preserve 1M KV VRAM. For high-concurrency batch workloads, removing `--speculative-*` and widening `--cuda-graph-bs-decode 1 2 4 8 16 24` (or enabling `configs/adaptive_mtp_k100ai_r20.json` to disable speculation at `C >= 8`) unlocks full single-card memory bandwidth:

| Mode | Concurrency (`C`) | Aggregate Throughput | Per-Request Speed | Operating Profile |
|---|---:|---:|---:|---|
| **R35 + DFlash2** | **C=1** | **77.0 tok/s** | 77.0 tok/s | Lowest single-stream latency |
| **R35 + DFlash2** | **C=2** | **106.6 tok/s** | 53.3 tok/s | Low-concurrency interactive |
| **R35 + DFlash2** | **C=4** | **178.8 tok/s** | 44.7 tok/s | Low-concurrency interactive |
| **R35 + DFlash2** | **C=8** | **212.9 tok/s** | 26.6 tok/s | **R35 interactive peak** |
| **R35 + DFlash2** | **C=16** | **195.3 tok/s** | 12.2 tok/s | Beyond `bs=8` graph with active draft verification |
| **Adaptive MTP (auto-off @ C>=8, R23)** | **C=16** | **302.7 tok/s** | 18.9 tok/s | Mid/high-concurrency balanced |
| **Adaptive MTP (auto-off @ C>=8, R23)** | **C=24** | **389.7 tok/s** | 16.2 tok/s | High-concurrency throughput |
| **Pure Decode (No Speculation, R15)** | **C=24** | **398.7 tok/s** | 16.6 tok/s | **Single-card ceiling (~400 tok/s)** |

> Note: R35 + DFlash2 rows were measured on Technical QA (`256 tok/req`). Adaptive MTP and Pure Decode baselines reflect pure decode-phase aggregate throughput (TTFT ~702–706 ms). Multi-card deployments scale linearly by running independent `TP=1` replicas.

### 3. Prefill Throughput & 1M Context Comparison (`chunked-prefill-size=2048`, `PROFILE=1m`)

`PROFILE=1m` uses `--chunked-prefill-size 2048 --mem-fraction-static 0.81` to lower peak activation memory for **~1M KV** capacity (~10–15% shorter-context prefill trade-off vs `chunk=4096`). Under identical `chunk=2048` settings, R35 outperforms R34 by **+19.1% to +29.5%** at 560K–1M context:

| Context Length (tokens) | R34 (`chunk=2048`) | R35 (`chunk=2048`) | R35 vs R34 | Notes |
|---:|---:|---:|---:|---|
| 5,569 | 3,307.3 tok/s | **3,239.0 tok/s** | Parity | ~4,300 tok/s with `PROFILE=fast-prefill` |
| 11,134 | 3,604.9 tok/s | **3,593.1 tok/s** | Parity | ~4,180 tok/s with `PROFILE=fast-prefill` |
| 22,668 | 3,576.5 tok/s | **3,574.5 tok/s** | Parity | ~4,045 tok/s with `PROFILE=fast-prefill` |
| 45,280 | 3,591.1 tok/s | **3,596.6 tok/s** | Parity | ~3,929 tok/s with `PROFILE=fast-prefill` |
| 86,967 (64K NIH) | 3,471.4 tok/s | **3,482.7 tok/s** | +0.3% | NIH **100% PASS** |
| 263,909 (180K) | 3,083.5 tok/s | **3,048.4 tok/s** | Parity | Long context |
| 392,345 (256K NIH) | — | **2,718.3 tok/s** | — | NIH **100% PASS** |
| 542,457 (370K) | 2,613.4 tok/s | **2,624.8 tok/s** | +0.4% | Ultra-long |
| 820,969 (560K) | 1,991.7 tok/s | **2,372.5 tok/s** | **+19.1%** | 512 MiB QSA/MQA persistent scratch |
| **952,910 (~1M)** | 1,729.6 tok/s (997K) | **2,240.0 tok/s** | **+29.5%** | **Single-Card ~1M OOM-Free PASS** |

---

## Reproduction & Quick Start

### 1. Base Container Image

This stack runs directly on top of the official Hygon DTK 26.10 + SGLang 0.5.22 base image without requiring a custom Docker build; all patches and compiled kernels are bind-mounted at launch:

```bash
docker pull harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b075-20261203-2255
```

### 2. Model Weights Preparation

The runtime expects SGLang's native `w8a8_int8` format (MoE routed experts quantized per-channel to INT8, with attention, shared experts, GDN linear attention, vision encoder, and PLE kept in BF16). Existing community INT8 checkpoints typically target vLLM's `compressed-tensors` format and are not directly drop-in compatible. Download the official BF16 base checkpoint and DFlash2 drafter, then run offline quantization (no calibration dataset required):

```bash
# 2.1 Download official BF16 base model (~106 GB, ModelScope or Hugging Face)
modelscope download --model Qwen/Qwen4-35B-A3B --local_dir /data/models/Qwen4-35B-A3B

# 2.2 Download DFlash2 draft model (~754 MB)
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir /data/models/Qwen4-35B-A3B-Dflash2

# 2.3 Offline EXPERTS-INT8 quantization inside the base container (default: MoE routed experts only)
docker run --rm --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
  --group-add video -v /opt/hyhal:/opt/hyhal -v /data/models:/data/models -v "$PWD:/work" \
  harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b075-20261203-2255 \
  python3 /work/scripts/quantize_qwen4_w8a8_int8.py \
    --src /data/models/Qwen4-35B-A3B \
    --dst /data/models/Qwen4-35B-A3B-EXPERTS-INT8
```

> To enable the shared 19.1 GB INT8 PLE table in `/dev/shm` (recommended for multi-card deployments to avoid 38.2 GB BF16 host RAM per card), run `python3 /work/scripts/quantize_ple_int8.py --model-dir /data/models/Qwen4-35B-A3B-EXPERTS-INT8 --out-dir /dev/shm/qwen4_ple_int8_shared` once inside the container before launch. If skipped, `hcu_ple_shm_r32.py` automatically falls back to the 38.2 GB BF16 host PLE table.

### 3. Build Kernels & Launch

```bash
git clone https://github.com/DocPang/k100ai-sglang-qwen4-35b.git
cd k100ai-sglang-qwen4-35b

# Build all 27 native gfx928 HIP extensions inside the base container
docker run --rm --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri   --group-add video -v /opt/hyhal:/opt/hyhal -v "$PWD:/work"   harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b075-20261203-2255   python3 /work/scripts/build_kernels.py

# 2A. Launch 1M KV Profile (default: chunk=2048, mem_frac=0.81)
bash scripts/launch_prod_r35_4to7.sh 4

# 2B. Launch Fast-Prefill Profile (~576K KV, chunk=4096, mem_frac=0.74, peak 4K-32K prefill ~4.3K/3.9K tok/s)
PROFILE=fast-prefill bash scripts/launch_prod_r35_4to7.sh 4
```

---

## FAQ

### Q1: Why use DFlash2 instead of the native MTP module?
- **Parallel block drafting & higher acceptance**: The native single-layer MTP drafts sequentially, yielding `accept_len ~2.3–2.5` (`60–69 tok/s` at `C=1`). DFlash2 is a lightweight 5-layer block-diffusion drafter (395M parameters) that proposes an entire token block in one pass, lifting typical QA/coding/math acceptance to `2.9–3.5 / 4` (`73–83 tok/s`, peaking at `96.1 tok/s` on rigid templates).
- **~6.6 GB VRAM savings for 1M KV**: Native `Qwen4ExpForCausalLMMTP` weights consume **7.41 GB** VRAM, whereas DFlash2 requires only **~754 MB** (with `fp8_e4m3` + 2048 sliding-window Draft KV), freeing ~6.6 GB HBM for single-card 1M context allocation.
- **Mathematically lossless**: Parallel block verification guarantees exact greedy parity and identical sampling distributions.

### Q2: How to choose between `PROFILE=1m` and `PROFILE=fast-prefill`?
- **`PROFILE=1m` (default)** uses `--chunked-prefill-size 2048 --mem-fraction-static 0.81` to lower activation peak VRAM and fit **~1M KV** on a single 64 GB card (~10–15% shorter-context prefill trade-off vs `chunk=4096`).
- **`PROFILE=fast-prefill`** uses `--chunked-prefill-size 4096 --mem-fraction-static 0.74` for **~576K KV** while keeping all R35 kernels and reaching **4,316 / 3,929 tok/s** at 4K / 32K prefill.

### Q3: Why does single-stream decode speed span `40.9–96.1 tok/s` across workloads?
Speculative decoding throughput scales nearly linearly with `avg_accept_len` (`[1, 4]`) under a ~39–41 ms verification step (~98 tok/s theoretical ceiling). Standard QA, coding, and reasoning cluster in **65–85 tok/s** (~75 tok/s typical); open-ended prose or higher sampling temperatures (`temperature=0.6–0.8`) increase output entropy and settle in **40–55 tok/s**; rates above `95 tok/s` require `accept_len >= 3.80` (>95% draft accuracy) and appear primarily in rigid JSON or repetitive boilerplate.

### Q4: How to maximize throughput for high-concurrency (`C > 8`) single-card workloads?
R35 defaults to low-concurrency interactive latency (`C <= 8`) with DFlash2 active and CUDA Graphs captured for `bs=1/2/4/8` to preserve 1M KV VRAM (causing aggregate throughput at `C=16` to dip to `195.3 tok/s`). For high-concurrency batch serving, remove `--speculative-*` and widen `--cuda-graph-bs-decode 1 2 4 8 16 24` (or use `configs/adaptive_mtp_k100ai_r20.json` to auto-disable speculation at `C >= 8`), scaling single-card throughput to **389.7–398.7 tok/s** at `C=24`.

### Q5: Why run offline quantization instead of loading existing community W8A8 INT8 checkpoints?
Public community INT8 checkpoints typically target vLLM's `compressed-tensors` format and may strip the vision tower or alter layer-protection rules. Hygon SGLang 0.5.22 natively loads `quant_method: "w8a8_int8"` (routed MoE experts quantized per-channel to INT8, with attention, shared experts, GDN, and vision kept in BF16). Running `scripts/quantize_qwen4_w8a8_int8.py` converts the official BF16 checkpoint offline without a calibration dataset.

---

## License

Apache-2.0 — see [LICENSE](./LICENSE).
