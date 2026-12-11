# Qwen4-35B-A3B on Hygon K100AI (`gfx928`) — SGLang R35 + Bitmask

<p align="center">
  <a href="./README.md">简体中文</a> | <b>English</b>
</p>

> **Production-ready 1M-context single-card & 4-card inference stack for `Qwen4-35B-A3B-EXPERTS-INT8` + `DFlash2` on Hygon K100AI (64 GB HBM, `gfx928`) with DTK 26.10 & SGLang 0.5.22.**

![Qwen4-35B-A3B R35 + Bitmask Performance on Hygon K100AI](./assets/r35_performance.svg)

---

## Highlights (`v3.5.0-r35`)

- **Single-Card ~1M Context Fresh Prefill (+29.5% vs R34)**: Sustained **`2,240.0 tok/s`** at `952,910` tokens (vs R34 `1,729.6 tok/s`) and **`2,372.5 tok/s`** at `820,969` tokens (vs R34 `1,991.7 tok/s`, **+19.1%**), with **100% exact Needle-in-a-Haystack (NIH)** recall at 64K and 256K.
- **Dual-Profile Launch (`1M KV` vs `Fast-Prefill 576K KV`)**: R35 itself **does not sacrifice prefill speed**. The default `PROFILE=1m` uses `--chunked-prefill-size 2048 --mem-fraction-static 0.81` to lower activation peak VRAM and fit **~1M KV tokens** on a single 64 GB card (~10–15% shorter-context prefill trade-off). If ~576K KV suffices, switch to `PROFILE=fast-prefill` (`--chunked-prefill-size 4096 --mem-fraction-static 0.74`) to keep all R35 optimizations while restoring **4K `4,316 tok/s` / 32K `3,929 tok/s`**.
- **Rigorous DFlash2 Decode Speed Range (`block_size=4`, `fp8_e4m3` Draft KV)**: Single-stream `C=1` spans **`40.9 – 83.2 tok/s`** depending on acceptance length (`1.48 – 3.45`: creative Chinese prose `40.9`, technical QA `73.1`, Python code `76.6`, competition math with `think=True` `83.2`). Single-card concurrency scales up to **`212.9 tok/s`** aggregate at `C=8`.
- **Native `gfx928` Triton Structured Outputs (`bitmask_ops_gfx928.py`)**: Zero-fallback in-place bitwise logits masking for JSON Schema / xgrammar constrained decoding.
- **Qwen4 Reasoning Parser (`#56330` Fix) & Tool Calling**: `--reasoning-parser qwen4` splits on the last `</think>` in non-streaming mode so literal `</think>` tokens inside reasoning traces never leak into `content`, paired with verified `--tool-call-parser qwen3_coder`.

---

## Verified Benchmarks (Single Card Hygon K100AI 64 GB, `TP=1`)

### 1. Single-Stream Decode Speed Range by Task & Acceptance Length (`C=1`, `384 tokens`, `temperature=0.0`)

| Workload | Thinking Mode | Avg Accept Len (`bs=4`) | Latency (`384 tok`) | Decode Speed (`C=1`) |
|---|---|---:|---:|---:|
| **Math Reasoning (Proof)** | `think=True` | **3.45** / 4 | 4.62 s | **83.2 tok/s** |
| **Code Generation (Python RB-Tree)** | `think=False` | **3.00** / 4 | 5.01 s | **76.6 tok/s** |
| **Technical QA (GPU/DCU Arch)** | `think=False` | **2.92** / 4 | 5.25 s | **73.1 tok/s** |
| **Creative Chinese Prose (Low Predictability)** | `think=False` | **1.48** / 4 | 9.39 s | **40.9 tok/s** |

### 2. Multi-Concurrency Decode Scaling (Technical QA, `256 tok/req`, CUDA Graph `bs=1/2/4/8`)

| Concurrency (`C`) | Total Tokens | Wall Time | Aggregate Throughput | Per-Request Speed |
|---:|---:|---:|---:|---:|
| **C=1** | 256 | 3.32 s | **77.0 tok/s** | 77.0 tok/s |
| **C=2** | 512 | 4.80 s | **106.6 tok/s** | 53.3 tok/s |
| **C=4** | 1,024 | 5.73 s | **178.8 tok/s** | 44.7 tok/s |
| **C=8** | 2,048 | 9.62 s | **212.9 tok/s** | 26.6 tok/s |

### 3. Apples-to-Apples Prefill: R34 vs R35 (`chunked-prefill-size=2048`, 1M KV Profile)

| Context Length (tokens) | R34 (`chunk=2048`) | R35 (`chunk=2048`) | R35 vs R34 | Notes |
|---:|---:|---:|---:|---|
| 5,569 | 3,307.3 tok/s | **3,239.0 tok/s** | Parity | ~4,300 tok/s with `chunk=4096` |
| 11,134 | 3,604.9 tok/s | **3,593.1 tok/s** | Parity | ~4,180 tok/s with `chunk=4096` |
| 22,668 | 3,576.5 tok/s | **3,574.5 tok/s** | Parity | ~4,045 tok/s with `chunk=4096` |
| 45,280 | 3,591.1 tok/s | **3,596.6 tok/s** | Parity | ~3,929 tok/s with `chunk=4096` |
| 86,967 (64K NIH) | 3,471.4 tok/s | **3,482.7 tok/s** | +0.3% | NIH **100% PASS** |
| 263,909 (180K) | 3,083.5 tok/s | **3,048.4 tok/s** | Parity | Long context |
| 392,345 (256K NIH) | — | **2,718.3 tok/s** | — | NIH **100% PASS** |
| 542,457 (370K) | 2,613.4 tok/s | **2,624.8 tok/s** | +0.4% | Ultra-long |
| 820,969 (560K) | 1,991.7 tok/s | **2,372.5 tok/s** | **+19.1%** | 512 MiB QSA/MQA persistent scratch |
| **952,910 (~1M)** | 1,729.6 tok/s (997K) | **2,240.0 tok/s** | **+29.5%** | **Single-Card ~1M OOM-Free PASS** |

---

## Quick Start

```bash
git clone https://github.com/DocPang/k100ai-sglang-qwen4-35b.git
cd k100ai-sglang-qwen4-35b

# 1. Build all 24 native gfx928 HIP extensions inside the DTK 26.10 + SGLang 0.5.22 container
docker run --rm --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
  --group-add video -v /opt/hyhal:/opt/hyhal -v "$PWD:/work" \
  harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b075-20261203-2255 \
  python3 /work/scripts/build_kernels.py

# 2A. Launch 1M KV Profile (default: chunk=2048, mem_frac=0.81)
./scripts/launch_prod_r35_4to7.sh 4

# 2B. Launch Fast-Prefill Profile (~576K KV, chunk=4096, mem_frac=0.74, peak 4K-32K prefill ~4.3K/3.9K tok/s)
PROFILE=fast-prefill ./scripts/launch_prod_r35_4to7.sh 4
```

---

## License

Apache-2.0 — see [LICENSE](./LICENSE).
