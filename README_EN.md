# Qwen4-35B-A3B on Hygon K100AI (`gfx928`) — SGLang R41 (2.84× L1 KV · 1M Context + 4K VL Physical Ceiling)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE_SCOPE.md)

<p align="center">
  <a href="./README.md">简体中文</a> | <b>English</b>
</p>

> **Major production release (`v4.1.0-r41`) for `Qwen4-35B-A3B-EXPERTS-INT8` + `DFlash2` on Hygon K100AI (64 GB HBM, `gfx928`), built on DTK 26.10 and SGLang 0.5.22. R41 combines 32 native `gfx928` HIP kernels (including R39 4-kernel rewrite + R41 `W8A16 MMAC`), Compact Ring `BF16` Draft KV, single-concurrency 4K Vision gating (`QWEN4_VL_MAX_CONCURRENCY=1`), and 3-tier HiCache—expanding single-card L1 GPU KV from `474,176` to `1,346,496` tokens (`2.84×` / `+184.0%`, `5.39M` total L1 KV across 4 production cards `hcu4–7`). Verified under 1,000,138-token 1M NIAH (`100%` exact recall) + Post-1M 4K VL (`8.75 s`) + Post-1M `MATH C=1` (`139.2 tok/s`) + mixed `C=8` text & 4K VL stress with zero OOM, zero GTT paging, and zero degradation in draft acceptance or single-stream speed.**

<p align="center">
  <img src="./assets/r41_architecture.png" alt="SGLang R41 Architecture on Hygon K100AI" width="96%" />
</p>

## What Changed Since `v3.7.0-r37`

| Dimension | Previous Release (`v3.7.0-r37`) | Major Release (`v4.1.0-r41`) | Impact |
|---|---|---|---|
| **Single-Card L1 GPU KV** | `474,176` tokens (`mem=0.76`) | **`1,346,496` tokens (`mem=0.86`)** | **`2.84×` (`+184.0%`)** — fits full 1M context in L1 HBM |
| **4-Card Prod L1 KV (`hcu4–7`)** | `1,896,704` tokens (`1.90M`) | **`5,385,984` tokens (`5.39M`)** | Rolled out zero-downtime across `hcu4–7` |
| **Native `gfx928` HIP Kernels** | 27 kernels | **32 kernels (+4 R39 + 1 R41 W8A16 MMAC)** | MoE v4, HC R39, GDN R39, BF16 MMAC LM Head, W8A16 MMAC |
| **DFlash2 Draft KV Pool** | 1:1 mirrored with target pool (`~4.46 GB`) | **Compact Ring BF16 (`27×2560 = 69,120` tok = `0.32 GB`)** | Frees **`4.14 GB` HBM** & **`14.11 GB` Host RAM** with zero accept-rate drop |
| **Unquantized Weights** | Full BF16 `unquant` / `HC` / `lm_head` | **In-place INT8 + `r41_w8a16_mmac.hip` zero-alloc dequant** | Frees **`~4.15 GB` HBM**; keeps `embed_tokens` in BF16 |
| **QSA Prefill Logits Peak** | Default large workspace | **`QWEN4_QSA_PREFILL_LOGITS_BUDGET_MB=128`** | Cuts **`384 MiB`** prefill peak workspace |
| **4K Vision (VL) Concurrency** | Unbounded concurrent VL spikes | **`QWEN4_VL_MAX_CONCURRENCY=1` (`asyncio.Semaphore(1)`)** | Strict per-card VL serialization; all saved VRAM goes to L1 KV |
| **1M NIAH + 4K VL Stress** | Validated up to 256K NIAH | **1,000,138-tok 1M NIAH (100%) + Post-1M 4K VL + `C=8`** | Proves `MEM_FRAC=0.86` is the exact 64 GB HBM ceiling (`804 MiB` free at peak) |

## 64 GB HBM Physical Ceiling Sweep (`MEM_FRAC = 0.86–0.89`)

<p align="center">
  <img src="./assets/r41_kv_and_vram_ceiling.png" alt="R41 L1 KV Expansion and 64 GB HBM Physical Ceiling Sweep" width="96%" />
</p>

| `MEM_FRAC` | L1 GPU KV / Card | Post-Init `avail` | Peak HBM (`65,520 MiB` max) | Empirical Outcome (4K VL `C=1` + 200K/1M NIAH + `C=8`) |
|---|---:|---:|---:|---|
| **`0.86` (R41 Prod Lock)** | **`1,346,496` (`1.284M`)** | `5.58 GB` | **`64,490 MiB`** (`1,030 MiB` free) | **Exact physical sweet spot**: full speed, zero OOM, zero GTT paging |
| `0.87` | `1,408,704` (`1.343M`) | `4.96 GB` | `65,456 MiB` (`64 MiB` free) | **OOM (HTTP 500)** on 2nd 4K VL after 200K NIAH (`96 MiB` alloc fail) |
| `0.88` | `1,470,912` (`1.403M`) | `4.29 GB` | `65,313 MiB` | **GTT paging**: 4K VL latency degrades `8.7s → 66.74s` (`7.7×` slower) |
| `0.89` | `1,533,120` (`1.462M`) | `3.67 GB` | `65,456 MiB` | **Severe GTT paging**: text decode drops `2.5×` (`MATH C=1` `48.2 tok/s`) |

## Benchmarks (Single Card Hygon K100AI 64 GB, `TP=1`)

<p align="center">
  <img src="./assets/r41_single_vs_multi_bench.png" alt="R41 Single-Concurrency vs Multi-Concurrency Benchmarks" width="96%" />
</p>

### 1. Single-Concurrency (`C=1`)

| Workload | R35 (`C=1`) | R37 (`C=1`, `474K` KV) | R41 (`C=1`, `1.35M` KV) | Notes |
|---|---:|---:|---:|---|
| **MATH Thinking (Cold)** | `83.2 tok/s` | `133.3 tok/s` | **`116.2 tok/s`** | Initial cold run at `MEM_FRAC=0.86` |
| **MATH Thinking (Post-1M Warm)** | — | — | **`139.2 tok/s`** | Full speed immediately after 1M NIAH + 4K VL (zero GTT paging) |
| **Standard Eval `C=1` (E2E / Dec)** | `78.1 tok/s` | `95.9 tok/s` | **`84.7 / 90.2 tok/s`** | `TTFT = 184 ms`, `spec_accept_length = 3.217` |
| **1M NIAH (`1,000,138` tokens)** | `952K / 2,240` (no HiCache) | Up to 256K | **`1,556.1 tok/s` (`642.70 s`)** | **100% exact recall** (`GAMMA-8421-DELTA`) |
| **Post-1M 4K VL (`3840×2160`)** | — | `8.84 s` (no 1M) | **`8.75 s`** | Exact recognition (`BLUE`) with 1M context resident, zero OOM |

### 2. Multi-Concurrency (`C=4 / 8 / 16 / 24`)

| Concurrency / Stress Workload | R37 E2E (`474K` KV) | R41 E2E (`1.35M` KV) | R41 Active Decode | Reliability |
|---|---:|---:|---:|---|
| **`C=4`** | `217.0 tok/s` | `160.2 tok/s` | **`203.7 tok/s`** | `4/4 OK` |
| **`C=8`** | `221.3 tok/s` | **`230.7 tok/s` (+4.2%)** | **`287.8 tok/s`** | `8/8 OK`, exceeds R37 peak |
| **`C=16`** | — | **`234.3 tok/s`** | **`539.2 tok/s`** | `16/16 OK` |
| **`C=24`** | `212.5 tok/s` | **`228.0 tok/s` (+7.3%)** | **`780.6 tok/s`** | `24/24 OK`, zero dropped streams |
| **Mixed `C=8` Text + `2×` 4K VL** | — | **`28.22 s` wall** | `VL=2/2` (`18.82s / 27.74s`) | `TXT=8/8`, `VL=2/2` exact, peak `63,760 MiB`, zero OOM |

## Quick Start & Reproduction

```bash
# 1. Build all 32 native gfx928 HIP extensions (8 parallel workers by default)
docker run --rm --ipc=host --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
  -v /opt/hyhal:/opt/hyhal -v "$(pwd)":/work \
  harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b075-20261203-2255 \
  python3 /work/scripts/build_kernels.py

# 2. Launch single-card R41 (MEM_FRAC=0.86, 1,346,496 L1 KV, VL C=1, max-running=8)
bash scripts/launch_r41_vram_opt.sh 0 18420 6

# 3. Launch 4-card production workers (hicache-ratio=1.5, per-card L3 /dev/shm)
for g in 4 5 6 7; do
  bash scripts/launch_r41_agent_prod.sh ${g} $((18420 + g)) 6
done
```

> Detailed technical report: [`docs/2026-12-24-r41-vram-kv-284x-and-1m-vl-ceiling.md`](./docs/2026-12-24-r41-vram-kv-284x-and-1m-vl-ceiling.md).

## License

Original work is licensed under [MITNC-1.0](./LICENSE_SCOPE.md); upstream patches retain their respective licenses. See [LICENSE](./LICENSE) and [LICENSE_SCOPE.md](./LICENSE_SCOPE.md).
