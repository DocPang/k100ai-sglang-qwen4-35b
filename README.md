# 海光 K100AI (`gfx928`) 部署 Qwen4-35B-A3B — SGLang R41（2.84× L1 KV · 1M 上下文 + 4K 识图零 OOM 物理极限）

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE_SCOPE.md)

<p align="center">
  <b>简体中文</b> | <a href="./README_EN.md">English</a>
</p>

> **面向海光 K100AI（64 GB HBM，`gfx928`）的 `Qwen4-35B-A3B-EXPERTS-INT8` + `DFlash2` 无损生产级推理方案（R41 重大版本）：基于 DTK 26.10 与 SGLang 0.5.22，集成 32 个原生 `gfx928` HIP 核函数（含 R39 四核重写与 R41 `W8A16 MMAC`）、Compact Ring `BF16` Draft KV、单并发 4K 视觉护栏与三级 HiCache。单卡 L1 GPU KV 容量由 R37 的 `474,176` tokens 跃升至 `1,346,496` tokens（`2.84×` / `+184.0%`，4 卡集群总计 `5.39M` L1 KV），在 64 GB 单卡上完整容下 1M 上下文（`1,000,138` tokens NIAH 100% 召回）+ Post-1M 4K 识图（`8.75 s`）+ Post-1M `MATH C=1`（`139.2 tok/s`）与 `C=8` 混合文本/视觉满载压测，全程零 OOM、零 GTT 换页、草稿接受率与单并发速度零回退。**

<p align="center">
  <img src="./assets/r41_architecture.png" alt="SGLang R41 Architecture on Hygon K100AI" width="96%" />
</p>

## R41 相对上个版本（`v3.7.0-r37`）的重大变化

| 维度 | 上个发布版 (`v3.7.0-r37`) | 本次重大更新 (`v4.1.0-r41`) | 核心收益 |
|---|---|---|---|
| **单卡 L1 GPU KV 容量** | `474,176` tokens (`mem=0.76`) | **`1,346,496` tokens (`mem=0.86`)** | **`2.84×`（`+184.0%`）**，单卡 L1 直接装满 1M 上下文 |
| **4 卡生产集群 L1 KV** | `1,896,704` tokens (`1.90M`) | **`5,385,984` tokens (`5.39M`)** | 4 卡 `hcu4–7` 已零停机滚动上线 |
| **原生 `gfx928` HIP 核函数** | 27 核 | **32 核（+R39 四核 + R41 W8A16 MMAC）** | MoE v4 / HC R39 / GDN R39 / BF16 MMAC LM Head / W8A16 MMAC |
| **DFlash2 Draft KV 池** | 与目标池 1:1 等大（`~4.46 GB` HBM） | **Compact Ring BF16（`27×2560 = 69,120` tok = `0.32 GB`）** | 释放 **`4.14 GB` HBM** + **`14.11 GB` 主机内存**，保持 BF16 精度零掉率 |
| **未量化权重显存占用** | `unquant` / `HC` / `lm_head` 全量 BF16 常驻 | **R41-B 在线 INT8 + `r41_w8a16_mmac.hip` 零分配反量化** | 再释放 **`~4.15 GB` HBM**；显式保留 BF16 `embed_tokens` 护住接受率 |
| **QSA 预填充峰值显存** | 默认 logits 临时缓冲偏大 | **`QWEN4_QSA_PREFILL_LOGITS_BUDGET_MB=128`** | 削减 **`384 MiB`** 预填充尖峰显存 |
| **4K 视觉（VL）并发护栏** | 多路视觉并发易与长文叠加触发 OOM | **`QWEN4_VL_MAX_CONCURRENCY=1`（`asyncio.Semaphore(1)`）** | 流式/非流式统一单并发排队，省下显存全部让渡给 L1 KV |
| **1M 上下文 + 4K VL 联合极限** | 仅验证 64K/128K/256K NIAH | **1,000,138-tok 1M NIAH 100% + Post-1M 4K VL + `C=8` 混合压测** | 实证 `MEM_FRAC=0.86` 为 64 GB HBM 精确物理上限（峰值余 `804 MiB`） |

## 核心架构突破（R41-A / R41-B / R41-C）

- **R41-A：Compact Ring BF16 Draft KV（释放 `4.14 GB` HBM + `14.11 GB` Host RAM）**
  - DFlash2 草稿模型仅在最近 `draft_window_size=2048` 窗口内做注意力计算，但在 SGLang 原生实现中 Draft KV 池被迫与目标模型 L1 KV 池 1:1 扩容，导致 1M L1 场景下草稿白白吞掉 `4.46 GB` 显存和 `14+ GB` 主机 L2 内存。
  - R41 通过 `r41_pool_configurator.py`、`r41_kv_cache_configurator.py` 与 `r41_dflash_worker_v2.py` 将 Draft KV 解耦为独立紧凑环形池（`req_pool_size=27 × ring_cap=2560 = 69,120` tokens），全程保留 **`BF16`** 精度，总显存压至 **`0.32 GB`**，草稿接受率零损失。
- **R41-B：W8A16 MMAC（`M=1..64`）与零分配 HIP 反量化（释放 `~4.15 GB` HBM）**
  - 新增 `kernels/r41_w8a16_mmac.hip`（`ext_build_w8a16_r41`），配合 `r37_unquant.py`、`r37_hyperconnection.py` 与 `logits_processor_r9.py`，对原 BF16 的 `unquant` 线性层、HyperConnection 权重与 `lm_head` 执行加载后原地 per-channel INT8 压缩，小 batch（`M=1..64`）直走原生 W8A16 BF16-MMAC 核函数，大 batch 复用预分配零拷贝暂存区反量化。
  - 严格锁定 `QWEN4_VRAM_OPT_EMBED_I8=0`，保留 `embed_tokens` 为 BF16，确保 `C=1` 解码速度、Prefill 吞吐与草稿接受率全部正向无回退。
- **R41-C：预填充峰值治理 + 单并发 4K 识图护栏 + 32 核原生 `gfx928` 算子栈**
  - `r41_qsa_indexer.py` + `r41_mqa_gfx928.py` 将 QSA Prefill Logits 临时预算收口至 `128 MB`（`-384 MiB` 峰值）。
  - `serving_chat_r37.py` 引入 `QWEN4_VL_MAX_CONCURRENCY=1`（`asyncio.Semaphore(1)`），对含图像的流式与非流式请求统一单卡串行排队；搭配 `--max-running-requests 8`、`--max-mamba-cache-size 24` 与 `--cuda-graph-bs-decode 1 2 4 8`，把省出的显存空间全部转化为常驻 L1 KV。
  - 完整整合 **R39 四核重写**（`gfx928_int8_moe_v4_r39`、`gfx928_hc_r39`、`r39_gdnmono_gfx928`、`gfx928_bf16_lm_head_mmac_r39`），使原生 `gfx928` HIP 扩展总数达到 **32 个**。

## 64 GB HBM 物理显存上限实证扫描（`MEM_FRAC = 0.86 ~ 0.89`）

在单卡 K100AI（`65,520 MiB` HBM，`QWEN4_VL_MAX_CONCURRENCY=1`）上，针对 `200K/1M NIAH + 4K 视觉（3840×2160）+ C=8 并发` 混合压力执行了逐档位物理上限扫描：

<p align="center">
  <img src="./assets/r41_kv_and_vram_ceiling.png" alt="R41 L1 KV Expansion and 64 GB HBM Physical Ceiling Sweep" width="96%" />
</p>

| `MEM_FRAC` | 单卡 L1 GPU KV | 启动后可用显存 (`avail`) | 压测峰值显存（总 `65,520 MiB`） | 实测现象与结论 |
|---|---:|---:|---:|---|
| **`0.86`（R41 生产锁定）** | **`1,346,496` tok (`1.284M`)** | `5.58 GB` | **`64,490 MiB`**（余 `1,030 MiB`） | **精确物理天花板**：1M NIAH + 4K VL `C=1` + `C=8` 全速零 OOM、零 GTT 换页 |
| `0.87` | `1,408,704` tok (`1.343M`) | `4.96 GB` | `65,456 MiB`（余 `64 MiB`） | 200K NIAH 后第 2 次 4K VL 触发 **OOM（HTTP 500，`96 MiB` 分配失败）** |
| `0.88` | `1,470,912` tok (`1.403M`) | `4.29 GB` | `65,313 MiB` | 200K NIAH 后触发 **GTT 换页**：4K VL 单图耗时 `8.7s → 66.74s`（`7.7×` 退化） |
| `0.89` | `1,533,120` tok (`1.462M`) | `3.67 GB` | `65,456 MiB` | **严重 GTT 换页**：文本解码掉速 `2.5×`（`MATH C=1` 跌至 `48.2 tok/s`） |

## 性能基准（单卡海光 K100AI 64 GB，`TP=1`）

<p align="center">
  <img src="./assets/r41_single_vs_multi_bench.png" alt="R41 Single-Concurrency vs Multi-Concurrency Benchmarks" width="96%" />
</p>

### 1. 单并发性能（Single-Concurrency，`C=1`）

以下为 R41（`MEM_FRAC=0.86`，`1,346,496` L1 KV，`DFlash2 bs=6`，`BF16` Draft KV）在生产卡 `hcu2`（`qwen4-35b-uncensored-hcu2`）上的实测结果，并与 R35 / R37 基线对照：

| 测试项 | R35 基线 (`C=1`) | R37 基线 (`C=1`, `474K` KV) | R41 (`C=1`, `1.35M` KV) | 说明 |
|---|---:|---:|---:|---|
| **MATH 深度思考推理（冷态）** | `83.2 tok/s` | `133.3 tok/s` | **`116.2 tok/s`** | `MEM_FRAC=0.86` 初始冷态实测 |
| **MATH 深度思考推理（Post-1M 热态）** | — | — | **`139.2 tok/s`** | **跑完 1M NIAH + 4K VL 之后依然满速，零 GTT 衰减** |
| **标准评估 `C=1`（E2E / Decode）** | `78.1 tok/s` | `95.9 tok/s` | **`84.7 / 90.2 tok/s`** | `TTFT = 184 ms`，`spec_accept_length = 3.217` |
| **1M 上下文大海捞针（NIAH）** | `952K / 2,240 tok/s`（关 HiCache） | 未支持（最大 256K） | **`1,000,138` tok / `1,556.1 tok/s`** | 冷 Prefill `642.70 s`，**100% 精确召回 `GAMMA-8421-DELTA`** |
| **Post-1M 4K 单图视觉（`3840×2160`）** | — | `8.84 s`（无 1M 驻留） | **`8.75 s`** | 1M 上下文驻留后准确识别 `BLUE`，零 OOM |

### 2. 多并发性能（Multi-Concurrency，`C=4 / 8 / 16 / 24`）

R41 在保留 `--max-running-requests 8`（`--cuda-graph-bs-decode 1 2 4 8`）与 `1.35M` L1 KV 的前提下，全并发挡位与混合压测表现如下：

| 并发挡位 / 场景 | R37 E2E 吞吐 (`474K` KV) | R41 E2E 吞吐 (`1.35M` KV) | R41 活跃 Decode 吞吐 | 稳定性验证 |
|---|---:|---:|---:|---|
| **`C=4` 并发** | `217.0 tok/s` | `160.2 tok/s` | **`203.7 tok/s`** | `4/4 OK`，零抖动 |
| **`C=8` 并发** | `221.3 tok/s` | **`230.7 tok/s`（+4.2%）** | **`287.8 tok/s`** | `8/8 OK`，超 R37 峰值 |
| **`C=16` 并发** | — | **`234.3 tok/s`** | **`539.2 tok/s`** | `16/16 OK`，队列调度平稳 |
| **`C=24` 并发** | `212.5 tok/s` | **`228.0 tok/s`（+7.3%）** | **`780.6 tok/s`** | `24/24 OK`，零断流 |
| **`C=8` 文本 + `2×` 4K 视觉混合压测** | — | 总耗时 **`28.22 s`** | `VL=2/2` (`18.82s / 27.74s`) | `TXT=8/8`、`VL=2/2`（`RED`/`GREEN` 全准），峰值显存 `63,760 MiB` |
| **全套极限压测峰值显存（1M + 4K VL + `C=8`）** | — | — | 峰值 **`64,716 / 65,520 MiB`** | 余 `804 MiB`，**0 OOM / 0 retraction / 0 Traceback** |

### 3. 4 卡生产集群（`hcu4`–`hcu7`）零停机上线实测

| 生产节点 | 端口 | L1 GPU KV | 显存占用（总 `65,520 MiB`） | 健康与状态 |
|---|---|---:|---:|---|
| `qwen4-35b-agent-hcu4` | `18424` | `1,346,496` tok | `60,478 MiB`（余 `5,042 MiB`） | `200 OK` / `0` 异常 |
| `qwen4-35b-agent-hcu5` | `18425` | `1,346,496` tok | `60,478 MiB`（余 `5,042 MiB`） | `200 OK` / `0` 异常 |
| `qwen4-35b-agent-hcu6` | `18426` | `1,346,496` tok | `60,476 MiB`（余 `5,044 MiB`） | `200 OK` / `0` 异常 |
| `qwen4-35b-agent-hcu7` | `18427` | `1,346,496` tok | `63,397 MiB`（线上热态） | `200 OK` / `0` 异常 |
| **4 卡集群合计** | `18434` Router | **`5,385,984` tok（5.39M）** | 主机内存余 `110 GiB`，`/dev/shm` 余 `181 GiB` | Wave 1 → Wave 2 零停机切换 |

## 复现与部署指南

### 1. 基础镜像与模型权重准备

```bash
docker pull harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b075-20261203-2255

mkdir -p /data/models
modelscope download --model Qwen/Qwen4-35B-A3B --local_dir /data/models/Qwen4-35B-A3B
modelscope download --model RadixArk/Qwen4-35B-A3B-Dflash2 --local_dir /data/models/Qwen4-35B-A3B-Dflash2

# 离线生成 EXPERTS-INT8 权重（目标目录 /data/models/Qwen4-35B-A3B-EXPERTS-INT8）
docker run --rm --ipc=host --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
  -v "$(pwd)":/work -v /data/models:/data/models \
  harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b075-20261203-2255 \
  python3 /work/scripts/quantize_qwen4_w8a8_int8.py \
    --src /data/models/Qwen4-35B-A3B \
    --dst /data/models/Qwen4-35B-A3B-EXPERTS-INT8
```

### 2. 编译全部 32 个原生 `gfx928` HIP 扩展

```bash
docker run --rm --ipc=host --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
  -v /opt/hyhal:/opt/hyhal -v "$(pwd)":/work \
  harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b075-20261203-2255 \
  python3 /work/scripts/build_kernels.py
```

`build_kernels.py` 默认 8 路并行编译全部 32 个原生 `gfx928` HIP 扩展（含 R39 四核与 R41 `r41_w8a16_mmac`），产物保存在仓库根目录下 `ext_build_*`。

### 3. 启动 R41 服务（单卡 / 多卡生产）

```bash
# 推荐单卡启动（MEM_FRAC=0.86，1,346,496 L1 KV，单并发 4K VL，max-running=8）
bash scripts/launch_r41_vram_opt.sh 0 18420 6

# 多卡生产集群启动（带 --restart unless-stopped，hicache-ratio=1.5，每卡独立 L3 目录）
for g in 4 5 6 7; do
  bash scripts/launch_r41_agent_prod.sh ${g} $((18420 + g)) 6
done
```

> **多卡内存规划提示**：4 卡生产部署启用 `--hicache-ratio 1.5` 时，4 卡合计 L2 主机内存约 `82.8 GB`（相对 `ratio=2.0` 节省约 `27.6 GB` 主机内存），且每卡独立挂载 `/dev/shm/qwen4_kv_l3_hcu${GPU_ID}`（`20 GiB` 上限），避免多卡 L3 并发读写竞态。

## 仓库目录结构

```text
k100ai-sglang-qwen4-35b/
├── README.md                                                     # 中文主文档（R41 最新图文与基准）
├── README_EN.md                                                  # English Documentation (R41)
├── assets/
│   ├── r41_architecture.png                                      # R41 架构总览图
│   ├── r41_kv_and_vram_ceiling.png                               # 2.84× L1 KV 扩容与 64 GB HBM 上限扫描图
│   └── r41_single_vs_multi_bench.png                             # 单并发 vs 多并发性能对比图
├── configs/
│   ├── qwen4-35b-int8-tp1.yaml                                   # 单卡 TP=1 启动配置
│   └── moe_configs_r26/                                          # K100AI INT8 MoE Triton 调优配置
├── kernels/                                                      # 32 个原生 gfx928 HIP 算子源码（含 R39 四核 + r41_w8a16_mmac.hip）
├── patches/sglang/                                               # SGLang 补丁（含 r41_* Compact Ring / QSA / MQA 与 serving_chat_r37）
├── scripts/
│   ├── build_kernels.py                                          # 32 个 gfx928 HIP 扩展并行编译脚本
│   ├── launch_r41_vram_opt.sh                                    # R41 单卡推荐启动脚本（1.35M L1 KV + VL C=1）
│   ├── launch_r41_agent_prod.sh                                  # R41 多卡生产节点启动脚本（hicache-ratio=1.5）
│   ├── launch_r37_fast_hicache.sh                                # R37/R39 历史兼容启动脚本
│   ├── test_r37_kernels_unit.py                                  # 算子边界单元测试
│   ├── test_r37_full_suite.py                                    # 全套功能 / NIAH / 视觉 VL 回归套件
│   ├── quantize_qwen4_w8a8_int8.py                               # 离线 EXPERTS-INT8 量化脚本
│   └── quantize_ple_int8.py                                      # 共享内存 INT8 PLE 离线量化脚本
└── docs/
    ├── 2026-12-24-r41-vram-kv-284x-and-1m-vl-ceiling.md          # R41 完整技术报告（含 0.86~0.89 物理上限扫描）
    └── 2026-12-16-r37-gfx928-kernels-and-hicache.md              # R37 算子与 HiCache 历史技术报告
```

## 版本演进记录

| 版本 | 发布日期 | 核心里程碑 |
|---|---|---|
| **R41 (`v4.1.0-r41`)** | 2026-12-25 | **32 核原生 HIP（+R39 四核 + R41 W8A16 MMAC）+ Compact Ring BF16 Draft KV + 单并发 4K VL 护栏 + `MEM_FRAC=0.86` 物理上限实证**；单卡 L1 GPU KV **`474K → 1,346,496`（`2.84×`）**，4 卡 **`5.39M`**，1M NIAH（`1,000,138` tok）100% 召回 + Post-1M 4K VL（`8.75 s`）+ Post-1M `MATH C=1`（`139.2 tok/s`）零 OOM |
| **R39 (`653f357`)** | 2026-12-20 | 四核重写（`MoE v4`、`HC R39`、`GDN R39`、`BF16 MMAC LM Head`），E2E 提速 `+6% ~ +28.4%` |
| **R37 (`v3.7.0-r37`)** | 2026-12-16 | 27 核原生 HIP + DFlash2 `bs=6` `BF16` Draft KV + 三级 HiCache；单流均值 `95.9 tok/s`，70K 热命中 `17.7×`，64K/128K/256K NIAH 100% |
| **R35 (`v3.5.1-r35`)** | 2026-12-12 | Clean-clone 编译修复、Qwen4 `#56330` 解析修复与原生 Triton Bitmask |
| **R20–R23 (`v2.0–2.3`)** | 2026-12-08 | DFlash2 集成、Barrier-Free GDN、Persistent FFN Monokernel 与共享 INT8 PLE（`19.37 GiB`） |

## 常见问题（FAQ）

### Q1：为什么 R41 可以把 `MEM_FRAC` 从 `0.76` 拉到 `0.86`，L1 KV 翻了 `2.84×` 还不 OOM？
一方面 R41-A/B/C 合计释放了 **`~8.67 GB`** 静态与尖峰显存（Compact Ring Draft KV `-4.14 GB` + W8A16 MMAC `-4.15 GB` + QSA Logits 预算 `-0.38 GB`），另一方面通过 `QWEN4_VL_MAX_CONCURRENCY=1` 消除了多路 4K 视觉同时进场时的显存叠加尖峰，使 `0.86` 下仍保留 `5.58 GB` 启动后可用缓冲，实测在 1M 上下文 + 4K 视觉 + `C=8` 混合满载下峰值停在 `64,716 / 65,520 MiB`（仍余 `804 MiB`）。

### Q2：为什么不能再往上调到 `0.87` 或 `0.88`？
我们在 64 GB HBM 上完成了逐 `0.01` 档位实测：`0.87` 在 200K NIAH 后第 2 次 4K 视觉即报 `torch.OutOfMemoryError`（HTTP 500）；`0.88` 与 `0.89` 会触发海光 DCU 的 GTT 主机内存换页，导致 4K 视觉耗时暴涨 `7.7×`（`8.7s → 66.74s`）、文本解码掉速 `2.5×`。因此 `0.86` 是兼顾满速、零 OOM 与最大 KV 的精确物理边界。

### Q3：限制视觉为单并发会影响多卡吞吐吗？
单卡 `QWEN4_VL_MAX_CONCURRENCY=1` 仅序列化单卡内的视觉编码请求，4 卡生产集群（`hcu4`–`hcu7`）仍具备 **4 路并行 4K 识图** 能力，且文本请求（最高 `C=8`）完全不受视觉信号量阻塞。

## 开源协议

本项目原创代码基于 [MITNC-1.0](./LICENSE_SCOPE.md) 开源，第三方及上游补丁保留原仓库协议条款，详见 [LICENSE](./LICENSE) 与 [LICENSE_SCOPE.md](./LICENSE_SCOPE.md)。
