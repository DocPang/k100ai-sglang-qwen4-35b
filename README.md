# 海光 K100AI (`gfx928`) 部署 Qwen4-35B-A3B — SGLang R37 + HiCache

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE_SCOPE.md)


<p align="center">
  <b>简体中文</b> | <a href="./README_EN.md">English</a>
</p>

> **面向海光 K100AI（64 GB HBM，`gfx928`）的 `Qwen4-35B-A3B-EXPERTS-INT8` + `DFlash2` 无损生产级推理方案：基于 DTK 26.10 与 SGLang 0.5.22，集成 27 个原生 `gfx928` HIP 核函数、DFlash2 `bs=6` + `BF16` Draft KV、三级 HiCache KV 卸载与原生多模态视觉（VL）理解。单卡单流 6 任务均值达 `95.9 tok/s`（较 R35 提升 `+22.8%`，峰值 `139.0 tok/s`），并发 `C=4/8` 达 `217.0 / 221.3 tok/s`，70K 上下文缓存热命中提速 `17.7×`，64K / 128K / 256K 大海捞针召回率均为 100%。**

---

## 核心特性

- **27 个原生 `gfx928` 无损 HIP 核函数（不引入 4-bit 量化）**：R37 在 R35（24 核）基础上新增 `gfx928_gdn_verify_r37`（多步无锁 GDN Verify）、`gfx928_hc_sw16_r37`（Sub-warp 16 HyperConnection）与 `gfx928_int8_linear_r37`（Split-K INT8 线性层），边界形态单测 **109/109 全通（0 NaN/Inf）**。
- **DFlash2 `block_size=6` + `BF16` Draft KV 精度无损提速**：A/B 消融验证将 `--speculative-draft-kv-cache-dtype` 由 `fp8_e4m3` 切换为 `bf16` 后，平均接受长度（`spec_accept_length`）由 `3.126` 提升至 **`3.825`（`+22.4%`）**，单流 6 任务均值由 R35 的 `78.1 tok/s` 跃升至 **`95.9 tok/s`（`+22.8%`）**。
- **三级 HiCache KV 卸载与跨进程共享 INT8 PLE**：GPU L1 `474,176` tokens（`FP8 E4M3` Target + `BF16` Draft，`post-graph` 剩余显存 `8.48 GB`）+ Host RAM L2 `948,416` Target / `948,480` Draft tokens（`16.19 GB` 主机内存，`hicache-ratio=2.0`）+ `/dev/shm` L3 文件缓存（`write_through_selective`，默认单卡上限 `20 GiB`），70K 上下文热命中 TTFT 由 `25.30 s` 降至 **`1.43 s`（`17.7×` 加速，命中率 `99.07%`）**；共享内存 INT8 PLE（`hcu_ple_shm_r32.py`）将多卡 PLE 常驻内存压缩至 `19.37 GiB` 跨进程复用。
- **长上下文稳定推理（64K / 128K / 256K NIAH 100%）**：R37 默认采用 `--mem-fraction-static 0.76`（规避 `0.81` 在 ~105K 处的显存临界 OOM），64K / 128K / 256K 大海捞针实测召回率均为 **100%**。
- **完整多模态视觉（VL）、思考解析与受限解码**：采用 `--mm-attention-backend triton_attn`（`VisionTritonAttention`，$O(N)$ 显存，避免 `sdpa` 大图 OOM，已通过 4K 单图与 2K+4K 双图端到端压测）；集成 `--reasoning-parser qwen4`（修复 SGLang `#56330`）、`protocol_r37.py` + `serving_chat_r37.py`（完整兼容 OpenAI 8 档 `reasoning_effort`：`off / none / minimal / low / medium / high / xhigh / max`）、`--tool-call-parser qwen3_coder` 与原生 `gfx928` Triton 结构化输出掩码（`bitmask_ops_gfx928.py`；鉴于 SGLang 0.5.22 的 xgrammar 结构化输出导入 `sglang/kernels/ops/grammar/bitmask_ops.py`，容器启动时需同时挂载 `sglang/srt/constrained/bitmask_ops.py` 与 `sglang/kernels/ops/grammar/bitmask_ops.py` 双路径，以避免 Wave64 `OutOfResources: threads 2048 > 1024` 错误）。

---

## 性能基准（单卡海光 K100AI 64 GB，`TP=1`）

### 1. R37 + 三级 HiCache 单流解码速率分布（DFlash2 `bs=6`，`draft-kv=bf16`，`temperature=0.0`，生成 `384 tokens`）

以下数据在单卡 K100AI 上运行 `scripts/launch_r37_fast_hicache.sh`（`mem=0.76`，`hicache-ratio=2.0`，`L3=20 GiB`）实测获得，并与 R35（`bs=4`，`draft-kv=fp8_e4m3`）基线对比：

| 任务类型 | 思考模式 | R35 基线 (`C=1`) | R37 + HiCache (`C=1`) | 相对提升 | 分布区间 |
|---|---|---:|---:|---:|---|
| **固定 JSON 数组模板（15 城市）** | `think=False` | 96.1 tok/s | **139.0 tok/s** | **+44.6%** | 高可预测模板右尾极值 |
| **数学推理（竞赛证明）** | `think=True` | 83.2 tok/s | **133.3 tok/s** | **+60.2%** | 主分布区（深度思考推理） |
| **代码生成（Python 红黑树）** | `think=False` | 76.6 tok/s | **94.0 tok/s** | **+22.7%** | 主分布区（算法编程） |
| **代码模板补全（10 个 dataclass）** | `think=False` | 86.8 tok/s | **88.4 tok/s** | **+1.8%** | 结构化代码生成 |
| **技术问答（GPU/DCU 架构）** | `think=False` | 73.1 tok/s | **78.3 tok/s** | **+7.1%** | 主分布区（技术问答） |
| **中文散文创作（低可预测性）** | `think=False` | 40.9 tok/s | **42.1 tok/s** | **+2.9%** | 开放写作（高熵输出） |
| **6 任务综合均值 (`AVG`)** | — | **78.1 tok/s** | **95.9 tok/s** | **+22.8%** | **R37 历史新高** |

### 2. Draft KV 精度消融（`bs=6`，R37 核函数）

| Draft KV 类型 | 平均接受长度 (`spec_accept_length`) | 单流 6 任务均值 (`C=1`) | 并发聚合吞吐 (`C=4`) | 说明 |
|---|---:|---:|---:|---|
| `fp8_e4m3` | 3.126 / 6 | 90.0 tok/s | 207.1 tok/s | FP8 量化误差显著降低草稿接受率 |
| **`bf16`（R37 默认）** | **3.825 / 6 (+22.4%)** | **94.5–95.9 tok/s** | **217.0–224.2 tok/s** | 仅增加 `1.13 GB` Draft KV，换取全挡位无损提速 |

### 3. 单卡并发扩展：R37 低延迟交互 vs 高并发吞吐模式

| 运行模式 | 并发数 (`C`) | 聚合总吞吐 | 单请求速率 | 适用场景 |
|---|---:|---:|---:|---|
| **R37 + HiCache (`bs=6, bf16`)** | **C=1** | **95.9 tok/s** | 95.9 tok/s | 极致单流低延迟（6 任务均值） |
| **R37 + HiCache (`bs=6, bf16`)** | **C=4** | **217.0 tok/s** | 54.2 tok/s | 低并发交互（`4.72 s` 完成） |
| **R37 + HiCache (`bs=6, bf16`)** | **C=8** | **221.3 tok/s** | 27.7 tok/s | **R37 交互模式单卡吞吐峰值（`9.26 s`）** |
| **R37 流式 SSE 满载压测** | **C=24** | **212.5 tok/s** | 8.9 tok/s | `24/24 OK`，零断流与异常 |
| **自适应 MTP（`C>=8` 自动关投机，R23）** | **C=24** | **389.7 tok/s** | 16.2 tok/s | 高并发均衡吞吐 |
| **纯解码无投机（R15 满载基线）** | **C=24** | **398.7 tok/s** | 16.6 tok/s | 单卡纯解码极限吞吐（~400 tok/s） |

### 4. 三级 HiCache 缓存命中、预填充吞吐与长上下文 NIAH 验证

| 测试项 | 输入规模 | 耗时 (TTFT) | 吞吐 / 加速比 | 验证结果 |
|---|---|---:|---:|---|
| **21K 常规长文 Prefill** | 21,040 tok | 6.72 s | **3,131 tok/s** | `chunked-prefill-size=2048` |
| **70K HiCache 冷启动（写穿至 L2/L3）** | 70,285 tok | 25.30 s | **2,778 tok/s** | 准确召回 `HICACHE-5908-OK`；L3 落盘 `229 MiB / 523 files` |
| **70K HiCache 热命中（L2/L3 回载）** | 70,286 tok | **1.43 s** | **`17.7×` 加速** | `cache_hit_rate = 99.07%`，准确召回 `HICACHE-5908-OK` |
| **64K 大海捞针（NIAH，`mem=0.76`）** | 65,838 tok | 23.39 s | **2,814 tok/s** | **100% 召回**（`ROBO-1350-WPMB`） |
| **128K 大海捞针（NIAH，`mem=0.76`）** | 135,181 tok | 52.73 s | **2,564 tok/s** | **100% 召回**（`ROBO-1864-FUQD`） |
| **256K 大海捞针（NIAH，`mem=0.76`）** | 270,308 tok | 166.96 s | **1,619 tok/s** | **100% 召回**（`ROBO-1400-OJIU`） |
| **R35 1M 极限预填充（参考基线）** | 952,910 tok | 425.4 s | **2,240 tok/s** | 关闭 HiCache、单卡 ~1M L1 KV 独立预填充实测 |

### 5. 全维度功能、算子单测与多模态视觉（VL）回归结果

| 验证模块 | 脚本 / 覆盖项 | 实测结果 |
|---|---|---|
| **R37 算子边界单测** | `scripts/test_r37_kernels_unit.py`（GDN `13/13` + HC `8/8` + INT8 Linear `88/88`） | **109 / 109 PASS**（零 NaN/Inf） |
| **基础推理、思考解析与工具调用** | `/health`、`17*23=391`、MATH Thinking `104.8 tok/s`、`qwen4` 零 `</think>` 泄漏、`qwen3_coder` 非流/流式 | **全部 PASS** |
| **Radix 缓存、长生成与混合并发** | 5 轮 Radix（`5/5` 召回，`6–10×` TTFT 下降）、1024-tok 长生成（0 重复死循环）、`C=8` 长短混合批（`8/8 OK`） | **全部 PASS** |
| **多模态视觉（VL）端到端压测** | 4K 单图（`3840×2160`，`8,195` tok）+ 2K/4K 双图（`11,793` tok），`--mm-attention-backend triton_attn` | **HTTP 200 PASS**（`8.84 s / 6.49 s`，零 OOM） |

---

## 复现与部署指南

### 1. 基础镜像准备

所有算子与补丁基于海光官方 DTK 26.10 + SGLang 0.5.22 镜像验证：

```bash
docker pull harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b075-20261203-2255
```

### 2. 模型权重准备（原始权重下载与离线量化）

将原始权重下载至宿主机 `/data/models/`，并在基础容器内执行离线 MoE 路由专家 INT8 量化（默认保留共享专家、注意力、GDN 与视觉编码器为 BF16，无需校准数据集）：

```bash
mkdir -p /data/models

# 2.1 下载官方 BF16 主模型（~106 GB）
modelscope download --model Qwen/Qwen4-35B-A3B --local_dir /data/models/Qwen4-35B-A3B

# 2.2 下载 DFlash2 草稿模型（~754 MB，注意发布组织为 RadixArk）
modelscope download --model RadixArk/Qwen4-35B-A3B-Dflash2 --local_dir /data/models/Qwen4-35B-A3B-Dflash2

# 2.3 离线生成 EXPERTS-INT8 权重（目标目录 /data/models/Qwen4-35B-A3B-EXPERTS-INT8）
docker run --rm --ipc=host --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
  -v "$(pwd)":/work -v /data/models:/data/models \
  harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b075-20261203-2255 \
  python3 /work/scripts/quantize_qwen4_w8a8_int8.py \
    --src /data/models/Qwen4-35B-A3B \
    --dst /data/models/Qwen4-35B-A3B-EXPERTS-INT8
```

### 3. 编译全部 27 个原生 `gfx928` HIP 扩展

```bash
docker run --rm --ipc=host --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
  -v /opt/hyhal:/opt/hyhal -v "$(pwd)":/work \
  harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b075-20261203-2255 \
  python3 /work/scripts/build_kernels.py
```

`build_kernels.py` 默认启用 8 路并行编译（`-j/--jobs` 可调，`--force` 强制重编），编译产物保存于仓库根目录下的 `ext_build_*` 中。

### 4. 启动服务与运行回归测试

```bash
# 推荐挡位：R37 极速 + 三级 HiCache + 视觉 VL（GPU 0，端口 18420，DFlash2 bs=6，单流均值 95.9 tok/s）
bash scripts/launch_r37_fast_hicache.sh 0 18420 6

# 运行全套功能、流式、长上下文 NIAH 与视觉 VL 回归验证
python3 scripts/test_r37_full_suite.py --port 18420

```

> **多卡横向扩展提示**：多卡部署时，每卡独立启动无状态 `TP=1` 副本并通过前端 Router 负载均衡；多卡共享主机内存时，建议将 `--hicache-ratio` 设为 `1.5`（单卡约 `12.6 GB` Host RAM），且**每卡必须使用独立的 L3 目录**（默认 `/dev/shm/qwen4_kv_l3_r37_hcu${GPU_ID}`），避免多卡共享同一目录引发 `OSError: Short read` 并发读写竞态。

---

## 仓库目录结构

```text
k100ai-sglang-qwen4-35b/
├── README.md                                            # 中文主文档（R37 + HiCache 最新数据）
├── README_EN.md                                         # English Documentation (R37 + HiCache)
├── configs/
│   ├── qwen4-35b-int8-tp1.yaml                          # 单卡 TP=1 启动配置
│   ├── adaptive_mtp_k100ai_r20.json                     # 可选高并发自适应 MTP 配置
│   └── moe_configs_r26/                                 # K100AI INT8 MoE Triton 调优配置
├── kernels/                                             # 27 个原生 gfx928 HIP 算子源码（含 3 个 R37 新核）
├── patches/sglang/                                      # SGLang 运行时补丁（含 r36_* / r37_* / bitmask_ops）
├── scripts/
│   ├── build_kernels.py                                 # 27 个 gfx928 HIP 扩展并行编译脚本
│   ├── launch_r37_fast_hicache.sh                       # R37 极速 + 三级 HiCache + 视觉 VL 启动脚本（推荐）
│   ├── test_r37_kernels_unit.py                         # R37 算子 109 用例边界单元测试
│   ├── test_r37_full_suite.py                           # R37 全套功能 / NIAH / 视觉 VL 回归套件
│   ├── quantize_qwen4_w8a8_int8.py                      # 离线 EXPERTS-INT8 量化脚本
│   └── quantize_ple_int8.py                             # 共享内存 INT8 PLE 离线量化脚本
└── docs/
    └── 2026-12-16-r37-gfx928-kernels-and-hicache.md     # R37 算子、A/B 消融与三级 HiCache 技术报告
```

---

## 版本演进记录

| 版本 | 发布日期 | 核心里程碑 |
|---|---|---|
| **R37 (`v3.7.0-r37`)** | 2026-12-16 | 新增 3 个无损 `gfx928` HIP 核函数（24 → 27）+ DFlash2 `bs=6` `BF16` Draft KV + 三级 HiCache 卸载 + 视觉 VL 验证；单流均值 **`95.9 tok/s`**（`+22.8%`）、70K 热命中 **`17.7×`**、64K/128K/256K NIAH **100%** |
| **R35 (`v3.5.1-r35`)** | 2026-12-12 | Clean-clone 编译与路径修复；单卡 1M 预填充 `2,240 tok/s`、Qwen4 `#56330` 解析修复与原生 Triton Bitmask |
| **R23 (`v2.3.0-r23`)** | 2026-12-08 | DFlash2 集成 + Barrier-Free GDN 融合与自适应 MTP |
| **R22 (`v2.2.0-r22`)** | 2026-12-08 | Persistent FFN Monokernel (`19→1`) + MTP=0 零拷贝原地 GDN |
| **R20 (`v2.0.0-r20`)** | 2026-12-08 | `Qwen4-35B-A3B` 初始生产基线（`69.1 tok/s` C=1 / `359.9 tok/s` C=24 / `19.37 GiB` 共享 INT8 PLE） |

---

## 常见问题（FAQ）

### Q1：为何 R37 采用 `mem-fraction-static=0.76` 而非 `0.81`？
实测表明，在启用 DFlash2 `bs=6` + `BF16` Draft KV 后，`0.81` 挡位在完成目标与草稿 CUDA Graph 捕获后仅余 `5.29 GB` 临时显存，在 ~105K 长上下文预填充阶段会触发临时缓冲 OOM；下调至 `0.76` 后，`post-graph` 显存余量提升至 `8.48 GB`，同时配合三级 HiCache（L1 `474K` + L2 `948K` + L3 `20 GiB`），64K / 128K / 256K 大海捞针均可稳定 100% 通过。

### Q2：为何将 Draft KV 设为 `bf16` 而目标模型 KV 保持 `fp8_e4m3`？
目标模型拥有全部注意力层，使用 `fp8_e4m3` 可在无损召回下将 L1 容量翻倍；而 DFlash2 草稿模型仅 5 层、2 KV Head，`bf16` 仅额外占用 `1.13 GB` 显存，却消除了 FP8 量化噪声对草稿分布的扰动，使平均接受长度提升 `+22.4%`（`3.126 → 3.825`），直接拉升全挡位解码速度。

### Q3：R37 是否支持高分辨率多模态视觉（图片输入）？
支持。`launch_r37_fast_hicache.sh` 采用 `--mm-attention-backend triton_attn`（`VisionTritonAttention`，$O(N)$ 显存）并保留视觉编码器 BF16 权重，规避了 `sdpa` 在高分辨率图片下的 $O(N^2)$ 显存暴涨问题，已通过 4K 单图（`3840×2160`，`8,195` tok，`8.84 s`）与 2K+4K 双图（`11,793` tok，`6.49 s`）端到端压测（`HTTP 200`，零 OOM）。

### Q4：为何需要离线量化，而不能直接加载社区 W8A8 INT8 权重？
社区全量 W8A8 权重通常同时量化敏感层，且不包含适配 `gfx928` `sdot4` 核函数的 per-channel scale 排布。本方案通过 `scripts/quantize_qwen4_w8a8_int8.py` 对线性层与 MoE 专家做无校准 per-channel INT8 量化，保留 `lm_head`、视觉编码器、`ple`、`hyper_connection`、`linear_attn` 与 `indexer` 为 BF16，在无损精度下兼顾显存压缩与原生算子峰值带宽。

---

## 许可证

本仓库由 DocPang 持有版权且有权重新许可的原创内容采用 [MIT + NO CLAUDE（MITNC-1.0）](LICENSE)，排除 Anthropic 及协议定义的关联方。第三方代码、上游派生内容、模型、固件和运行时保留各自许可；适用范围见 [LICENSE_SCOPE.md](LICENSE_SCOPE.md)。
