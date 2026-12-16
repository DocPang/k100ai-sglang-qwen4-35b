# 海光 K100AI (`gfx928`) 部署 Qwen4-35B-A3B — SGLang R37 + HiCache

<p align="center">
  <b>简体中文</b> | <a href="./README_EN.md">English</a>
</p>

> **面向海光 K100AI（64 GB HBM，`gfx928`）的 `Qwen4-35B-A3B-EXPERTS-INT8` + `DFlash2` 生产级推理方案：基于 DTK 26.10 与 SGLang 0.5.22。R37 新增 3 个无损 `gfx928` HIP 算子、DFlash2 `bs=6` + `BF16` Draft KV 与三级 HiCache KV 卸载，单流均值达 `95.9 tok/s`（较 R35 提升 `+22.8%`），70K 上下文热命中提速 `17.7×`，并完整保留多模态视觉（VL）与单卡 1M 上下文能力。**

![海光 K100AI Qwen4-35B-A3B R35 + Bitmask 性能总览](./assets/r35_performance.svg)

---

## 核心特性

- **R37 无损算子与三级 HiCache 极速模式（新增）**：新增 `gfx928_gdn_verify_r37`、`gfx928_hc_sw16_r37` 与 `gfx928_int8_linear_r37` 三个无损 HIP 核函数，配合 DFlash2 `block_size=6`、`BF16` Draft KV（平均接受长度由 `3.126` 提升至 `3.825`，`+22.4%`）及三级 HiCache（GPU L1 `474K` + Host L2 `948K` + `/dev/shm` L3 `20 GiB`），单流 6 任务均值达 **`95.9 tok/s`**（最高 `139.0 tok/s`），并发 `C=4/8` 达 **`217.0 / 221.3 tok/s`**，70K 缓存热命中 TTFT 由 `25.30 s` 降至 **`1.43 s`（`17.7×` 加速）**；同步保留原生 `--mm-attention-backend sdpa` 多模态视觉理解能力。
- **单卡 1M 上下文推理**：通过 `FP8 E4M3` KV 缓存、`512 MiB` QSA/MQA 持久缓存与共享内存 INT8 PLE，单卡 64 GB 显存可分配约 **1M KV**；在 `952,910` tokens 输入下维持 **`2,240.0 tok/s`** 预填充吞吐（较 R34 提升 **+29.5%**），64K 与 256K 大海捞针（NIH）召回率均达 **100%**。
- **双挡位显存与预填充配置**：提供 `PROFILE=1m`（默认，单卡 ~1M KV）与 `PROFILE=fast-prefill`（单卡 ~576K KV，4K/32K 预填充达 `4,316` / `3,929 tok/s`）两种启动模式，按上下文容量与短文预填充需求切换。
- **DFlash2 投机解码与并发扩展**：单流典型解码速率约 **`75 tok/s`**（常规问答、代码与推理区间 **`65–85 tok/s`**）；单卡并发 `C=8` 聚合吞吐达 **`212.9 tok/s`**。高并发批量场景关闭投机或启用自适应 MTP 后，单卡 `C=24` 上限达 **`398.7 tok/s`**。
- **原生 `gfx928` Triton 结构化输出**：`patches/sglang/bitmask_ops_gfx928.py` 实现原地按位掩码核函数，零回退支持 JSON Schema / xgrammar 受限解码。
- **Qwen4 思考解析与工具调用**：`--reasoning-parser qwen4`（修复 SGLang `#56330`）在非流式模式下按最后一个 `</think>` 切分，避免思考段内字面标签泄漏至正文，并完整支持 `--tool-call-parser qwen3_coder`。
- **三级 HiCache 与跨进程共享 PLE**：支持 GPU L1 FP8 KV + Host L2 + `80 GiB` `/dev/shm` L3 文件缓存（`write_through_selective`）及共享内存 INT8 PLE（`hcu_ple_shm_r32.py`）。

---

## 性能基准（单卡海光 K100AI 64 GB，`TP=1`）

### 0. R37 + 三级 HiCache 极速挡位实测（`bs=6`，`draft-kv=bf16`，`mem=0.76`）

通过 `scripts/launch_r37_fast_hicache.sh` 启动，在保持无损精度与多模态视觉（VL）可用的前提下，实测单卡 K100AI 性能如下（`temperature=0.0`，生成 `384 tokens`）：

| 评测维度 | R35 基线 (`bs=4, fp8`) | R37 + HiCache (`bs=6, bf16`) | 相对变化 / 验证结论 |
|---|---:|---:|---|
| **单流 6 任务均值 (`C=1 AVG`)** | 78.1 tok/s | **95.9 tok/s** | **+22.8%**（JSON `139.0` / Math `133.3` / RB-Tree `94.0` / Code `88.4` / Arch `78.3` / CN `42.1`） |
| **并发聚合吞吐 (`C=4` / `C=8`)** | 178.8 / 212.9 tok/s | **217.0 / 221.3 tok/s** | `C=4` 提升 **+21.4%**，`C=8` 达 **221.3 tok/s** |
| **21K 预填充吞吐** | — | **3,131 tok/s (`6.72 s`)** | `chunked-prefill-size=2048` |
| **70K HiCache 冷/热命中** | — | **冷 `25.30 s` → 热 `1.43 s`** | **`17.7×` 加速**（`cache_hit_rate=99.07%`，L3 `/dev/shm` 落盘 `229 MiB / 523 files`） |
| **64K / 128K / 256K NIAH 召回** | 64K & 256K 100% | **64K / 128K / 256K 全 100%** | 吞吐 `2,814 / 2,564 / 1,619 tok/s`，`post-graph` 剩余显存 `8.48 GB` |
| **算子边界单测与多模态视觉 (VL)** | — | **109/109 PASS & VL HTTP 200** | 3 个 R37 算子零 NaN/Inf；128×128 红蓝双色 PNG 端到端识别准确 |

> 完整设计、A/B 消融数据与长上下文显存预算详见 [`docs/2026-12-16-r37-gfx928-kernels-and-hicache.md`](./docs/2026-12-16-r37-gfx928-kernels-and-hicache.md)。

### 1. 单流解码速率分布（R35 基线，DFlash2 `block_size=4`）

![Qwen4-35B-A3B R35 解码速率分布与并发吞吐](./assets/r35_decode_distribution.svg)

投机解码的输出速率取决于草稿模型的平均接受长度（`avg_accept_len` ∈ `[1, 4]`）。以下在单卡 K100AI（R35 + `fp8_e4m3` Draft KV，`temperature=0.0`，生成 `384 tokens`）上按 6 类典型任务实测：

| 任务类型 | 思考模式 | 平均接受长度 (`accept_len`) | 耗时 (`384 tok`) | 单流解码速率 (`C=1`) | 分布区间 |
|---|---|---:|---:|---:|---|
| **固定 JSON 数组模板（15 城市）** | `think=False` | **3.80** / 4 | 4.00 s | **96.1 tok/s** | 极值右尾（逼近理论上限） |
| **代码模板补全（10 个 dataclass）** | `think=False` | **3.83** / 4 | 4.42 s | **86.8 tok/s** | 高可预测模板区间 |
| **数学推理（竞赛证明）** | `think=True` | **3.45** / 4 | 4.62 s | **83.2 tok/s** | 常规主分布区（推理） |
| **代码生成（Python 红黑树）** | `think=False` | **3.00** / 4 | 5.01 s | **76.6 tok/s** | 常规主分布区（编程） |
| **技术问答（GPU/DCU 架构）** | `think=False` | **2.92** / 4 | 5.25 s | **73.1 tok/s** | 常规主分布区（问答） |
| **中文散文创作（低可预测性）** | `think=False` | **1.48** / 4 | 9.39 s | **40.9 tok/s** | 低可预测区间（开放写作/高温采样） |

- **速率分布与理论上限**：DFlash2 `block_size=4` 单步校验耗时约 `39–41 ms`，单步最大输出 `4.0` tokens，理论速率上限约 `98 tok/s`。`95+ tok/s` 要求平均接受长度维持在 `3.80–3.95 / 4.0`（命中率超过 95%），仅出现于结构高度重复的 JSON 或样板代码生成；常规问答、编程与推理集中在 `65–85 tok/s`（典型值约 `75 tok/s`）；开放式写作或较高采样温度（`temperature=0.6–0.8`）场景下输出熵升高，平均接受长度回落至 `1.4–2.1`（`40–55 tok/s`）。
- **评测口径**：参照 Artificial Analysis、vLLM 与 SGLang 评测惯例，本文分别汇报混合任务典型值、常规分布区间与边界极值，并同步标注 `avg_accept_len` 与 `temperature`；首字延迟（TTFT）、单请求速率与并发聚合吞吐独立统计。

### 2. 单卡并发扩展：低延迟交互模式 vs 高并发吞吐模式

R35 默认面向 **1M 上下文与低并发交互场景（`C <= 8`）**，保留 DFlash2 投机解码并捕获 `bs=1/2/4/8` CUDA Graph 以预留 1M KV 显存；若面向高并发吞吐场景，可通过移除 `--speculative-*` 并扩展 `--cuda-graph-bs-decode 1 2 4 8 16 24`（或启用 `configs/adaptive_mtp_k100ai_r20.json` 在 `C >= 8` 时自动关闭投机验证），充分释放单卡显存带宽：

| 运行模式 | 并发数 (`C`) | 聚合总吞吐 | 单请求速率 | 适用定位 |
|---|---:|---:|---:|---|
| **R35 + DFlash2** | **C=1** | **77.0 tok/s** | 77.0 tok/s | 极致单流低延迟 |
| **R35 + DFlash2** | **C=2** | **106.6 tok/s** | 53.3 tok/s | 低并发交互 |
| **R35 + DFlash2** | **C=4** | **178.8 tok/s** | 44.7 tok/s | 低并发交互 |
| **R35 + DFlash2** | **C=8** | **212.9 tok/s** | 26.6 tok/s | **R35 交互模式吞吐峰值** |
| **R35 + DFlash2** | **C=16** | **195.3 tok/s** | 12.2 tok/s | 超出 `bs=8` Graph 且持续执行投机验证 |
| **自适应 MTP（C>=8 自动关投机，R23）** | **C=16** | **302.7 tok/s** | 18.9 tok/s | 中高并发均衡吞吐 |
| **自适应 MTP（C>=8 自动关投机，R23）** | **C=24** | **389.7 tok/s** | 16.2 tok/s | 高并发吞吐 |
| **纯解码无投机（R15 满载基线）** | **C=24** | **398.7 tok/s** | 16.6 tok/s | **单卡极限吞吐（~400 tok/s）** |

> 注：R35 + DFlash2 列测试条件为技术问答 `256 tok/req`；自适应 MTP 与纯解码基线列为纯 Decode 阶段聚合吞吐（TTFT 约 `702–706 ms`）。多卡部署时按无状态 `TP=1` 副本横向扩展即可获得线性总吞吐。

### 3. 预填充吞吐与 1M 长上下文对比（`chunked-prefill-size=2048`，`PROFILE=1m`）

`PROFILE=1m` 采用 `--chunked-prefill-size 2048 --mem-fraction-static 0.81` 压缩峰值激活显存，以支持单卡约 **1M KV** 分配（4K–32K 短中上下文预填充吞吐较 `chunk=4096` 挡位低约 10%–15%）。在相同 `chunk=2048` 口径下，R35 在 560K–1M 区间较 R34 提升 **19.1%–29.5%**：

| 输入长度 (tokens) | R34 (`chunk=2048`) | R35 (`chunk=2048`) | R35 相对 R34 | 说明 / 召回验证 |
|---:|---:|---:|---:|---|
| 5,569 | 3,307.3 tok/s | **3,239.0 tok/s** | 持平 | `fast-prefill` 挡位可达 ~4,300 tok/s |
| 11,134 | 3,604.9 tok/s | **3,593.1 tok/s** | 持平 | `fast-prefill` 挡位可达 ~4,180 tok/s |
| 22,668 | 3,576.5 tok/s | **3,574.5 tok/s** | 持平 | `fast-prefill` 挡位可达 ~4,045 tok/s |
| 45,280 | 3,591.1 tok/s | **3,596.6 tok/s** | 持平 | `fast-prefill` 挡位可达 ~3,929 tok/s |
| 86,967 (64K NIH) | 3,471.4 tok/s | **3,482.7 tok/s** | +0.3% | 大海捞针 **100% PASS** |
| 263,909 (180K) | 3,083.5 tok/s | **3,048.4 tok/s** | 持平 | 长上下文 |
| 392,345 (256K NIH) | — | **2,718.3 tok/s** | — | 大海捞针 **100% PASS** |
| 542,457 (370K) | 2,613.4 tok/s | **2,624.8 tok/s** | +0.4% | 超长上下文 |
| 820,969 (560K) | 1,991.7 tok/s | **2,372.5 tok/s** | **+19.1%** | 512 MiB QSA/MQA 持久缓存收益 |
| **952,910 (~1M)** | 1,729.6 tok/s (997K) | **2,240.0 tok/s** | **+29.5%** | **单卡 ~1M 零 OOM PASS** |

### 4. 功能回归验证（6/6 通过）

完整验证 `think=True` 非流式与 SSE 流式思考输出、`think=False` 零泄漏（`reasoning_content` 为空）、SGLang `#56330` 推理段内字面 `</think>` 精确切分、多轮思考连贯性、`qwen3_coder` 工具调用以及 `bitmask_ops_gfx928` JSON Schema 结构化输出。

---

## 复现与部署指南

### 1. 基础镜像准备

本方案直接基于海光官方 DTK 26.10 + SGLang 0.5.22 基础镜像运行，无需重新构建 Docker 镜像；所有 Python 补丁与编译产物均在启动阶段通过只读卷挂载注入容器：

```bash
docker pull harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b075-20261203-2255
```

### 2. 模型权重准备（原始权重下载与离线量化）

当前方案使用 SGLang 原生 `w8a8_int8`（仅量化 MoE 路由专家层，注意力、共享专家、线性注意力、视觉编码器及 PLE 保留 BF16）格式。由于社区现有 INT8 权重多采用 vLLM `compressed-tensors` 格式，需从官方 BF16 权重离线转换，并下载 DFlash2 草稿模型：

```bash
# 2.1 下载官方 BF16 主模型（~106 GB，ModelScope / Hugging Face 任选其一）
modelscope download --model Qwen/Qwen4-35B-A3B --local_dir /data/models/Qwen4-35B-A3B

# 2.2 下载 DFlash2 草稿模型（~754 MB）
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir /data/models/Qwen4-35B-A3B-Dflash2

# 2.3 在容器内离线生成 EXPERTS-INT8 权重（默认仅量化 MoE 路由专家层，无需校准数据集）
docker run --rm --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
  --group-add video -v /opt/hyhal:/opt/hyhal -v /data/models:/data/models -v "$PWD:/work" \
  harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b075-20261203-2255 \
  python3 /work/scripts/quantize_qwen4_w8a8_int8.py \
    --src /data/models/Qwen4-35B-A3B \
    --dst /data/models/Qwen4-35B-A3B-EXPERTS-INT8
```

> 如需启用跨进程共享的 19.1 GB INT8 PLE 表（多卡部署推荐，可避免每卡各占 38.2 GB BF16 主机内存），请在启动前于容器内运行一次 `python3 /work/scripts/quantize_ple_int8.py --model-dir /data/models/Qwen4-35B-A3B-EXPERTS-INT8 --out-dir /dev/shm/qwen4_ple_int8_shared`；若跳过该步，`hcu_ple_shm_r32.py` 将自动回退为 38.2 GB BF16 宿主内存表。

### 3. 编译 27 个原生 `gfx928` HIP 扩展

```bash
git clone https://github.com/DocPang/k100ai-sglang-qwen4-35b.git
cd k100ai-sglang-qwen4-35b

docker run --rm --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri   --group-add video -v /opt/hyhal:/opt/hyhal -v "$PWD:/work"   harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b075-20261203-2255   python3 /work/scripts/build_kernels.py
```

### 4. 启动服务（R37 极速 HiCache 挡位 / R35 1M 挡位）

```bash
# 挡位 A（默认）：1M 上下文模式（chunked-prefill-size=2048, mem-fraction-static=0.81, 单卡 ~1M KV）
bash scripts/launch_prod_r35_4to7.sh 4

# 挡位 B：高预填充模式（chunked-prefill-size=4096, mem-fraction-static=0.74, 单卡 ~576K KV, 4K–32K ~4.3K/3.9K tok/s）
PROFILE=fast-prefill bash scripts/launch_prod_r35_4to7.sh 4

# 多卡横向扩展（HCU 4–7 分别监听 18424–18427）
for card in 4 5 6 7; do
  bash scripts/launch_prod_r35_4to7.sh "$card"
done
```

### 5. 结构化输出与工具调用示例

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:18424/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": '计算 17 * 23，并按 JSON {"answer": int} 格式返回。'}],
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

## 仓库目录结构

```text
.
├── README.md                              # 简体中文说明（默认）
├── README_EN.md                           # English README
├── assets/
│   ├── r35_performance.svg                # R35 + Bitmask 性能与预填充总览图
│   ├── r35_decode_distribution.svg        # R35 解码速率分布与并发吞吐图
│   └── r23_performance.svg / r22 / r20    # 历史版本性能图
├── configs/
│   ├── qwen4-35b-int8-tp1.yaml            # HCU SGLang TP=1 启动配置
│   ├── moe_configs_r26/                   # R26 Triton 3.7.0 W8A8 MoE 调优配置 (N=256/512)
│   └── adaptive_mtp_k100ai_r20.json       # 自适应 MTP 阈值配置
├── docs/
│   ├── 2026-12-11-r35-1m-longctx-prefill-and-bitmask.md  # R24–R35 + Bitmask 工程日志
│   └── ... (R15–R23 历史技术文档)
├── kernels/                               # 24 个原生海光 K100AI (gfx928) HIP 算子
├── patches/sglang/                        # SGLang 0.5.22 / hcu_sglang 挂载补丁（R23–R35 + Bitmask）
└── scripts/
    ├── build_kernels.py                   # 一键编译全部 24 个 gfx928 HIP 扩展
    ├── launch_prod_r35_4to7.sh            # R35 + Bitmask 双挡位启动脚本（PROFILE=1m | fast-prefill）
    ├── launch_prod_r23_4to7.sh            # 历史 R23 启动脚本
    ├── quantize_qwen4_w8a8_int8.py        # 离线 per-channel W8A8 INT8 MoE 量化脚本
    └── quantize_ple_int8.py               # 离线 INT8 PLE 共享内存量化脚本
```

---

## 版本演进与历史基线

### 预填充优化演进（R28 → R33，`chunked-prefill-size=4096`，~576K KV 挡位）

| 版本 | 4K Prefill | 8K Prefill | 16K Prefill | 32K Prefill | 核心优化点 |
|---|---:|---:|---:|---:|---|
| **R28** | — | 2,807.2 tok/s (8.5K) | 3,155.2 tok/s | 2,866.4 tok/s (30K) | R27 FLA 调优后基线 |
| **R29** | 2,629.5 tok/s | 3,814.7 tok/s | 3,131.3 tok/s | 2,926.3 tok/s | HyperConnection R29 融合 |
| **R30** | 4,264.2 tok/s | 4,051.4 tok/s | 3,620.5 tok/s | 3,181.5 tok/s | MoE 块对齐与 `sgl_kernel` 路由优化 |
| **R31** | 4,297.5 tok/s | 4,103.5 tok/s | 3,696.8 tok/s | 3,272.3 tok/s | QSA Top-K 降序重排 + 64 KiB LDS 保护 |
| **R32** | **4,316.2 tok/s** | 4,167.9 tok/s | 4,042.6 tok/s | **3,928.7 tok/s** | QSA 预排序块展开 + 共享内存 INT8 PLE |
| **R33** | 4,301.9 tok/s | **4,179.5 tok/s** | **4,044.9 tok/s** | 3,912.1 tok/s | 长上下文稳定性验证（单卡 KV 上限 576K） |

### Release 记录

| Release | 日期 | 核心更新 |
|---|---|---|
| **[`v3.5.0-r35`](https://github.com/DocPang/k100ai-sglang-qwen4-35b/releases/tag/v3.5.0-r35)** | 2026-12-11 | 单卡 ~1M 预填充（953K 达 `2,240 tok/s`，较 R34 +29.5%）、双挡位启动（`1m` / `fast-prefill`）、DFlash2 全场景解码分布（典型 `75 tok/s`）、Qwen4 `#56330` 解析器、`gfx928` Triton Bitmask |
| [`v2.3.0-r23`](https://github.com/DocPang/k100ai-sglang-qwen4-35b/releases/tag/v2.3.0-r23) | 2026-12-08 | DFlash2 (`bs=4`) + 无栅栏 GDN 融合 + 自适应 MTP 生产基线 |
| [`v2.2.0-r22`](https://github.com/DocPang/k100ai-sglang-qwen4-35b/releases/tag/v2.2.0-r22) | 2026-12-08 | 持久化 FFN Monokernel + MTP=0 原地 GDN |
| [`v2.0.0-r20`](https://github.com/DocPang/k100ai-sglang-qwen4-35b/releases/tag/v2.0.0-r20) | 2026-12-08 | 四合一优化（INT8 KV、Sub-warp HC、共享 INT8 PLE、自适应 MTP） |
| [`v1.0.0-r15`](https://github.com/DocPang/k100ai-sglang-qwen4-35b/releases/tag/v1.0.0-r15) | 2026-12-05 | 首个 `gfx928` W8A8 INT8 MoE 与 SGLang 0.5.22 适配版本 |

---

## 常见问题（FAQ）

### Q1：为何采用 DFlash2 而非模型自带的原生 MTP？
- **并行出块与更高接受率**：原生 MTP 为单层结构，多步预测需串行自回归执行，实测单流平均接受长度约 `2.3–2.5`，速率位于 `60–69 tok/s`；DFlash2 为 5 层轻量块扩散草稿模型（395M 参数），单次前向即可并行输出整块候选 token，常规问答、代码与推理接受长度提升至 `2.9–3.5 / 4`，单流速率达 `73–83 tok/s`（模板类峰值 `96.1 tok/s`）。
- **显著节省显存以支持 1M KV**：原生 `Qwen4ExpForCausalLMMTP` 权重占用约 **7.41 GB** 显存，而 DFlash2 完整权重仅 **~754 MB**（草稿 KV 支持 `fp8_e4m3` 与 2048 滑动窗口），可释放约 **6.6 GB HBM** 分配给单卡 1M 上下文 KV 缓存。
- **数学无损**：并行块验证保证贪心解码与主模型逐 token 一致，随机采样保持等价分布。

### Q2：`PROFILE=1m` 与 `PROFILE=fast-prefill` 两种启动挡位如何选择？
- **`PROFILE=1m`（默认）**：采用 `--chunked-prefill-size 2048 --mem-fraction-static 0.81`，降低预填充峰值激活显存，使单卡 64 GB 稳定支持 **~1M KV**；代价是 4K–32K 短中上下文预填充吞吐较 `chunk=4096` 低约 `10%–15%`。
- **`PROFILE=fast-prefill`**：采用 `--chunked-prefill-size 4096 --mem-fraction-static 0.74`，保留全部 R35 算子优化，单卡 KV 上限约 **~576K**，可将 4K / 32K 预填充吞吐提升至 **4,316 / 3,929 tok/s**。

### Q3：单流解码速率为何在不同任务间呈 `40.9–96.1 tok/s` 波动？
投机解码速率与草稿平均接受长度（`avg_accept_len` ∈ `[1, 4]`）近似线性相关。在 `block_size=4`、单步耗时约 `39–41 ms` 的硬件约束下，理论速率上限约 `98 tok/s`：
- 常规问答、代码与数学推理集中在 **65–85 tok/s**（`accept_len 2.9–3.5`，典型值约 `75 tok/s`）；
- 开放式创作、翻译润色或较高采样温度（`temperature=0.6–0.8`）下输出熵升高，接受长度回落至 `1.4–2.1`（**40–55 tok/s**）；
- `95+ tok/s` 要求草稿命中率超过 95%（`accept_len >= 3.80`），仅出现于结构高度重复的 JSON 或样板代码生成。

### Q4：单卡高并发（`C > 8`）场景如何获取更高聚合吞吐？
R35 默认面向低并发交互与 1M 上下文，DFlash2 未启用按批大小动态关闭投机，且 CUDA Graph 仅捕获 `bs=1/2/4/8` 以预留 KV 显存（因此在 `C=16` 时聚合吞吐回落至 `195.3 tok/s`）。面向高并发批量推理时，移除 `--speculative-*` 并扩展 `--cuda-graph-bs-decode 1 2 4 8 16 24`（或采用 `configs/adaptive_mtp_k100ai_r20.json` 在 `C >= 8` 时自动关闭投机验证），单卡 `C=24` 聚合吞吐可达 **389.7–398.7 tok/s**。

### Q5：为何需离线量化，而不能直接加载社区现有的 W8A8 INT8 权重？
社区公开的 Qwen4-35B-A3B INT8 权重普遍采用 vLLM `compressed-tensors` 格式，且部分衍生版本裁剪了视觉编码器或修改了层保护范围。海光 SGLang 0.5.22 原生加载 `quant_method: "w8a8_int8"` 格式（仅量化 MoE 路由专家层，保留注意力、共享专家、GDN 与视觉塔为 BF16），直接运行 `scripts/quantize_qwen4_w8a8_int8.py` 即可在不依赖校准数据集的前提下完成离线转换。

---

## 开源协议

Apache-2.0 — 详见 [LICENSE](./LICENSE)。
