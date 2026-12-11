# 海光 K100AI (`gfx928`) 部署 Qwen4-35B-A3B — SGLang R35 + Bitmask

<p align="center">
  <b>简体中文</b> | <a href="./README_EN.md">English</a>
</p>

> **面向海光 K100AI（64 GB HBM，`gfx928`）的生产级 1M 超长上下文单卡与 4 卡推理方案：基于 DTK 26.10 + SGLang 0.5.22 + `Qwen4-35B-A3B-EXPERTS-INT8` + `DFlash2`。**

![海光 K100AI Qwen4-35B-A3B R35 + Bitmask 性能总览](./assets/r35_performance.svg)

---

## 核心亮点 (`v3.5.0-r35`)

- **单卡 64 GB 跑通 ~1M 上下文（较 R34 超长预填充提速 +29.5%）**：在 `952,910` tokens 输入下保持 **`2,240.0 tok/s`**（R34 为 `1,729.6 tok/s`），821K 输入下达 **`2,372.5 tok/s`**（R34 为 `1,991.7 tok/s`，**+19.1%**）；64K 与 256K 大海捞针（NIH）均实现 **100% 精确召回**。
- **双挡位一键切换（1M KV vs 极致预填充）**：R35 本身**没有牺牲任何预填充速度**；默认 `PROFILE=1m` 将 `--chunked-prefill-size` 设为 `2048` 以压缩峰值激活显存、换取单卡 **~1M KV 容量**；若业务仅需 **~576K KV** 且追求极致短中上下文预填充，直接启用 `PROFILE=fast-prefill`（`--chunked-prefill-size 4096 --mem-fraction-static 0.74`），即可在保留全部 R35 优化的同时跑满 **4K `4,316 tok/s` / 32K `3,929 tok/s`**。
- **DFlash2 投机解码（按接受率给出严谨区间）**：单卡 `C=1`（`block_size=4`，`fp8_e4m3` Draft KV）实测速度区间为 **`40.9 ~ 83.2 tok/s`**（对应平均接受长度 `1.48 ~ 3.45`：开放式中文散文 `40.9 tok/s`，技术问答 `73.1 tok/s`，代码生成 `76.6 tok/s`，数学推理 `83.2 tok/s`）；单卡并发扩展至 `C=8` 时总吞吐达 **`212.9 tok/s`**。
- **原生 `gfx928` Triton 结构化输出（Bitmask）**：`patches/sglang/bitmask_ops_gfx928.py` 实现原地按位掩码核函数，零回退支持 JSON Schema / xgrammar 受限解码。
- **Qwen4 思考解析器（`#56330` 修复）与工具调用**：`--reasoning-parser qwen4`（`reasoning_parser_r34.py` + `serving_chat_r34.py`）在非流式模式下按最后一个 `</think>` 切分，避免思考段内出现字面 `</think>` 泄漏正文，并完整验证 `--tool-call-parser qwen3_coder`。
- **三级 HiCache + 跨卡共享 INT8 PLE**：GPU L1 FP8 KV + Host L2 + `80 GiB` `/dev/shm` L3 文件缓存（`write_through_selective`）与共享内存 INT8 PLE（`hcu_ple_shm_r32.py`）。

---

## 实测基准数据（单卡海光 K100AI 64 GB，`TP=1`）

### 1. 解码速度区间实测（DFlash2 `block_size=4`，随任务接受率变化）

投机解码（DFlash2）的真实生成速度强依赖草稿模型的**平均接受长度（`avg_accept_len` ∈ `[1, 4]`）**。以下在单卡 K100AI（R35 + `fp8_e4m3` Draft KV，`temperature=0.0`，生成 `384 tokens`）上按四类典型任务实测：

| 任务类型 | 思考模式 | 平均接受长度 (`accept_len`) | 耗时 (`384 tok`) | 单流解码速度 (`C=1`) |
|---|---|---:|---:|---:|
| **数学推理（竞赛证明）** | `think=True` | **3.45** / 4 | 4.62 s | **83.2 tok/s** |
| **代码生成（Python 红黑树）** | `think=False` | **3.00** / 4 | 5.01 s | **76.6 tok/s** |
| **技术问答（GPU/DCU 架构）** | `think=False` | **2.92** / 4 | 5.25 s | **73.1 tok/s** |
| **中文散文创作（低可预测性）** | `think=False` | **1.48** / 4 | 9.39 s | **40.9 tok/s** |

> 注：结构化模板/高重复代码/JSON 补全场景接受长度可达 `3.5–3.9`，速度可进一步逼近 `85–95+ tok/s`；高随机性创意写作或高 `temperature` 采样下接受率下降，速度位于 `40–50 tok/s` 区间下沿。

### 2. 单卡多并发解码吞吐（技术问答，每请求 `256 tokens`，CUDA Graph `bs=1/2/4/8`）

| 并发数 (`C`) | 总生成 Tokens | 端到端耗时 | 聚合总吞吐 | 单请求速度 |
|---:|---:|---:|---:|---:|
| **C=1** | 256 | 3.32 s | **77.0 tok/s** | 77.0 tok/s |
| **C=2** | 512 | 4.80 s | **106.6 tok/s** | 53.3 tok/s |
| **C=4** | 1,024 | 5.73 s | **178.8 tok/s** | 44.7 tok/s |
| **C=8** | 2,048 | 9.62 s | **212.9 tok/s** | 26.6 tok/s |

### 3. 预填充吞吐：两种显存/切块挡位与 R34 vs R35 同口径对比

> **关于 4K–32K 预填充速度变化的说明**：R33 使用 `--chunked-prefill-size 4096 --mem-fraction-static 0.74`（最大单卡 KV 约 **576K**，超过 612K 会报长度超限）；为让单卡 64 GB 装下 **~1M KV**，R34/R35 默认切换为 `--chunked-prefill-size 2048 --mem-fraction-static 0.81`，切块减半降低峰值激活显存，但使 4K–32K 预填充因单次 GEMM/MoE 批量减半而有约 **10%–15%** 的吞吐折中。**这不是 R35 算子退化**——同为 `chunk=2048` 口径下，R35 短文与 R34 持平，超长上下文则显著更快：

| 输入长度 (tokens) | R34 (`chunk=2048`, 1M 挡) | R35 (`chunk=2048`, 1M 挡) | R35 相对 R34 | 说明 / 召回验证 |
|---:|---:|---:|---:|---|
| 5,569 | 3,307.3 tok/s | **3,239.0 tok/s** | 持平 | 若改 `chunk=4096` 可达 ~4,300 tok/s |
| 11,134 | 3,604.9 tok/s | **3,593.1 tok/s** | 持平 | 若改 `chunk=4096` 可达 ~4,180 tok/s |
| 22,668 | 3,576.5 tok/s | **3,574.5 tok/s** | 持平 | 若改 `chunk=4096` 可达 ~4,045 tok/s |
| 45,280 | 3,591.1 tok/s | **3,596.6 tok/s** | 持平 | 若改 `chunk=4096` 可达 ~3,929 tok/s |
| 86,967 (64K NIH) | 3,471.4 tok/s | **3,482.7 tok/s** | +0.3% | 大海捞针 **100% PASS** |
| 263,909 (180K) | 3,083.5 tok/s | **3,048.4 tok/s** | 持平 | 长上下文 |
| 392,345 (256K NIH) | — | **2,718.3 tok/s** | — | 大海捞针 **100% PASS** |
| 542,457 (370K) | 2,613.4 tok/s | **2,624.8 tok/s** | +0.4% | 超长上下文 |
| 820,969 (560K) | 1,991.7 tok/s | **2,372.5 tok/s** | **+19.1%** | 512 MiB QSA/MQA 持久缓存收益 |
| **952,910 (~1M)** | 1,729.6 tok/s (997K) | **2,240.0 tok/s** | **+29.5%** | **单卡 ~1M 零 OOM PASS** |

### 4. R28 → R33 预填充优化演进（`chunked-prefill-size=4096`，~576K KV 挡）

| 版本 | 4K Prefill | 8K Prefill | 16K Prefill | 32K Prefill | 核心优化点 |
|---|---:|---:|---:|---:|---|
| **R28** | — | 2,807.2 tok/s (8.5K) | 3,155.2 tok/s | 2,866.4 tok/s (30K) | R27 FLA 调优后基线 |
| **R29** | 2,629.5 tok/s | 3,814.7 tok/s | 3,131.3 tok/s | 2,926.3 tok/s | HyperConnection R29 融合 |
| **R30** | 4,264.2 tok/s | 4,051.4 tok/s | 3,620.5 tok/s | 3,181.5 tok/s | MoE 块对齐与 `sgl_kernel` 路由优化 |
| **R31** | 4,297.5 tok/s | 4,103.5 tok/s | 3,696.8 tok/s | 3,272.3 tok/s | QSA Top-K 降序重排 + 64 KiB LDS 保护 |
| **R32** | **4,316.2 tok/s** | 4,167.9 tok/s | 4,042.6 tok/s | **3,928.7 tok/s** | QSA 预排序块展开 + 共享内存 INT8 PLE |
| **R33** | 4,301.9 tok/s | **4,179.5 tok/s** | **4,044.9 tok/s** | 3,912.1 tok/s | 长上下文稳定性验证（单卡 KV 上限 576K） |

### 5. 生产功能回归门禁（6/6 全通过）
- `think=True` 非流式与 SSE 流式思考输出
- `think=False` 零思考泄漏（`reasoning_content` 为空）
- SGLang `#56330` 推理段内含字面 `</think>` 的精确切分
- 多轮对话思考上下文连贯性
- `qwen3_coder` OpenAI 工具调用与 `bitmask_ops_gfx928` JSON Schema 结构化输出

---

## 仓库目录结构

```text
.
├── README.md                              # 简体中文说明（默认）
├── README_EN.md                           # English README
├── assets/
│   ├── r35_performance.svg                # 最新 R35 + Bitmask 性能与解码区间总览图
│   ├── r23_performance.svg / r22 / r20    # 历史版本性能图
├── configs/
│   ├── qwen4-35b-int8-tp1.yaml            # HCU SGLang TP=1 启动配置
│   ├── moe_configs_r26/                   # R26 Triton 3.7.0 W8A8 MoE 调优配置 (N=256/512)
│   └── adaptive_mtp_k100ai_r20.json       # 自适应 MTP 阈值配置
├── docs/
│   ├── 2026-12-11-r35-1m-longctx-prefill-and-bitmask.md  # R24–R35 + Bitmask 完整工程日志
│   └── ... (R15–R23 历史技术文档)
├── kernels/                               # 24 个原生海光 K100AI (gfx928) HIP 算子
├── patches/sglang/                        # SGLang 0.5.22 / hcu_sglang 挂载补丁（含 R23–R35 + Bitmask）
└── scripts/
    ├── build_kernels.py                   # 一键编译全部 24 个 gfx928 HIP 扩展
    ├── launch_prod_r35_4to7.sh            # R35 + Bitmask 双挡位启动脚本（PROFILE=1m | fast-prefill）
    ├── launch_prod_r23_4to7.sh            # 历史 R23 启动脚本
    ├── quantize_qwen4_w8a8_int8.py        # 离线 per-channel W8A8 INT8 MoE 量化脚本
    └── quantize_ple_int8.py               # 离线 INT8 PLE 共享内存量化脚本
```

---

## 快速复现指南（海光 K100AI）

### 第一步：克隆仓库并编译全部 24 个原生 `gfx928` HIP 算子

```bash
git clone https://github.com/DocPang/k100ai-sglang-qwen4-35b.git
cd k100ai-sglang-qwen4-35b

docker run --rm --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
  --group-add video -v /opt/hyhal:/opt/hyhal -v "$PWD:/work" \
  harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b075-20261203-2255 \
  python3 /work/scripts/build_kernels.py
```

### 第二步：按需选择挡位启动 R35 + Bitmask

> **无需退回 R34**：R35 启动脚本内置两种显存/预填充挡位，直接通过 `PROFILE` 环境变量切换即可：

```bash
# 挡位 A（默认）：1M 超长上下文模式（chunked-prefill-size=2048, mem-fraction-static=0.81, 单卡 ~1M KV）
./scripts/launch_prod_r35_4to7.sh 4

# 挡位 B：高预填充模式（chunked-prefill-size=4096, mem-fraction-static=0.74, 单卡 ~576K KV, 4K–32K 预填充 ~4.3K/3.9K tok/s）
PROFILE=fast-prefill ./scripts/launch_prod_r35_4to7.sh 4

# 或一键拉起 4 卡集群（HCU 4–7 -> 端口 18424–18427）
for card in 4 5 6 7; do
  ./scripts/launch_prod_r35_4to7.sh "$card"
done
```

### 第三步：验证思考解析（`#56330`）、工具调用与 JSON 结构化输出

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

## 版本演进记录

| Release | 日期 | 核心更新 |
|---|---|---|
| **[`v3.5.0-r35`](https://github.com/DocPang/k100ai-sglang-qwen4-35b/releases/tag/v3.5.0-r35)** | 2026-12-11 | **单卡 ~1M 预填充（953K 达 `2,240 tok/s`，较 R34 +29.5%）**、双挡位启动（1M KV / 高预填充 576K KV）、DFlash2 多场景解码 `40.9–83.2 tok/s`（C=8 达 `212.9`）、Qwen4 `#56330` 解析器、`gfx928` Triton Bitmask |
| [`v2.3.0-r23`](https://github.com/DocPang/k100ai-sglang-qwen4-35b/releases/tag/v2.3.0-r23) | 2026-12-08 | DFlash2 (`bs=4`) + 无栅栏 GDN 融合 + 生产 Plan B（4 卡 3.18M KV） |
| [`v2.2.0-r22`](https://github.com/DocPang/k100ai-sglang-qwen4-35b/releases/tag/v2.2.0-r22) | 2026-12-08 | 持久化 FFN Monokernel + MTP=0 原地 GDN |
| [`v2.0.0-r20`](https://github.com/DocPang/k100ai-sglang-qwen4-35b/releases/tag/v2.0.0-r20) | 2026-12-08 | 四合一优化（INT8 KV、Sub-warp HC、共享 INT8 PLE、自适应 MTP） |
| [`v1.0.0-r15`](https://github.com/DocPang/k100ai-sglang-qwen4-35b/releases/tag/v1.0.0-r15) | 2026-12-05 | 首个 `gfx928` W8A8 INT8 MoE 与 SGLang 0.5.22 适配版本 |

---

## 开源协议

Apache-2.0 — 详见 [LICENSE](./LICENSE)。
