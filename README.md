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
- **DFlash2 投机解码（典型值 + 全场景实测分布）**：单卡 `C=1`（`block_size=4`，`fp8_e4m3` Draft KV）典型速度约 **`~75 tok/s`**（日常问答/代码/推理主战场 **`65 ~ 85 tok/s`**，开放式散文下沿 **`40.9 tok/s`**，固定 JSON 模板极值可达 **`96.1 tok/s`**）；低延迟交互档单卡 `C=8` 达 **`212.9 tok/s`**（`26.6 tok/s/req`），关闭投机 / 自适应 MTP 高并发档单卡 `C=24` 上限可达 **`389.7 ~ 398.7 tok/s`**（4 卡集群 `C=64` 达 **`695.1 tok/s`**）。
- **原生 `gfx928` Triton 结构化输出（Bitmask）**：`patches/sglang/bitmask_ops_gfx928.py` 实现原地按位掩码核函数，零回退支持 JSON Schema / xgrammar 受限解码。
- **Qwen4 思考解析器（`#56330` 修复）与工具调用**：`--reasoning-parser qwen4`（`reasoning_parser_r34.py` + `serving_chat_r34.py`）在非流式模式下按最后一个 `</think>` 切分，避免思考段内出现字面 `</think>` 泄漏正文，并完整验证 `--tool-call-parser qwen3_coder`。
- **三级 HiCache + 跨卡共享 INT8 PLE**：GPU L1 FP8 KV + Host L2 + `80 GiB` `/dev/shm` L3 文件缓存（`write_through_selective`）与共享内存 INT8 PLE（`hcu_ple_shm_r32.py`）。

---

## 实测基准数据（单卡海光 K100AI 64 GB，`TP=1`）

### 1. 解码速度区间实测与分布（DFlash2 `block_size=4`，按任务接受率）

![Qwen4-35B-A3B R35 解码速度分布与并发上限](./assets/r35_decode_distribution.svg)

投机解码（DFlash2）的真实生成速度强依赖草稿模型的**平均接受长度（`avg_accept_len` ∈ `[1, 4]`）**。以下在同一张单卡 K100AI（R35 + `fp8_e4m3` Draft KV，`temperature=0.0`，每组生成 `384 tokens`）上对 6 类从低可预测到高模板化的真实任务实测：

| 任务类型 | 思考模式 | 平均接受长度 (`accept_len`) | 耗时 (`384 tok`) | 单流解码速度 (`C=1`) | 真实业务定位 |
|---|---|---:|---:|---:|---|
| **固定 JSON 数组模板（15 城市）** | `think=False` | **3.80** / 4 | 4.00 s | **96.1 tok/s** | 窄右尾极值（逼近物理墙） |
| **代码模板补全（10 个 dataclass）** | `think=False` | **3.83** / 4 | 4.42 s | **86.8 tok/s** | 高重复样板代码 |
| **数学推理（竞赛证明）** | `think=True` | **3.45** / 4 | 4.62 s | **83.2 tok/s** | 日常主战场（推理） |
| **代码生成（Python 红黑树）** | `think=False` | **3.00** / 4 | 5.01 s | **76.6 tok/s** | 日常主战场（编程） |
| **技术问答（GPU/DCU 架构）** | `think=False` | **2.92** / 4 | 5.25 s | **73.1 tok/s** | 日常主战场（问答） |
| **中文散文创作（低可预测性）** | `think=False` | **1.48** / 4 | 9.39 s | **40.9 tok/s** | 高频下沿（开放写作/高温闲聊） |

#### 为什么主口径写「典型 ~75 tok/s（常见 65–85）」，而不是直接拿 `96 tok/s` 当门面？
- **物理机制决定右尾极窄**：DFlash2 `block_size=4` 每步校验耗时稳定在 **~39–41 ms**，单步最多产出 4 个 token，理论天花板仅 **~98 tok/s**。要摸到 `95+ tok/s`，草稿模型每步必须平均猜对 **3.80–3.95 / 4.0** 个 token（命中率超 95%），几乎只出现在字段高度重复的 JSON/样板代码场景。
- **高频下沿远比 95+ 常见**：开放式闲聊、创意写作、翻译润色或开启 `temperature=0.6–0.8` 采样时，输出熵显著升高，接受长度自然回落到 `1.4–2.1`（`40–55 tok/s`）。
- **遵循业内标速规范**：Artificial Analysis、vLLM、SGLang 等工程评测均采用 **「固定混合任务 P50/典型值 + 常见区间 + 边界备注」**，并同步公开 `avg_accept_len` 与 `temperature`，同时将 **TTFT**、**单流速度（TPOT）** 与 **高并发总吞吐** 严格拆分标注。

### 2. 单卡与 4 卡多并发吞吐：低延迟交互档 vs 高并发极限上限

#### 2A. R35 + DFlash2 低延迟交互档（单卡推荐 `C <= 8`，技术问答 `256 tok/req`，CUDA Graph `bs=1/2/4/8`）

| 并发数 (`C`) | 总生成 Tokens | 端到端耗时 | 聚合总吞吐 | 单请求速度 | 状态说明 |
|---:|---:|---:|---:|---:|---|
| **C=1** | 256 | 3.32 s | **77.0 tok/s** | 77.0 tok/s | CUDA Graph + DFlash2 |
| **C=2** | 512 | 4.80 s | **106.6 tok/s** | 53.3 tok/s | CUDA Graph + DFlash2 |
| **C=4** | 1,024 | 5.73 s | **178.8 tok/s** | 44.7 tok/s | CUDA Graph + DFlash2 |
| **C=8** | 2,048 | 9.62 s | **212.9 tok/s** | 26.6 tok/s | **R35+DFlash2 单卡交互甜点** |
| **C=16** | 4,096 | 20.97 s | **195.3 tok/s** | 12.2 tok/s | 掉出 `bs=8` Graph 且仍做 `16×4` 校验，吞吐回落 |

#### 2B. 高并发极限吞吐上限（关闭投机 / 自适应 MTP 高并发动态关投机模式）

> **关于高并发动态关闭投机解码的说明**：R20–R23 采用 **自适应 MTP（`configs/adaptive_mtp_k100ai_r20.json`）**，当单卡并发 `C >= 8` 时自动将投机退化为 `accept_len=1.00`（关闭草稿验证，切回纯 Decode CUDA Graph），从而在高并发下继续线性榨干显存带宽；而 R35 当前面向 **1M 上下文 + 单卡 `C <= 8` 交互优先**，DFlash2 暂未内置按 batch 动态关闭开关，且默认仅捕获 `bs=1/2/4/8` 以把显存留给 1M KV。若业务需要极限高并发吞吐，可参考下表实测上限（关闭 `--speculative-*` 并扩大 `--cuda-graph-bs-decode 1 2 4 8 16 24`，或切回自适应 MTP 方案）：

| 部署形态与模式 | 并发数 (`C`) | 聚合总吞吐 | 单请求速度 | 备注 |
|---|---:|---:|---:|---|
| **单卡 · 自适应 MTP（R23，C>=8 自动关投机）** | **C=16** | **302.7 tok/s** | 18.9 tok/s | 纯 Decode 阶段吞吐（TTFT 702 ms） |
| **单卡 · 自适应 MTP（R23 Combo）** | **C=24** | **389.7 tok/s** | 16.2 tok/s | 纯 Decode 阶段吞吐（TTFT 706 ms） |
| **单卡 · 纯 Decode 无投机（R15 满载基线）** | **C=24** | **398.7 tok/s** | 16.6 tok/s | **单卡极限吞吐逼近 ~400 tok/s** |
| **4 卡集群 · 自适应 MTP（HCU 4–7 路由）** | **C=32** | **428.0 tok/s** | 20.3 tok/s | 端到端聚合吞吐 |
| **4 卡集群 · 自适应 MTP（HCU 4–7 路由）** | **C=64** | **695.1 tok/s** | 16.6 tok/s | **4 卡极限端到端总吞吐 ~695 tok/s** |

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
│   ├── r35_performance.svg                # 最新 R35 + Bitmask 性能与预填充总览图
│   ├── r35_decode_distribution.svg        # R35 解码速度分布、6 场景实测与并发上限图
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
