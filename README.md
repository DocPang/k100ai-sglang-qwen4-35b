# 海光 K100AI (`gfx928`) 部署 Qwen4-35B-A3B — SGLang R35 + Bitmask

<p align="center">
  <b>简体中文</b> | <a href="./README_EN.md">English</a>
</p>

> **面向海光 K100AI（64 GB HBM，`gfx928`）的生产级 1M 超长上下文单卡与 4 卡推理方案：基于 DTK 26.10 + SGLang 0.5.22 + `Qwen4-35B-A3B-EXPERTS-INT8` + `DFlash2`。**

![海光 K100AI Qwen4-35B-A3B R35 + Bitmask 性能总览](./assets/r35_performance.svg)

---

## 核心亮点 (`v3.5.0-r35`)

- **单卡 64 GB 跑通 ~1M 上下文冷启预填充**：在 **`952,910` tokens** 输入下保持 **`2,240.0 tok/s`**（端到端 `425.4 s`，全程零 OOM），并在 **64K（`3,482.7 tok/s`）** 与 **256K（`2,718.3 tok/s`）** 大海捞针（NIH）测试中实现 **100% 精确召回**。
- **R28 → R35 预填充吞吐大幅跃升（32K 提升 +37%）**：Warm 预填充峰值达到 **`4,316.2 tok/s`**（4K）与 **`3,928.7 tok/s`**（32K），得益于原生 `gfx928` `causal_conv1d_varlen` + QSA MQA HIP 算子、Triton 3.7.0 MoE 重调优配置、QSA 预排序块展开、`64 KiB` LDS 保护以及 **512 MiB** 持久 QSA Indexer / MQA 显存池。
- **DFlash2 投机解码高速生成**：单并发 `C=1` 达 **`73.4 tok/s`**（`block_size=4`，`fp8_e4m3` Draft KV），`C=2` 并发（`bs=2` CUDA Graph）总吞吐达 **`104.6 tok/s`**，底层整合 24 个原生 `gfx928` HIP 融合算子（`sdot4` INT8 MoE、无栅栏 GDN 融合、HyperConnection 融合、INT8 LM Head 等）。
- **原生 `gfx928` Triton 结构化输出（Bitmask）**：新增 `patches/sglang/bitmask_ops_gfx928.py`，通过 Triton 原地按位掩码核函数实现零回退的 JSON Schema / xgrammar 受限解码。
- **Qwen4 思考解析器（`#56330` 修复）与工具调用**：专用 `--reasoning-parser qwen4`（`reasoning_parser_r34.py` + `serving_chat_r34.py`）在非流式模式下按最后一个 `</think>` 切分，彻底解决思考段内出现字面 `</think>` 导致正文泄漏的问题，并完整验证 `--tool-call-parser qwen3_coder`。
- **三级 HiCache + 跨卡共享 INT8 PLE**：GPU L1 FP8 KV + Host L2 + `80 GiB` `/dev/shm` L3 文件缓存（`write_through_selective`），结合共享内存 INT8 PLE 卸载（`hcu_ple_shm_r32.py`），最大化单卡与 4 卡集群有效上下文容量。

---

## 实测基准数据（单卡海光 K100AI 64 GB，`TP=1`）

### 1. R35 单卡长上下文冷启预填充曲线（5.5K → 953K Tokens）

测试配置：`Qwen4-35B-A3B-EXPERTS-INT8` + `DFlash2`（`block_size=4`，Target 与 Draft KV 均为 `fp8_e4m3`，`--context-length 1048576`，`--mem-fraction-static 0.81`，`--chunked-prefill-size 2048`）：

| 输入上下文长度 (tokens) | 耗时 | 冷启预填充速度 | 验证项 |
|---:|---:|---:|---|
| 5,569 | 1.72 s | **3,239.0 tok/s** | 短文本预热 |
| 11,134 | 3.10 s | **3,593.1 tok/s** | 短文本 |
| 22,668 | 6.34 s | **3,574.5 tok/s** | 中等长度 |
| 45,280 | 12.59 s | **3,596.6 tok/s** | 中等长度 |
| 86,967 (64K NIH) | 24.97 s | **3,482.7 tok/s** | 大海捞针 **100% PASS** |
| 263,909 (180K) | 86.57 s | **3,048.4 tok/s** | 长上下文 |
| 392,345 (256K NIH) | 144.33 s | **2,718.3 tok/s** | 大海捞针 **100% PASS** |
| 542,457 (370K) | 206.67 s | **2,624.8 tok/s** | 超长上下文 |
| 820,969 (560K) | 346.03 s | **2,372.5 tok/s** | 超长上下文 |
| **952,910 (~1M)** | **425.40 s** | **2,240.0 tok/s** | **单卡 ~1M 零 OOM PASS** |

### 2. R28 → R35 预填充优化演进（Warm Prefill，`TP=1`）

| 版本 | 4K Prefill | 8K Prefill | 16K Prefill | 32K Prefill | 核心优化点 |
|---|---:|---:|---:|---:|---|
| **R28** | — | 2,807.2 tok/s (8.5K) | 3,155.2 tok/s | 2,866.4 tok/s (30K) | R27 FLA 调优后基线 |
| **R29** | 2,629.5 tok/s | 3,814.7 tok/s | 3,131.3 tok/s | 2,926.3 tok/s | HyperConnection R29 融合 |
| **R30** | 4,264.2 tok/s | 4,051.4 tok/s | 3,620.5 tok/s | 3,181.5 tok/s | MoE 块对齐与 `sgl_kernel` 路由优化 |
| **R31** | 4,297.5 tok/s | 4,103.5 tok/s | 3,696.8 tok/s | 3,272.3 tok/s | QSA Top-K 降序重排 + 64 KiB LDS 保护 |
| **R32** | **4,316.2 tok/s** | 4,167.9 tok/s | 4,042.6 tok/s | **3,928.7 tok/s** | QSA 预排序块展开 + 共享内存 INT8 PLE |
| **R33** | 4,301.9 tok/s | **4,179.5 tok/s** | **4,044.9 tok/s** | 3,912.1 tok/s | 长上下文稳定性与缓存命中验证 |
| **R35** | 3,239.0 (冷启 5.5K) | 3,593.1 (冷启 11K) | 3,574.5 (冷启 22K) | 3,596.6 (冷启 45K) | **512 MiB QSA/MQA 持久缓存 + Fast TopK-512 + Bitmask + `#56330`** |

### 3. 解码速度与功能回归验证（`R35 + Bitmask`）

- **单流解码（`C=1`，DFlash2 `bs=4`）**：**`73.4 tok/s`**（`128` tokens 耗时 `1.743 s`）
- **2 并发解码（`C=2`，`bs=2` CUDA Graph）**：**`104.6 tok/s`** 总吞吐（`256` tokens 耗时 `2.448 s`）
- **生产功能回归门禁（6/6 全通过）**：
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
│   ├── r35_performance.svg                # 最新 R35 + Bitmask 1M 上下文性能图
│   ├── r23_performance.svg                # 历史 R23 DFlash2 性能图
│   ├── r22_performance.svg                # 历史 R22 性能图
│   └── r20_performance.svg                # 历史 R20 性能图
├── configs/
│   ├── qwen4-35b-int8-tp1.yaml            # HCU SGLang TP=1 启动配置
│   ├── moe_configs_r26/                   # R26 Triton 3.7.0 W8A8 MoE 调优配置 (N=256/512)
│   ├── moe_configs/                       # 基线 Triton MoE 配置
│   └── adaptive_mtp_k100ai_r20.json       # 自适应 MTP 阈值配置
├── docs/
│   ├── 2026-12-11-r35-1m-longctx-prefill-and-bitmask.md  # R24–R35 + Bitmask 完整工程日志
│   ├── 2026-12-08-r23-dflash2-gdn-fusion.md
│   ├── 2026-12-08-r22-monokernel-mtp0-inplace.md
│   ├── 2026-12-08-r20-4in1-optimization.md
│   └── 2026-12-06-multi-card-cache-pool-and-128k-tuning.md
├── kernels/                               # 24 个原生海光 K100AI (gfx928) HIP 算子
│   ├── gfx928_int8_moe_v3_fb_r24.hip      # [R24 新增] Wave64 分桶 INT8 MoE v3 回退算子
│   ├── gfx928_prefill_r25.hip             # [R25 新增] 原生 causal_conv1d_varlen + QSA MQA 预填充算子
│   ├── r23_gdnmono_gfx928.hip             # [R23] 无栅栏 GDN 前后处理融合算子
│   ├── r23_replayssm_gfx928.hip           # [R23] 原生 HIP ReplaySSM 算子
│   └── ... (20 个 R5–R22 HIP 算子)
├── patches/sglang/                        # SGLang 0.5.22 / hcu_sglang 挂载补丁
│   ├── bitmask_ops_gfx928.py              # [新增] gfx928 Triton 原地 Bitmask（JSON/文法受限解码）
│   ├── qsa_indexer_r35.py                 # [R35] 512 MiB QSA 预填充 logits 显存预算
│   ├── mqa_gfx928_r35.py                  # [R35] 512 MiB 持久缓存 + 64x128/64x256 分块路由
│   ├── fast_topk_r35.py                   # [R35] fast_topk (topk=512, batch>=128) + 持久缓存
│   ├── reasoning_parser_r34.py            # [R34] Qwen4 思考解析器（#56330 修复）
│   ├── serving_chat_r34.py                # [R34] OpenAI serving_chat 思考与工具调用支持
│   ├── qsa_prefill_r32.py                 # [R32] QSA 预排序块展开
│   ├── hcu_ple_shm_r32.py                 # [R32] 共享内存 INT8 PLE 卸载
│   ├── sparse_attn_r31.py                 # [R31] Top-K 降序重排 + 64KiB LDS 保护
│   ├── qwen_sparse_attn_backend_r31.py    # [R31] QSA 后端预填充优化
│   ├── alignment_r30.py / sgl_kernel_moe_r30.py
│   ├── hyperconnection_r29.py / wy_fast_r27.py / chunk_o_r26.py
│   ├── causal_conv1d_r25.py / gfx928_prefill_r25_reg.py / w8a8_int8_r24.py
│   ├── r23_combo_qwen4_exp.py / r23_dflash2_*.py
│   └── ... (R9–R22 补丁)
└── scripts/
    ├── build_kernels.py                   # 一键编译全部 24 个 gfx928 HIP 扩展
    ├── launch_prod_r35_4to7.sh            # R35 + Bitmask 生产启动脚本（单卡/多卡）
    ├── launch_prod_r23_4to7.sh            # 历史 R23 启动脚本
    ├── quantize_qwen4_w8a8_int8.py        # 离线 per-channel W8A8 INT8 MoE 量化脚本
    └── quantize_ple_int8.py               # 离线 INT8 PLE 共享内存量化脚本
```

---

## 快速复现指南（海光 K100AI）

### 环境要求
- **硬件**：1～4 张海光 K100AI（64 GB HBM，`gfx928`），宿主机内存 ≥ 128 GB，`/dev/shm` ≥ 128 GB（用于共享 INT8 PLE 与 80 GiB L3 HiCache）。
- **基础镜像**：`harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b075-20261203-2255`
- **模型权重**：
  - 主模型：`/data/models/Qwen4-35B-A3B-EXPERTS-INT8`（可使用 `scripts/quantize_qwen4_w8a8_int8.py` 从 BF16 离线量化）
  - 投机草稿模型：`/data/models/Qwen4-35B-A3B-Dflash2`

### 第一步：克隆仓库与离线量化（如从 BF16 起步）

```bash
git clone https://github.com/DocPang/k100ai-sglang-qwen4-35b.git
cd k100ai-sglang-qwen4-35b

# 可选：离线 W8A8 INT8 MoE 量化与共享 INT8 PLE 准备
python3 scripts/quantize_qwen4_w8a8_int8.py --help
python3 scripts/quantize_ple_int8.py --help
```

### 第二步：编译全部 24 个原生 `gfx928` HIP 算子

在 DTK 26.10 + SGLang 0.5.22 容器内将本仓库挂载为 `/work` 后运行：

```bash
docker run --rm --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri   --group-add video -v /opt/hyhal:/opt/hyhal -v "$PWD:/work"   harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b075-20261203-2255   python3 /work/scripts/build_kernels.py
```

### 第三步：启动 R35 + Bitmask 生产实例

```bash
# 单卡启动（例如 HCU 4 -> 127.0.0.1:18424）
./scripts/launch_prod_r35_4to7.sh 4

# 或一键拉起 4 卡集群（HCU 4–7 -> 端口 18424–18427）
for card in 4 5 6 7; do
  ./scripts/launch_prod_r35_4to7.sh "$card"
done
```

### 第四步：验证思考解析（`#56330`）、工具调用与 JSON 结构化输出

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
| **[`v3.5.0-r35`](https://github.com/DocPang/k100ai-sglang-qwen4-35b/releases/tag/v3.5.0-r35)** | 2026-12-11 | **单卡 ~1M 冷启预填充（953K 达 `2,240 tok/s`，4K Warm 达 `4,316 tok/s`）**、512 MiB QSA/MQA 持久缓存、Fast TopK-512、Qwen4 `#56330` 思考解析器、`gfx928` Triton Bitmask 结构化输出 |
| [`v2.3.0-r23`](https://github.com/DocPang/k100ai-sglang-qwen4-35b/releases/tag/v2.3.0-r23) | 2026-12-08 | DFlash2 (`bs=4`) + 无栅栏 GDN 融合 + 生产 Plan B（4 卡 3.18M KV） |
| [`v2.2.0-r22`](https://github.com/DocPang/k100ai-sglang-qwen4-35b/releases/tag/v2.2.0-r22) | 2026-12-08 | 持久化 FFN Monokernel + MTP=0 原地 GDN |
| [`v2.0.0-r20`](https://github.com/DocPang/k100ai-sglang-qwen4-35b/releases/tag/v2.0.0-r20) | 2026-12-08 | 四合一优化（INT8 KV、Sub-warp HC、共享 INT8 PLE、自适应 MTP） |
| [`v1.0.0-r15`](https://github.com/DocPang/k100ai-sglang-qwen4-35b/releases/tag/v1.0.0-r15) | 2026-12-05 | 首个 `gfx928` W8A8 INT8 MoE 与 SGLang 0.5.22 适配版本 |

---

## 开源协议

Apache-2.0 — 详见 [LICENSE](./LICENSE)。
