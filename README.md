# K100AI SGLang R15 — Qwen4-35B-A3B 单卡极致推理优化包

面向**海光 K100AI（`gfx928`, 64GB HBM, 120 CUs, Wave64）**与 **SGLang 0.5.22 + DTK 26.10** 的 **Qwen4-35B-A3B** 生产级单卡（`TP=1`）算子与部署优化方案。

通过 **10 个手写 `gfx928` 原生 HIP 核函数**（Wave64 `sdot4` / `mmac`、Expert-Grouped INT8 MoE、W8A16 MMAC、Fused HyperConnection、GDN Conv1D/Proj 融合）+ **7 个 SGLang Python 补丁** + **Experts-Only W8A8 无损量化** + **SGLang 原生自适应 MTP（`--speculative-adaptive`）**，在单张 K100AI 上实现了：

- **单并发 (`B=1`, `MTP=3`)**：**`70.24 tok/s`**（5 项中文政务 OA 任务实测均值，峰值 `74.54 tok/s`），较初始 BF16 TP2 (`4.75 tok/s`) 提升 **14.8×**；
- **多并发吞吐 (`B=24`, 无损 W8A8/BF16)**：**`398.69 tok/s` 聚合纯 Decode**（`16.61 tok/s/用户`，E2E `321.79 tok/s`）；
- **生产自适应模式 (`--speculative-adaptive`)**：低并发（`BS 1–7`）自动开启 `MTP=1/3` 享高单路速度，高并发（`BS ≥ 16`）自动关闭 MTP（`steps=0`）释放满血多并发吞吐；
- **零精度回退**：路由专家 INT8（W8A8）+ 160 个小稠密层保留 BF16 + 38.15 GB PLE 卸载至 pinned host RAM（零显存占用），实测中文政务公文起草、JSON 结构化计算、政策问答与 BF16 基线精度一致。

> 如果你是 AI Coding Agent（Gemini / Codex / Claude Code 等），请直接阅读 [`AGENTS.md`](./AGENTS.md) 获取机器可执行的部署契约、挂载映射表、验收断言和避坑红线。

---

## 1. 实测性能总览（单卡 K100AI, `TP=1`, 64GB HBM）

### 1.1 多并发 Pareto 吞吐曲线（R15，实测日志见 `benchmarks/results/knee_r15_clean.log`）

| 并发数 (`B`) | TTFT (ms) | 单用户 Decode (tok/s) | 聚合纯 Decode (tok/s) | 聚合 E2E (tok/s) |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 589 | 51.51 | 51.51 | 43.30 |
| 2 | 883 | 42.80 | 85.59 | 69.23 |
| 4 | 980 | 34.38 | 137.52 | 113.58 |
| 8 | 1,135 | 26.03 | 208.21 | 175.69 |
| 12 | 1,253 | 22.30 | 267.54 | 227.68 |
| 16 | 1,382 | 20.36 | 325.78 | 276.90 |
| 20 | 2,125 | 18.41 | 368.22 | 295.70 |
| **24** | 2,294 | **16.61** | **398.69** | **321.79** |

### 1.2 单并发 + MTP=3 中文政务 OA 5 任务实测（日志见 `benchmarks/results/r15_mtp3.log`）

| 任务 | 生成长度 | Pure Decode (tok/s) |
| :--- | :---: | :---: |
| `T1_公文起草` | 300 tok | 63.68 |
| `T2_纪要结构化JSON` | 300 tok | **74.54** |
| `T3_政策窗口答疑` | 300 tok | 71.00 |
| `T4_公文润色改写` | 300 tok | 69.33 |
| `T5_长文摘要` | 300 tok | 72.65 |
| **5 任务均值** | — | **70.24 tok/s** |

### 1.3 单卡 K100AI 三引擎横向定位

| 引擎 & 量化 | 单并发 Plain | 单并发 + MTP | 多并发极限 (`B=24`) | 适用定位 |
| :--- | :---: | :---: | :---: | :--- |
| **SGLang R15 (本仓库)** (W8A8/BF16 无损) | 51.51 tok/s | 70.24 tok/s (`MTP=3`) | **398.69 tok/s** | **生产多并发与综合之王**（支持自适应 MTP） |
| Strata `q4-lite` (`Balanced` 4.85b QAT) | 58.11 tok/s | **75.11 tok/s** (`K=2`) | 仅单流 | 单并发极速专线 |
| `llama.cpp` mainline (`UD-Q4_K_XL`) | 52.28 tok/s | 46.48 tok/s | 36.28 tok/s（`B≥12` Tensile 悬崖） | 对比基线 |

---

## 2. 目录结构

```text
k100ai-sglang-qwen4-35b/
├── README.md                          # 本文档（面向人类工程师）
├── AGENTS.md                          # AI Agent 机器可执行规范与硬约束
├── LICENSE                            # Apache-2.0
├── kernels/                           # 10 个海光 gfx928 原生 HIP 核函数源码
│   ├── gfx928_int8_moe.hip            # R5 基础 Wave64 sdot4 INT8 MoE（无原子、HIP Graph 安全）
│   ├── gfx928_int8_moe_v2.hip         # R12 Expert-Grouped INT8 MoE
│   ├── gfx928_int8_moe_v3.hip         # R14 LDS + 8-tok + 4-row Wave64 INT8 MoE
│   ├── gfx928_w8a16_mmac_v3.hip       # R15 K64 int4 W8A16 MMAC 线性层与融合 HC Mix
│   ├── gfx928_int8_linear.hip         # INT8 sdot4 Linear & lm_head (248K×2048)
│   ├── gfx928_bf16_gemv.hip           # 小批量 BF16 GEMV (M<=8)
│   ├── gfx928_hc_fused.hip            # Fused HyperConnection (M<=8)
│   ├── gfx928_hc_v2.hip               # R14 修复版 M=1..64 BF16 HyperConnection v2
│   ├── gfx928_gdn_conv.hip            # R10 Gated DeltaNet Conv1D 原生核
│   └── gfx928_gdn_conv_v2.hip         # R12B GDN Conv1D + Fused Proj 核
├── patches/sglang/                    # 7 个 SGLang 0.5.22 只读挂载覆盖补丁
│   ├── w8a8_int8_r15.py               # MoE 路由至 gfx928_int8_moe(_v2/_v3) + MTP 修复
│   ├── unquant_r15.py                 # 稠密层路由至 W8A16 MMAC v3 / INT8 Linear / BF16 GEMV
│   ├── hyperconnection_r15.py         # HC 路由至 gfx928_hc_fused / hc_v2 / w8a16_mmac_v3
│   ├── logits_processor_r9.py         # lm_head 动态量化 INT8 sdot4 (省 ~3.6 ms/步)
│   ├── gdn_triton_r10.py              # GDN 挂载 gfx928_gdn_conv.so
│   ├── triton_gdn_fused_proj_r12.py   # GDN 融合投影挂载 gfx928_gdn_conv_v2.so
│   └── sparse_attn.py                 # QSA 限制 bn<=32 修复 >=8K 时 64 KiB LDS 溢出崩溃
├── configs/
│   ├── qwen4-35b-int8-tp1.yaml        # HCU launch config 覆盖
│   ├── adaptive_mtp_k100ai.json       # K100AI 自适应 MTP 并发分档策略
│   └── moe_configs/*.json             # 4 个 K100_AI Triton INT8 W8A8 MoE 调优表
├── scripts/
│   ├── quantize_qwen4_w8a8_int8.py    # 离线 Experts-Only INT8 量化脚本
│   ├── build_kernels.py               # 一键编译全部 10 个 gfx928 HIP 扩展
│   └── launch_sglang_r15.sh           # 一键单卡部署脚本（adaptive / mtp3 / nomtp）
└── benchmarks/
    ├── bench_knee_sweep.py            # 并发 1..24 Pareto 拐点压测
    ├── bench_r15_mtp3.py              # 中文政务 OA 5 任务单并发评测
    └── results/                       # 原始实测日志留档
```

---

## 3. 快速部署（5 分钟复现）

### 3.1 环境前置
- **硬件**：海光 K100AI（`gfx928`, 64GB HBM），宿主已安装 HyHAL（`/opt/hyhal` 提供 `librocm_smi64.so.2`），宿主机空闲内存 ≥ 45 GB（供 38.15 GB PLE 卸载至 pinned host RAM）。
- **基础镜像**：DTK 26.10 + PyTorch 2.13 + Triton 3.7 + SGLang 0.5.22（例：`sglang0.5.22-ubuntu22.04-dtk2610-py3.12`）。

### 3.2 第一步：准备 Experts-Only INT8 权重
将原始 BF16 `Qwen4-35B-A3B` 的 80 个路由 MoE 3D 专家张量量化为 per-channel INT8（其余 160 个小稠密层保持 BF16，显存占用仅 ~36.4 GB）：
```bash
python3 scripts/quantize_qwen4_w8a8_int8.py \
  --src /data/models/Qwen4-35B-A3B \
  --dst /data/models/Qwen4-35B-A3B-EXPERTS-INT8
```

### 3.3 第二步：在容器内一键编译全部 10 个 `gfx928` HIP 核函数
```bash
docker run --rm \
  --device=/dev/kfd --device=/dev/dri --group-add video \
  --security-opt seccomp=unconfined --ipc=host \
  -e HIP_VISIBLE_DEVICES=0 -e CUDA_VISIBLE_DEVICES=0 \
  -v "$(pwd)":/work -v /opt/hyhal:/opt/hyhal:ro \
  "$SGLANG_IMAGE" \
  python3 /work/scripts/build_kernels.py
```
编译完成后会在 `/work/ext_build*` 下生成 10 个 `.so` 文件（耗时约 1–2 分钟）。

### 3.4 第三步：启动单卡服务（推荐 `MODE=adaptive` 自适应 MTP）
```bash
GPU_ID=0 PORT=18426 MODE=adaptive \
MODEL_DIR=/data/models/Qwen4-35B-A3B-EXPERTS-INT8 \
WORK_DIR="$(pwd)" \
bash scripts/launch_sglang_r15.sh
```
- 单卡极速固定 `MTP=3`：`MODE=mtp3`
- 纯高并发无投机基线：`MODE=nomtp`
- 多卡水平扩展：在不同 `GPU_ID` 和 `PORT` 上各启一个 `TP=1` 容器，前端通过 LiteLLM / Nginx 负载均衡（单卡 `TP=1` 无跨卡 AllReduce 开销，扩展线性度最高）。

### 3.5 第四步：验证加载与性能复测
检查容器日志应出现以下原生算子加载确认：
```text
[R14] Loaded LDS+8tok+4row MoE v3 gfx928_int8_moe_v3.so
[R15] Loaded K64 int4 W8A16 MMAC fused HC mix
[R14] Loaded bug-free M=1..64 BF16 HC v2 gfx928_hc_v2.so
[R10] Loaded gfx928_gdn_conv.so in gdn_triton.py
[QWEN4-GFX928] Quantized lm_head (248320, 2048) -> INT8 sdot4
Built adaptive runtime state steps=0 / steps=3
```
运行压测：
```bash
python3 benchmarks/bench_knee_sweep.py --port 18426 --model qwen4-35b-a3b
```

---

## 4. 关键避坑记录（已验证的 Dead Ends）

1. **禁止全量 W8A8（不要量化 160 个小稠密层）**：K100AI 上 `sgl_kernel.int8_scaled_mm` 在 `M=1..4` 比 BF16 慢 7.4×；必须采用 **Experts-Only INT8** + 自研 `gfx928_w8a16_mmac_v3` / `gfx928_int8_linear`。
2. **禁止 W4A8 MoE**：实测在 `gfx928` 上解包开销抵消带宽收益，且中文政务精度出现退化。
3. **必须挂载 `sparse_attn.py` 修复 QSA LDS 溢出**：原版 `sparse_attn.py` 在上下文 ≥ 8K 时会申请 `67,584 B` LDS 超过 K100AI 的 `65,536 B` 上限导致直接崩溃，本仓库补丁将 `bn` 限幅至 `<= 32`。
4. **必须设置 `HCU_FA_IMPL=triton`、`HCU_FUSED_MOE_IMPL=triton`、`HCU_CONV1D_IMPL=fork`、`HCU_AITER_AR=0`**：DTK 26.10 镜像内的 `aiter` / `flash_attn` / `causal_conv1d` 均缺少 `gfx928` ISA，切勿关闭上述开关。

---

## 5. License

本项目以 [Apache-2.0](./LICENSE) 开源。
