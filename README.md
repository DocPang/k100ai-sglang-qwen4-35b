# K100AI SGLang R23 — Qwen4-35B-A3B 高性能推理优化方案

面向 **海光 K100AI（`gfx928`, 64GB HBM, 120 CUs, Wave64）** 与 **SGLang 0.5.22 + DTK 26.10** 的 **Qwen4-35B-A3B** 单卡（`TP=1`）及多卡水平扩展（`N×TP=1`）开源推理优化包。

![K100AI SGLang R22 Performance](./assets/r22_performance.svg)

通过 **22 个手写 `gfx928` 原生 HIP 核函数** + **DFlash2 轻量级块验证投机解码（395M BF16，净省 6.16 GB Draft 显存）** + **100% 无栅栏 GDN 前后算子融合（`r23_gdnmono_gfx928.hip`, `M<=16`）** + **可选 QSA Ring16（解锁 `block_size=8`）** + **R22 持久化 FFN Monokernel / `MTP=0` 零拷贝原地更新 / Experts-Only W8A8 INT8 / 共享 INT8 PLE**，在单张 K100AI（1M 上下文，方案 B 生产配置：`mem=0.86, mamba_ratio=0.40, max_req=16`）上实现：

- **单流推理 (`MATH C=1`, Thinking)**：**`93.2–93.7 tok/s`**（相对 R22 `79.4` **+17.4%~+18.0%**；开启可选 `block_size=8` QSA Ring16 可破百达 **`104.7 tok/s`** / **+31.9%**）；
- **单并发 (`C=1`)**：**`81.7–87.1 tok/s`** 纯 Decode（`TTFT 196 ms`），Python/HIP 代码生成 **`81.3 tok/s` (+30.7%)**，中文逻辑推理 **`92.2 tok/s` (+28.8%)**；
- **低 / 中并发 (`C=4 / C=8`)**：`C=4` 达 **`202.4–207.5 tok/s`**（**+12.4%**），`C=8` 达 **`271.7–278.6 tok/s`**（相对 R22 `203.0` **+37.2%**，`TTFT 706 ms` 较 R22 砍半）；
- **高并发 (`C=16 / C=24`)**：`C=16` 达 **`297.3–308.9 tok/s`**（`TTFT 675–692 ms`），方案 A（`ratio=0.50`）`C=24` 达 **`419.1 tok/s`**；
- **单卡 1M 上下文 & 三级缓存池**：GPU FP8 KV **`794,112 tokens`**（4 卡 **317.6 万 tokens**）+ Host L2 **`794,176 tokens`** + `/dev/shm` L3 **80 GiB**，保留 **`2.28 GB`** 安全显存余量；
- **主机内存减半 & 冷启动提速 2.37×**：38.15 GiB BF16 PLE 表逐行量化为共享 INT8（**`19.37 GiB`**，节省 **`18.78 GiB` / -49.2%**，余弦相似度 `cos = 0.999977–0.999986`）。

> 更多演进细节见工程日志：
> - [2026-12-08 R23 DFlash2 投机解码、无栅栏 GDN 前后融合与 QSA Ring16 (`bs=8`) 实测日志](./docs/2026-12-08-r23-dflash2-gdn-fusion.md)
> - [2026-12-08 R22 持久化 FFN Monokernel 与 MTP=0 零拷贝原地更新 GDN State](./docs/2026-12-08-r22-monokernel-mtp0-inplace.md)
> - [2026-12-08 R20 四合一优化与压测日志](./docs/2026-12-08-r20-4in1-optimization.md)
> - [2026-12-06 多卡三级缓存池、原生 QSA MQA 与 128K 调优日志](./docs/2026-12-06-multi-card-cache-pool-and-128k-tuning.md)

## 1. 实测性能总览（单卡 K100AI `TP=1`, 128K 上下文）

测试口径：4 组长上下文中文技术提示，`180` output tokens，`temperature=0.0`，流式 SSE。

| 并发数 (`C`) | R20 Decode 聚合 / 单路 | **R22 Decode 聚合 / 单路** | **R22 单步峰值** | 相对 R20 提升 | R22 TTFT |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 69.1 / 69.1 tok/s | **73.7 / 73.7 tok/s**（数学题 **81.2 tok/s**） | **79.04 tok/s** | **+6.7%** | **247 ms** |
| **4** | 148.2 / 37.0 tok/s | **173.3 / 43.3 tok/s** | **183.62 tok/s** | **+16.9%** | 753 ms |
| **8** | 184.7 / 23.1 tok/s | **205.6 / 25.7 tok/s** | **209.53 tok/s** | **+11.3%** | 818 ms |
| **16** | 290.6 / 18.2 tok/s | **330.4 / 20.6 tok/s** | **335.16 tok/s** | **+13.7%** | 772 ms |
| **24** | 359.9 / 15.0 tok/s | **397.2 / 16.6 tok/s** | **414.90 tok/s** | **+10.4%** | — |

### 核心算子微基准（K100AI `gfx928`）

| 算子 | 基线 | R22 原生 HIP 核 | 加速比 / 收益 | 精度校验 |
| :--- | :---: | :---: | :---: | :---: |
| **FFN Monokernel (`19 核 → 1 核`, `M=1 / 2 / 4 / 8`)** | ~189 / ~295–330 μs (`M=1 / 4`) | **112.6 / 144.9 / 227.3 / 367.4 μs** | **1.68× (`M=1`) · -738 launches/step** | `cos = 0.999993–0.999996` |
| **全局原子栅栏 (`grid_barrier`, `120 / 240` 块)** | 逐核 launch 气泡 (~4–6 μs) | **1.081 / 1.268 μs** | **HIP Graph 100% 兼容无死锁** | Bit-exact |
| **`MTP=0` 原地更新 GDN State (`cache_steps=1`)** | 4.86 ms/步 (`1.44 GB` 回拷) | **0 Bytes 回拷**（直接写 `ssm_states`） | **跳过 38.7% 可见 GPU 拷贝** | Bit-exact |
| `mamba_scatter_v2_r21`（空 track 槽早退） | 259.4 μs | **8.4 μs** | **31.02×** | Bit-exact |
| `hc_mix` (`M=1 / 4 / 8`) | 27.7 / 48.1 / 81.7 μs | **20.3 / 34.6 / 55.7 μs** | **1.37× / 1.39× / 1.47×** | `cos = 0.999999` |
| `qsa_mqa_decode` (10 层 @ 1M ctx) | 43.337 ms (PyTorch) | **0.075 ms** | **578×** | `max_diff = 3e-6` |
| Per-Row INT8 PLE Table (`160M×128`) | 38.15 GiB BF16 | **19.37 GiB INT8+Scale** | **内存 -49.2% / 加载 2.37×** | `cos = 0.999977–0.999986` |

## 2. 仓库目录结构

```text
k100ai-sglang-qwen4-35b/
├── README.md                              # 本文档（含 R22 从 0 开始完整复现教程）
├── AGENTS.md                              # AI Agent 机器可执行部署契约
├── LICENSE                                # Apache-2.0
├── assets/
│   ├── r22_performance.svg                # [R22] 最新版性能总览图
│   └── r20_performance.svg                # R20 历史性能图
├── docs/
│   ├── 2026-12-08-r23-dflash2-gdn-fusion.md
│   ├── 2026-12-08-r22-monokernel-mtp0-inplace.md
│   ├── 2026-12-08-r20-4in1-optimization.md
│   └── 2026-12-06-multi-card-cache-pool-and-128k-tuning.md
├── kernels/                               # 22 个海光 gfx928 原生 HIP 核函数源码
│   ├── r23_gdnmono_gfx928.hip             # [R23] 100% 无栅栏 GDN 前后融合核 (M=1..32, 78-102 us)
│   ├── r23_replayssm_gfx928.hip           # [R23] 可选原生 HIP ReplaySSM (L=8 环形缓冲)
│   ├── gfx928_ffn_monokernel_r22.hip      # [R22] 240 持久化块 FFN Monokernel（19 核→1 核）
│   ├── gfx928_gdn_verify_r22.hip          # [R22] 支持 cache_steps==1 原地写回的 GDN Verify
│   └── ...
├── patches/sglang/                        # SGLang 0.5.22 / HCU Adapter 只读挂载补丁
│   ├── r23_combo_qwen4_exp.py             # [R23] DFlash2 aux-tap + 无栅栏 GDN 融合 (M<=16)
│   ├── r23_dflash2_hcu_qwen4_exp.py       # [R23] HCU 3-tuple aux hidden 透传
│   ├── r23_dflash2_model.py / _utils.py   # [R23] DFlash2 原生 torch.topk & HIP Triton renorm
│   ├── r23_qsa_*.py / r23_qwen_sparse_attn_backend.py # [R23] 可选 QSA Ring16 解锁 block_size=8
│   └── ...
├── configs/
│   ├── qwen4-35b-int8-tp1.yaml            # HCU launch config 覆盖
│   ├── adaptive_mtp_k100ai_r20.json       # K100AI 自适应 MTP 分档（3→1→0）
│   └── moe_configs/*.json                 # K100_AI Triton INT8 W8A8 MoE 调优表
└── scripts/
    ├── quantize_qwen4_w8a8_int8.py        # Step 2: 离线 Experts-Only INT8 权重量化
    ├── quantize_ple_int8.py               # Step 3: 离线 GPU 逐行 INT8 PLE 共享表量化
    ├── build_kernels.py                   # Step 4: 一键编译全部 22 个 gfx928 HIP 核函数
    ├── launch_prod_r23_4to7.sh            # [R23] 生产 4 卡方案 B 启动脚本 (DFlash2 + GDN M<=16)
    ├── r23_eval_port.py                   # [R23] 标准化端到端评测脚本
    └── launch_sglang_r22.sh               # R22 单卡启动脚本
```

## 3. 从 0 开始完整复现教程

### Step 0：硬件与基础环境准备

1. **硬件要求**
   - **加速卡**：至少 1 张海光 K100AI（`gfx928`, 64GB HBM）。
   - **宿主机内存**：单卡建议空闲内存 **≥ 32 GB**（共享 INT8 PLE 仅占 `19.37 GiB`，且多卡复用同一份 `/dev/shm`，8 卡也仅需 1 份 `19.37 GiB`）。
   - **宿主机 `/dev/shm` 容量**：建议 ≥ 64 GB（若启用跨卡 80 GB L3 KV 缓存池，建议 ≥ 128 GB）：
     ```bash
     df -h /dev/shm
     mount -o remount,size=128G /dev/shm
     ```
2. **宿主机驱动与镜像**
   - 确认 `/dev/kfd`、`/dev/mkfd`、`/dev/dri` 及 `/opt/hyhal` 存在。
   - 准备 **DTK 26.10 + PyTorch 2.13 + Triton 3.7 + SGLang 0.5.22** 容器镜像：
     ```bash
     export SGLANG_IMAGE="harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b075-20261203-2255"
     ```

### Step 1：获取代码并准备原始模型权重

```bash
git clone git@github.com:DocPang/k100ai-sglang-qwen4-35b.git
cd k100ai-sglang-qwen4-35b
export WORK_DIR="$(pwd)"
```

将原始 BF16 `Qwen4-35B-A3B` 权重下载或放置在宿主机目录（例如 `/data/models/Qwen4-35B-A3B`），并从 ModelScope 下载 DFlash2 Draft 模型至 `/data/models/Qwen4-35B-A3B-Dflash2`。

### Step 2：离线量化 Experts-Only W8A8 INT8 权重

仅将 80 个路由 MoE 3D 专家张量量化为 per-channel INT8，其余 160 个小稠密层保留 BF16（显存占用约 `36.8 GB`）：

```bash
docker run --rm --ipc=host \
  -v "${WORK_DIR}:/work" \
  -v /data/models:/data/models \
  "${SGLANG_IMAGE}" \
  python3 /work/scripts/quantize_qwen4_w8a8_int8.py \
    --src /data/models/Qwen4-35B-A3B \
    --dst /data/models/Qwen4-35B-A3B-EXPERTS-INT8
```

### Step 3：离线生成共享 Per-Row INT8 PLE 表（约 60 秒）

```bash
mkdir -p /dev/shm/qwen4_ple_int8_shared

docker run --rm --ipc=host \
  --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri --group-add video \
  -e HIP_VISIBLE_DEVICES=0 \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v "${WORK_DIR}:/work" \
  -v /data/models:/data/models:ro \
  -v /dev/shm/qwen4_ple_int8_shared:/dev/shm/qwen4_ple_int8_shared \
  "${SGLANG_IMAGE}" \
  python3 /work/scripts/quantize_ple_int8.py \
    --model-dir /data/models/Qwen4-35B-A3B-EXPERTS-INT8 \
    --out-dir /dev/shm/qwen4_ple_int8_shared
```

### Step 4：一键编译全部 22 个 `gfx928` 原生 HIP 核函数（约 4 分钟）

```bash
docker run --rm --ipc=host \
  --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri --group-add video \
  --security-opt seccomp=unconfined \
  -e HIP_VISIBLE_DEVICES=0 -e CUDA_VISIBLE_DEVICES=0 \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v "${WORK_DIR}:/work" \
  "${SGLANG_IMAGE}" \
  python3 /work/scripts/build_kernels.py
```

### Step 5：启动 R23 生产推理服务（DFlash2 + 无栅栏 GDN 融合）

```bash
bash scripts/launch_prod_r23_4to7.sh 4
```

## 4. 关键避坑与已验证的 Dead Ends

1. **禁止全量 W8A8（不要量化 160 个小稠密层）**：K100AI 上 `sgl_kernel.int8_scaled_mm` 在 `M=1..4` 比 BF16 慢 7.4×；必须采用 **Experts-Only INT8** + 原生 `gfx928_w8a16_mmac_v3` / `gfx928_int8_linear`。
2. **禁止 W4A8 MoE**：在 `gfx928` 上无原生 FP4 Tensor Core，反量化解包开销抵消带宽收益且存在精度回退。
3. **GDN 融合核严禁使用跨块 `grid_barrier`**：与 SGLang 并发 `PLE prefetch` 流会产生栅栏竞争死锁；R23 `r23_gdnmono_gfx928.hip` 采用 100% 无栅栏设计并将阈值控制在 `M<=16`。
4. **DFlash2 Draft KV 须保持 `bf16` 且 `mem_fraction_static <= 0.86`**：无校准 scale 的 FP8 会导致 5 层 Draft `AL` 退化；`0.86` 配合 `--max-running-requests 16` 可兼顾 `794K` GPU KV 与 `2.28 GB` 安全余量。
5. **禁止开启 SGLang 内置 Triton `--enable-linear-replayssm-spec`**：会绕过原生 HIP `gfx928_gdn_verify_r22.so` 导致 `-28%~-48%` 性能回退；`--enable-unified-memory` 在 SGLang 0.5.22 上明确不支持 `Qwen4-Exp`。

## 5. License

本项目基于 [Apache-2.0](./LICENSE) 协议开源。
