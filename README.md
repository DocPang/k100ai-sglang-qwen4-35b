# K100AI SGLang R23 — Qwen4-35B-A3B 高性能推理优化方案

面向 **海光 K100AI（`gfx928`, 64GB HBM, 120 CUs, Wave64）** 与 **SGLang 0.5.22 + DTK 26.10** 的 **Qwen4-35B-A3B** 单卡（`TP=1`）及多卡水平扩展（`N×TP=1`）开源推理优化包。

![K100AI SGLang R23 Performance](./assets/r23_performance.svg)

通过 **22 个手写 `gfx928` 原生 HIP 核函数** + **DFlash2 轻量级块验证投机解码（395M BF16，净省 6.16 GB Draft 显存）** + **100% 无栅栏 GDN 前后算子融合（`r23_gdnmono_gfx928.hip`, `M<=16`）** + **可选 QSA Ring16（解锁 `block_size=8`）** + **R22 持久化 FFN Monokernel / `MTP=0` 零拷贝原地更新 / Experts-Only W8A8 INT8 / 共享 INT8 PLE**，在单张 K100AI（1M 上下文，方案 B 生产配置：`mem=0.86, mamba_ratio=0.40, max_req=16`）上实现：

- **单流推理 (`MATH C=1`, Thinking)**：**`93.2–93.7 tok/s`**（相对 R22 `79.4` **+17.4%~+18.0%**；开启可选 `block_size=8` QSA Ring16 可破百达 **`104.7 tok/s`** / **+31.9%**）；
- **单并发 (`C=1`)**：**`81.7–87.1 tok/s`** 纯 Decode（`TTFT 196 ms`），Python/HIP 代码生成 **`81.3 tok/s` (+30.7%)**，中文逻辑推理 **`92.2 tok/s` (+28.8%)**；
- **低 / 中并发 (`C=4 / C=8`)**：`C=4` 达 **`202.4–207.5 tok/s`**（**+9.6%~+12.4%**），`C=8` 达 **`271.7–278.6 tok/s`**（相对 R22 `203.0` **+37.2%**，`TTFT 706 ms`）；
- **高并发 (`C=16 / C=24`)**：方案 B `C=16` 达 **`297.3 tok/s`** 且 **`TTFT 1172 → 692 ms (-41.0%)`**；方案 A（`ratio=0.50`）`C=24` 达 **`419.1 tok/s`**；
- **单卡 1M 上下文 & 三级缓存池**：单卡 GPU FP8 KV **`794,112 tokens`**（4 卡 **3,176,448 tokens**）+ Host L2 **`~3.18M tokens`** + `/dev/shm` L3 **80 GiB**，每卡保留 **`2.28 GB`** 安全显存余量；
- **生产 4 卡路由验收（`HCU4–7 :18434`）**：`HEALTH: 200`，单流 MATH **`93.0 tok/s`**，24 并发突发 **`24/24 OK` / `342.2 tok/s agg`**；
- **主机内存减半 & 冷启动提速 2.37×**：38.15 GiB BF16 PLE 表逐行量化为共享 INT8（**`19.37 GiB`**，节省 **`18.78 GiB` / -49.2%**，余弦相似度 `cos = 0.999977–0.999986`）。

> 更多演进细节见工程日志：
> - [2026-12-08 R23 DFlash2 投机解码、无栅栏 GDN 前后融合与 QSA Ring16 (`bs=8`) 实测日志](./docs/2026-12-08-r23-dflash2-gdn-fusion.md)
> - [2026-12-08 R22 持久化 FFN Monokernel 与 MTP=0 零拷贝原地更新 GDN State](./docs/2026-12-08-r22-monokernel-mtp0-inplace.md)
> - [2026-12-08 R20 四合一优化与压测日志](./docs/2026-12-08-r20-4in1-optimization.md)
> - [2026-12-06 多卡三级缓存池、原生 QSA MQA 与 128K 调优日志](./docs/2026-12-06-multi-card-cache-pool-and-128k-tuning.md)

## 1. 实测性能总览

### 1.1 单卡 R23 方案 B（1M 上下文）vs R22 基线

测试口径：`scripts/r23_eval_port.py`，同口径流式 SSE，所有输出均通过算术与概念无损校验（`17 × 23 = 391`）。

| 场景 / 并发 (`C`) | R22 基线 (Card 0) | **R23 方案 B (Card 2)** | 变化 | 延迟 / 备注 |
| :---: | :---: | :---: | :---: | :--- |
| **MATH C=1 (Thinking)** | 79.4 tok/s | **93.2 tok/s** | **+17.4%** | 可选 Ring16 `bs=8` 达 **104.7 tok/s (+31.9%)** |
| **通用 C=1** | 76.8 tok/s | **81.7 tok/s** | **+6.4%** | E2E `76.8` · **TTFT 196 ms** |
| **中并发 C=4** | 184.6 tok/s | **202.4 tok/s** | **+9.6%** | `50.6 tok/s/req` · TTFT `858 ms` |
| **高并发 C=8** | 203.0 tok/s | **278.6 tok/s** | **+37.2%** | `34.8 tok/s/req` · TTFT `706 ms` |
| **满载 C=16** | **321.2 tok/s** | 297.3 tok/s | -7.4% | **TTFT 1172 → 692 ms (-41.0%)** · 留出 `2.28 GB` 余量 |

### 1.2 生产 4 卡集群验收（`qwen4-35b-agent-hcu4..7` + `qwen4-35b-router-4to7 :18434`）

| 验收项 | 单卡实测（`hcu4..7` 一致） | 4 卡集群合计 / 路由表现 |
| :--- | :---: | :---: |
| **GPU FP8 KV 容量** | `794,112` tokens | **3,176,448 tokens**（1M ctx） |
| **Host L2 / `/dev/shm` L3** | `~794K` tokens（`hicache_ratio=1.0`） | **~3.18M tokens L2** + **80 GiB L3** |
| **空闲显存安全余量** | **2.28 GB** | 4 × 2.28 GB（防高并发 Prefill OOM） |
| **最大并发运行请求** | `16`（超限自动排队） | **64** |
| **路由健康与压测（`:18434`）** | `:18424..18427` 全部 `200 OK` | `HEALTH: 200` · MATH C=1 **93.0 tok/s** · C=24 突发 **24/24 OK（342.2 tok/s agg）** |

### 1.3 核心算子微基准（K100AI `gfx928`）

| 算子 | 基线 | R23 / R22 原生 HIP 核 | 加速比 / 收益 | 精度校验 |
| :--- | :---: | :---: | :---: | :---: |
| **无栅栏 GDN 融合 Pre/Post (`r23_gdnmono`, `M=1 / 4 / 8 / 16`)** | 分立投影 + Norm + HC 多次 HBM 往返 | **78.3 / 102.3 / 154.8 / 220.8 μs** | **零 `grid_barrier` · 并发流 & HIP Graph 安全** | `cos = 0.999969–0.999980` |
| **DFlash2 块验证投机解码 (`bs=4`, `bf16`)** | 原厂 MTP (7.41 GB) | **395M Draft (1.25 GB)** | **净省 6.16 GB 显存 · Code +30.7% / CN Logic +28.8%** | 100% 无损验证 |
| **FFN Monokernel (`19 核 → 1 核`, `M=1 / 2 / 4 / 8`)** | ~189 / ~295–330 μs (`M=1 / 4`) | **112.6 / 144.9 / 227.3 / 367.4 μs** | **1.68× (`M=1`) · -738 launches/step** | `cos = 0.999993–0.999996` |
| **`MTP=0` 原地更新 GDN State (`cache_steps=1`)** | 4.86 ms/步 (`1.44 GB` 回拷) | **0 Bytes 回拷**（直接写 `ssm_states`） | **跳过 38.7% 可见 GPU 拷贝** | Bit-exact |
| `mamba_scatter_v2_r21`（空 track 槽早退） | 259.4 μs | **8.4 μs** | **31.02×** | Bit-exact |
| `qsa_mqa_decode` (10 层 @ 1M ctx) | 43.337 ms (PyTorch) | **0.075 ms** | **578×** | `max_diff = 3e-6` |
| Per-Row INT8 PLE Table (`160M×128`) | 38.15 GiB BF16 | **19.37 GiB INT8+Scale** | **内存 -49.2% / 加载 2.37×** | `cos = 0.999977–0.999986` |

## 2. 仓库目录结构

```text
k100ai-sglang-qwen4-35b/
├── README.md                                  # 本文档（含 R23 方案 B 完整复现教程）
├── AGENTS.md                                  # AI Agent 机器可执行部署契约
├── LICENSE                                    # Apache-2.0
├── assets/
│   ├── r23_performance.svg                    # [R23] 最新版性能总览图
│   ├── r22_performance.svg                    # R22 历史性能图
│   └── r20_performance.svg                    # R20 历史性能图
├── docs/
│   ├── 2026-12-08-r23-dflash2-gdn-fusion.md   # [R23] DFlash2 + 无栅栏 GDN 融合 + 方案 B 实测
│   ├── 2026-12-08-r22-monokernel-mtp0-inplace.md
│   ├── 2026-12-08-r20-4in1-optimization.md
│   └── 2026-12-06-multi-card-cache-pool-and-128k-tuning.md
├── kernels/                                   # 22 个海光 gfx928 原生 HIP 核函数源码
│   ├── r23_gdnmono_gfx928.hip                 # [R23] 100% 无栅栏 GDN 前后融合核 (M=1..32)
│   ├── r23_replayssm_gfx928.hip               # [R23] 可选原生 HIP ReplaySSM (L=8)
│   ├── gfx928_ffn_monokernel_r22.hip          # [R22] 240 持久化块 FFN Monokernel（19 核→1 核）
│   ├── gfx928_gdn_verify_r22.hip              # [R22] 支持 cache_steps==1 原地写回的 GDN Verify
│   ├── gfx928_int8_moe_r21.hip / _v2_r21 / _v3_fb_r21.hip
│   ├── gfx928_mamba_scatter_v2_r21.hip        # [R21] 空 track 槽 31× 早退 Mamba Scatter
│   ├── gfx928_hc_sw16_r20.hip                 # [R20] 16-lane sub-warp INT8 sdot4 HC Mix
│   ├── gfx928_int8_kv.hip                     # [R16] QSA MQA Decode + INT8 KV 核
│   └── gfx928_w8a16_mmac_v3.hip / _int8_linear / _bf16_gemv / _hc_* / _gdn_* / _int8_moe*
├── patches/sglang/                            # SGLang 0.5.22 / HCU Adapter 只读挂载补丁
│   ├── r23_combo_qwen4_exp.py                 # [R23] DFlash2 aux 抓取 + 无栅栏 GDN 融合路由
│   ├── r23_dflash2_hcu_qwen4_exp.py           # [R23] HCU adapter 透传 3-tuple aux hidden
│   ├── r23_dflash2_model.py / r23_dflash2_utils.py # [R23] gfx928 DFlash2 原生 topk 与 Triton renorm
│   ├── r23_qsa_*.py                           # [R23] 可选 QSA Ring16（解锁 block_size=8）
│   ├── qwen4_exp_r22.py / gdn_triton_r22.py / hcu_*_r22.py / spec_utils_r22.py / hybrid_linear_attn_backend_r22.py
│   └── w8a8_int8_r21.py / mamba_state_scatter_triton_r21.py / hyperconnection_r20.py / hcu_ple_shm_r20.py / ...
├── configs/
│   ├── qwen4-35b-int8-tp1.yaml                # HCU launch config 覆盖
│   ├── adaptive_mtp_k100ai_r20.json           # R22 自适应 MTP 分档（3→1→0）
│   └── moe_configs/*.json                     # K100_AI Triton INT8 W8A8 MoE 调优表
└── scripts/
    ├── quantize_qwen4_w8a8_int8.py            # Step 2: 离线 Experts-Only INT8 权重量化
    ├── quantize_ple_int8.py                   # Step 3: 离线 GPU 逐行 INT8 PLE 共享表量化
    ├── build_kernels.py                       # Step 4: 一键编译全部 22 个 gfx928 HIP 核函数
    ├── launch_prod_r23_4to7.sh                # Step 5: [R23] 生产方案 B 启动脚本（HCU4–7）
    └── launch_sglang_r22.sh                   # R22 基线启动脚本
```

## 3. 从 0 开始完整复现教程

### Step 0：硬件与基础环境准备

1. **硬件要求**
   - **加速卡**：至少 1 张海光 K100AI（`gfx928`, 64GB HBM）。
   - **宿主机内存**：单卡建议空闲内存 **≥ 32 GB**（共享 INT8 PLE 仅占 `19.37 GiB`，多卡复用同一份 `/dev/shm`）。
   - **宿主机 `/dev/shm` 容量**：建议 ≥ 64 GB（启用跨卡 80 GiB L3 KV 缓存池建议 ≥ 128 GB）：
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

### Step 1：获取代码并准备模型权重

```bash
git clone git@github.com:DocPang/k100ai-sglang-qwen4-35b.git
cd k100ai-sglang-qwen4-35b
export WORK_DIR="$(pwd)"
```

准备两份模型目录：
- 主模型原始 BF16 权重：`/data/models/Qwen4-35B-A3B`
- DFlash2 草稿模型（395M BF16）：下载 [RadixArk/Qwen4-35B-A3B-Dflash2](https://www.modelscope.cn/models/RadixArk/Qwen4-35B-A3B-Dflash2) 至 `/data/models/Qwen4-35B-A3B-Dflash2`

### Step 2：离线量化 Experts-Only W8A8 INT8 权重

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

### Step 4：一键编译全部 22 个 `gfx928` 原生 HIP 核函数（约 4.5 分钟）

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

### Step 5：启动 R23 方案 B 生产服务（单卡 / 4 卡滚动部署）

按波次零停机拉起生产卡 4–7（先升级卡 4、5 并验收 `200 OK`，再升级卡 6、7）：

```bash
bash scripts/launch_prod_r23_4to7.sh 4
bash scripts/launch_prod_r23_4to7.sh 5
bash scripts/launch_prod_r23_4to7.sh 6
bash scripts/launch_prod_r23_4to7.sh 7
```

配套 `sglang_router` 路由（示例 `:18434`）：

```bash
SCHEME="http"
docker run -d --name qwen4-35b-router-4to7 --network=host --restart unless-stopped \
  "${SGLANG_IMAGE}" \
  python3 -m sglang_router.launch_router \
    --worker-urls ${SCHEME}://127.0.0.1:18424 ${SCHEME}://127.0.0.1:18425 ${SCHEME}://127.0.0.1:18426 ${SCHEME}://127.0.0.1:18427 \
    --policy cache_aware \
    --balance-abs-threshold 2 --balance-rel-threshold 1.1 \
    --host 0.0.0.0 --port 18434
```

### Step 6：验证 R23 方案 B 加载与容量遥测

启动后确认每卡日志输出一致：
```text
max_total_num_tokens=794112, chunked_prefill_size=4096, max_prefill_tokens=16384, max_running_requests=16, context_len=1048576, available_gpu_mem=2.28 GB
```

## 4. 关键避坑与已验证的 Dead Ends

1. **DFlash2 Draft KV 必须保持 `bf16`**：实测 `draft_kv_cache_dtype=fp8_e4m3`（无校准 scale）会导致 5 层 DFlash2 草稿模型接受长度退化（`2.86 → 1.00–2.45`）。
2. **`mem_fraction_static` 生产上限为 `0.86`**：`0.90` 在图捕获阶段 OOM，`0.87–0.88` 在 `C=16` Prefill 出现 `free device mem: 0.00 GiB`；配合 `bs<=16` 与 `--max-running-requests 16` 在 `0.86` 下保留 `2.28 GB` 安全余量，24 并发突发 `24/24 OK`。
3. **禁止对 HiCache 开启 `--speculative-draft-window-size 2048`**：触发 `compact_cache=True` 会在 HiCache draft host pool 分配阶段卡死。
4. **禁止开启 SGLang 内置 Triton `--enable-linear-replayssm-spec`**：绕过原生 HIP 验证核导致 `-28%~-48%` 严重负优化。
5. **GDN 融合核必须无跨块 `grid_barrier` 且阈值设为 `M<=16`**：规避与并发 `PLE prefetch` 流的栅栏竞争死锁，并在 `M>16` 时自动回退 Tensile/MMAC GEMM。
6. **禁止全量 W8A8 / W4A8 MoE**：坚持 **Experts-Only INT8** + 原生 `gfx928_w8a16_mmac_v3` / `gfx928_int8_linear`，并保留 `sparse_attn.py`、`HCU_FA_IMPL=triton`、`HCU_FUSED_MOE_IMPL=triton`、`HCU_CONV1D_IMPL=fork`、`HCU_AITER_AR=0`。

## 5. License

本项目基于 [Apache-2.0](./LICENSE) 协议开源。
