# K100AI SGLang R22 — Qwen4-35B-A3B 高性能推理优化方案

面向 **海光 K100AI（`gfx928`, 64GB HBM, 120 CUs, Wave64）** 与 **SGLang 0.5.22 + DTK 26.10** 的 **Qwen4-35B-A3B** 单卡（`TP=1`）及多卡水平扩展（`N×TP=1`）开源推理优化包。

![K100AI SGLang R22 Performance](./assets/r22_performance.svg)

通过 **20 个手写 `gfx928` 原生 HIP 核函数** + **持久化 FFN Monokernel 超大核融合（`19→1`，240 持久化块）** + **`MTP=0` 零拷贝原地更新 GDN State** + **Experts-Only W8A8 INT8 量化** + **跨卡共享 Per-Row INT8 PLE** + **Mamba 状态槽位瘦身（`5→3`）** + **K100AI 自适应 MTP 调度**，在单张 K100AI（128K 上下文）上实现：

- **单并发 (`C=1`, Adaptive MTP=3)**：**`73.7 tok/s` 纯 Decode**（数学/高可预测任务可达 **`81.2 tok/s`**，单步峰值 **`79.04 tok/s`** / `32.6 ms/step`，`TTFT 247 ms`）；
- **低并发 (`C=4`)**：**`173.3 tok/s` 聚合纯 Decode**（单路 **`43.3 tok/s`**，单步峰值 **`183.62 tok/s`**，较 R20 **+16.9%**）；
- **中并发 (`C=8`, `MTP=0` 原地更新)**：**`205.6 tok/s` 聚合纯 Decode**（`E2E 184.9 tok/s`，单步峰值 **`209.53 tok/s`**，单卡首次突破 200 tok/s）；
- **高并发 (`C=16 / C=24`, 128K)**：`C=16` 达 **`330.4 tok/s`**（单步峰值 **`335.16 tok/s`**）；`C=24` 达 **`397.2 tok/s`** 聚合纯 Decode（单步峰值 **`414.90 tok/s`**，较 R20 **+10.4%**）；
- **主机内存减半 & 冷启动提速 2.37×**：38.15 GiB BF16 PLE 表逐行量化为共享 INT8（**`19.37 GiB`**，节省 **`18.78 GiB` / -49.2%**，余弦相似度 `cos = 0.999977–0.999986`），权重加载耗时从 **`60.2 s` 降至 `25.37 s`**；
- **单卡 KV 容量提升 25.7%**：Mamba 状态槽位由 `5 → 3` slots/req，仅用 `mamba-full-memory-ratio=0.80` 即可支持 **`max_running_requests = 27`**，HBM FP8 KV 容量达 **`679,936` tokens**（+139K）。

> 更多演进细节见工程日志：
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
│   ├── 2026-12-08-r22-monokernel-mtp0-inplace.md
│   ├── 2026-12-08-r20-4in1-optimization.md
│   └── 2026-12-06-multi-card-cache-pool-and-128k-tuning.md
├── kernels/                               # 20 个海光 gfx928 原生 HIP 核函数源码
│   ├── gfx928_ffn_monokernel_r22.hip      # [R22] 240 持久化块 FFN Monokernel（19 核→1 核）
│   ├── gfx928_gdn_verify_r22.hip          # [R22] 支持 cache_steps==1 原地写回的 GDN Verify
│   ├── gfx928_int8_moe_r21.hip            # [R21] Zero-Bucket LDS+sub32 INT8 MoE (M=1, 1.50×)
│   ├── gfx928_int8_moe_v2_r21.hip         # [R21] Wave64 并行 Bucketer MoE (M=2..8, 1.24×)
│   ├── gfx928_int8_moe_v3_fb_r21.hip      # [R21] Wave64 并行 Bucketer MoE (M=9..64)
│   ├── gfx928_mamba_scatter_v2_r21.hip    # [R21] 空 track 槽 31× 早退 Mamba Scatter
│   ├── gfx928_hc_sw16_r20.hip             # [R20] 16-lane sub-warp INT8 sdot4 HC Mix
│   ├── gfx928_int8_kv.hip                 # [R16] QSA MQA Decode + INT8 KV 核
│   ├── gfx928_w8a16_mmac_v3.hip           # K64 int4 W8A16 MMAC 线性层与融合 HC Mix
│   ├── gfx928_int8_linear.hip             # INT8 sdot4 Linear & lm_head (248K×2048)
│   ├── gfx928_bf16_gemv.hip               # 小批量 BF16 GEMV (M<=8)
│   ├── gfx928_hc_fused.hip / _v2.hip      # Fused HyperConnection (M=1..64)
│   ├── gfx928_gdn_conv.hip / _v2.hip      # Gated DeltaNet Conv1D 原生核
│   └── gfx928_int8_moe*.hip / _gdn_verify.hip / _mamba_scatter_v2.hip
├── patches/sglang/                        # SGLang 0.5.22 / HCU Adapter 只读挂载补丁
│   ├── qwen4_exp_r22.py                   # [R22] _run_ffn_stage 接入 Persistent FFN Monokernel
│   ├── gdn_triton_r22.py                  # [R22] 挂载原地写回 gfx928_gdn_verify_r22.so
│   ├── hcu_speculative_kda_r22.py         # [R22] 透传 batch.spec_info.draft_token_num
│   ├── hcu_kda_backend_r22.py             # [R22] MTP=0 跳过 intermediate_ssm→ssm_states 回拷
│   ├── spec_utils_r22.py                  # [R22] 上游 spec_utils 同步透传 draft_token_num
│   ├── hybrid_linear_attn_backend_r22.py  # [R22] 上游 hybrid_linear_attn 同步零拷贝分支
│   ├── w8a8_int8_r21.py                   # [R21] 分档路由 R21 MoE 内核 (M=1 / 2..8 / 9..64)
│   ├── mamba_state_scatter_triton_r21.py  # [R21] 挂载 31× 早退 Mamba Scatter v2
│   ├── hyperconnection_r20.py             # [R20] HC 路由至 gfx928_hc_sw16_r20 / w8a16_v3 / hc_v2
│   ├── hcu_ple_shm_r20.py / hcu_qwen4_exp_r20.py # [R20] 共享 INT8 PLE 加载与防覆写保护
│   ├── eagle_worker_v2_r19.py             # [R19] QSA MTP Index Sharing（Adaptive 安全）
│   └── unquant_r15.py / logits_processor_r9.py / triton_gdn_fused_proj_r12.py / sparse_attn.py / mqa_gfx928.py / kvcacheio_gfx928.py / template_manager_r17.py
├── configs/
│   ├── qwen4-35b-int8-tp1.yaml            # HCU launch config 覆盖
│   ├── adaptive_mtp_k100ai_r20.json       # K100AI 自适应 MTP 分档（3→1→0）
│   └── moe_configs/*.json                 # K100_AI Triton INT8 W8A8 MoE 调优表
└── scripts/
    ├── quantize_qwen4_w8a8_int8.py        # Step 2: 离线 Experts-Only INT8 权重量化
    ├── quantize_ple_int8.py               # Step 3: 离线 GPU 逐行 INT8 PLE 共享表量化
    ├── build_kernels.py                   # Step 4: 一键编译全部 20 个 gfx928 HIP 核函数
    └── launch_sglang_r22.sh               # Step 5: 一键启动单卡 TP=1 R22 推理服务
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

将原始 BF16 `Qwen4-35B-A3B` 权重下载或放置在宿主机目录（例如 `/data/models/Qwen4-35B-A3B`）。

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

### Step 4：一键编译全部 20 个 `gfx928` 原生 HIP 核函数（约 4 分钟）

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

### Step 5：启动单卡 `TP=1` R22 推理服务

```bash
GPU_ID=0 PORT=18420 \
MODEL_DIR=/data/models/Qwen4-35B-A3B-EXPERTS-INT8 \
WORK_DIR="${WORK_DIR}" \
SGLANG_IMAGE="${SGLANG_IMAGE}" \
bash scripts/launch_sglang_r22.sh
```

常用环境变量覆盖：
- `CTX=131072`：上下文长度（默认 `131072`；如需 1M 上下文可设为 `CTX=1048576 MAMBA_RATIO=0.50`）
- `MAMBA_RATIO=0.80`：Mamba 内存占比（默认 `0.80`，支持 `max_running_requests=27` 与 `679,936` HBM FP8 KV tokens）
- `SERVED_NAME=qwen4-35b-a3b`：OpenAI 兼容接口对外模型名

### Step 6：（可选）多卡水平扩展（`4×TP=1` / `8×TP=1` + 三级缓存池）

```bash
for i in 0 1 2 3; do
  GPU_ID=$i PORT=$((18420 + i)) \
  MODEL_DIR=/data/models/Qwen4-35B-A3B-EXPERTS-INT8 \
  WORK_DIR="${WORK_DIR}" \
  SGLANG_IMAGE="${SGLANG_IMAGE}" \
  bash scripts/launch_sglang_r22.sh
done

SCHEME="http"
docker run -d --name qwen4-35b-router --network=host \
  "${SGLANG_IMAGE}" \
  python3 -m sglang_router.launch_router \
    --worker-urls ${SCHEME}://127.0.0.1:18420 ${SCHEME}://127.0.0.1:18421 ${SCHEME}://127.0.0.1:18422 ${SCHEME}://127.0.0.1:18423 \
    --policy cache_aware \
    --balance-abs-threshold 2 --balance-rel-threshold 1.1 \
    --host 0.0.0.0 --port 18430
```

### Step 7：验证 R22 加载与性能复测

检查日志确认 R22 双优化均已激活：
```text
[R22] Loaded Persistent FFN Monokernel gfx928_ffn_monokernel_r22.so (M=1..8, 19->1)
[R22] Loaded inplace-MTP0 gfx928_gdn_verify_r22.so in gdn_triton.py
[R22-HIT] MTP=0 zero-copy in-place GDN state commit active (B=8)
[R21] Loaded Wave64-parallel-bucket MoE v2_r21 / v3_fb_r21 / zero-bucket r21
[R21] Loaded gfx928_mamba_scatter_v2_r21.so (31x empty-track early-exit)
[R20] Loaded shared INT8 PLE table: /dev/shm/qwen4_ple_int8_shared/ple_int8_160003584_128.bin (19.07 GiB vs 38.15 GiB BF16)
```

## 4. 关键避坑与已验证的 Dead Ends

1. **禁止全量 W8A8（不要量化 160 个小稠密层）**：K100AI 上 `sgl_kernel.int8_scaled_mm` 在 `M=1..4` 比 BF16 慢 7.4×；必须采用 **Experts-Only INT8** + 原生 `gfx928_w8a16_mmac_v3` / `gfx928_int8_linear`。
2. **禁止 W4A8 MoE**：在 `gfx928` 上无原生 FP4 Tensor Core，反量化解包开销抵消带宽收益且存在精度回退。
3. **持久化 Monokernel 并发块上限**：在 `gfx928`（120 CU）上，全局原子栅栏安全驻留上限为 `2 blocks/CU`（`240` 块、`__launch_bounds__(256, 2)`、128 VGPRs/线程零溢出）；设 `4 blocks/CU`（480 块）会导致硬件队列驻留不足引发栅栏死锁。
4. **`MTP=0` 零拷贝必须同步修补 `hcu_sglang` 钩子**：`hcu_sglang/speculative_kda.py` 与 `hcu_sglang/layers/attention/linear/kda_backend.py` 在启动时会覆盖上游 `spec_utils` 与 `hybrid_linear_attn_backend`，且须使用 `batch.spec_info.draft_token_num` 判断单步模式。
5. **必须配套挂载 `hcu_qwen4_exp_r20.py` 与 `hcu_ple_shm_r20.py`**：避免权重加载阶段用 BF16 分片覆写共享 INT8 PLE 内存映射。
6. **必须挂载 `sparse_attn.py` 修复 QSA LDS 溢出**，并保持 `HCU_FA_IMPL=triton`、`HCU_FUSED_MOE_IMPL=triton`、`HCU_CONV1D_IMPL=fork`、`HCU_AITER_AR=0`。

## 5. License

本项目基于 [Apache-2.0](./LICENSE) 协议开源。
