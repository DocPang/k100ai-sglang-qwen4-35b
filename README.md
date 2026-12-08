# K100AI SGLang R20 — Qwen4-35B-A3B 高性能推理优化方案

面向 **海光 K100AI（`gfx928`, 64GB HBM, 120 CUs, Wave64）** 与 **SGLang 0.5.22 + DTK 26.10** 的 **Qwen4-35B-A3B** 单卡（`TP=1`）及多卡水平扩展（`N×TP=1`）开源推理优化包。

![K100AI SGLang R20 Performance](./assets/r20_performance.svg)

通过 **14 个手写 `gfx928` 原生 HIP 核函数** + **Experts-Only W8A8 INT8 量化** + **跨卡共享 Per-Row INT8 PLE** + **Mamba 状态槽位瘦身（`5→3`）** + **K100AI 自适应 MTP 调度**，在单张 K100AI（128K 上下文）上实现：

- **单并发 (`C=1`, Adaptive MTP=3)**：**`69.1 tok/s` 纯 Decode**（`E2E 63.5 tok/s`，`TTFT 269 ms`）；
- **中并发 (`C=8`, `BS=8` 凹陷修复)**：**`173.4 tok/s` E2E 吞吐**（较 R19 **+52.0%**，`TTFT 1,453 → 605 ms`，**-58.4%**）；
- **高并发 (`C=24`, 128K)**：**`359.9 tok/s` 聚合纯 Decode**（`E2E 347.2 tok/s`，瞬时 step 峰值 **`376.28 tok/s`**，`TTFT 546 ms`）；
- **4 卡水平扩展池（`4×TP=1` + `sglang_router`）**：实测 `C=64` 聚合吞吐突破 **`1,037.7 tok/s`**（4 卡精确均衡 `16/16/16/16`，100% 成功）；
- **主机内存减半 & 冷启动提速 2.37×**：38.15 GiB BF16 PLE 表逐行量化为共享 INT8（**`19.37 GiB`**，节省 **`18.78 GiB` / -49.2%**，余弦相似度 `cos = 0.999977–0.999986`），权重加载耗时从 **`60.2 s` 降至 `25.37 s`**；
- **单卡 KV 容量提升 25.7%**：Mamba 状态槽位由 `5 → 3` slots/req，仅用 `mamba-full-memory-ratio=0.80` 即可支持 **`max_running_requests = 27`**，HBM FP8 KV 容量达 **`679,936` tokens**（+139K）。

> 更多演进细节见工程日志：
> - [2026-12-08 R20 四合一优化与压测日志](./docs/2026-12-08-r20-4in1-optimization.md)
> - [2026-12-06 多卡三级缓存池、原生 QSA MQA 与 128K 调优日志](./docs/2026-12-06-multi-card-cache-pool-and-128k-tuning.md)

---

## 1. 实测性能总览（单卡 K100AI `TP=1`, 128K 上下文）

测试口径：4 组长上下文提示（约 1K tokens/条），`200` output tokens，`temperature=0.0`，`enable_thinking=False`，流式 SSE。

| 并发数 (`C`) | R19 E2E 吞吐 | R20 E2E 吞吐 | E2E 变化 | R19 Decode 聚合 / 单路 | R20 Decode 聚合 / 单路 | R19 TTFT | R20 TTFT |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 62.9 tok/s | **63.5 tok/s** | +1.0% | 69.0 / 69.0 tok/s | **69.1 / 69.1 tok/s** | 294 ms | **269 ms** (-8.5%) |
| **4** | 132.0 tok/s | **132.3 tok/s** | +0.2% | 142.3 / 35.6 tok/s | **148.2 / 37.0 tok/s** (+4.1%) | 250 ms | 528 ms |
| **8** | 114.1 tok/s | **173.4 tok/s** | **+52.0%** | 194.2 / 24.3 tok/s | 184.7 / 23.1 tok/s | 1,453 ms | **605 ms** (-58.4%) |
| **16** | 270.8 tok/s | **275.2 tok/s** | +1.6% | 285.2 / 17.8 tok/s | **290.6 / 18.2 tok/s** (+1.9%) | 647 ms | 664 ms |
| **24** | 328.2 tok/s | **347.2 tok/s** | **+5.8%** | 353.9 / 14.7 tok/s | **359.9 / 15.0 tok/s** (+1.7%) | 1,119 ms | **546 ms** (-51.2%) |

### 核心算子微基准（K100AI `gfx928`）

| 算子 | 基线 | R20 原生 HIP 核 | 加速比 | 精度校验 |
| :--- | :---: | :---: | :---: | :---: |
| `hc_mix` (`M=1 / 4 / 8`) | 27.7 / 48.1 / 81.7 μs | **20.3 / 34.6 / 55.7 μs** | **1.37× / 1.39× / 1.47×** | `cos = 0.999999` |
| `lm_head` INT8 (`248K×2048`, `M=1 / 4 / 8`) | 1.84 / 1.59 / 1.60 ms | **0.67 / 0.70 / 1.33 ms** | **2.75× / 2.29× / 1.20×** | 动态 per-token INT8 |
| `qsa_mqa_decode` (10 层 @ 1M ctx) | 43.337 ms (PyTorch) | **0.075 ms** | **578×** | `max_diff = 3e-6` |
| `mamba_state_scatter` (uint4 persistent) | Triton baseline | `gfx928_mamba_scatter_v2.so` | **2.8×–5.2×** | Bit-exact |
| Per-Row INT8 PLE Table (`160M×128`) | 38.15 GiB BF16 | **19.37 GiB INT8+Scale** | **内存 -49.2% / 加载 2.37×** | `cos = 0.999977–0.999986` |

---

## 2. 仓库目录结构

```text
k100ai-sglang-qwen4-35b/
├── README.md                              # 本文档（含从 0 开始完整复现教程）
├── AGENTS.md                              # AI Agent 机器可执行部署契约
├── LICENSE                                # Apache-2.0
├── docs/
│   ├── 2026-12-08-r20-4in1-optimization.md
│   └── 2026-12-06-multi-card-cache-pool-and-128k-tuning.md
├── kernels/                               # 14 个海光 gfx928 原生 HIP 核函数源码
│   ├── gfx928_int8_moe.hip                # Wave64 sdot4 INT8 MoE（无原子、HIP Graph 安全）
│   ├── gfx928_int8_moe_v2.hip             # Expert-Grouped INT8 MoE
│   ├── gfx928_int8_moe_v3.hip             # LDS + 8-tok + 4-row Wave64 INT8 MoE
│   ├── gfx928_w8a16_mmac_v3.hip           # K64 int4 W8A16 MMAC 线性层与融合 HC Mix
│   ├── gfx928_int8_linear.hip             # INT8 sdot4 Linear & lm_head (248K×2048)
│   ├── gfx928_bf16_gemv.hip               # 小批量 BF16 GEMV (M<=8)
│   ├── gfx928_hc_fused.hip                # Fused HyperConnection (M<=8)
│   ├── gfx928_hc_v2.hip                   # M=1..64 BF16 HyperConnection v2
│   ├── gfx928_hc_sw16_r20.hip             # [R20] 16-lane sub-warp INT8 sdot4 HC Mix
│   ├── gfx928_gdn_conv.hip                # Gated DeltaNet Conv1D 原生核
│   ├── gfx928_gdn_conv_v2.hip             # GDN Conv1D + Fused Proj 核
│   ├── gfx928_gdn_verify.hip              # [R16] GDN Speculative Verify 原生核
│   ├── gfx928_mamba_scatter_v2.hip        # [R18] Persistent uint4 Mamba State Scatter
│   └── gfx928_int8_kv.hip                 # [R16] QSA MQA Decode + INT8 KV 核
├── patches/sglang/                        # SGLang 0.5.22 / HCU Adapter 只读挂载补丁
│   ├── w8a8_int8_r15.py                   # MoE 路由至 gfx928_int8_moe(_v2/_v3) + MTP 适配
│   ├── unquant_r15.py                     # 稠密层路由至 W8A16 MMAC v3 / INT8 Linear / BF16 GEMV
│   ├── hyperconnection_r20.py             # [R20] HC 路由至 gfx928_hc_sw16_r20 / w8a16_v3 / hc_v2
│   ├── logits_processor_r9.py             # lm_head 动态量化 INT8 sdot4 (M<=8)
│   ├── triton_gdn_fused_proj_r12.py       # GDN 融合投影挂载 gfx928_gdn_conv_v2.so
│   ├── gdn_triton_r17.py                  # [R17] GDN Conv + GDN Verify 挂载
│   ├── mamba_state_scatter_triton_r18.py  # [R18] Mamba Scatter v2 挂载
│   ├── template_manager_r17.py            # [R17] 多模态/对话模板兼容修复
│   ├── sparse_attn.py                     # QSA 限制 bn<=32 修复 >=8K 时 64 KiB LDS 溢出
│   ├── mqa_gfx928.py                      # [R16] QSA MQA 原生核入口
│   ├── gfx928_int8_kv_reg.py              # [R16] gfx928_int8_kv 扩展注册模块
│   ├── hcu_ple_shm_r20.py                 # [R20] 跨卡共享 Per-Row INT8 PLE 加载与 UVA 映射
│   ├── hcu_qwen4_exp_r20.py               # [R20] 跳过预量化 INT8 PLE 分片覆写（2.37× 加速加载）
│   ├── qwen4_exp_r20.py                   # [R20] Qwen4 模型层预量化 INT8 PLE 保护
│   ├── kvcacheio_gfx928.py                # [R16] 跨卡 L3 File HiCache KV IO 适配
│   └── eagle_worker_v2_r19.py             # [R19] QSA MTP Index Sharing（Adaptive 安全）
├── configs/
│   ├── qwen4-35b-int8-tp1.yaml            # HCU launch config 覆盖
│   ├── adaptive_mtp_k100ai_r20.json       # [R20] K100AI 自适应 MTP 分档（修复 BS=8 凹陷）
│   └── moe_configs/*.json                 # K100_AI Triton INT8 W8A8 MoE 调优表
└── scripts/
    ├── quantize_qwen4_w8a8_int8.py        # Step 2: 离线 Experts-Only INT8 权重量化
    ├── quantize_ple_int8.py               # Step 3: 离线 GPU 逐行 INT8 PLE 共享表量化
    ├── build_kernels.py                   # Step 4: 一键编译全部 14 个 gfx928 HIP 核函数
    └── launch_sglang_r20.sh               # Step 5: 一键启动单卡 TP=1 R20 推理服务
```

---

## 3. 从 0 开始完整复现教程

### Step 0：硬件与基础环境准备

1. **硬件要求**
   - **加速卡**：至少 1 张海光 K100AI（`gfx928`, 64GB HBM）。
   - **宿主机内存**：单卡建议空闲内存 **≥ 32 GB**（共享 INT8 PLE 仅占 `19.37 GiB`，且多卡复用同一份 `/dev/shm`，8 卡也仅需 1 份 `19.37 GiB`）。
   - **宿主机 `/dev/shm` 容量**：建议 ≥ 64 GB（若启用跨卡 80 GB L3 KV 缓存池，建议 ≥ 128 GB）：
     ```bash
     # 检查当前 /dev/shm 大小
     df -h /dev/shm
     # 如不足可按需扩容（需 root 权限，示例扩至 128G）
     mount -o remount,size=128G /dev/shm
     ```
2. **宿主机驱动与镜像**
   - 已安装海光驱动与 HyHAL（确认 `/dev/kfd`、`/dev/mkfd`、`/dev/dri` 及 `/opt/hyhal` 存在）。
   - 准备 **DTK 26.10 + PyTorch 2.13 + Triton 3.7 + SGLang 0.5.22** 容器镜像（下称 `$SGLANG_IMAGE`）：
     ```bash
     export SGLANG_IMAGE="harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b075-20261203-2255"
     ```

---

### Step 1：获取代码并准备原始模型权重

```bash
git clone git@github.com:DocPang/k100ai-sglang-qwen4-35b.git
cd k100ai-sglang-qwen4-35b
export WORK_DIR="$(pwd)"
```

将原始 BF16 `Qwen4-35B-A3B` 权重下载或放置在宿主机目录（例如 `/data/models/Qwen4-35B-A3B`）。

---

### Step 2：离线量化 Experts-Only W8A8 INT8 权重

仅将 80 个路由 MoE 3D 专家张量量化为 per-channel INT8，其余 160 个小稠密层保留 BF16（显存占用约 `36.8 GB`，为 KV Cache 留出充足 HBM）：

```bash
docker run --rm --ipc=host \
  -v "${WORK_DIR}:/work" \
  -v /data/models:/data/models \
  "${SGLANG_IMAGE}" \
  python3 /work/scripts/quantize_qwen4_w8a8_int8.py \
    --src /data/models/Qwen4-35B-A3B \
    --dst /data/models/Qwen4-35B-A3B-EXPERTS-INT8
```

---

### Step 3：离线生成共享 Per-Row INT8 PLE 表（约 60 秒）

将 `38.15 GiB` BF16 PLE 嵌入表（`160,003,584 × 128`）在 GPU 上逐行量化为 `19.07 GiB` INT8 + `305 MiB` BF16 scale，并写入 `/dev/shm/qwen4_ple_int8_shared` 供所有卡共享：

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

> 预期输出：`Verify row 0: cos=0.99998x`，`/dev/shm/qwen4_ple_int8_shared` 下生成 `ple_int8_160003584_128.bin`（19.07 GiB）与 `ple_scale_160003584_bf16.bin`（305 MiB）。
> 若宿主机重启，重新执行本步骤即可恢复 `/dev/shm` 共享表（约 1 分钟）。

---

### Step 4：一键编译全部 14 个 `gfx928` 原生 HIP 核函数（约 2 分钟）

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

编译完成后会在 `${WORK_DIR}/ext_build*` 下生成全部 14 个 `.so` 文件。

---

### Step 5：启动单卡 `TP=1` R20 推理服务

```bash
GPU_ID=0 PORT=18420 \
MODEL_DIR=/data/models/Qwen4-35B-A3B-EXPERTS-INT8 \
WORK_DIR="${WORK_DIR}" \
SGLANG_IMAGE="${SGLANG_IMAGE}" \
bash scripts/launch_sglang_r20.sh
```

常用环境变量覆盖：
- `CTX=131072`：上下文长度（默认 `131072`）
- `MAMBA_RATIO=0.80`：Mamba 内存占比（默认 `0.80`，支持 `max_running_requests=27` 且单卡 HBM KV 达 `679,936` tokens）
- `SERVED_NAME=qwen4-35b-a3b`：OpenAI 兼容接口对外模型名

首次启动包含约 `25s` 权重加载与约 `3 min` CUDA Graph 捕获（`bs = 1, 2, 4, 8, 12, 16, 24`）。查看启动日志：

```bash
docker logs -f qwen4-35b-r20-hcu0
```

---

### Step 6：（可选）多卡水平扩展（`4×TP=1` / `8×TP=1` + 三级缓存池）

由于 K100AI 跨卡 P2P 带宽有限，多卡场景强烈推荐 **`N×TP=1` + `sglang_router`** 而非 `TP=4/TP=8`：所有卡共享同一份 `19.37 GiB` `/dev/shm/qwen4_ple_int8_shared` 与同一份 `/dev/shm/qwen4_kv_l3` 跨卡 L3 KV 缓存池（实测跨卡 L3 缓存命中率 **99.0%**）。

1. **依次启动 4 张单卡实例（GPU 0–3，端口 `18420–18423`）**：
   ```bash
   for i in 0 1 2 3; do
     GPU_ID=$i PORT=$((18420 + i)) \
     MODEL_DIR=/data/models/Qwen4-35B-A3B-EXPERTS-INT8 \
     WORK_DIR="${WORK_DIR}" \
     SGLANG_IMAGE="${SGLANG_IMAGE}" \
     bash scripts/launch_sglang_r20.sh
   done
   ```

2. **启动 `sglang_router` 做前缀感知负载均衡（示例端口 `:18430`）**：
   ```bash
   SCHEME="http"
   docker run -d --name qwen4-35b-router --network=host \
     "${SGLANG_IMAGE}" \
     python3 -m sglang_router.launch_router \
       --worker-urls ${SCHEME}://127.0.0.1:18420 ${SCHEME}://127.0.0.1:18421 ${SCHEME}://127.0.0.1:18422 ${SCHEME}://127.0.0.1:18423 \
       --policy cache_aware \
       --balance-abs-threshold 2 --balance-rel-threshold 1.1 \
       --host 0.0.0.0 --port 18430
   ```

---

### Step 7：验证加载与性能复测

1. **检查日志关键行**（确认 R20 全部算子与特性已激活）：
   ```text
   [R14] Loaded LDS+8tok+4row MoE v3 gfx928_int8_moe_v3.so
   [R15] Loaded K64 int4 W8A16 MMAC fused HC mix
   [R18] Loaded gfx928_mamba_scatter_v2.so (2.8x-5.2x persistent uint4)
   [R20] Loaded 16-lane sub-warp INT8 sdot4 HC mix gfx928_hc_sw16_r20.so (1.37x-1.47x)
   [R20] Loaded shared INT8 PLE table: /dev/shm/qwen4_ple_int8_shared/ple_int8_160003584_128.bin (19.07 GiB vs 38.15 GiB BF16)
   Load weight end. elapsed=25.37 s, type=Qwen4ExpForConditionalGeneration
   max_running_requests is capped to 27 by the mamba state cache (max_mamba_cache_size=82, 3 state slots per request)
   KV Cache is allocated. dtype: torch.float8_e4m3fn, #tokens: 679936
   ```

2. **使用 OpenAI Python SDK 验证流式推理**：
   ```python
   from openai import OpenAI

   client = OpenAI(base_url="http:" + "//127.0.0.1:18420/v1", api_key="EMPTY")
   stream = client.chat.completions.create(
       model="qwen4-35b-a3b",
       messages=[{"role": "user", "content": "请用三点说明稀疏混合专家模型（MoE）在推理阶段的显存与带宽瓶颈。"}],
       max_tokens=200,
       temperature=0.0,
       stream=True,
   )
   for chunk in stream:
       print(chunk.choices[0].delta.content or "", end="", flush=True)
   ```

3. **并发吞吐压测**：
   ```bash
   python3 benchmarks/bench_knee_sweep.py --port 18420 --model qwen4-35b-a3b
   ```

---

## 4. 关键避坑与已验证的 Dead Ends

1. **禁止全量 W8A8（不要量化 160 个小稠密层）**：K100AI 上 `sgl_kernel.int8_scaled_mm` 在 `M=1..4` 比 BF16 慢 7.4×；必须采用 **Experts-Only INT8** + 原生 `gfx928_w8a16_mmac_v3` / `gfx928_int8_linear`。
2. **禁止 W4A8 MoE**：在 `gfx928` 上反量化解包开销抵消带宽收益，且存在精度回退。
3. **必须挂载 `hcu_qwen4_exp_r20.py` 与 `hcu_ple_shm_r20.py` 配套使用**：原版 `hcu_sglang/models/qwen/qwen4_exp.py` 在 `load_weights` 时会将 BF16 PLE 分片直接 `copy_` 写入 INT8 mmap，导致绝对值 `< 1.0` 的权重被截断为 `0/±1`；挂载 `hcu_qwen4_exp_r20.py` 跳过预量化分片写入后即可彻底避免并提速加载 2.37×。
4. **不要使用 `--mamba-radix-cache-strategy no_buffer`**：QSA 压缩索引要求 `page_size=64`，`no_buffer` 会触发 `AssertionError: no_buffer only supports page_size=1`；应使用 `extra_buffer_lazy` + `SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1`（槽位 `5 → 3`）。
5. **必须挂载 `sparse_attn.py` 修复 QSA LDS 溢出**：原版在上下文 ≥ 8K 时会申请 `67,584 B` LDS 超过 K100AI 的 `65,536 B` 上限崩溃，本仓库补丁将 `bn` 限幅至 `<= 32`。
6. **必须保持 `HCU_FA_IMPL=triton`、`HCU_FUSED_MOE_IMPL=triton`、`HCU_CONV1D_IMPL=fork`、`HCU_AITER_AR=0`**：DTK 26.10 镜像内 `aiter` / `flash_attn` / `causal_conv1d` 缺少 `gfx928` ISA。

---

## 5. License

本项目基于 [Apache-2.0](./LICENSE) 协议开源。
