# R23 工程日志：DFlash2 投机解码 + 无栅栏 GDN 前后算子融合 + QSA Ring16 (`block_size=8`)

> 日期：2026-12-08  
> 硬件：Hygon K100AI（`gfx928`, 64GB HBM, 120 CUs, Wave64）  
> 基线：R22（Adaptive MTP `3→1→0` + 20 原生 HIP 核）

## 1. 三条并行优化路线与消融结论

在测试卡 0–3 上同口径（`scripts/r23_eval_port.py`，128K ctx，`mamba_ratio=0.80`）完成全部单模块与组合评测，所有输出均通过算术与概念无损校验（`17 × 23 = 391`）：

| 场景 / 指标 | 卡 0：R22 基线 | 卡 1：DFlash2 单模块 (`bs=4`) | 卡 2：GDN 融合单模块 (`M<=32`) | 路线 3a：内置 Triton ReplaySSM | 卡 3：R23 组合 (`bs=4, M<=32`) | 卡 2：R23-Opt (`bs=4, M<=16`) | 卡 3：R23-BS8 (`bs=8, M<=16`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MATH C=1 (Thinking)** | 79.4 tok/s | 90.6 (+14.1%) | 81.2 (+2.3%) | 57.5 (-27.6%) | **93.7 (+18.0%)** | 93.3 (+17.5%) | **104.7 (+31.9%)** |
| **C=1 Decode / req** | 76.8 | 83.6 (+8.9%) | 69.9 | 51.5 (-32.9%) | **87.1 (+13.4%)** | 80.3–81.7 | 81.5 (+6.1%) |
| **C=4 Decode agg** | 184.6 | 184.6 (0.0%) | 175.3 | 129.7 (-29.7%) | **207.5 (+12.4%)** | **206.6 (+11.9%)** | 152.8 (-17.2%) |
| **C=8 Decode agg** | 203.0 | 258.7 (+27.4%) | 192.9 | 124.0 (-38.9%) | 254.3 (+25.3%) | **271.7–278.6 (+37.2%)** | 167.5 (-17.5%) |
| **C=16 Decode agg** | **321.2** | 283.0 (-11.9%) | 295.8 | 172.5 (-46.3%) | 260.4 | **302.7** | 288.1 |
| **C=24 Decode agg** | 387.5 | 392.3 (+1.2%) | 355.2 | 201.5 (-48.0%) | 389.7 (+0.6%) | 389.1–419.1 | **421.3 (+8.7%)** |
| **Draft 显存 / AL** | MTP 7.41 GB | **1.25 GB (-6.16 GB)** / 2.89 | MTP 7.41 GB | `ssm=0 GB`, cap=186 | **1.25 GB** / 2.86 | **1.25 GB** / 2.75 | **1.25 GB** / 4.4–5.8 |

## 2. 核心技术实现

### 2.1 DFlash2 适配 `gfx928`（`patches/sglang/r23_dflash2_*.py`）
- Draft 模型：`RadixArk/Qwen4-35B-A3B-Dflash2`（395M BF16，5 层 GQA，`target_layer_ids=[19,23,27,31,35]`，Draft 权重仅 `1.25 GB`，较原厂 MTP `7.41 GB` 净省 `6.16 GB`）。
- 解决 `gfx928` 五处兼容性障碍：
  1. `r23_combo_qwen4_exp.py`：实现 `set_dflash_layers_to_capture`，在 `_prepare_attn_stage` 后精确抓取单流 `[M, 2048]` aux hidden states 并返回 3-tuple。
  2. `r23_dflash2_hcu_qwen4_exp.py`：`around_model_forward` 透传 3-tuple `result[2]`。
  3. `r23_dflash2_model.py`：关闭 `_flashinfer_top_k` 回退原生 `torch.topk`（K100AI 实测 `B=3..24` 仅 `0.12–0.31 ms`）。
  4. `r23_dflash2_utils.py`：绕过 `HCU_PLATFORM_SEMANTICS=cuda` 触发的 FlashInfer JIT，直通内建 `is_hip()` Triton renorm 分支。
  5. Draft KV 实测须保持 `bf16`（无校准 scale 的 `fp8_e4m3` 会导致 5 层 Draft `AL` 退化）。

### 2.2 100% 无栅栏 GDN 前后融合核（`kernels/r23_gdnmono_gfx928.hip`）
- 彻底摒弃跨块 `grid_barrier`（规避与并发 `PLE prefetch` 流的栅栏竞争死锁），拆分为纯数据流无死锁融合核：
  - `gdn_pre_fused_qkvz_ba`：融合 per-token INT8 量化 + `in_proj_qkvz` (`12288×2048` sdot4) + `in_proj_ba` (`64×2048` BF16) + 零拷贝直接拆分写入 `mixed_qkv / z / b / a`。
  - `gdn_post_fused_norm_outproj_hc`：融合 `RMSNormGated(sigmoid)` + per-token INT8 量化 + `out_proj` (`2048×4096` sdot4) + `attn_hc_combine`。
- CUDAGraph 微基准（`gfx928`）：`M=1` **78.3 μs**、`M=4` **102.3 μs**、`M=8` **154.8 μs**、`M=16` **220.8 μs**（`cos = 0.99995–1.00000`）。
- 生产阈值收紧至 `QWEN4_GFX928_GDN_MONO_MAX_M=16`（`M>16` 自动回退 Tensile/MMAC GEMM），避免高并发 `C=16` 回退。

### 2.3 中英文与代码分场景实测（512 tok，`temperature=0`）

| 场景 | R22 MTP | R23 `bs=4` | R23 `bs=8` |
| :--- | :---: | :---: | :---: |
| **Python / HIP 代码** | 62.2 tok/s | **81.3 (+30.7%)** | 75.9 (`AL=5.80`) |
| **中文逻辑推理** | 71.6 tok/s | 92.2 (+28.8%) | **95.2 (+33.0%, `AL=4.40`)** |
| **中文技术问答** | 59.4 tok/s | **63.8 (+7.4%)** | 61.8 |
| **中文多轮对话** | 68.4 tok/s | **72.3 (+5.7%)** | 65.9 |
| **中文正式公文** | 65.2 tok/s | **67.9 (+4.1%)** | 49.6 |
| **English Tech** | 64.8 tok/s | **66.1 (+2.0%)** | 60.9 |
| **中文散文 / 创意** | **56.9 tok/s** | 54.1 (-4.9%) | 37.5 |

### 2.4 可选扩展：QSA Ring16 解锁 `block_size=8` 与原生 HIP ReplaySSM
- **QSA Ring16**（`r23_qsa_kv_pool.py` / `r23_qsa_metadata.py` / `r23_qsa_graph_metadata.py` / `r23_qwen_sparse_attn_backend.py`）：将 QSA pending key ring 步长从 `compress_ratio=4` 扩至 `16`，100% 无损解锁 `block_size=8`，单流 MATH 首次破百达 **104.7 tok/s**（适合纯推理专用卡；综合生产仍推荐 `bs=4`）。
- **原生 HIP ReplaySSM**（`kernels/r23_replayssm_gfx928.hip`, `L=8`）：8 步精度 `cos=0.999995–0.999996`，`B=16/24` 核内加速 `1.12× / 1.07×`，`B<=8` 反慢 `0.76–0.98×`；SGLang 内置 Triton `--enable-linear-replayssm-spec` 会绕过原生 HIP 验证核导致 `-28%~-48%` 回退，已排除。

## 3. 生产部署参数（卡 4–7 方案 B，`scripts/launch_prod_r23_4to7.sh`）
- `--mem-fraction-static 0.86 --mamba-full-memory-ratio 0.40 --context-length 1048576`
- `--speculative-algorithm DFLASH --speculative-dflash-block-size 4 --speculative-draft-kv-cache-dtype bf16`
- `--max-running-requests 16 --cuda-graph-bs-decode 1 2 4 8 12 16`
- 开启三层 HiCache（GPU **794,112 tokens** + Host L2 **794,176 tokens** + `/dev/shm` L3 **80 GiB**），图捕获后保留 **`2.28 GB`** 安全余量。
- 生产四卡路由（`:18434`）实测：单流 MATH **`93.0 tok/s`**，24 路并发突发 **`24/24 OK` / `342.2 tok/s agg`**。
