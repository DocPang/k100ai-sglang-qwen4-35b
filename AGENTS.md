# AGENTS.md — Machine-Executable Specification for AI Coding Agents

This file is written specifically for autonomous AI coding agents (Gemini, Codex, Claude Code, OpenCode, etc.) tasked with building, deploying, verifying, debugging, or extending **K100AI SGLang R15 (`Qwen4-35B-A3B`)** on Hygon K100AI (`gfx928`).

Follow every contract below verbatim. Do not improvise around hardware invariants or previously falsified dead ends.

---

## 1. Hardware & Runtime Invariants

| Property | Exact Value / Rule |
| :--- | :--- |
| GPU Architecture | Hygon K100AI (`gfx928`), 64 GB HBM/card, 120 CUs, **Wave64**, **64 KiB (65,536 B) LDS**, measured HBM copy BW `728.9 GB/s` |
| Native Fast Instructions | INT8 `__builtin_amdgcn_sdot4`, matrix `__builtin_amdgcn_mmac_*`. **NO native FP8.** |
| Host Library Mount | **MANDATORY**: `-v /opt/hyhal:/opt/hyhal:ro` (provides `librocm_smi64.so.2`) |
| Base Container Stack | DTK 26.10 + HIP 7.2 + PyTorch 2.13 + Triton 3.7.0 + SGLang 0.5.22 |
| Missing ISA in Base Image | `aiter`, `flash_attn`, and `causal_conv1d` lack `gfx928` ISA binaries — never enable them |
| Model Topology (`Qwen4-35B-A3B`) | `hidden_size=2048`, `num_hidden_layers=40` (10 × [3 GDN + 1 QSA]), `hc_count=4`, `hc_lowrank=256`, `num_experts=256`, `topk=8`, `moe_intermediate_size=512`, `shared_expert_intermediate_size=512`, `ple_layer_ids=[2]`, `mtp.num_hidden_layers=1`, `vocab_size=248320` |
| Weight Format | **Experts-Only INT8** (`Qwen4-35B-A3B-EXPERTS-INT8`): 80 routed MoE 3D tensors in per-channel INT8; 160 small dense layers in BF16; 38.15 GB PLE offloaded to pinned host RAM via `--ple-offload-embedding` (~36.41 GB VRAM total) |

---

## 2. Exact Container Mount Contract

When launching SGLang 0.5.22 (`SITE_PKG=/usr/local/lib/python3.12/site-packages`), mount the repository root at `/work` and bind **all 10** overlay targets below read-only:

| Source (relative to repo root) | Container Destination | Purpose |
| :--- | :--- | :--- |
| `patches/sglang/w8a8_int8_r15.py` | `${SITE_PKG}/sglang/srt/layers/quantization/w8a8_int8.py` | Routes MoE (`1 <= M <= 32`) to `gfx928_int8_moe` / `v2` / `v3`; fixes MTP `RadixAttention` quantization tag |
| `patches/sglang/unquant_r15.py` | `${SITE_PKG}/sglang/srt/layers/quantization/unquant.py` | Routes dense linear ops to `gfx928_w8a16_mmac_v3`, `gfx928_int8_linear`, `gfx928_bf16_gemv` |
| `patches/sglang/hyperconnection_r15.py` | `${SITE_PKG}/sglang/srt/layers/hyperconnection.py` | Routes HC to `gfx928_hc_fused`, `gfx928_hc_v2` (M=1..64), `gfx928_w8a16_mmac_v3` |
| `patches/sglang/logits_processor_r9.py` | `${SITE_PKG}/sglang/srt/layers/logits_processor.py` | Quantizes `lm_head` (`248320×2048`) to INT8 `sdot4` on load |
| `patches/sglang/gdn_triton_r10.py` | `${SITE_PKG}/sglang/srt/layers/attention/linear/kernels/gdn_triton.py` | Loads `/work/ext_build_gdn_conv/gfx928_gdn_conv.so` |
| `patches/sglang/triton_gdn_fused_proj_r12.py` | `${SITE_PKG}/sglang/kernels/ops/attention/triton_gdn_fused_proj.py` | Loads `/work/ext_build_gdn_v2/gfx928_gdn_conv_v2.so` |
| `patches/sglang/sparse_attn.py` | `${SITE_PKG}/sglang/srt/layers/attention/qsa/sparse_attn.py` | Clamps `bn <= 32` to prevent `67,584 B > 65,536 B` LDS overflow at ctx >= 8K |
| `configs/qwen4-35b-int8-tp1.yaml` | `${SITE_PKG}/hcu_sglang/launch_configs/qwen38-flash-next-channel-int8.yaml` | HCU launch config override |
| `configs/qwen4-35b-int8-tp1.yaml` | `${SITE_PKG}/hcu_sglang/launch_configs/qwen38-flash-next-bf16.yaml` | HCU launch config override |
| `configs/moe_configs` | `${SITE_PKG}/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_7_0` | K100_AI Triton INT8 W8A8 MoE tuning tables (prefill `M > 32`) |

### Required Compiled `.so` Paths (created by `scripts/build_kernels.py`)
The Python overlays load extensions from these exact paths under `/work`:
- `/work/ext_build/gfx928_int8_moe.so`
- `/work/ext_build_moe_v2/gfx928_int8_moe_v2.so`
- `/work/ext_build_moe_v3/gfx928_int8_moe_v3.so`
- `/work/ext_build_w8a16_v3/gfx928_w8a16_mmac_v3.so`
- `/work/ext_build_int8_linear/gfx928_int8_linear.so`
- `/work/ext_build_bf16_gemv/gfx928_bf16_gemv.so`
- `/work/ext_build_hc/gfx928_hc_fused.so`
- `/work/ext_build_hc_v2/gfx928_hc_v2.so`
- `/work/ext_build_gdn_conv/gfx928_gdn_conv.so`
- `/work/ext_build_gdn_v2/gfx928_gdn_conv_v2.so`

---

## 3. Mandatory Environment Variables Contract

All 12 flags below MUST be set in the container environment:

```bash
HCU_FA3_EMU=0
HCU_AITER_AR=0
HCU_FA_IMPL=triton
HCU_FUSED_MOE_IMPL=triton
HCU_CONV1D_IMPL=fork
SGLANG_ENABLE_QWEN4_PLE_FUSION=1
QWEN4_GFX928_NATIVE_MOE=1
QWEN4_GFX928_NATIVE_MTP_MOE=1
QWEN4_GFX928_INT8_LINEAR=1
QWEN4_GFX928_INT8_LM_HEAD=1
QWEN4_GFX928_BF16_GEMV=1
QWEN4_GFX928_FUSED_HC=1
```

---

## 4. Deterministic Build, Launch & Verification Protocol

Execute steps strictly in order:

1. **Build all 10 HIP extensions** (inside container with `--offload-arch=gfx928`):
   ```bash
   python3 /work/scripts/build_kernels.py
   ```
   **Assert**: Exit code `0` and all 10 `.so` files exist at the paths in Section 2.
2. **Launch server**:
   ```bash
   GPU_ID=<id> PORT=<port> MODE=adaptive MODEL_DIR=<model_path> WORK_DIR=<repo_path> \
     bash scripts/launch_sglang_r15.sh
   ```
   - Use `MODE=adaptive` for mixed production traffic (`configs/adaptive_mtp_k100ai.json`: `BS 1..7 -> [1,3]`, `BS 8..15 -> [0,1,3]`, `BS >=16 -> [0]`).
   - Use `MODE=mtp3` for pure single-stream latency benchmarks.
   - Use `MODE=nomtp` for pure high-concurrency knee sweeps.
3. **Assert startup log invariants** (`docker logs <container>`):
   - Must contain: `[R14] Loaded LDS+8tok+4row MoE v3 gfx928_int8_moe_v3.so`
   - Must contain: `[R15] Loaded K64 int4 W8A16 MMAC fused HC mix`
   - Must contain: `[R14] Loaded bug-free M=1..64 BF16 HC v2 gfx928_hc_v2.so`
   - Must contain: `[R10] Loaded gfx928_gdn_conv.so in gdn_triton.py`
   - Must contain: `[QWEN4-GFX928] Quantized lm_head (248320, 2048) -> INT8 sdot4`
   - In `MODE=adaptive`, must contain: `Built adaptive runtime state steps=0` and `Built adaptive runtime state steps=3` (no `speculative_adaptive disabled` warning).
4. **Assert API & numerical correctness**:
   - `GET /v1/models` returns `200` with `qwen4-35b-a3b`.
   - Greedy (`temperature=0.0`) arithmetic JSON extraction test (`4800 - 1250`) must output valid JSON with `3550`.
5. **Performance regression thresholds (single K100AI `TP=1`)**:
   - `MODE=mtp3`, `B=1`: pure decode average `>= 68 tok/s` (reference: `70.24 tok/s`).
   - `MODE=nomtp`, `B=1`: `>= 50 tok/s` (reference: `51.51 tok/s`); `B=24`: `>= 385 tok/s` aggregate (reference: `398.69 tok/s`).

---

## 5. Strict Guardrails (Do-Not-Do / Known Dead Ends)

1. **NEVER quantize all 160 small dense layers to `sgl_kernel.int8_scaled_mm`**: On `gfx928`, `int8_scaled_mm` is ~7.4× slower than BF16 for `M=1..4`. Keep Experts-Only INT8 (`quantize_qwen4_w8a8_int8.py`) and rely on `gfx928_w8a16_mmac_v3` / `gfx928_int8_linear`.
2. **NEVER deploy W4A8 MoE on `gfx928`**: Dequant overhead negates HBM savings and degrades Chinese task quality.
3. **NEVER remove `patches/sglang/sparse_attn.py`**: Unpatched QSA allocates `67,584 B` LDS (`> 65,536 B` hardware limit) and crashes at context length `>= 8192`.
4. **NEVER allocate device memory (`hipMalloc`/`cudaMalloc`) inside HIP kernel launch paths**: Breaks `--cuda-graph-bs-decode` capture (`operation failed due to a previous error during capture`). Use pre-allocated buffers or static `__device__` scratch.
5. **NEVER assume Wave32 warp intrinsics**: `gfx928` is **Wave64**. Always use 64-lane reductions or explicit sub-warp widths (`__shfl_xor(..., 64)` / `16`) and avoid `0xffffffffu`-only assumptions when computing `ballot` over 64 lanes.
6. **NEVER enable `HCU_AITER_AR=1`, `HCU_FA_IMPL=flash_attn`, or `HCU_CONV1D_IMPL=causal_conv1d`**: Missing `gfx928` ISA in DTK 26.10 images.

---

## 6. Extension Hooks for Future R16+ Work

- **Adding a new `gfx928` kernel**: Place `.hip` source in `kernels/`, add one tuple to `TARGETS` in `scripts/build_kernels.py`, gate dispatch in `patches/sglang/*.py` behind an env var (`QWEN4_GFX928_*`), and verify both HIP Graph capture safety and greedy numerical parity (`cosine_sim >= 0.9995`).
- **Tuning adaptive MTP thresholds**: Edit `configs/adaptive_mtp_k100ai.json` (`candidate_steps`, `up_hysteresis`, `down_hysteresis`) without rebuilding any kernel.
