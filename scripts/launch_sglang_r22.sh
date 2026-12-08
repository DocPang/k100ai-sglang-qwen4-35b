#!/usr/bin/env bash
# Launch a single-card (TP=1) Qwen4-35B-A3B SGLang R22 server on Hygon K100AI (gfx928).
# Includes R22 Persistent FFN Monokernel (19->1, 240 persistent blocks) + MTP=0 Zero-Copy In-Place GDN State Update.
#
# Example:
#   GPU_ID=0 PORT=18420 MODEL_DIR=/data/models/Qwen4-35B-A3B-EXPERTS-INT8 \
#   WORK_DIR="$(pwd)" bash scripts/launch_sglang_r22.sh
#
# Optional env overrides:
#   SGLANG_IMAGE   Container image (DTK 26.10 + SGLang 0.5.22)
#   CTX            Context length (default: 131072; set 1048576 with MAMBA_RATIO=0.50 for 1M context)
#   MAMBA_RATIO    --mamba-full-memory-ratio (default: 0.80 -> max_running_requests=27, 679K KV)
#   PLE_INT8_DIR   Shared per-row INT8 PLE directory (default: /dev/shm/qwen4_ple_int8_shared)
#   KV_L3_DIR      Shared L3 HiCache directory (default: /dev/shm/qwen4_kv_l3)
#   SERVED_NAME    API model name (default: qwen4-35b-a3b)

set -euo pipefail

GPU_ID="${GPU_ID:-0}"
PORT="${PORT:-$((18420 + GPU_ID))}"
NAME="${CONTAINER_NAME:-qwen4-35b-r22-hcu${GPU_ID}}"
MODEL_DIR="${MODEL_DIR:-/data/models/Qwen4-35B-A3B-EXPERTS-INT8}"
WORK_DIR="${WORK_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SGLANG_IMAGE="${SGLANG_IMAGE:-harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b075-20261203-2255}"
CTX="${CTX:-131072}"
MAMBA_RATIO="${MAMBA_RATIO:-0.80}"
PLE_INT8_DIR="${PLE_INT8_DIR:-/dev/shm/qwen4_ple_int8_shared}"
KV_L3_DIR="${KV_L3_DIR:-/dev/shm/qwen4_kv_l3}"
SERVED_NAME="${SERVED_NAME:-qwen4-35b-a3b}"
HOST="${HOST:-0.0.0.0}"

mkdir -p "${KV_L3_DIR}" "${WORK_DIR}/cache"

if [[ ! -f "${PLE_INT8_DIR}/ple_int8_160003584_128.bin" ]]; then
  echo "[ERROR] Missing INT8 PLE table at ${PLE_INT8_DIR}/ple_int8_160003584_128.bin"
  echo "        Run scripts/quantize_ple_int8.py first."
  exit 1
fi

docker rm -f "${NAME}" 2>/dev/null || true

SP="/usr/local/lib/python3.12/site-packages"

docker run -d --name "${NAME}" \
  --network=host --ipc=host --shm-size=64g \
  --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
  --group-add video --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  -e HIP_VISIBLE_DEVICES="${GPU_ID}" -e CUDA_VISIBLE_DEVICES="${GPU_ID}" \
  -e PYTHONPATH="/work/patches/sglang:${PYTHONPATH:-}" \
  -e HCU_FA3_EMU=0 -e HCU_FA_IMPL=triton -e HCU_FUSED_MOE_IMPL=triton \
  -e HCU_CONV1D_IMPL=fork -e HCU_AITER_AR=0 \
  -e SGLANG_ENABLE_QWEN4_PLE_FUSION=1 \
  -e SGLANG_PLE_PIN_MEMORY=off \
  -e QWEN4_PLE_INT8_SHM_DIR="${PLE_INT8_DIR}" \
  -e QWEN4_GFX928_INT8_LINEAR=1 -e QWEN4_GFX928_BF16_GEMV=1 \
  -e QWEN4_GFX928_NATIVE_MOE=1 -e QWEN4_GFX928_NATIVE_MTP_MOE=1 \
  -e QWEN4_GFX928_INT8_LM_HEAD=1 -e QWEN4_GFX928_FUSED_HC=1 \
  -e QWEN4_GFX928_QSA_MQA=1 -e QWEN4_GFX928_GDN_VERIFY=1 \
  -e QWEN4_GFX928_FFN_MONO=1 \
  -e SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND=1 \
  -e SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1 \
  -e SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR="${KV_L3_DIR}" \
  -e SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE=85899345920 \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v "${MODEL_DIR}:/data/model:ro" \
  -v "${WORK_DIR}:/work" \
  -v "${WORK_DIR}/cache:/root/.cache" \
  -v "${PLE_INT8_DIR}:${PLE_INT8_DIR}" \
  -v "${KV_L3_DIR}:${KV_L3_DIR}" \
  -v "${WORK_DIR}/configs/qwen4-35b-int8-tp1.yaml:${SP}/hcu_sglang/launch_configs/qwen38-flash-next-bf16.yaml:ro" \
  -v "${WORK_DIR}/configs/qwen4-35b-int8-tp1.yaml:${SP}/hcu_sglang/launch_configs/qwen38-flash-next-channel-int8.yaml:ro" \
  -v "${WORK_DIR}/configs/moe_configs:${SP}/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_7_0:ro" \
  -v "${WORK_DIR}/patches/sglang/unquant_r15.py:${SP}/sglang/srt/layers/quantization/unquant.py:ro" \
  -v "${WORK_DIR}/patches/sglang/w8a8_int8_r21.py:${SP}/sglang/srt/layers/quantization/w8a8_int8.py:ro" \
  -v "${WORK_DIR}/patches/sglang/hyperconnection_r20.py:${SP}/sglang/srt/layers/hyperconnection.py:ro" \
  -v "${WORK_DIR}/patches/sglang/logits_processor_r9.py:${SP}/sglang/srt/layers/logits_processor.py:ro" \
  -v "${WORK_DIR}/patches/sglang/triton_gdn_fused_proj_r12.py:${SP}/sglang/kernels/ops/attention/triton_gdn_fused_proj.py:ro" \
  -v "${WORK_DIR}/patches/sglang/gdn_triton_r22.py:${SP}/sglang/srt/layers/attention/linear/kernels/gdn_triton.py:ro" \
  -v "${WORK_DIR}/patches/sglang/mamba_state_scatter_triton_r21.py:${SP}/sglang/kernels/ops/mamba/mamba_state_scatter_triton.py:ro" \
  -v "${WORK_DIR}/patches/sglang/template_manager_r17.py:${SP}/sglang/srt/parser/template_manager.py:ro" \
  -v "${WORK_DIR}/patches/sglang/sparse_attn.py:${SP}/sglang/srt/layers/attention/qsa/sparse_attn.py:ro" \
  -v "${WORK_DIR}/patches/sglang/mqa_gfx928.py:${SP}/sglang/srt/layers/attention/qsa/mqa.py:ro" \
  -v "${WORK_DIR}/patches/sglang/hcu_ple_shm_r20.py:${SP}/hcu_sglang/models/qwen/ple.py:ro" \
  -v "${WORK_DIR}/patches/sglang/hcu_qwen4_exp_r20.py:${SP}/hcu_sglang/models/qwen/qwen4_exp.py:ro" \
  -v "${WORK_DIR}/patches/sglang/qwen4_exp_r22.py:${SP}/sglang/srt/models/qwen4_exp.py:ro" \
  -v "${WORK_DIR}/patches/sglang/kvcacheio_gfx928.py:${SP}/sgl_kernel/kvcacheio.py:ro" \
  -v "${WORK_DIR}/patches/sglang/hcu_speculative_kda_r22.py:${SP}/hcu_sglang/speculative_kda.py:ro" \
  -v "${WORK_DIR}/patches/sglang/hcu_kda_backend_r22.py:${SP}/hcu_sglang/layers/attention/linear/kda_backend.py:ro" \
  -v "${WORK_DIR}/patches/sglang/spec_utils_r22.py:${SP}/sglang/srt/speculative/spec_utils.py:ro" \
  -v "${WORK_DIR}/patches/sglang/hybrid_linear_attn_backend_r22.py:${SP}/sglang/srt/layers/attention/hybrid_linear_attn_backend.py:ro" \
  -v "${WORK_DIR}/patches/sglang/eagle_worker_v2_r19.py:${SP}/sglang/srt/speculative/eagle_worker_v2.py:ro" \
  "${SGLANG_IMAGE}" \
  python3 -m sglang.launch_server \
    --model-path /data/model \
    --served-model-name "${SERVED_NAME}" \
    --tp-size 1 --host "${HOST}" --port "${PORT}" \
    --trust-remote-code --ple-offload-embedding \
    --attention-backend triton --mm-attention-backend sdpa --moe-runner-backend triton \
    --kv-cache-dtype fp8_e4m3 --speculative-draft-kv-cache-dtype fp8_e4m3 \
    --mamba-ssm-dtype bfloat16 --mamba-full-memory-ratio "${MAMBA_RATIO}" --mamba-radix-cache-strategy extra_buffer_lazy \
    --speculative-algorithm EAGLE --speculative-num-steps 3 \
    --speculative-eagle-topk 1 --speculative-num-draft-tokens 4 \
    --speculative-adaptive --speculative-adaptive-config /work/configs/adaptive_mtp_k100ai_r20.json \
    --enable-hierarchical-cache --hicache-ratio 1.0 --hicache-write-policy write_through_selective --hicache-storage-backend file \
    --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
    --enable-metrics \
    --mem-fraction-static 0.92 --context-length "${CTX}" --chunked-prefill-size 4096 \
    --cuda-graph-bs-decode 1 2 4 8 12 16 24 --cuda-graph-backend-prefill disabled

echo "[LAUNCHED] ${NAME} on GPU ${GPU_ID} (port ${PORT}, ctx=${CTX}, mamba_ratio=${MAMBA_RATIO})"
