#!/usr/bin/env bash
# Launch SGLang R15 Qwen4-35B-A3B on a single Hygon K100AI (gfx928, TP=1).
#
# Usage:
#   GPU_ID=0 PORT=18426 MODE=adaptive MODEL_DIR=/data/models/Qwen4-35B-A3B-EXPERTS-INT8 \
#     WORK_DIR=/data/k100ai-sglang-qwen4-35b bash scripts/launch_sglang_r15.sh
#
# Modes:
#   adaptive  - SGLang 0.5.22 native --speculative-adaptive (recommended for production:
#               MTP=1/3 at low concurrency, auto-disabled at BS>=16 for max throughput)
#   mtp3      - Static EAGLE MTP=3 (single-concurrency peak ~70.24 tok/s)
#   nomtp     - No speculative decoding (pure high-concurrency baseline, 398.69 tok/s @ B=24)

set -euo pipefail

GPU_ID="${GPU_ID:-0}"
PORT="${PORT:-18426}"
HOST="${HOST:-127.0.0.1}"
MODE="${MODE:-adaptive}"
SERVED_NAME="${SERVED_NAME:-qwen4-35b-a3b}"
CONTAINER_NAME="${CONTAINER_NAME:-qwen4-35b-sglang-hcu${GPU_ID}}"
MODEL_DIR="${MODEL_DIR:-/data/models/Qwen4-35B-A3B-EXPERTS-INT8}"
WORK_DIR="${WORK_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
SGLANG_IMAGE="${SGLANG_IMAGE:-harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b075-20261203-2255}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-65536}"
MEM_FRACTION="${MEM_FRACTION:-0.85}"

SITE_PKG="/usr/local/lib/python3.12/site-packages"

SPEC_ARGS=()
case "${MODE}" in
  adaptive)
    SPEC_ARGS=(
      --speculative-algorithm EAGLE
      --speculative-eagle-topk 1
      --speculative-adaptive
      --speculative-adaptive-config /work/configs/adaptive_mtp_k100ai.json
      --cuda-graph-bs-decode 1 2 4 8 16
    )
    ;;
  mtp3)
    SPEC_ARGS=(
      --speculative-algorithm EAGLE
      --speculative-num-steps 3
      --speculative-eagle-topk 1
      --speculative-num-draft-tokens 4
      --cuda-graph-bs-decode 1 2 4 8
    )
    ;;
  nomtp)
    SPEC_ARGS=(
      --cuda-graph-max-bs 32
    )
    ;;
  *)
    echo "Unknown MODE=${MODE}. Use adaptive | mtp3 | nomtp." >&2
    exit 1
    ;;
esac

mkdir -p "${WORK_DIR}/cache"

docker rm -f "${CONTAINER_NAME}" 2>/dev/null || true

docker run -d \
  --name "${CONTAINER_NAME}" \
  --restart unless-stopped \
  --network host --ipc=host --shm-size=16g \
  --device=/dev/kfd --device=/dev/dri --group-add video \
  --security-opt seccomp=unconfined \
  -e HIP_VISIBLE_DEVICES="${GPU_ID}" \
  -e CUDA_VISIBLE_DEVICES="${GPU_ID}" \
  -e HCU_FA3_EMU=0 \
  -e HCU_AITER_AR=0 \
  -e HCU_FA_IMPL=triton \
  -e HCU_FUSED_MOE_IMPL=triton \
  -e HCU_CONV1D_IMPL=fork \
  -e SGLANG_ENABLE_QWEN4_PLE_FUSION=1 \
  -e QWEN4_GFX928_NATIVE_MOE=1 \
  -e QWEN4_GFX928_NATIVE_MTP_MOE=1 \
  -e QWEN4_GFX928_INT8_LINEAR=1 \
  -e QWEN4_GFX928_INT8_LM_HEAD=1 \
  -e QWEN4_GFX928_BF16_GEMV=1 \
  -e QWEN4_GFX928_FUSED_HC=1 \
  -v "${MODEL_DIR}:${MODEL_DIR}:ro" \
  -v "${WORK_DIR}:/work" \
  -v "${WORK_DIR}/cache:/root/.cache" \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v "${WORK_DIR}/patches/sglang/w8a8_int8_r15.py:${SITE_PKG}/sglang/srt/layers/quantization/w8a8_int8.py:ro" \
  -v "${WORK_DIR}/patches/sglang/unquant_r15.py:${SITE_PKG}/sglang/srt/layers/quantization/unquant.py:ro" \
  -v "${WORK_DIR}/patches/sglang/hyperconnection_r15.py:${SITE_PKG}/sglang/srt/layers/hyperconnection.py:ro" \
  -v "${WORK_DIR}/patches/sglang/logits_processor_r9.py:${SITE_PKG}/sglang/srt/layers/logits_processor.py:ro" \
  -v "${WORK_DIR}/patches/sglang/gdn_triton_r10.py:${SITE_PKG}/sglang/srt/layers/attention/linear/kernels/gdn_triton.py:ro" \
  -v "${WORK_DIR}/patches/sglang/triton_gdn_fused_proj_r12.py:${SITE_PKG}/sglang/kernels/ops/attention/triton_gdn_fused_proj.py:ro" \
  -v "${WORK_DIR}/patches/sglang/sparse_attn.py:${SITE_PKG}/sglang/srt/layers/attention/qsa/sparse_attn.py:ro" \
  -v "${WORK_DIR}/configs/qwen4-35b-int8-tp1.yaml:${SITE_PKG}/hcu_sglang/launch_configs/qwen38-flash-next-channel-int8.yaml:ro" \
  -v "${WORK_DIR}/configs/qwen4-35b-int8-tp1.yaml:${SITE_PKG}/hcu_sglang/launch_configs/qwen38-flash-next-bf16.yaml:ro" \
  -v "${WORK_DIR}/configs/moe_configs:${SITE_PKG}/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_7_0:ro" \
  "${SGLANG_IMAGE}" \
  python3 -m sglang.launch_server \
    --model-path "${MODEL_DIR}" \
    --served-model-name "${SERVED_NAME}" \
    --tp-size 1 \
    --host "${HOST}" \
    --port "${PORT}" \
    --trust-remote-code \
    --ple-offload-embedding \
    --attention-backend triton \
    --mm-attention-backend sdpa \
    --moe-runner-backend triton \
    --mamba-ssm-dtype bfloat16 \
    --mamba-full-memory-ratio 0.5 \
    --reasoning-parser qwen3 \
    --mem-fraction-static "${MEM_FRACTION}" \
    --context-length "${CONTEXT_LENGTH}" \
    --cuda-graph-backend-prefill disabled \
    "${SPEC_ARGS[@]}"

echo "Started ${CONTAINER_NAME} (GPU=${GPU_ID}, ${HOST}:${PORT}, mode=${MODE})"
