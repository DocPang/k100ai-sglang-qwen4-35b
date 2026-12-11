#!/bin/bash
# Production R35 + Bitmask launcher for Qwen4-35B-A3B-EXPERTS-INT8 + DFlash2 on Hygon K100AI (gfx928)
#
# Supports two profiles via PROFILE env var:
#   PROFILE=1m (default)       : --chunked-prefill-size 2048 --mem-fraction-static 0.81 (~1M single-card KV)
#   PROFILE=fast-prefill       : --chunked-prefill-size 4096 --mem-fraction-static 0.74 (~576K KV, peak 4K-32K prefill ~4.3K/3.9K tok/s)
#
# Usage:
#   ./scripts/launch_prod_r35_4to7.sh <card_id> [port]
#   PROFILE=fast-prefill ./scripts/launch_prod_r35_4to7.sh <card_id> [port]
set -euo pipefail

CARD="${1:?Usage: $0 <card_id> [port]}"
PORT="${2:-$((18420 + CARD))}"
PROFILE="${PROFILE:-1m}"
NAME="${CONTAINER_NAME:-qwen4-35b-r35-hcu${CARD}}"

case "${PROFILE}" in
  1m)
    MEM_FRAC="${MEM_FRAC:-0.81}"
    CHUNK_SIZE="${CHUNK_SIZE:-2048}"
    ;;
  fast-prefill)
    MEM_FRAC="${MEM_FRAC:-0.74}"
    CHUNK_SIZE="${CHUNK_SIZE:-4096}"
    ;;
  *)
    echo "Unsupported PROFILE=${PROFILE}. Use '1m' or 'fast-prefill'." >&2
    exit 1
    ;;
esac

REPO_DIR="${REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
MODEL_ROOT="${MODEL_ROOT:-/data/models}"
IMAGE="${SGLANG_IMAGE:-harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b075-20261203-2255}"
PLE_SHM_DIR="${PLE_SHM_DIR:-/dev/shm/qwen4_ple_int8_shared}"
KV_L3_DIR="${KV_L3_DIR:-/dev/shm/qwen4_kv_l3}"

mkdir -p "${PLE_SHM_DIR}" "${KV_L3_DIR}" "${REPO_DIR}/cache"

echo "[ROLLOUT-R35] Starting ${NAME} (card=${CARD}, port=${PORT}, profile=${PROFILE}, chunk=${CHUNK_SIZE}, mem_frac=${MEM_FRAC})..."
docker rm -f "${NAME}" 2>/dev/null || true

docker run -d --name "${NAME}" \
  --restart unless-stopped \
  --network=host --ipc=host --shm-size=64g \
  --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
  --group-add video --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  -e HIP_VISIBLE_DEVICES="${CARD}" -e CUDA_VISIBLE_DEVICES="${CARD}" \
  -e HCU_FA3_EMU=0 -e HCU_FA_IMPL=triton -e HCU_FUSED_MOE_IMPL=triton \
  -e HCU_CONV1D_IMPL=fork -e HCU_AITER_AR=0 \
  -e SGLANG_ENABLE_QWEN4_PLE_FUSION=1 \
  -e SGLANG_PLE_PIN_MEMORY=off \
  -e SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 \
  -e QWEN4_PLE_INT8_SHM_DIR="${PLE_SHM_DIR}" \
  -e SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR="${KV_L3_DIR}" \
  -e SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE=85899345920 \
  -e QWEN4_GFX928_INT8_LINEAR=1 -e QWEN4_GFX928_BF16_GEMV=1 \
  -e QWEN4_GFX928_NATIVE_MOE=1 -e QWEN4_GFX928_NATIVE_MTP_MOE=1 \
  -e QWEN4_GFX928_INT8_LM_HEAD=1 -e QWEN4_GFX928_FUSED_HC=1 \
  -e QWEN4_GFX928_QSA_MQA=1 -e QWEN4_GFX928_GDN_VERIFY=1 \
  -e QWEN4_GFX928_GDN_MONO=1 -e QWEN4_GFX928_GDN_MONO_MAX_M=16 \
  -e SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1 \
  -e SGLANG_GDN_CHUNK_H_BV=64 -e SGLANG_GDN_CHUNK_H_NUM_WARPS=4 -e SGLANG_GDN_CHUNK_H_NUM_STAGES=2 \
  -v /opt/hyhal:/opt/hyhal \
  -v "${MODEL_ROOT}:/data/models" \
  -v "${REPO_DIR}:/work" \
  -v "${REPO_DIR}/cache:/root/.cache" \
  -v "${PLE_SHM_DIR}:${PLE_SHM_DIR}" \
  -v "${KV_L3_DIR}:${KV_L3_DIR}" \
  -v "${REPO_DIR}/configs/qwen4-35b-int8-tp1.yaml:/usr/local/lib/python3.12/site-packages/hcu_sglang/launch_configs/qwen38-flash-next-bf16.yaml" \
  -v "${REPO_DIR}/configs/qwen4-35b-int8-tp1.yaml:/usr/local/lib/python3.12/site-packages/hcu_sglang/launch_configs/qwen38-flash-next-channel-int8.yaml" \
  -v "${REPO_DIR}/configs/moe_configs_r26:/usr/local/lib/python3.12/site-packages/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_7_0" \
  -v "${REPO_DIR}/patches/sglang/unquant_r15.py:/usr/local/lib/python3.12/site-packages/sglang/srt/layers/quantization/unquant.py" \
  -v "${REPO_DIR}/patches/sglang/bitmask_ops_gfx928.py:/usr/local/lib/python3.12/site-packages/sglang/kernels/ops/grammar/bitmask_ops.py" \
  -v "${REPO_DIR}/patches/sglang/w8a8_int8_r24.py:/usr/local/lib/python3.12/site-packages/sglang/srt/layers/quantization/w8a8_int8.py" \
  -v "${REPO_DIR}/patches/sglang/hyperconnection_r29.py:/usr/local/lib/python3.12/site-packages/sglang/srt/layers/hyperconnection.py" \
  -v "${REPO_DIR}/patches/sglang/logits_processor_r9.py:/usr/local/lib/python3.12/site-packages/sglang/srt/layers/logits_processor.py" \
  -v "${REPO_DIR}/patches/sglang/triton_gdn_fused_proj_r12.py:/usr/local/lib/python3.12/site-packages/sglang/kernels/ops/attention/triton_gdn_fused_proj.py" \
  -v "${REPO_DIR}/patches/sglang/gdn_triton_r22.py:/usr/local/lib/python3.12/site-packages/sglang/srt/layers/attention/linear/kernels/gdn_triton.py" \
  -v "${REPO_DIR}/patches/sglang/mamba_state_scatter_triton_r21.py:/usr/local/lib/python3.12/site-packages/sglang/kernels/ops/mamba/mamba_state_scatter_triton.py" \
  -v "${REPO_DIR}/patches/sglang/template_manager_r17.py:/usr/local/lib/python3.12/site-packages/sglang/srt/parser/template_manager.py" \
  -v "${REPO_DIR}/patches/sglang/reasoning_parser_r34.py:/usr/local/lib/python3.12/site-packages/sglang/srt/parser/reasoning_parser.py" \
  -v "${REPO_DIR}/patches/sglang/serving_chat_r34.py:/usr/local/lib/python3.12/site-packages/sglang/srt/entrypoints/openai/serving_chat.py" \
  -v "${REPO_DIR}/patches/sglang/sparse_attn_r31.py:/usr/local/lib/python3.12/site-packages/sglang/srt/layers/attention/qsa/sparse_attn.py" \
  -v "${REPO_DIR}/patches/sglang/qsa_indexer_r35.py:/usr/local/lib/python3.12/site-packages/sglang/srt/layers/attention/qsa/qsa_indexer.py" \
  -v "${REPO_DIR}/patches/sglang/qsa_prefill_r32.py:/usr/local/lib/python3.12/site-packages/hcu_sglang/models/qwen/qsa_prefill.py" \
  -v "${REPO_DIR}/patches/sglang/qwen_sparse_attn_backend_r31.py:/usr/local/lib/python3.12/site-packages/sglang/srt/layers/attention/qwen_sparse_attn_backend.py" \
  -v "${REPO_DIR}/patches/sglang/alignment_r30.py:/usr/local/lib/python3.12/site-packages/hcu_sglang/layers/moe/alignment.py" \
  -v "${REPO_DIR}/patches/sglang/sgl_kernel_moe_r30.py:/usr/local/lib/python3.12/site-packages/sgl_kernel/moe.py" \
  -v "${REPO_DIR}/patches/sglang/causal_conv1d_r25.py:/usr/local/lib/python3.12/site-packages/sglang/srt/layers/attention/mamba/causal_conv1d.py" \
  -v "${REPO_DIR}/patches/sglang/chunk_o_r26.py:/usr/local/lib/python3.12/site-packages/sglang/kernels/ops/attention/fla/chunk_o.py" \
  -v "${REPO_DIR}/patches/sglang/wy_fast_r27.py:/usr/local/lib/python3.12/site-packages/sglang/kernels/ops/attention/fla/wy_fast.py" \
  -v "${REPO_DIR}/patches/sglang/mqa_gfx928_r35.py:/usr/local/lib/python3.12/site-packages/sglang/srt/layers/attention/qsa/mqa.py" \
  -v "${REPO_DIR}/patches/sglang/fast_topk_r35.py:/usr/local/lib/python3.12/site-packages/sglang/kernels/ops/attention/fast_topk.py" \
  -v "${REPO_DIR}/patches/sglang/hcu_ple_shm_r32.py:/usr/local/lib/python3.12/site-packages/hcu_sglang/models/qwen/ple.py" \
  -v "${REPO_DIR}/patches/sglang/r23_dflash2_hcu_qwen4_exp.py:/usr/local/lib/python3.12/site-packages/hcu_sglang/models/qwen/qwen4_exp.py" \
  -v "${REPO_DIR}/patches/sglang/r23_dflash2_utils.py:/usr/local/lib/python3.12/site-packages/sglang/srt/speculative/dflash_utils.py" \
  -v "${REPO_DIR}/patches/sglang/r23_dflash2_model.py:/usr/local/lib/python3.12/site-packages/sglang/srt/models/dflash.py" \
  -v "${REPO_DIR}/patches/sglang/r23_combo_qwen4_exp.py:/usr/local/lib/python3.12/site-packages/sglang/srt/models/qwen4_exp.py" \
  -v "${REPO_DIR}/patches/sglang/kvcacheio_gfx928.py:/usr/local/lib/python3.12/site-packages/sgl_kernel/kvcacheio.py" \
  -v "${REPO_DIR}/patches/sglang/hcu_speculative_kda_r22.py:/usr/local/lib/python3.12/site-packages/hcu_sglang/speculative_kda.py" \
  -v "${REPO_DIR}/patches/sglang/hcu_kda_backend_r22.py:/usr/local/lib/python3.12/site-packages/hcu_sglang/layers/attention/linear/kda_backend.py" \
  -v "${REPO_DIR}/patches/sglang/spec_utils_r22.py:/usr/local/lib/python3.12/site-packages/sglang/srt/speculative/spec_utils.py" \
  -v "${REPO_DIR}/patches/sglang/hybrid_linear_attn_backend_r22.py:/usr/local/lib/python3.12/site-packages/sglang/srt/layers/attention/hybrid_linear_attn_backend.py" \
  "${IMAGE}" \
  python3 -m sglang.launch_server \
    --model-path /data/models/Qwen4-35B-A3B-EXPERTS-INT8 \
    --served-model-name qwen4-35b-a3b \
    --tp-size 1 --host 127.0.0.1 --port "${PORT}" \
    --trust-remote-code --ple-offload-embedding \
    --attention-backend triton --mm-attention-backend sdpa --moe-runner-backend triton \
    --kv-cache-dtype fp8_e4m3 \
    --mamba-ssm-dtype bfloat16 --max-mamba-cache-size 24 --mamba-radix-cache-strategy extra_buffer_lazy \
    --speculative-algorithm DFLASH \
    --speculative-draft-model-path /data/models/Qwen4-35B-A3B-Dflash2 \
    --speculative-dflash-block-size 4 \
    --speculative-draft-kv-cache-dtype fp8_e4m3 \
    --speculative-draft-attention-backend triton \
    --speculative-use-block-verification \
    --enable-hierarchical-cache --hicache-ratio 1.0 --hicache-write-policy write_through_selective --hicache-storage-backend file \
    --reasoning-parser qwen4 --tool-call-parser qwen3_coder \
    --enable-metrics --watchdog-timeout 600 \
    --mem-fraction-static "${MEM_FRAC}" --context-length 1048576 --chunked-prefill-size "${CHUNK_SIZE}" \
    --max-running-requests 16 \
    --cuda-graph-bs-decode 1 2 4 8 --cuda-graph-backend-prefill disabled

echo "[ROLLOUT-R35] Container ${NAME} launched on 127.0.0.1:${PORT} (profile=${PROFILE})"
