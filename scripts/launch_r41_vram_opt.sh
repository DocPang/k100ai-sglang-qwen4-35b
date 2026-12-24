#!/bin/bash
# K100AI SGLang R37 — Fastest Speed + 3-Tier HiCache KV Offload (L1 GPU + L2 Host RAM + L3 /dev/shm)
# Usage: bash scripts/launch_r37_fast_hicache.sh [GPU_ID=0] [PORT=18420+GPU_ID] [DFLASH_BS=6]
set -euo pipefail

GPU_ID=${1:-0}
PORT=${2:-$((18420 + GPU_ID))}
BS=${3:-6}
INT8_DRAFT=${INT8_DRAFT:-1}

WORK_DIR="${QWEN4_WORK_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
PATCH_DIR="${WORK_DIR}/patches/sglang"
CONF_DIR="${WORK_DIR}/configs"
MODEL_DIR="${QWEN4_MODEL_DIR:-/data/models}"
IMAGE="${SGLANG_IMAGE:-harbor.sourcefind.cn:5443/hcu/admin/base/custom:sglang0.5.22-ubuntu22.04-dtk2610-py3.12-sf_b075-20261203-2255}"

NAME="qwen4-35b-r40-hcu${GPU_ID}"
KV_L3_DIR="${QWEN4_KV_L3_DIR:-/dev/shm/qwen4_kv_l3_r37_hcu${GPU_ID}}"
KV_L3_MAX_BYTES="${QWEN4_KV_L3_MAX_BYTES:-21474836480}" # 20 GiB default L3 cap per card
PLE_SHM_DIR="${QWEN4_PLE_INT8_SHM_DIR:-/dev/shm/qwen4_ple_int8_shared}"

docker rm -f "${NAME}" 2>/dev/null || true
mkdir -p "${KV_L3_DIR}" "${WORK_DIR}/cache"

docker run -d --name "${NAME}" --restart no \
  --network=host --ipc=host --shm-size=64g \
  --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
  --group-add video --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  -e HIP_VISIBLE_DEVICES="${GPU_ID}" -e CUDA_VISIBLE_DEVICES="${GPU_ID}" \
  -e HCU_FA3_EMU=0 -e HCU_FA_IMPL=triton -e HCU_FUSED_MOE_IMPL=triton \
  -e HCU_CONV1D_IMPL=fork -e HCU_AITER_AR=0 \
  -e SGLANG_ENABLE_QWEN4_PLE_FUSION=1 \
  -e SGLANG_PLE_PIN_MEMORY=off \
  -e SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 \
  -e SGLANG_GDN_CHUNK_H_BV=64 -e SGLANG_GDN_CHUNK_H_NUM_WARPS=4 -e SGLANG_GDN_CHUNK_H_NUM_STAGES=2 \
  -e QWEN4_PLE_INT8_SHM_DIR="${PLE_SHM_DIR}" \
  -e QWEN4_GFX928_INT8_LINEAR=1 -e QWEN4_GFX928_BF16_GEMV=1 \
  -e QWEN4_GFX928_NATIVE_MOE=1 -e QWEN4_GFX928_NATIVE_MTP_MOE=1 -e QWEN4_GFX928_MOE_V4=1 \
  -e QWEN4_GFX928_INT8_LM_HEAD=1 -e QWEN4_GFX928_BF16_LM_HEAD_R39=1 -e QWEN4_GFX928_FUSED_HC=1 -e QWEN4_GFX928_HC_R39=1 \
  -e QWEN4_GFX928_QSA_MQA=1 -e QWEN4_GFX928_GDN_VERIFY=1 \
  -e QWEN4_GFX928_GDN_MONO=1 -e QWEN4_GFX928_GDN_R39=1 -e QWEN4_GFX928_GDN_MONO_MAX_M=48 \
  -e QWEN4_DFLASH_INT8_LM_HEAD="${INT8_DRAFT}" \
  -e QWEN4_QSA_PENDING_RING_STRIDE=16 -e QWEN4_VL_MAX_CONCURRENCY=1 \
  -e QWEN4_VRAM_OPT_EMBED_I8=${QWEN4_VRAM_OPT_EMBED_I8:-0} \
  -e QWEN4_VRAM_OPT_UNQUANT_I8=${QWEN4_VRAM_OPT_UNQUANT_I8:-1} \
  -e QWEN4_VRAM_OPT_HC_I8=${QWEN4_VRAM_OPT_HC_I8:-1} \
  -e QWEN4_VRAM_OPT_LM_HEAD_I8=${QWEN4_VRAM_OPT_LM_HEAD_I8:-1} \
  -e QWEN4_DFLASH_COMPACT_RING_KV=${QWEN4_DFLASH_COMPACT_RING_KV:-1} \
  -e QWEN4_DFLASH_RING_CAP=${QWEN4_DFLASH_RING_CAP:-2560} \
  -e QWEN4_QSA_PREFILL_LOGITS_BUDGET_MB=${QWEN4_QSA_PREFILL_LOGITS_BUDGET_MB:-128} \
  -e SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1 \
  -e SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR="${KV_L3_DIR}" \
  -e SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE="${KV_L3_MAX_BYTES}" \
  -v /opt/hyhal:/opt/hyhal \
  -v "${MODEL_DIR}:/data/models" \
  -v "${WORK_DIR}:/work" \
  -v "${WORK_DIR}/cache:/root/.cache" \
  -v "${PLE_SHM_DIR}:${PLE_SHM_DIR}" \
  -v "${KV_L3_DIR}:${KV_L3_DIR}" \
  -v "${CONF_DIR}/qwen4-35b-int8-tp1.yaml:/usr/local/lib/python3.12/site-packages/hcu_sglang/launch_configs/qwen38-flash-next-bf16.yaml" \
  -v "${CONF_DIR}/qwen4-35b-int8-tp1.yaml:/usr/local/lib/python3.12/site-packages/hcu_sglang/launch_configs/qwen38-flash-next-channel-int8.yaml" \
  -v "${CONF_DIR}/moe_configs_r26:/usr/local/lib/python3.12/site-packages/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_7_0" \
  -v "${PATCH_DIR}/r37_unquant.py:/usr/local/lib/python3.12/site-packages/sglang/srt/layers/quantization/unquant.py" \
  -v "${PATCH_DIR}/bitmask_ops_gfx928.py:/usr/local/lib/python3.12/site-packages/sglang/srt/constrained/bitmask_ops.py" \
  -v "${PATCH_DIR}/bitmask_ops_gfx928.py:/usr/local/lib/python3.12/site-packages/sglang/kernels/ops/grammar/bitmask_ops.py" \
  -v "${PATCH_DIR}/w8a8_int8_r24.py:/usr/local/lib/python3.12/site-packages/sglang/srt/layers/quantization/w8a8_int8.py" \
  -v "${PATCH_DIR}/r37_hyperconnection.py:/usr/local/lib/python3.12/site-packages/sglang/srt/layers/hyperconnection.py" \
  -v "${PATCH_DIR}/logits_processor_r9.py:/usr/local/lib/python3.12/site-packages/sglang/srt/layers/logits_processor.py" \
  -v "${PATCH_DIR}/triton_gdn_fused_proj_r12.py:/usr/local/lib/python3.12/site-packages/sglang/kernels/ops/attention/triton_gdn_fused_proj.py" \
  -v "${PATCH_DIR}/r37_gdn_triton.py:/usr/local/lib/python3.12/site-packages/sglang/srt/layers/attention/linear/kernels/gdn_triton.py" \
  -v "${PATCH_DIR}/mamba_state_scatter_triton_r21.py:/usr/local/lib/python3.12/site-packages/sglang/kernels/ops/mamba/mamba_state_scatter_triton.py" \
  -v "${PATCH_DIR}/template_manager_r17.py:/usr/local/lib/python3.12/site-packages/sglang/srt/parser/template_manager.py" \
  -v "${PATCH_DIR}/reasoning_parser_r34.py:/usr/local/lib/python3.12/site-packages/sglang/srt/parser/reasoning_parser.py" \
  -v "${PATCH_DIR}/serving_chat_r37.py:/usr/local/lib/python3.12/site-packages/sglang/srt/entrypoints/openai/serving_chat.py" \
  -v "${PATCH_DIR}/protocol_r37.py:/usr/local/lib/python3.12/site-packages/sglang/srt/entrypoints/openai/protocol.py" \
  -v "${PATCH_DIR}/sparse_attn_r31.py:/usr/local/lib/python3.12/site-packages/sglang/srt/layers/attention/qsa/sparse_attn.py" \
  -v "${PATCH_DIR}/r41_qsa_indexer.py:/usr/local/lib/python3.12/site-packages/sglang/srt/layers/attention/qsa/qsa_indexer.py" \
  -v "${PATCH_DIR}/qsa_prefill_r32.py:/usr/local/lib/python3.12/site-packages/hcu_sglang/models/qwen/qsa_prefill.py" \
  -v "${PATCH_DIR}/r36_qwen_sparse_attn_backend.py:/usr/local/lib/python3.12/site-packages/sglang/srt/layers/attention/qwen_sparse_attn_backend.py" \
  -v "${PATCH_DIR}/r36_qsa_kv_pool.py:/usr/local/lib/python3.12/site-packages/sglang/srt/mem_cache/qsa_kv_pool.py" \
  -v "${PATCH_DIR}/r36_qsa_metadata.py:/usr/local/lib/python3.12/site-packages/sglang/srt/layers/attention/qsa/metadata.py" \
  -v "${PATCH_DIR}/r36_qsa_graph_metadata.py:/usr/local/lib/python3.12/site-packages/sglang/srt/layers/attention/qsa/graph_metadata.py" \
  -v "${PATCH_DIR}/alignment_r30.py:/usr/local/lib/python3.12/site-packages/hcu_sglang/layers/moe/alignment.py" \
  -v "${PATCH_DIR}/sgl_kernel_moe_r30.py:/usr/local/lib/python3.12/site-packages/sgl_kernel/moe.py" \
  -v "${PATCH_DIR}/causal_conv1d_r25.py:/usr/local/lib/python3.12/site-packages/sglang/srt/layers/attention/mamba/causal_conv1d.py" \
  -v "${PATCH_DIR}/chunk_o_r26.py:/usr/local/lib/python3.12/site-packages/sglang/kernels/ops/attention/fla/chunk_o.py" \
  -v "${PATCH_DIR}/wy_fast_r27.py:/usr/local/lib/python3.12/site-packages/sglang/kernels/ops/attention/fla/wy_fast.py" \
  -v "${PATCH_DIR}/r41_mqa_gfx928.py:/usr/local/lib/python3.12/site-packages/sglang/srt/layers/attention/qsa/mqa.py" \
  -v "${PATCH_DIR}/r41_pool_configurator.py:/usr/local/lib/python3.12/site-packages/sglang/srt/model_executor/pool_configurator.py" \
  -v "${PATCH_DIR}/r41_kv_cache_configurator.py:/usr/local/lib/python3.12/site-packages/sglang/srt/mem_cache/kv_cache_configurator.py" \
  -v "${PATCH_DIR}/r41_dflash_worker_v2.py:/usr/local/lib/python3.12/site-packages/sglang/srt/speculative/dflash_worker_v2.py" \
  -v "${PATCH_DIR}/fast_topk_r35.py:/usr/local/lib/python3.12/site-packages/sglang/kernels/ops/attention/fast_topk.py" \
  -v "${PATCH_DIR}/hcu_ple_shm_r32.py:/usr/local/lib/python3.12/site-packages/hcu_sglang/models/qwen/ple.py" \
  -v "${PATCH_DIR}/r23_dflash2_hcu_qwen4_exp.py:/usr/local/lib/python3.12/site-packages/hcu_sglang/models/qwen/qwen4_exp.py" \
  -v "${PATCH_DIR}/r23_dflash2_utils.py:/usr/local/lib/python3.12/site-packages/sglang/srt/speculative/dflash_utils.py" \
  -v "${PATCH_DIR}/r36_dflash2_model.py:/usr/local/lib/python3.12/site-packages/sglang/srt/models/dflash.py" \
  -v "${PATCH_DIR}/r23_combo_qwen4_exp.py:/usr/local/lib/python3.12/site-packages/sglang/srt/models/qwen4_exp.py" \
  -v "${PATCH_DIR}/kvcacheio_gfx928.py:/usr/local/lib/python3.12/site-packages/sgl_kernel/kvcacheio.py" \
  -v "${PATCH_DIR}/hcu_speculative_kda_r22.py:/usr/local/lib/python3.12/site-packages/hcu_sglang/speculative_kda.py" \
  -v "${PATCH_DIR}/hcu_kda_backend_r22.py:/usr/local/lib/python3.12/site-packages/hcu_sglang/layers/attention/linear/kda_backend.py" \
  -v "${PATCH_DIR}/spec_utils_r22.py:/usr/local/lib/python3.12/site-packages/sglang/srt/speculative/spec_utils.py" \
  -v "${PATCH_DIR}/hybrid_linear_attn_backend_r22.py:/usr/local/lib/python3.12/site-packages/sglang/srt/layers/attention/hybrid_linear_attn_backend.py" \
  "${IMAGE}" \
  python3 -m sglang.launch_server \
    --model-path /data/models/Qwen4-35B-A3B-EXPERTS-INT8 \
    --served-model-name qwen4-35b-a3b \
    --tp-size 1 --host 127.0.0.1 --port "${PORT}" \
    --trust-remote-code --ple-offload-embedding \
    --attention-backend triton --mm-attention-backend triton_attn --moe-runner-backend triton \
    --kv-cache-dtype fp8_e4m3 \
    --mamba-ssm-dtype bfloat16 --max-mamba-cache-size 24 --mamba-radix-cache-strategy extra_buffer_lazy \
    --speculative-algorithm DFLASH \
    --speculative-draft-model-path /data/models/Qwen4-35B-A3B-Dflash2 \
    --speculative-dflash-block-size "${BS}" \
    --speculative-draft-window-size ${DRAFT_WINDOW_SIZE:-2048} \
    --speculative-draft-kv-cache-dtype bf16 \
    --speculative-draft-attention-backend triton \
    --speculative-use-block-verification \
    --reasoning-parser qwen4 --tool-call-parser qwen3_coder \
    --enable-metrics --watchdog-timeout 600 \
    --enable-hierarchical-cache \
    --hicache-ratio 2.0 --hicache-write-policy write_through_selective --hicache-storage-backend file \
    --mem-fraction-static ${MEM_FRAC:-0.86} --context-length 1048576 --chunked-prefill-size 2048 \
    --max-running-requests 8 \
    --cuda-graph-bs-decode 1 2 4 8 --cuda-graph-backend-prefill disabled

echo "LAUNCHED R37-FAST-HICACHE: ${NAME} on GPU ${GPU_ID}, port ${PORT}, block_size=${BS}"
