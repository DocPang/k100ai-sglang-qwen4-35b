#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <cstdint>
#include <cmath>

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    // Round to nearest even
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float wave64_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 32, 64));
    v = fmaxf(v, __shfl_xor(v, 16, 64));
    v = fmaxf(v, __shfl_xor(v, 8, 64));
    v = fmaxf(v, __shfl_xor(v, 4, 64));
    v = fmaxf(v, __shfl_xor(v, 2, 64));
    v = fmaxf(v, __shfl_xor(v, 1, 64));
    return v;
}

__device__ __forceinline__ float wave64_reduce_sum(float v) {
    v += __shfl_xor(v, 32, 64);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 8, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 1, 64);
    return v;
}

// ============================================================================
// 1. int8_kv_store: Quantize BF16 [N, H, 256] -> INT8 [slots, H, 256] + FP16 scale [slots, H]
// Grid: (N, 2 * H), Block: 64 (1 Wave64 per token-head, 4 elems/lane = 256)
// ============================================================================
template <typename LocT>
__global__ void int8_kv_store_kernel(
    const uint16_t* __restrict__ cache_k,
    const uint16_t* __restrict__ cache_v,
    const LocT* __restrict__ loc,
    int8_t* __restrict__ k_buf,
    int8_t* __restrict__ v_buf,
    __half* __restrict__ k_scale,
    __half* __restrict__ v_scale,
    int64_t k_s0, int64_t k_s1,
    int64_t v_s0, int64_t v_s1,
    int64_t buf_s0, int H, int64_t size_limit
) {
    const int tok = blockIdx.x;
    const int hy = blockIdx.y;
    const bool is_v = (hy >= H);
    const int head = is_v ? (hy - H) : hy;
    const int lane = threadIdx.x; // 0..63

    const int64_t slot = static_cast<int64_t>(loc[tok]);
    if (slot < 0 || slot >= size_limit) return;

    const uint16_t* src = is_v
        ? (cache_v + tok * v_s0 + head * v_s1 + lane * 4)
        : (cache_k + tok * k_s0 + head * k_s1 + lane * 4);

    // Load 4 BF16 values (64-bit aligned when head_dim=256)
    uint64_t packed_bf16 = *reinterpret_cast<const uint64_t*>(src);
    float f0 = bf16_to_f32(static_cast<uint16_t>(packed_bf16 & 0xFFFFu));
    float f1 = bf16_to_f32(static_cast<uint16_t>((packed_bf16 >> 16) & 0xFFFFu));
    float f2 = bf16_to_f32(static_cast<uint16_t>((packed_bf16 >> 32) & 0xFFFFu));
    float f3 = bf16_to_f32(static_cast<uint16_t>((packed_bf16 >> 48) & 0xFFFFu));

    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    amax = wave64_reduce_max(amax);

    float scale = fmaxf(amax * (1.0f / 127.0f), 1e-6f);
    float inv_scale = 1.0f / scale;

    int8_t q0 = static_cast<int8_t>(fminf(fmaxf(rintf(f0 * inv_scale), -127.0f), 127.0f));
    int8_t q1 = static_cast<int8_t>(fminf(fmaxf(rintf(f1 * inv_scale), -127.0f), 127.0f));
    int8_t q2 = static_cast<int8_t>(fminf(fmaxf(rintf(f2 * inv_scale), -127.0f), 127.0f));
    int8_t q3 = static_cast<int8_t>(fminf(fmaxf(rintf(f3 * inv_scale), -127.0f), 127.0f));

    uint32_t packed_i8 =
        (static_cast<uint32_t>(static_cast<uint8_t>(q0))) |
        (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
        (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
        (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);

    int8_t* dst = (is_v ? v_buf : k_buf) + slot * buf_s0 + static_cast<int64_t>(head) * 256 + lane * 4;
    *reinterpret_cast<uint32_t*>(dst) = packed_i8;

    if (lane == 0) {
        __half* s_dst = (is_v ? v_scale : k_scale) + slot * H + head;
        *s_dst = __float2half(scale);
    }
}

void int8_kv_store(
    torch::Tensor cache_k,
    torch::Tensor cache_v,
    torch::Tensor loc,
    torch::Tensor k_buf,
    torch::Tensor v_buf,
    torch::Tensor k_scale,
    torch::Tensor v_scale,
    int64_t size_limit
) {
    const int N = cache_k.size(0);
    if (N == 0) return;
    const int H = cache_k.size(1);
    dim3 grid(N, 2 * H);
    dim3 block(64);
    hipStream_t stream = at::hip::getCurrentHIPStream();
    if (loc.scalar_type() == at::kLong) {
        int8_kv_store_kernel<int64_t><<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(cache_k.data_ptr()),
            reinterpret_cast<const uint16_t*>(cache_v.data_ptr()),
            loc.data_ptr<int64_t>(),
            reinterpret_cast<int8_t*>(k_buf.data_ptr()),
            reinterpret_cast<int8_t*>(v_buf.data_ptr()),
            reinterpret_cast<__half*>(k_scale.data_ptr()),
            reinterpret_cast<__half*>(v_scale.data_ptr()),
            cache_k.stride(0), cache_k.stride(1),
            cache_v.stride(0), cache_v.stride(1),
            k_buf.stride(0), H, size_limit
        );
    } else {
        int8_kv_store_kernel<int32_t><<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(cache_k.data_ptr()),
            reinterpret_cast<const uint16_t*>(cache_v.data_ptr()),
            loc.data_ptr<int32_t>(),
            reinterpret_cast<int8_t*>(k_buf.data_ptr()),
            reinterpret_cast<int8_t*>(v_buf.data_ptr()),
            reinterpret_cast<__half*>(k_scale.data_ptr()),
            reinterpret_cast<__half*>(v_scale.data_ptr()),
            cache_k.stride(0), cache_k.stride(1),
            cache_v.stride(0), cache_v.stride(1),
            k_buf.stride(0), H, size_limit
        );
    }
}

// ============================================================================
// 2. int8_kv_gather_compact: Drop-in for qwen_sparse_kv_extraction_compact_triton
// Grid: (cdiv(pad_cols, 4), batch * H), Block: 64
// ============================================================================
template <bool ZERO_FILL>
__global__ void int8_kv_gather_compact_kernel(
    const int8_t* __restrict__ k_buf,
    const int8_t* __restrict__ v_buf,
    const __half* __restrict__ k_scale,
    const __half* __restrict__ v_scale,
    const int32_t* __restrict__ req_to_token,
    const int32_t* __restrict__ req_indices,
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ cu_k,
    uint16_t* __restrict__ out_k,
    uint16_t* __restrict__ out_v,
    int64_t req_stride,
    int64_t idx_stride,
    int64_t buf_s0,
    int H, int topk, int pad_cols
) {
    const int bh = blockIdx.y;
    const int b = bh / H;
    const int head = bh % H;
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;

    const int length = seq_lens[b];
    const int req = req_indices[b];
    const int pack_start = cu_k[b];
    const int valid_count = cu_k[b + 1] - pack_start;
    const int32_t* req_row = req_to_token + static_cast<int64_t>(req) * req_stride;
    const int32_t* idx_row = indices + static_cast<int64_t>(b) * idx_stride;

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int col = col_base + c;
        if (col >= pad_cols) break;

        const int pos = (col < topk) ? idx_row[col] : -1;
        const bool valid = (col < valid_count) && (pos >= 0) && (pos < length);

        const int64_t dst_off =
            static_cast<int64_t>(pack_start + col) * H * 256 +
            static_cast<int64_t>(head) * 256 + lane * 4;

        if (valid) {
            const int64_t slot = static_cast<int64_t>(req_row[pos]);
            const float ks = __half2float(k_scale[slot * H + head]);
            const float vs = __half2float(v_scale[slot * H + head]);
            const int64_t src_off = slot * buf_s0 + static_cast<int64_t>(head) * 256 + lane * 4;

            uint32_t pk = *reinterpret_cast<const uint32_t*>(k_buf + src_off);
            uint32_t pv = *reinterpret_cast<const uint32_t*>(v_buf + src_off);

            uint64_t ok =
                (static_cast<uint64_t>(f32_to_bf16(static_cast<float>(static_cast<int8_t>(pk & 0xFFu)) * ks))) |
                (static_cast<uint64_t>(f32_to_bf16(static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu)) * ks)) << 16) |
                (static_cast<uint64_t>(f32_to_bf16(static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu)) * ks)) << 32) |
                (static_cast<uint64_t>(f32_to_bf16(static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu)) * ks)) << 48);

            uint64_t ov =
                (static_cast<uint64_t>(f32_to_bf16(static_cast<float>(static_cast<int8_t>(pv & 0xFFu)) * vs))) |
                (static_cast<uint64_t>(f32_to_bf16(static_cast<float>(static_cast<int8_t>((pv >> 8) & 0xFFu)) * vs)) << 16) |
                (static_cast<uint64_t>(f32_to_bf16(static_cast<float>(static_cast<int8_t>((pv >> 16) & 0xFFu)) * vs)) << 32) |
                (static_cast<uint64_t>(f32_to_bf16(static_cast<float>(static_cast<int8_t>((pv >> 24) & 0xFFu)) * vs)) << 48);

            *reinterpret_cast<uint64_t*>(out_k + dst_off) = ok;
            *reinterpret_cast<uint64_t*>(out_v + dst_off) = ov;
        } else if (ZERO_FILL) {
            *reinterpret_cast<uint64_t*>(out_k + dst_off) = 0ull;
            *reinterpret_cast<uint64_t*>(out_v + dst_off) = 0ull;
        }
    }
}

void int8_kv_gather_compact(
    torch::Tensor k_buf,
    torch::Tensor v_buf,
    torch::Tensor k_scale,
    torch::Tensor v_scale,
    torch::Tensor req_to_token,
    torch::Tensor req_indices,
    torch::Tensor indices,
    torch::Tensor seq_lens,
    torch::Tensor cu_k,
    torch::Tensor out_k,
    torch::Tensor out_v,
    int batch,
    int topk,
    int zero_fill_cols
) {
    if (batch <= 0) return;
    const int H = k_buf.size(1);
    const int pad_cols = (zero_fill_cols > 0) ? zero_fill_cols : topk;
    dim3 grid((pad_cols + 3) / 4, batch * H);
    dim3 block(64);
    hipStream_t stream = at::hip::getCurrentHIPStream();
    if (zero_fill_cols > 0) {
        int8_kv_gather_compact_kernel<true><<<grid, block, 0, stream>>>(
            reinterpret_cast<const int8_t*>(k_buf.data_ptr()),
            reinterpret_cast<const int8_t*>(v_buf.data_ptr()),
            reinterpret_cast<const __half*>(k_scale.data_ptr()),
            reinterpret_cast<const __half*>(v_scale.data_ptr()),
            req_to_token.data_ptr<int32_t>(),
            req_indices.data_ptr<int32_t>(),
            indices.data_ptr<int32_t>(),
            seq_lens.data_ptr<int32_t>(),
            cu_k.data_ptr<int32_t>(),
            reinterpret_cast<uint16_t*>(out_k.data_ptr()),
            reinterpret_cast<uint16_t*>(out_v.data_ptr()),
            req_to_token.stride(0),
            indices.stride(0),
            k_buf.stride(0),
            H, topk, pad_cols
        );
    } else {
        int8_kv_gather_compact_kernel<false><<<grid, block, 0, stream>>>(
            reinterpret_cast<const int8_t*>(k_buf.data_ptr()),
            reinterpret_cast<const int8_t*>(v_buf.data_ptr()),
            reinterpret_cast<const __half*>(k_scale.data_ptr()),
            reinterpret_cast<const __half*>(v_scale.data_ptr()),
            req_to_token.data_ptr<int32_t>(),
            req_indices.data_ptr<int32_t>(),
            indices.data_ptr<int32_t>(),
            seq_lens.data_ptr<int32_t>(),
            cu_k.data_ptr<int32_t>(),
            reinterpret_cast<uint16_t*>(out_k.data_ptr()),
            reinterpret_cast<uint16_t*>(out_v.data_ptr()),
            req_to_token.stride(0),
            indices.stride(0),
            k_buf.stride(0),
            H, topk, pad_cols
        );
    }
}

// ============================================================================
// 3. int8_kv_pack_prefill: Drop-in for pack_qsa_prefill_kv
// Grid: (cdiv(max_k, 4), batch * H), Block: 64
// ============================================================================
__global__ void int8_kv_pack_prefill_kernel(
    const int8_t* __restrict__ k_buf,
    const int8_t* __restrict__ v_buf,
    const __half* __restrict__ k_scale,
    const __half* __restrict__ v_scale,
    const int32_t* __restrict__ req_to_token,
    const int32_t* __restrict__ req_indices,
    const int32_t* __restrict__ cu_k,
    uint16_t* __restrict__ packed_k,
    uint16_t* __restrict__ packed_v,
    int64_t req_stride,
    int64_t buf_s0,
    int H
) {
    const int bh = blockIdx.y;
    const int b = bh / H;
    const int head = bh % H;
    const int lane = threadIdx.x;
    const int col_base = blockIdx.x * 4;

    const int pack_start = cu_k[b];
    const int seq_len = cu_k[b + 1] - pack_start;
    if (col_base >= seq_len) return;

    const int req = req_indices[b];
    const int32_t* req_row = req_to_token + static_cast<int64_t>(req) * req_stride;

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int col = col_base + c;
        if (col >= seq_len) break;
        const int64_t slot = static_cast<int64_t>(req_row[col]);
        const float ks = __half2float(k_scale[slot * H + head]);
        const float vs = __half2float(v_scale[slot * H + head]);
        const int64_t src_off = slot * buf_s0 + static_cast<int64_t>(head) * 256 + lane * 4;
        const int64_t dst_off =
            static_cast<int64_t>(pack_start + col) * H * 256 +
            static_cast<int64_t>(head) * 256 + lane * 4;

        uint32_t pk = *reinterpret_cast<const uint32_t*>(k_buf + src_off);
        uint32_t pv = *reinterpret_cast<const uint32_t*>(v_buf + src_off);

        uint64_t ok =
            (static_cast<uint64_t>(f32_to_bf16(static_cast<float>(static_cast<int8_t>(pk & 0xFFu)) * ks))) |
            (static_cast<uint64_t>(f32_to_bf16(static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu)) * ks)) << 16) |
            (static_cast<uint64_t>(f32_to_bf16(static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu)) * ks)) << 32) |
            (static_cast<uint64_t>(f32_to_bf16(static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu)) * ks)) << 48);

        uint64_t ov =
            (static_cast<uint64_t>(f32_to_bf16(static_cast<float>(static_cast<int8_t>(pv & 0xFFu)) * vs))) |
            (static_cast<uint64_t>(f32_to_bf16(static_cast<float>(static_cast<int8_t>((pv >> 8) & 0xFFu)) * vs)) << 16) |
            (static_cast<uint64_t>(f32_to_bf16(static_cast<float>(static_cast<int8_t>((pv >> 16) & 0xFFu)) * vs)) << 32) |
            (static_cast<uint64_t>(f32_to_bf16(static_cast<float>(static_cast<int8_t>((pv >> 24) & 0xFFu)) * vs)) << 48);

        *reinterpret_cast<uint64_t*>(packed_k + dst_off) = ok;
        *reinterpret_cast<uint64_t*>(packed_v + dst_off) = ov;
    }
}

void int8_kv_pack_prefill(
    torch::Tensor k_buf,
    torch::Tensor v_buf,
    torch::Tensor k_scale,
    torch::Tensor v_scale,
    torch::Tensor req_to_token,
    torch::Tensor req_indices,
    torch::Tensor cu_k,
    torch::Tensor packed_k,
    torch::Tensor packed_v,
    int max_k
) {
    const int batch = req_indices.numel();
    if (batch <= 0 || max_k <= 0) return;
    const int H = k_buf.size(1);
    dim3 grid((max_k + 3) / 4, batch * H);
    dim3 block(64);
    hipStream_t stream = at::hip::getCurrentHIPStream();
    int8_kv_pack_prefill_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const int8_t*>(k_buf.data_ptr()),
        reinterpret_cast<const int8_t*>(v_buf.data_ptr()),
        reinterpret_cast<const __half*>(k_scale.data_ptr()),
        reinterpret_cast<const __half*>(v_scale.data_ptr()),
        req_to_token.data_ptr<int32_t>(),
        req_indices.data_ptr<int32_t>(),
        cu_k.data_ptr<int32_t>(),
        reinterpret_cast<uint16_t*>(packed_k.data_ptr()),
        reinterpret_cast<uint16_t*>(packed_v.data_ptr()),
        req_to_token.stride(0),
        k_buf.stride(0),
        H
    );
}

// ============================================================================
// 4. gfx928_qsa_mqa_decode: Native paged QSA MQA decode (replaces 43ms torch fallback)
// q: [B, H, D] BF16 (D=128 or 64, H<=32)
// k_cache: [num_pages, page_size, 1, D] BF16
// page_table: [B, max_pages] int32
// context_lens: [B] int32
// logits: [B, max_model_len] float32
// Grid: (256, B), Block: 64 (1 Wave64 per CTA, CUDA Graph safe)
// ============================================================================
__global__ void gfx928_qsa_mqa_decode_d128_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k_cache,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ context_lens,
    float* __restrict__ logits,
    int H, int page_size, int max_pages, int max_model_len,
    float inv_scale, int min_scored_len
) {
    const int b = blockIdx.y;
    const int lane = threadIdx.x; // 0..63
    const int ctx_len = context_lens[b];

    // Fast exit: fast_topk(k=512) ignores scores when ctx_len <= min_scored_len
    if (min_scored_len > 0 && ctx_len <= min_scored_len) return;

    __shared__ float q_lds[32][128];
    const uint16_t* q_row = q + static_cast<int64_t>(b) * H * 128;
    for (int h = 0; h < H; ++h) {
        uint32_t q2 = *reinterpret_cast<const uint32_t*>(q_row + h * 128 + lane * 2);
        q_lds[h][lane * 2]     = bf16_to_f32(static_cast<uint16_t>(q2 & 0xFFFFu));
        q_lds[h][lane * 2 + 1] = bf16_to_f32(static_cast<uint16_t>(q2 >> 16));
    }
    __syncthreads();

    const int32_t* pt_row = page_table + static_cast<int64_t>(b) * max_pages;
    float* out_row = logits + static_cast<int64_t>(b) * max_model_len;
    const int limit = (ctx_len < max_model_len) ? ctx_len : max_model_len;

    for (int blk = blockIdx.x; blk < limit; blk += gridDim.x) {
        int page = pt_row[blk / page_size];
        if (page < 0) page = 0;
        int off = blk % page_size;
        const int64_t k_off = (static_cast<int64_t>(page) * page_size + off) * 128 + lane * 2;
        uint32_t k2 = *reinterpret_cast<const uint32_t*>(k_cache + k_off);
        float k0 = bf16_to_f32(static_cast<uint16_t>(k2 & 0xFFFFu));
        float k1 = bf16_to_f32(static_cast<uint16_t>(k2 >> 16));

        float sum_relu = 0.0f;
        for (int h = 0; h < H; ++h) {
            float dot = q_lds[h][lane * 2] * k0 + q_lds[h][lane * 2 + 1] * k1;
            dot = wave64_reduce_sum(dot);
            sum_relu += fmaxf(dot, 0.0f);
        }
        if (lane == 0) {
            out_row[blk] = sum_relu * inv_scale;
        }
    }

    if (min_scored_len == 0) {
        const int stride = gridDim.x * 64;
        for (int blk = limit + blockIdx.x * 64 + lane; blk < max_model_len; blk += stride) {
            out_row[blk] = -INFINITY;
        }
    }
}

void gfx928_qsa_mqa_decode(
    torch::Tensor q,
    torch::Tensor k_cache,
    torch::Tensor page_table,
    torch::Tensor context_lens,
    torch::Tensor logits,
    float score_scale,
    int min_scored_len
) {
    const int B = q.size(0);
    const int H = q.size(1);
    const int max_model_len = logits.size(1);
    if (B <= 0 || max_model_len <= 0) return;
    const int page_size = k_cache.size(1);
    const int max_pages = page_table.size(1);
    const float inv_scale = 1.0f / score_scale;
    dim3 grid(256, B);
    dim3 block(64);
    hipStream_t stream = at::hip::getCurrentHIPStream();
    gfx928_qsa_mqa_decode_d128_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(q.data_ptr()),
        reinterpret_cast<const uint16_t*>(k_cache.data_ptr()),
        page_table.data_ptr<int32_t>(),
        context_lens.data_ptr<int32_t>(),
        logits.data_ptr<float>(),
        H, page_size, max_pages, max_model_len,
        inv_scale, min_scored_len
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("int8_kv_store", &int8_kv_store, "gfx928 INT8 KV store");
    m.def("int8_kv_gather_compact", &int8_kv_gather_compact, "gfx928 INT8 KV gather compact");
    m.def("int8_kv_pack_prefill", &int8_kv_pack_prefill, "gfx928 INT8 KV pack prefill");
    m.def("gfx928_qsa_mqa_decode", &gfx928_qsa_mqa_decode, "gfx928 QSA MQA decode");
}
