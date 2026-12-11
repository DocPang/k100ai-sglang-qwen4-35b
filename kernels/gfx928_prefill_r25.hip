#include <torch/extension.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <ATen/hip/HIPContext.h>
#include <cstdint>
#include <cmath>

typedef short short4_v __attribute__((ext_vector_type(4)));
typedef float float4_v __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float bf16_to_f32(uint16_t v) {
    uint32_t u = static_cast<uint32_t>(v) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t bias = 0x7fffu + lsb;
    return static_cast<uint16_t>((u + bias) >> 16);
}

// ============================================================================
// 1. gfx928_causal_conv1d_varlen_fwd (W <= 4, BF16, arbitrary x/out/cs strides)
// x: [D, T] BF16, out: [D, T] BF16 (separate tensor for race-free T-chunking)
// weight: [D, W] contiguous BF16, bias: [D] BF16 (or nullptr)
// query_start_loc: [B + 1] int32
// cache_indices: [B] int32 (or nullptr)
// has_initial_state: [B] uint8/bool (or nullptr)
// conv_states: [num_slots, D, W-1] BF16 with strides (cs_s0, cs_s1, cs_s2)
// Grid: (cdiv(D, 64), chunks_per_seq, B), Block: 64 (1 Wave64 per CTA)
// ============================================================================
template <int W, int CHUNK_T, bool HAS_BIAS, bool SILU>
__global__ void gfx928_causal_conv1d_varlen_bf16_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    const uint16_t* __restrict__ bias,
    uint16_t* __restrict__ out,
    uint16_t* __restrict__ conv_states,
    const int32_t* __restrict__ query_start_loc,
    const int32_t* __restrict__ cache_indices,
    const uint8_t* __restrict__ has_initial_state,
    int D,
    int64_t x_sd, int64_t x_st,
    int64_t out_sd, int64_t out_st,
    int64_t cs_s0, int64_t cs_s1, int64_t cs_s2,
    int pad_slot_id
) {
    const int d = blockIdx.x * 64 + threadIdx.x;
    if (d >= D) return;
    const int b = blockIdx.z;

    int slot = -1;
    if (cache_indices != nullptr) {
        slot = cache_indices[b];
        if (slot == pad_slot_id) return;
    }

    const int seq_start = query_start_loc[b];
    const int seq_end = query_start_loc[b + 1];
    const int seq_len = seq_end - seq_start;
    if (seq_len <= 0) return;

    const int t_start = blockIdx.y * CHUNK_T;
    if (t_start >= seq_len) return;
    int t_end = t_start + CHUNK_T;
    if (t_end > seq_len) t_end = seq_len;

    const uint16_t* w_ptr = weight + (int64_t)d * W;
    float w0 = (W >= 4) ? bf16_to_f32(w_ptr[0]) : 0.0f;
    float w1 = (W >= 3) ? bf16_to_f32(w_ptr[W - 3]) : 0.0f;
    float w2 = (W >= 2) ? bf16_to_f32(w_ptr[W - 2]) : 0.0f;
    float w3 = bf16_to_f32(w_ptr[W - 1]);
    float b_val = HAS_BIAS ? bf16_to_f32(bias[d]) : 0.0f;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    if (t_start == 0) {
        if (conv_states != nullptr && slot >= 0 && has_initial_state != nullptr && has_initial_state[b] != 0) {
            const int64_t cs_base = (int64_t)slot * cs_s0 + (int64_t)d * cs_s1;
            if (W >= 4) s0 = bf16_to_f32(conv_states[cs_base + 0 * cs_s2]);
            if (W >= 3) s1 = bf16_to_f32(conv_states[cs_base + (W - 3) * cs_s2]);
            if (W >= 2) s2 = bf16_to_f32(conv_states[cs_base + (W - 2) * cs_s2]);
        }
    } else {
        // t_start >= CHUNK_T >= 3, read previous 3 raw inputs from read-only x
        const int64_t d_off = (int64_t)d * x_sd;
        if (W >= 4) s0 = bf16_to_f32(x[d_off + (int64_t)(seq_start + t_start - 3) * x_st]);
        if (W >= 3) s1 = bf16_to_f32(x[d_off + (int64_t)(seq_start + t_start - 2) * x_st]);
        if (W >= 2) s2 = bf16_to_f32(x[d_off + (int64_t)(seq_start + t_start - 1) * x_st]);
    }

    const int64_t x_d_off = (int64_t)d * x_sd;
    const int64_t out_d_off = (int64_t)d * out_sd;

    for (int t = t_start; t < t_end; ++t) {
        float cur = bf16_to_f32(x[x_d_off + (int64_t)(seq_start + t) * x_st]);
        float acc = b_val + cur * w3;
        if (W >= 2) acc += s2 * w2;
        if (W >= 3) acc += s1 * w1;
        if (W >= 4) acc += s0 * w0;
        if (SILU) {
            acc = acc / (1.0f + __expf(-acc));
        }
        out[out_d_off + (int64_t)(seq_start + t) * out_st] = f32_to_bf16(acc);
        s0 = s1;
        s1 = s2;
        s2 = cur;
    }

    if (t_end == seq_len && conv_states != nullptr && slot >= 0) {
        const int64_t cs_base = (int64_t)slot * cs_s0 + (int64_t)d * cs_s1;
        if (W >= 4) conv_states[cs_base + 0 * cs_s2] = f32_to_bf16(s0);
        if (W >= 3) conv_states[cs_base + (W - 3) * cs_s2] = f32_to_bf16(s1);
        if (W >= 2) conv_states[cs_base + (W - 2) * cs_s2] = f32_to_bf16(s2);
    }
}

void gfx928_causal_conv1d_varlen_fwd(
    torch::Tensor x,
    torch::Tensor weight,
    c10::optional<torch::Tensor> bias_opt,
    torch::Tensor out,
    c10::optional<torch::Tensor> conv_states_opt,
    torch::Tensor query_start_loc,
    c10::optional<torch::Tensor> cache_indices_opt,
    c10::optional<torch::Tensor> has_initial_state_opt,
    bool silu_activation,
    int64_t pad_slot_id,
    int64_t max_seq_len
) {
    const int D = x.size(0);
    const int W = weight.size(1);
    const int B = query_start_loc.size(0) - 1;
    if (D == 0 || B == 0 || max_seq_len <= 0) return;
    TORCH_CHECK(W == 4, "gfx928_causal_conv1d_varlen_fwd requires W==4");

    const uint16_t* x_ptr = reinterpret_cast<const uint16_t*>(x.data_ptr());
    const uint16_t* w_ptr = reinterpret_cast<const uint16_t*>(weight.data_ptr());
    const uint16_t* b_ptr = (bias_opt.has_value() && bias_opt.value().defined())
        ? reinterpret_cast<const uint16_t*>(bias_opt.value().data_ptr()) : nullptr;
    uint16_t* out_ptr = reinterpret_cast<uint16_t*>(out.data_ptr());

    uint16_t* cs_ptr = nullptr;
    int64_t cs_s0 = 0, cs_s1 = 0, cs_s2 = 0;
    if (conv_states_opt.has_value() && conv_states_opt.value().defined()) {
        auto cs = conv_states_opt.value();
        cs_ptr = reinterpret_cast<uint16_t*>(cs.data_ptr());
        cs_s0 = cs.stride(0);
        cs_s1 = cs.stride(1);
        cs_s2 = cs.stride(2);
    }

    const int32_t* qsl_ptr = query_start_loc.data_ptr<int32_t>();
    const int32_t* ci_ptr = (cache_indices_opt.has_value() && cache_indices_opt.value().defined())
        ? cache_indices_opt.value().data_ptr<int32_t>() : nullptr;
    const uint8_t* his_ptr = (has_initial_state_opt.has_value() && has_initial_state_opt.value().defined())
        ? reinterpret_cast<const uint8_t*>(has_initial_state_opt.value().data_ptr()) : nullptr;

    constexpr int CHUNK_T = 128;
    const int chunks = (max_seq_len + CHUNK_T - 1) / CHUNK_T;
    dim3 grid((D + 63) / 64, chunks, B);
    dim3 block(64);
    hipStream_t stream = at::hip::getCurrentHIPStream();

    if (b_ptr != nullptr) {
        if (silu_activation) {
            gfx928_causal_conv1d_varlen_bf16_kernel<4, CHUNK_T, true, true><<<grid, block, 0, stream>>>(
                x_ptr, w_ptr, b_ptr, out_ptr, cs_ptr, qsl_ptr, ci_ptr, his_ptr,
                D, x.stride(0), x.stride(1), out.stride(0), out.stride(1),
                cs_s0, cs_s1, cs_s2, (int)pad_slot_id);
        } else {
            gfx928_causal_conv1d_varlen_bf16_kernel<4, CHUNK_T, true, false><<<grid, block, 0, stream>>>(
                x_ptr, w_ptr, b_ptr, out_ptr, cs_ptr, qsl_ptr, ci_ptr, his_ptr,
                D, x.stride(0), x.stride(1), out.stride(0), out.stride(1),
                cs_s0, cs_s1, cs_s2, (int)pad_slot_id);
        }
    } else {
        if (silu_activation) {
            gfx928_causal_conv1d_varlen_bf16_kernel<4, CHUNK_T, false, true><<<grid, block, 0, stream>>>(
                x_ptr, w_ptr, b_ptr, out_ptr, cs_ptr, qsl_ptr, ci_ptr, his_ptr,
                D, x.stride(0), x.stride(1), out.stride(0), out.stride(1),
                cs_s0, cs_s1, cs_s2, (int)pad_slot_id);
        } else {
            gfx928_causal_conv1d_varlen_bf16_kernel<4, CHUNK_T, false, false><<<grid, block, 0, stream>>>(
                x_ptr, w_ptr, b_ptr, out_ptr, cs_ptr, qsl_ptr, ci_ptr, his_ptr,
                D, x.stride(0), x.stride(1), out.stride(0), out.stride(1),
                cs_s0, cs_s1, cs_s2, (int)pad_slot_id);
        }
    }
}

// ============================================================================
// 2. gfx928_qsa_mqa_prefill_d128: Native LDS+Wave64 fused QSA MQA Prefill
// Replaces torch.einsum("mhd,nd->mnh") + relu + sum + mask (zero [M,N,H] alloc)
// q: [M, H, 128] contiguous BF16 (H <= 16)
// k: [N, 1, 128] contiguous BF16
// row_starts: [M] int32, row_ends: [M] int32
// logits: [M, N] float32
// Block: 256 (16 keys x 16 heads), handles 4 query rows x N_CHUNK keys per CTA
// Grid: (cdiv(N, N_CHUNK), cdiv(M, 4))
// ============================================================================
constexpr int MQA_N_CHUNK = 256;

__global__ void gfx928_qsa_mqa_prefill_d128_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const int32_t* __restrict__ row_starts,
    const int32_t* __restrict__ row_ends,
    float* __restrict__ logits,
    int M, int H, int N,
    float inv_scale
) {
    const int tid = threadIdx.x;        // 0..255
    const int h = tid & 15;             // 0..15 (within 16-lane sub-wave)
    const int n_loc = tid >> 4;         // 0..15

    const int m_base = blockIdx.y * 4;
    const int n_chunk_start = blockIdx.x * MQA_N_CHUNK;
    int n_chunk_end = n_chunk_start + MQA_N_CHUNK;
    if (n_chunk_end > N) n_chunk_end = N;

    int rs[4], re[4];
    int min_rs = 2147483647;
    int max_re = -2147483648;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int m = m_base + i;
        if (m < M) {
            rs[i] = row_starts[m];
            re[i] = row_ends[m];
            if (rs[i] < min_rs) min_rs = rs[i];
            if (re[i] > max_re) max_re = re[i];
        } else {
            rs[i] = 0;
            re[i] = 0;
        }
    }

    // Fast path: all 4 rows completely masked out in this N chunk
    if (n_chunk_end <= min_rs || n_chunk_start >= max_re) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int m = m_base + i;
            if (m < M) {
                float* out_row = logits + (int64_t)m * N;
                for (int n = n_chunk_start + tid; n < n_chunk_end; n += 256) {
                    out_row[n] = -INFINITY;
                }
            }
        }
        return;
    }

    // Shared memory: sq[4][16][128] bf16 (16 KB) + sk[16][128] bf16 (4 KB)
    __shared__ uint16_t sq[4][16][128];
    __shared__ uint16_t sk[16][128];

    // Load Q[m_base..m_base+3, 0..H-1, 0..127] into sq using 64-bit loads (4 bf16/thread)
    // Total 4 * 16 * 32 = 2048 uint64_t loads -> 8 per thread
    for (int idx = tid; idx < 4 * 16 * 32; idx += 256) {
        int d4 = idx & 31;
        int rem = idx >> 5;
        int hh = rem & 15;
        int mi = rem >> 4;
        int m = m_base + mi;
        uint64_t v = 0;
        if (m < M && hh < H) {
            v = *reinterpret_cast<const uint64_t*>(q + ((int64_t)m * H + hh) * 128 + d4 * 4);
        }
        *reinterpret_cast<uint64_t*>(&sq[mi][hh][d4 * 4]) = v;
    }
    __syncthreads();

    for (int n_base = n_chunk_start; n_base < n_chunk_end; n_base += 16) {
        if (n_base + 16 <= min_rs || n_base >= max_re) {
            if (tid < 64) {
                int mi = tid >> 4;
                int nl = tid & 15;
                int m = m_base + mi;
                int n = n_base + nl;
                if (m < M && n < n_chunk_end) {
                    logits[(int64_t)m * N + n] = -INFINITY;
                }
            }
            continue;
        }

        // Load K[n_base..n_base+15, 0..127] into sk (16 * 32 = 512 uint64_t -> 2 per thread)
        for (int idx = tid; idx < 16 * 32; idx += 256) {
            int d4 = idx & 31;
            int nl = idx >> 5;
            int n = n_base + nl;
            uint64_t v = 0;
            if (n < n_chunk_end) {
                v = *reinterpret_cast<const uint64_t*>(k + (int64_t)n * 128 + d4 * 4);
            }
            *reinterpret_cast<uint64_t*>(&sk[nl][d4 * 4]) = v;
        }
        __syncthreads();

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if (h < H && (n_base + n_loc) < n_chunk_end) {
            const uint32_t* k32 = reinterpret_cast<const uint32_t*>(&sk[n_loc][0]);
            const uint32_t* q0_32 = reinterpret_cast<const uint32_t*>(&sq[0][h][0]);
            const uint32_t* q1_32 = reinterpret_cast<const uint32_t*>(&sq[1][h][0]);
            const uint32_t* q2_32 = reinterpret_cast<const uint32_t*>(&sq[2][h][0]);
            const uint32_t* q3_32 = reinterpret_cast<const uint32_t*>(&sq[3][h][0]);

            #pragma unroll 8
            for (int d = 0; d < 64; ++d) {
                uint32_t kv = k32[d];
                float k_lo = bf16_to_f32(static_cast<uint16_t>(kv & 0xffffu));
                float k_hi = bf16_to_f32(static_cast<uint16_t>(kv >> 16));

                uint32_t qv0 = q0_32[d];
                acc0 = fmaf(k_lo, bf16_to_f32(static_cast<uint16_t>(qv0 & 0xffffu)), acc0);
                acc0 = fmaf(k_hi, bf16_to_f32(static_cast<uint16_t>(qv0 >> 16)), acc0);

                uint32_t qv1 = q1_32[d];
                acc1 = fmaf(k_lo, bf16_to_f32(static_cast<uint16_t>(qv1 & 0xffffu)), acc1);
                acc1 = fmaf(k_hi, bf16_to_f32(static_cast<uint16_t>(qv1 >> 16)), acc1);

                uint32_t qv2 = q2_32[d];
                acc2 = fmaf(k_lo, bf16_to_f32(static_cast<uint16_t>(qv2 & 0xffffu)), acc2);
                acc2 = fmaf(k_hi, bf16_to_f32(static_cast<uint16_t>(qv2 >> 16)), acc2);

                uint32_t qv3 = q3_32[d];
                acc3 = fmaf(k_lo, bf16_to_f32(static_cast<uint16_t>(qv3 & 0xffffu)), acc3);
                acc3 = fmaf(k_hi, bf16_to_f32(static_cast<uint16_t>(qv3 >> 16)), acc3);
            }
        }

        acc0 = (h < H) ? fmaxf(acc0, 0.0f) : 0.0f;
        acc1 = (h < H) ? fmaxf(acc1, 0.0f) : 0.0f;
        acc2 = (h < H) ? fmaxf(acc2, 0.0f) : 0.0f;
        acc3 = (h < H) ? fmaxf(acc3, 0.0f) : 0.0f;

        #pragma unroll
        for (int offset = 8; offset >= 1; offset >>= 1) {
            acc0 += __shfl_xor(acc0, offset);
            acc1 += __shfl_xor(acc1, offset);
            acc2 += __shfl_xor(acc2, offset);
            acc3 += __shfl_xor(acc3, offset);
        }

        if (h == 0) {
            int n = n_base + n_loc;
            if (n < n_chunk_end) {
                if (m_base + 0 < M) logits[(int64_t)(m_base + 0) * N + n] = (n >= rs[0] && n < re[0]) ? (acc0 * inv_scale) : -INFINITY;
                if (m_base + 1 < M) logits[(int64_t)(m_base + 1) * N + n] = (n >= rs[1] && n < re[1]) ? (acc1 * inv_scale) : -INFINITY;
                if (m_base + 2 < M) logits[(int64_t)(m_base + 2) * N + n] = (n >= rs[2] && n < re[2]) ? (acc2 * inv_scale) : -INFINITY;
                if (m_base + 3 < M) logits[(int64_t)(m_base + 3) * N + n] = (n >= rs[3] && n < re[3]) ? (acc3 * inv_scale) : -INFINITY;
            }
        }
        __syncthreads();
    }
}

void gfx928_qsa_mqa_prefill_d128(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor row_starts,
    torch::Tensor row_ends,
    torch::Tensor logits,
    double score_scale
) {
    const int M = q.size(0);
    const int H = q.size(1);
    const int N = k.size(0);
    if (M == 0 || N == 0) return;
    TORCH_CHECK(q.size(2) == 128 && k.size(2) == 128 && H <= 16,
                "gfx928_qsa_mqa_prefill_d128 requires D==128, H<=16");

    const float inv_scale = 1.0f / static_cast<float>(score_scale);
    dim3 grid((N + MQA_N_CHUNK - 1) / MQA_N_CHUNK, (M + 3) / 4);
    dim3 block(256);
    hipStream_t stream = at::hip::getCurrentHIPStream();

    gfx928_qsa_mqa_prefill_d128_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(q.data_ptr()),
        reinterpret_cast<const uint16_t*>(k.data_ptr()),
        row_starts.data_ptr<int32_t>(),
        row_ends.data_ptr<int32_t>(),
        logits.data_ptr<float>(),
        M, H, N, inv_scale
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gfx928_causal_conv1d_varlen_fwd", &gfx928_causal_conv1d_varlen_fwd, "gfx928 causal_conv1d varlen fwd");
    m.def("gfx928_qsa_mqa_prefill_d128", &gfx928_qsa_mqa_prefill_d128, "gfx928 QSA MQA prefill LDS+Wave64");
}
