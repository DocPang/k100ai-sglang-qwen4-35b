#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <torch/extension.h>
#include <c10/hip/HIPStream.h>
#include <cstdint>
#include <cmath>

static __device__ __forceinline__ float wave64_sum_f32(float v) {
    v += __shfl_xor(v, 32, 64);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 8, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 1, 64);
    return v;
}

// Native gfx928 Zero-LDS Wave64 GDN target_verify kernel (H=16, HV=32, K=128, V=128, BF16 state, T <= 8)
// Preloads & L2-normalizes all T steps of q/k/g/beta once per warp, then reuses across 8 V-rows!
// Grid: (4, B * HV), Block: (256) = 4 Wave64 warps
__global__ void gdn_target_verify_bf16_gfx928_kernel(
    const hip_bfloat16* __restrict__ q,          // [total_T, H, 128] (strided on dim 0)
    const hip_bfloat16* __restrict__ k,          // [total_T, H, 128]
    const hip_bfloat16* __restrict__ v,          // [total_T, HV, 128]
    const hip_bfloat16* __restrict__ a_in,       // [total_T, HV]
    const hip_bfloat16* __restrict__ b_in,       // [total_T, HV]
    const float*        __restrict__ A_log,      // [HV]
    const float*        __restrict__ dt_bias,    // [HV]
    hip_bfloat16* __restrict__ ssm_states, // [slots, HV, 128, 128]
    const int32_t*      __restrict__ h0_indices, // [B]
    const int32_t*      __restrict__ cu_seqlens, // [B + 1]
    hip_bfloat16*       __restrict__ inter_buf,  // [inter_slots, cache_steps, HV, 128, 128]
    const int32_t*      __restrict__ inter_idx,  // [B]
    hip_bfloat16*       __restrict__ out,        // [total_T, HV, 128]
    float scale,
    int64_t stride_q, int64_t stride_k, int64_t stride_v,
    int64_t stride_a, int64_t stride_b, int64_t stride_h0_slot, int64_t stride_inter_slot,
    int H, int HV, int cache_steps, bool use_l2norm
) {
    const int v_chunk = blockIdx.x;        // 0..3 (32 V-rows per block)
    const int nh      = blockIdx.y;        // 0..B*HV-1
    const int i_n     = nh / HV;
    const int i_hv    = nh % HV;
    const int i_h     = i_hv / (HV / H);

    const int warp_id = threadIdx.x >> 6;  // 0..3
    const int lane    = threadIdx.x & 63;  // 0..63
    const int k0_idx  = lane << 1;         // 0, 2, ..., 126
    const int v_base  = v_chunk * 32 + warp_id * 8;

    const int bos = cu_seqlens[i_n];
    const int eos = cu_seqlens[i_n + 1];
    const int T   = eos - bos;
    if (T <= 0 || T > 8) return;

    const int32_t slot  = h0_indices[i_n];
    const int32_t c_idx = inter_idx[i_n];

    // Preload q, k (with L2 norm + scale), exp_g, beta for all T steps into registers (reused 8x across V-rows!)
    float q0_arr[8], q1_arr[8];
    float k0_arr[8], k1_arr[8];
    float exp_g_arr[8], beta_arr[8];

    const float a_log_exp = __expf(A_log[i_hv]);
    const float dt_b      = dt_bias[i_hv];

    for (int t = 0; t < T; ++t) {
        const int tok = bos + t;
        const hip_bfloat16* q_ptr = q + (int64_t)tok * stride_q + (int64_t)i_h * 128 + k0_idx;
        const hip_bfloat16* k_ptr = k + (int64_t)tok * stride_k + (int64_t)i_h * 128 + k0_idx;

        const uint32_t q_raw = *reinterpret_cast<const uint32_t*>(q_ptr);
        const uint32_t k_raw = *reinterpret_cast<const uint32_t*>(k_ptr);
        const hip_bfloat16* q_bf = reinterpret_cast<const hip_bfloat16*>(&q_raw);
        const hip_bfloat16* k_bf = reinterpret_cast<const hip_bfloat16*>(&k_raw);

        float q0 = (float)q_bf[0], q1 = (float)q_bf[1];
        float k0 = (float)k_bf[0], k1 = (float)k_bf[1];

        if (use_l2norm) {
            const float q_inv = rsqrtf(wave64_sum_f32(q0 * q0 + q1 * q1) + 1e-6f);
            const float k_inv = rsqrtf(wave64_sum_f32(k0 * k0 + k1 * k1) + 1e-6f);
            q0 *= q_inv; q1 *= q_inv;
            k0 *= k_inv; k1 *= k_inv;
        }
        q0_arr[t] = q0 * scale;
        q1_arr[t] = q1 * scale;
        k0_arr[t] = k0;
        k1_arr[t] = k1;

        const float a_val = (float)a_in[(int64_t)tok * stride_a + i_hv];
        const float b_val = (float)b_in[(int64_t)tok * stride_b + i_hv];
        const float x_sp  = a_val + dt_b;
        const float sp_x  = (x_sp <= 20.0f) ? __logf(1.0f + __expf(x_sp)) : x_sp;
        exp_g_arr[t] = __expf(-a_log_exp * sp_x);
        beta_arr[t]  = 1.0f / (1.0f + __expf(-b_val));
    }

    hip_bfloat16* h0_head = (slot >= 0)
        ? (ssm_states + (int64_t)slot * stride_h0_slot + (int64_t)i_hv * (128 * 128))
        : nullptr;

    const int64_t step_stride_inter = (int64_t)HV * 128 * 128;
    hip_bfloat16* inter_head_base = (c_idx >= 0)
        ? (inter_buf + (int64_t)c_idx * stride_inter_slot + (int64_t)i_hv * (128 * 128))
        : nullptr;

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int v_idx = v_base + r;
        float s0 = 0.0f, s1 = 0.0f;
        if (h0_head != nullptr) {
            const uint32_t h_raw = *reinterpret_cast<const uint32_t*>(h0_head + (int64_t)v_idx * 128 + k0_idx);
            const hip_bfloat16* h_bf = reinterpret_cast<const hip_bfloat16*>(&h_raw);
            s0 = (float)h_bf[0];
            s1 = (float)h_bf[1];
        }

        for (int t = 0; t < T; ++t) {
            const int tok = bos + t;
            const float eg = exp_g_arr[t];
            s0 *= eg;
            s1 *= eg;

            const float k0 = k0_arr[t];
            const float k1 = k1_arr[t];
            const float kv_mem = wave64_sum_f32(s0 * k0 + s1 * k1);
            const float v_val  = (float)v[(int64_t)tok * stride_v + (int64_t)i_hv * 128 + v_idx];
            const float delta  = (v_val - kv_mem) * beta_arr[t];

            s0 += delta * k0;
            s1 += delta * k1;

            const float o_val = wave64_sum_f32(s0 * q0_arr[t] + s1 * q1_arr[t]);
            if (lane == 0) {
                out[((int64_t)tok * HV + i_hv) * 128 + v_idx] = hip_bfloat16(o_val);
            }

            if (cache_steps == 1) {
                if (h0_head != nullptr) {
                    hip_bfloat16 h_out[2] = { hip_bfloat16(s0), hip_bfloat16(s1) };
                    *reinterpret_cast<uint32_t*>(
                        h0_head + (int64_t)v_idx * 128 + k0_idx
                    ) = *reinterpret_cast<const uint32_t*>(h_out);
                }
            } else if (inter_head_base != nullptr && t < cache_steps) {
                hip_bfloat16 h_out[2] = { hip_bfloat16(s0), hip_bfloat16(s1) };
                *reinterpret_cast<uint32_t*>(
                    inter_head_base + (int64_t)t * step_stride_inter + (int64_t)v_idx * 128 + k0_idx
                ) = *reinterpret_cast<const uint32_t*>(h_out);
            }
        }
    }
}

torch::Tensor gfx928_gdn_target_verify(
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor ssm_states,
    torch::Tensor h0_indices,
    torch::Tensor cu_seqlens,
    torch::Tensor intermediate_states_buffer,
    torch::Tensor intermediate_state_indices,
    int cache_steps,
    double scale,
    bool use_qk_l2norm
) {
    // q/k/v may be 4D [1, total_T, H, K] or 3D [total_T, H, K]; a/b may be [1, total_T, HV] or [total_T, HV]
    auto q_v = (q.dim() == 4) ? q.squeeze(0) : q;
    auto k_v = (k.dim() == 4) ? k.squeeze(0) : k;
    auto v_v = (v.dim() == 4) ? v.squeeze(0) : v;
    auto a_v = (a.dim() == 3) ? a.squeeze(0) : a;
    auto b_v = (b.dim() == 3) ? b.squeeze(0) : b;

    const int total_T = q_v.size(0);
    const int H       = q_v.size(1);
    const int HV      = v_v.size(1);
    const int B       = h0_indices.size(0);

    auto A_f  = (A_log.scalar_type() == torch::kFloat32 && A_log.is_contiguous()) ? A_log : A_log.to(torch::kFloat32).contiguous();
    auto dt_f = (dt_bias.scalar_type() == torch::kFloat32 && dt_bias.is_contiguous()) ? dt_bias : dt_bias.to(torch::kFloat32).contiguous();
    auto h0_i = (h0_indices.scalar_type() == torch::kInt32 && h0_indices.is_contiguous()) ? h0_indices : h0_indices.to(torch::kInt32).contiguous();
    auto cu_s = (cu_seqlens.scalar_type() == torch::kInt32 && cu_seqlens.is_contiguous()) ? cu_seqlens : cu_seqlens.to(torch::kInt32).contiguous();
    auto in_i = (intermediate_state_indices.scalar_type() == torch::kInt32 && intermediate_state_indices.is_contiguous())
                    ? intermediate_state_indices : intermediate_state_indices.to(torch::kInt32).contiguous();

    auto out = torch::empty({1, total_T, HV, 128}, v_v.options());
    if (q.dim() == 3) {
        out = out.squeeze(0);
    }

    hipStream_t stream = (hipStream_t)c10::hip::getCurrentHIPStream().stream();
    dim3 grid(4, B * HV);
    hipLaunchKernelGGL(
        gdn_target_verify_bf16_gfx928_kernel, grid, dim3(256), 0, stream,
        reinterpret_cast<const hip_bfloat16*>(q_v.data_ptr()),
        reinterpret_cast<const hip_bfloat16*>(k_v.data_ptr()),
        reinterpret_cast<const hip_bfloat16*>(v_v.data_ptr()),
        reinterpret_cast<const hip_bfloat16*>(a_v.data_ptr()),
        reinterpret_cast<const hip_bfloat16*>(b_v.data_ptr()),
        A_f.data_ptr<float>(),
        dt_f.data_ptr<float>(),
        reinterpret_cast<hip_bfloat16*>(ssm_states.data_ptr()),
        h0_i.data_ptr<int32_t>(),
        cu_s.data_ptr<int32_t>(),
        reinterpret_cast<hip_bfloat16*>(intermediate_states_buffer.data_ptr()),
        in_i.data_ptr<int32_t>(),
        reinterpret_cast<hip_bfloat16*>(out.data_ptr()),
        (float)scale,
        q_v.stride(0), k_v.stride(0), v_v.stride(0),
        a_v.stride(0), b_v.stride(0), ssm_states.stride(0), intermediate_states_buffer.stride(0),
        H, HV, cache_steps, use_qk_l2norm
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gdn_target_verify", &gfx928_gdn_target_verify, "Native gfx928 Zero-LDS Wave64 GDN target_verify (BF16 state)");
}
