#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <torch/extension.h>
#include <c10/hip/HIPStream.h>
#include <cstdint>
#include <cmath>

static __device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(((uint32_t)bits) << 16);
}

static __device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    hip_bfloat16 b(v);
    return *reinterpret_cast<const uint16_t*>(&b);
}

static __device__ __forceinline__ float wave64_sum_f32(float v) {
    v += __shfl_xor(v, 32, 64);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 8, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 1, 64);
    return v;
}

// High-occupancy Zero-LDS Wave64 GDN target_verify (ROWS_PER_WARP = 1, 2, or 4)
// Grid: (32 / ROWS_PER_WARP, B * HV), Block: (256) = 4 warps
template <int ROWS_PER_WARP>
__global__ void gdn_target_verify_r37_kernel(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ a_in,
    const uint16_t* __restrict__ b_in,
    const float*    __restrict__ A_log,
    const float*    __restrict__ dt_bias,
    uint16_t*       __restrict__ ssm_states,
    const int32_t*  __restrict__ h0_indices,
    const int32_t*  __restrict__ cu_seqlens,
    uint16_t*       __restrict__ inter_buf,
    const int32_t*  __restrict__ inter_idx,
    uint16_t*       __restrict__ out,
    float scale,
    int64_t stride_q, int64_t stride_k, int64_t stride_v,
    int64_t stride_a, int64_t stride_b, int64_t stride_h0_slot, int64_t stride_inter_slot,
    int H, int HV, int cache_steps, bool use_l2norm
) {
    const int v_chunk = blockIdx.x;
    const int nh      = blockIdx.y;
    const int i_n     = nh / HV;
    const int i_hv    = nh % HV;
    const int i_h     = i_hv / (HV / H);

    const int warp_id = threadIdx.x >> 6;  // 0..3
    const int lane    = threadIdx.x & 63;  // 0..63
    const int k0_idx  = lane << 1;
    const int v_base  = (v_chunk * 4 + warp_id) * ROWS_PER_WARP;

    const int bos = cu_seqlens[i_n];
    const int eos = cu_seqlens[i_n + 1];
    const int T   = eos - bos;
    if (T <= 0 || T > 8) return;

    const int32_t slot  = h0_indices[i_n];
    const int32_t c_idx = inter_idx[i_n];

    // Load q, k, exp_g, beta once per BLOCK into LDS (shared across all 4 warps! saves 4x preload!)
    __shared__ float s_q0[8][64], s_q1[8][64];
    __shared__ float s_k0[8][64], s_k1[8][64];
    __shared__ float s_eg[8], s_beta[8];

    const float a_log_exp = __expf(A_log[i_hv]);
    const float dt_b      = dt_bias[i_hv];

    // 4 warps cooperatively preload T steps (each warp handles t = warp_id, warp_id+4)
    for (int t = warp_id; t < T; t += 4) {
        const int tok = bos + t;
        const uint32_t q_raw = *reinterpret_cast<const uint32_t*>(q + (int64_t)tok * stride_q + (int64_t)i_h * 128 + k0_idx);
        const uint32_t k_raw = *reinterpret_cast<const uint32_t*>(k + (int64_t)tok * stride_k + (int64_t)i_h * 128 + k0_idx);
        float q0 = bf16_to_f32(q_raw & 0xFFFF), q1 = bf16_to_f32(q_raw >> 16);
        float k0 = bf16_to_f32(k_raw & 0xFFFF), k1 = bf16_to_f32(k_raw >> 16);
        if (use_l2norm) {
            const float q_inv = rsqrtf(wave64_sum_f32(q0 * q0 + q1 * q1) + 1e-6f);
            const float k_inv = rsqrtf(wave64_sum_f32(k0 * k0 + k1 * k1) + 1e-6f);
            q0 *= q_inv; q1 *= q_inv;
            k0 *= k_inv; k1 *= k_inv;
        }
        s_q0[t][lane] = q0 * scale;
        s_q1[t][lane] = q1 * scale;
        s_k0[t][lane] = k0;
        s_k1[t][lane] = k1;
        if (lane == 0) {
            const float a_val = bf16_to_f32(a_in[(int64_t)tok * stride_a + i_hv]);
            const float b_val = bf16_to_f32(b_in[(int64_t)tok * stride_b + i_hv]);
            const float x_sp  = a_val + dt_b;
            const float sp_x  = (x_sp <= 20.0f) ? __logf(1.0f + __expf(x_sp)) : x_sp;
            s_eg[t]   = __expf(-a_log_exp * sp_x);
            s_beta[t] = 1.0f / (1.0f + __expf(-b_val));
        }
    }
    __syncthreads();

    uint16_t* h0_head = (slot >= 0)
        ? (ssm_states + (int64_t)slot * stride_h0_slot + (int64_t)i_hv * (128 * 128))
        : nullptr;
    const int64_t step_stride_inter = (int64_t)HV * 128 * 128;
    uint16_t* inter_head_base = (c_idx >= 0)
        ? (inter_buf + (int64_t)c_idx * stride_inter_slot + (int64_t)i_hv * (128 * 128))
        : nullptr;

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const int v_idx = v_base + r;
        float s0 = 0.0f, s1 = 0.0f;
        if (h0_head != nullptr) {
            const uint32_t h_raw = *reinterpret_cast<const uint32_t*>(h0_head + (int64_t)v_idx * 128 + k0_idx);
            s0 = bf16_to_f32(h_raw & 0xFFFF);
            s1 = bf16_to_f32(h_raw >> 16);
        }

        for (int t = 0; t < T; ++t) {
            const int tok = bos + t;
            const float eg = s_eg[t];
            s0 *= eg;
            s1 *= eg;

            const float k0 = s_k0[t][lane];
            const float k1 = s_k1[t][lane];
            const float kv_mem = wave64_sum_f32(s0 * k0 + s1 * k1);
            const float v_val  = bf16_to_f32(v[(int64_t)tok * stride_v + (int64_t)i_hv * 128 + v_idx]);
            const float delta  = (v_val - kv_mem) * s_beta[t];

            s0 += delta * k0;
            s1 += delta * k1;

            const float o_val = wave64_sum_f32(s0 * s_q0[t][lane] + s1 * s_q1[t][lane]);
            if (lane == 0) {
                out[((int64_t)tok * HV + i_hv) * 128 + v_idx] = f32_to_bf16_bits(o_val);
            }

            uint32_t packed = (uint32_t)f32_to_bf16_bits(s0) | ((uint32_t)f32_to_bf16_bits(s1) << 16);
            if (cache_steps == 1) {
                if (h0_head != nullptr) {
                    *reinterpret_cast<uint32_t*>(h0_head + (int64_t)v_idx * 128 + k0_idx) = packed;
                }
            } else if (inter_head_base != nullptr && t < cache_steps) {
                *reinterpret_cast<uint32_t*>(
                    inter_head_base + (int64_t)t * step_stride_inter + (int64_t)v_idx * 128 + k0_idx
                ) = packed;
            }
        }
    }
}

torch::Tensor gfx928_gdn_target_verify_r37(
    torch::Tensor A_log, torch::Tensor dt_bias,
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor a, torch::Tensor b,
    torch::Tensor ssm_states, torch::Tensor h0_indices,
    torch::Tensor cu_seqlens,
    torch::Tensor intermediate_states_buffer, torch::Tensor intermediate_state_indices,
    int cache_steps, double scale, bool use_qk_l2norm
) {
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
    if (q.dim() == 3) out = out.squeeze(0);

    hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
    const uint16_t* qp = reinterpret_cast<const uint16_t*>(q_v.data_ptr());
    const uint16_t* kp = reinterpret_cast<const uint16_t*>(k_v.data_ptr());
    const uint16_t* vp = reinterpret_cast<const uint16_t*>(v_v.data_ptr());
    const uint16_t* ap = reinterpret_cast<const uint16_t*>(a_v.data_ptr());
    const uint16_t* bp = reinterpret_cast<const uint16_t*>(b_v.data_ptr());
    uint16_t* sp = reinterpret_cast<uint16_t*>(ssm_states.data_ptr());
    uint16_t* ip = reinterpret_cast<uint16_t*>(intermediate_states_buffer.data_ptr());
    uint16_t* op = reinterpret_cast<uint16_t*>(out.data_ptr());

    int64_t sq = q_v.stride(0), sk = k_v.stride(0), sv = v_v.stride(0);
    int64_t sa = a_v.stride(0), sb = b_v.stride(0);
    int64_t sh0 = ssm_states.stride(0), si0 = intermediate_states_buffer.stride(0);

    const int rows_per_warp = (cache_steps <= 4 || B >= 8) ? 2 : 1;
    if (rows_per_warp == 1) {
        hipLaunchKernelGGL(gdn_target_verify_r37_kernel<1>, dim3(32, B * HV), dim3(256), 0, stream,
            qp, kp, vp, ap, bp, A_f.data_ptr<float>(), dt_f.data_ptr<float>(),
            sp, h0_i.data_ptr<int32_t>(), cu_s.data_ptr<int32_t>(), ip, in_i.data_ptr<int32_t>(), op,
            (float)scale, sq, sk, sv, sa, sb, sh0, si0, H, HV, cache_steps, use_qk_l2norm);
    } else if (rows_per_warp == 2) {
        hipLaunchKernelGGL(gdn_target_verify_r37_kernel<2>, dim3(16, B * HV), dim3(256), 0, stream,
            qp, kp, vp, ap, bp, A_f.data_ptr<float>(), dt_f.data_ptr<float>(),
            sp, h0_i.data_ptr<int32_t>(), cu_s.data_ptr<int32_t>(), ip, in_i.data_ptr<int32_t>(), op,
            (float)scale, sq, sk, sv, sa, sb, sh0, si0, H, HV, cache_steps, use_qk_l2norm);
    } else {
        hipLaunchKernelGGL(gdn_target_verify_r37_kernel<4>, dim3(8, B * HV), dim3(256), 0, stream,
            qp, kp, vp, ap, bp, A_f.data_ptr<float>(), dt_f.data_ptr<float>(),
            sp, h0_i.data_ptr<int32_t>(), cu_s.data_ptr<int32_t>(), ip, in_i.data_ptr<int32_t>(), op,
            (float)scale, sq, sk, sv, sa, sb, sh0, si0, H, HV, cache_steps, use_qk_l2norm);
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gdn_target_verify", &gfx928_gdn_target_verify_r37, "R37 GDN verify");
}
