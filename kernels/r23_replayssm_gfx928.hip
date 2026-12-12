#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <torch/extension.h>
#include <c10/hip/HIPStream.h>
#include <cstdint>
#include <cmath>

// ============================================================================
// R23 Native gfx928 Zero-LDS Wave64 ReplaySSM GDN Decode Kernel (T=1, L=8)
// - On steps pos = 0..L-2 (7/8 of steps):
//     Reads frozen S0 (read-only!), replays pos tiny (d, k, eg) ring entries in
//     registers, computes current step delta & o = S @ q, writes ONLY 1 tiny
//     (d, k, eg) entry (512B instead of 32KB) — ZERO ssm_states HBM write-back!
// - On step pos = L-1 (1/8 of steps) or force_flush:
//     Replays + current step, writes folded S back to ssm_states once!
// ============================================================================

static __device__ __forceinline__ float wave64_sum_f32(float v) {
    v += __shfl_xor(v, 32, 64);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 8, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 1, 64);
    return v;
}

__global__ void gdn_replayssm_step_bf16_gfx928_kernel(
    const hip_bfloat16* __restrict__ q,          // [B, H, 128]
    const hip_bfloat16* __restrict__ k,          // [B, H, 128]
    const hip_bfloat16* __restrict__ v,          // [B, HV, 128]
    const hip_bfloat16* __restrict__ a_in,       // [B, HV]
    const hip_bfloat16* __restrict__ b_in,       // [B, HV]
    const float*        __restrict__ A_log,      // [HV]
    const float*        __restrict__ dt_bias,    // [HV]
    hip_bfloat16*       __restrict__ ssm_states, // [slots, HV, 128, 128]
    const int32_t*      __restrict__ h0_indices, // [B]
    hip_bfloat16*       __restrict__ ring_d,     // [slots, L, HV, 128]
    hip_bfloat16*       __restrict__ ring_k,     // [slots, L, H, 128]
    float*              __restrict__ ring_eg,    // [slots, L, HV]
    const int32_t*      __restrict__ ring_pos,   // [B] (0..L-1)
    const int32_t*      __restrict__ force_flush,// [B] (0 or 1)
    hip_bfloat16*       __restrict__ out,        // [B, HV, 128]
    float scale,
    int64_t stride_q, int64_t stride_k, int64_t stride_v,
    int64_t stride_a, int64_t stride_b, int64_t stride_h0_slot,
    int H, int HV, int L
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

    const int32_t slot = h0_indices[i_n];
    if (slot < 0) return;

    const int pos = ring_pos[i_n];
    const bool do_flush = (pos >= L - 1) || (force_flush[i_n] != 0);

    // Load & L2-normalize current step q, k, eg, beta
    const uint32_t q_raw = *reinterpret_cast<const uint32_t*>(q + (int64_t)i_n * stride_q + (int64_t)i_h * 128 + k0_idx);
    const uint32_t k_raw = *reinterpret_cast<const uint32_t*>(k + (int64_t)i_n * stride_k + (int64_t)i_h * 128 + k0_idx);
    const hip_bfloat16* q_bf = reinterpret_cast<const hip_bfloat16*>(&q_raw);
    const hip_bfloat16* k_bf = reinterpret_cast<const hip_bfloat16*>(&k_raw);

    float q0 = (float)q_bf[0], q1 = (float)q_bf[1];
    float k0 = (float)k_bf[0], k1 = (float)k_bf[1];
    const float q_inv = rsqrtf(wave64_sum_f32(q0 * q0 + q1 * q1) + 1e-6f);
    const float k_inv = rsqrtf(wave64_sum_f32(k0 * k0 + k1 * k1) + 1e-6f);
    q0 = q0 * q_inv * scale;
    q1 = q1 * q_inv * scale;
    k0 *= k_inv;
    k1 *= k_inv;

    const float a_val = (float)a_in[(int64_t)i_n * stride_a + i_hv];
    const float b_val = (float)b_in[(int64_t)i_n * stride_b + i_hv];
    const float x_sp  = a_val + dt_bias[i_hv];
    const float sp_x  = (x_sp <= 20.0f) ? __logf(1.0f + __expf(x_sp)) : x_sp;
    const float eg_cur   = __expf(-__expf(A_log[i_hv]) * sp_x);
    const float beta_cur = 1.0f / (1.0f + __expf(-b_val));

    // Preload previous pos ring_k and ring_eg into registers (reused across all 8 V-rows!)
    float rk0[8], rk1[8], reg[8];
    const int64_t rk_slot_base = (int64_t)slot * L * H * 128;
    const int64_t reg_slot_base = (int64_t)slot * L * HV;
    const int64_t rd_slot_base = (int64_t)slot * L * HV * 128;

    for (int j = 0; j < pos; ++j) {
        const uint32_t raw = *reinterpret_cast<const uint32_t*>(ring_k + rk_slot_base + ((int64_t)j * H + i_h) * 128 + k0_idx);
        const hip_bfloat16* bf = reinterpret_cast<const hip_bfloat16*>(&raw);
        rk0[j] = (float)bf[0];
        rk1[j] = (float)bf[1];
        reg[j] = ring_eg[reg_slot_base + (int64_t)j * HV + i_hv];
    }

    // Store current normalized k and eg to ring if not flushing
    if (!do_flush) {
        if (v_chunk == 0 && warp_id == 0) {
            if ((i_hv % (HV / H)) == 0) {
                hip_bfloat16* rk_dst = ring_k + rk_slot_base + ((int64_t)pos * H + i_h) * 128 + k0_idx;
                rk_dst[0] = hip_bfloat16(k0);
                rk_dst[1] = hip_bfloat16(k1);
            }
            if (lane == 0) {
                ring_eg[reg_slot_base + (int64_t)pos * HV + i_hv] = eg_cur;
            }
        }
    }

    hip_bfloat16* h0_head = ssm_states + (int64_t)slot * stride_h0_slot + (int64_t)i_hv * (128 * 128);

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int v_idx = v_base + r;
        const uint32_t h_raw = *reinterpret_cast<const uint32_t*>(h0_head + (int64_t)v_idx * 128 + k0_idx);
        const hip_bfloat16* h_bf = reinterpret_cast<const hip_bfloat16*>(&h_raw);
        float s0 = (float)h_bf[0];
        float s1 = (float)h_bf[1];

        // Replay pos cached rank-1 updates in registers!
        for (int j = 0; j < pos; ++j) {
            const float dj = (float)ring_d[rd_slot_base + ((int64_t)j * HV + i_hv) * 128 + v_idx];
            const float ej = reg[j];
            s0 = fmaf(s0, ej, dj * rk0[j]);
            s1 = fmaf(s1, ej, dj * rk1[j]);
        }

        // Current step update
        s0 *= eg_cur;
        s1 *= eg_cur;
        const float kv_mem = wave64_sum_f32(s0 * k0 + s1 * k1);
        const float v_val  = (float)v[(int64_t)i_n * stride_v + (int64_t)i_hv * 128 + v_idx];
        const float delta  = (v_val - kv_mem) * beta_cur;
        s0 = fmaf(delta, k0, s0);
        s1 = fmaf(delta, k1, s1);

        const float o_val = wave64_sum_f32(s0 * q0 + s1 * q1);
        if (lane == 0) {
            out[((int64_t)i_n * HV + i_hv) * 128 + v_idx] = hip_bfloat16(o_val);
            if (!do_flush) {
                ring_d[rd_slot_base + ((int64_t)pos * HV + i_hv) * 128 + v_idx] = hip_bfloat16(delta);
            }
        }
        if (do_flush) {
            hip_bfloat16* dst = h0_head + (int64_t)v_idx * 128 + k0_idx;
            dst[0] = hip_bfloat16(s0);
            dst[1] = hip_bfloat16(s1);
        }
    }
}

torch::Tensor gdn_replayssm_step_bf16_gfx928(
    torch::Tensor q, torch::Tensor k, torch::Tensor v,
    torch::Tensor a, torch::Tensor b,
    torch::Tensor A_log, torch::Tensor dt_bias,
    torch::Tensor ssm_states, torch::Tensor h0_indices,
    torch::Tensor ring_d, torch::Tensor ring_k, torch::Tensor ring_eg,
    torch::Tensor ring_pos, torch::Tensor force_flush,
    double scale
) {
    const int B  = (int)q.size(0);
    const int H  = (int)q.size(1);
    const int HV = (int)v.size(1);
    const int L  = (int)ring_d.size(1);
    auto out = torch::empty({B, HV, 128}, v.options());
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();
    hipLaunchKernelGGL(
        gdn_replayssm_step_bf16_gfx928_kernel,
        dim3(4, B * HV), dim3(256), 0, stream,
        reinterpret_cast<const hip_bfloat16*>(q.data_ptr()),
        reinterpret_cast<const hip_bfloat16*>(k.data_ptr()),
        reinterpret_cast<const hip_bfloat16*>(v.data_ptr()),
        reinterpret_cast<const hip_bfloat16*>(a.data_ptr()),
        reinterpret_cast<const hip_bfloat16*>(b.data_ptr()),
        A_log.data_ptr<float>(),
        dt_bias.data_ptr<float>(),
        reinterpret_cast<hip_bfloat16*>(ssm_states.data_ptr()),
        h0_indices.data_ptr<int32_t>(),
        reinterpret_cast<hip_bfloat16*>(ring_d.data_ptr()),
        reinterpret_cast<hip_bfloat16*>(ring_k.data_ptr()),
        ring_eg.data_ptr<float>(),
        ring_pos.data_ptr<int32_t>(),
        force_flush.data_ptr<int32_t>(),
        reinterpret_cast<hip_bfloat16*>(out.data_ptr()),
        (float)scale,
        q.stride(0), k.stride(0), v.stride(0),
        a.stride(0), b.stride(0), ssm_states.stride(0),
        H, HV, L
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gdn_replayssm_step_bf16_gfx928", &gdn_replayssm_step_bf16_gfx928, "R23 Native HIP ReplaySSM GDN Decode");
}
