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

// Kernel 1: Native gfx928 fused_qkvzba_causal_conv1d_update_contiguous (width=4, bf16)
// Grid: ((qkv_dim + 255) / 256, B), Block: (256)
__global__ void fused_qkvzba_conv1d_w4_gfx928_kernel(
    const hip_bfloat16* __restrict__ mixed_qkvz,  // [B, stride_qkvz]
    const hip_bfloat16* __restrict__ mixed_ba,    // [B, stride_ba]
    hip_bfloat16*       __restrict__ conv_state,  // [slots, qkv_dim, 3] (strided)
    const hip_bfloat16* __restrict__ conv_weight, // [qkv_dim, 4]
    const hip_bfloat16* __restrict__ conv_bias,   // [qkv_dim] or nullptr
    const int32_t*      __restrict__ indices,     // [B]
    hip_bfloat16*       __restrict__ out_qkv,     // [B, qkv_dim]
    hip_bfloat16*       __restrict__ out_z,       // [B, v_dim]
    hip_bfloat16*       __restrict__ out_b,       // [B, num_v_heads]
    hip_bfloat16*       __restrict__ out_a,       // [B, num_v_heads]
    int B, int qkv_dim, int v_dim, int num_v_heads,
    int64_t stride_qkvz, int64_t stride_ba,
    int64_t cs_s0, int64_t cs_s1, int64_t cs_s2,
    int pad_slot_id, bool apply_silu
) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    if (d >= qkv_dim || b >= B) return;

    const hip_bfloat16* qkvz_row = mixed_qkvz + (int64_t)b * stride_qkvz;
    const hip_bfloat16 x_bf = qkvz_row[d];
    const int32_t slot = indices[b];

    if (slot != pad_slot_id && slot >= 0) {
        const float xv = (float)x_bf;
        hip_bfloat16* cs_base = conv_state + (int64_t)slot * cs_s0 + (int64_t)d * cs_s1;
        const float s0 = (float)cs_base[0 * cs_s2];
        const float s1 = (float)cs_base[1 * cs_s2];
        const float s2 = (float)cs_base[2 * cs_s2];

        cs_base[0 * cs_s2] = hip_bfloat16(s1);
        cs_base[1 * cs_s2] = hip_bfloat16(s2);
        cs_base[2 * cs_s2] = x_bf;

        const hip_bfloat16* w = conv_weight + (int64_t)d * 4;
        float acc = s0 * (float)w[0] + s1 * (float)w[1] + s2 * (float)w[2] + xv * (float)w[3];
        if (conv_bias != nullptr) acc += (float)conv_bias[d];
        if (apply_silu) acc = acc / (1.0f + __expf(-acc));
        out_qkv[(int64_t)b * qkv_dim + d] = hip_bfloat16(acc);
    } else {
        out_qkv[(int64_t)b * qkv_dim + d] = x_bf;
    }

    if (d < v_dim) {
        out_z[(int64_t)b * v_dim + d] = qkvz_row[qkv_dim + d];
    }
    if (d < num_v_heads) {
        const hip_bfloat16* ba_row = mixed_ba + (int64_t)b * stride_ba;
        out_b[(int64_t)b * num_v_heads + d] = ba_row[d];
        out_a[(int64_t)b * num_v_heads + d] = ba_row[num_v_heads + d];
    }
}

// Kernel 2a: GDN packed_decode 4-way V-split (optimal for B <= 6)
__global__ void gdn_packed_decode_split4_gfx928_kernel(
    const hip_bfloat16* __restrict__ mixed_qkv,
    const hip_bfloat16* __restrict__ a_in,
    const hip_bfloat16* __restrict__ b_in,
    const float*        __restrict__ A_log,
    const float*        __restrict__ dt_bias,
    hip_bfloat16*       __restrict__ ssm_states,
    const int32_t*      __restrict__ indices,
    hip_bfloat16*       __restrict__ out,
    float scale,
    int64_t stride_qkv, int64_t stride_a, int64_t stride_b, int64_t stride_state_slot,
    int H, int HV, bool use_l2norm
) {
    const int v_chunk = blockIdx.x;
    const int nh      = blockIdx.y;
    const int i_n     = nh / HV;
    const int i_hv    = nh % HV;
    const int i_h     = i_hv / (HV / H);
    const int warp_id = threadIdx.x >> 6;
    const int lane    = threadIdx.x & 63;
    const int k0_idx  = lane << 1;

    const int32_t slot = indices[i_n];
    hip_bfloat16* o_head = out + ((int64_t)i_n * HV + i_hv) * 128;
    if (slot < 0) {
        const int v_start = v_chunk * 32 + warp_id * 8;
        if (lane < 8) o_head[v_start + lane] = hip_bfloat16(0.0f);
        return;
    }

    const hip_bfloat16* qkv_row = mixed_qkv + (int64_t)i_n * stride_qkv;
    const uint32_t q_raw = *reinterpret_cast<const uint32_t*>(qkv_row + i_h * 128 + k0_idx);
    const uint32_t k_raw = *reinterpret_cast<const uint32_t*>(qkv_row + H * 128 + i_h * 128 + k0_idx);
    const hip_bfloat16* v_ptr = qkv_row + 2 * H * 128 + i_hv * 128;
    const hip_bfloat16* q_bf = reinterpret_cast<const hip_bfloat16*>(&q_raw);
    const hip_bfloat16* k_bf = reinterpret_cast<const hip_bfloat16*>(&k_raw);
    float q0 = (float)q_bf[0], q1 = (float)q_bf[1];
    float k0 = (float)k_bf[0], k1 = (float)k_bf[1];
    if (use_l2norm) {
        const float q_inv = rsqrtf(wave64_sum_f32(q0 * q0 + q1 * q1) + 1e-6f);
        const float k_inv = rsqrtf(wave64_sum_f32(k0 * k0 + k1 * k1) + 1e-6f);
        q0 *= q_inv; q1 *= q_inv; k0 *= k_inv; k1 *= k_inv;
    }
    q0 *= scale; q1 *= scale;

    const float x_sp  = (float)a_in[(int64_t)i_n * stride_a + i_hv] + dt_bias[i_hv];
    const float sp_x  = (x_sp <= 20.0f) ? __logf(1.0f + __expf(x_sp)) : x_sp;
    const float exp_g = __expf(-__expf(A_log[i_hv]) * sp_x);
    const float beta  = (float)hip_bfloat16(1.0f / (1.0f + __expf(-(float)b_in[(int64_t)i_n * stride_b + i_hv])));

    hip_bfloat16* h_head = ssm_states + (int64_t)slot * stride_state_slot + (int64_t)i_hv * 16384;
    const int v_base = v_chunk * 32 + warp_id * 8;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int v_idx = v_base + r;
        uint32_t* h_ptr = reinterpret_cast<uint32_t*>(h_head + (int64_t)v_idx * 128 + k0_idx);
        const uint32_t h_raw = *h_ptr;
        const hip_bfloat16* h_bf = reinterpret_cast<const hip_bfloat16*>(&h_raw);
        float s0 = (float)h_bf[0] * exp_g;
        float s1 = (float)h_bf[1] * exp_g;
        const float delta = ((float)v_ptr[v_idx] - wave64_sum_f32(s0 * k0 + s1 * k1)) * beta;
        s0 += delta * k0; s1 += delta * k1;
        hip_bfloat16 h_out[2] = { hip_bfloat16(s0), hip_bfloat16(s1) };
        *h_ptr = *reinterpret_cast<const uint32_t*>(h_out);
        const float o_val = wave64_sum_f32(s0 * q0 + s1 * q1);
        if (lane == 0) o_head[v_idx] = hip_bfloat16(o_val);
    }
}

// Kernel 2b: GDN packed_decode Zero-Split (1 block = 1 head, 4 warps x 32 V-rows, optimal for B >= 7!)
// Grid: (B * HV), Block: (256)
__global__ void gdn_packed_decode_nosplit_gfx928_kernel(
    const hip_bfloat16* __restrict__ mixed_qkv,
    const hip_bfloat16* __restrict__ a_in,
    const hip_bfloat16* __restrict__ b_in,
    const float*        __restrict__ A_log,
    const float*        __restrict__ dt_bias,
    hip_bfloat16*       __restrict__ ssm_states,
    const int32_t*      __restrict__ indices,
    hip_bfloat16*       __restrict__ out,
    float scale,
    int64_t stride_qkv, int64_t stride_a, int64_t stride_b, int64_t stride_state_slot,
    int H, int HV, bool use_l2norm
) {
    const int nh      = blockIdx.x;
    const int i_n     = nh / HV;
    const int i_hv    = nh % HV;
    const int i_h     = i_hv / (HV / H);
    const int warp_id = threadIdx.x >> 6;
    const int lane    = threadIdx.x & 63;
    const int k0_idx  = lane << 1;

    const int32_t slot = indices[i_n];
    hip_bfloat16* o_head = out + ((int64_t)i_n * HV + i_hv) * 128;
    if (slot < 0) {
        if (lane < 32) o_head[warp_id * 32 + lane] = hip_bfloat16(0.0f);
        return;
    }

    const hip_bfloat16* qkv_row = mixed_qkv + (int64_t)i_n * stride_qkv;
    const uint32_t q_raw = *reinterpret_cast<const uint32_t*>(qkv_row + i_h * 128 + k0_idx);
    const uint32_t k_raw = *reinterpret_cast<const uint32_t*>(qkv_row + H * 128 + i_h * 128 + k0_idx);
    const hip_bfloat16* v_ptr = qkv_row + 2 * H * 128 + i_hv * 128;
    const hip_bfloat16* q_bf = reinterpret_cast<const hip_bfloat16*>(&q_raw);
    const hip_bfloat16* k_bf = reinterpret_cast<const hip_bfloat16*>(&k_raw);
    float q0 = (float)q_bf[0], q1 = (float)q_bf[1];
    float k0 = (float)k_bf[0], k1 = (float)k_bf[1];
    if (use_l2norm) {
        const float q_inv = rsqrtf(wave64_sum_f32(q0 * q0 + q1 * q1) + 1e-6f);
        const float k_inv = rsqrtf(wave64_sum_f32(k0 * k0 + k1 * k1) + 1e-6f);
        q0 *= q_inv; q1 *= q_inv; k0 *= k_inv; k1 *= k_inv;
    }
    q0 *= scale; q1 *= scale;

    const float x_sp  = (float)a_in[(int64_t)i_n * stride_a + i_hv] + dt_bias[i_hv];
    const float sp_x  = (x_sp <= 20.0f) ? __logf(1.0f + __expf(x_sp)) : x_sp;
    const float exp_g = __expf(-__expf(A_log[i_hv]) * sp_x);
    const float beta  = (float)hip_bfloat16(1.0f / (1.0f + __expf(-(float)b_in[(int64_t)i_n * stride_b + i_hv])));

    hip_bfloat16* h_head = ssm_states + (int64_t)slot * stride_state_slot + (int64_t)i_hv * 16384;
    const int v_base = warp_id * 32;
    #pragma unroll 4
    for (int r = 0; r < 32; ++r) {
        const int v_idx = v_base + r;
        uint32_t* h_ptr = reinterpret_cast<uint32_t*>(h_head + (int64_t)v_idx * 128 + k0_idx);
        const uint32_t h_raw = *h_ptr;
        const hip_bfloat16* h_bf = reinterpret_cast<const hip_bfloat16*>(&h_raw);
        float s0 = (float)h_bf[0] * exp_g;
        float s1 = (float)h_bf[1] * exp_g;
        const float delta = ((float)v_ptr[v_idx] - wave64_sum_f32(s0 * k0 + s1 * k1)) * beta;
        s0 += delta * k0; s1 += delta * k1;
        hip_bfloat16 h_out[2] = { hip_bfloat16(s0), hip_bfloat16(s1) };
        *h_ptr = *reinterpret_cast<const uint32_t*>(h_out);
        const float o_val = wave64_sum_f32(s0 * q0 + s1 * q1);
        if (lane == 0) o_head[v_idx] = hip_bfloat16(o_val);
    }
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor> gfx928_fused_qkvzba_conv1d(
    torch::Tensor mixed_qkvz,
    torch::Tensor mixed_ba,
    torch::Tensor conv_state,
    torch::Tensor conv_weight,
    c10::optional<torch::Tensor> conv_bias_opt,
    torch::Tensor conv_state_indices,
    int qkv_dim, int v_dim, int num_v_heads, int head_v_dim,
    int pad_slot_id, bool apply_silu
) {
    const int B = mixed_qkvz.size(0);
    auto opts = mixed_qkvz.options();
    auto out_qkv = torch::empty({B, qkv_dim}, opts);
    auto out_z   = torch::empty({B, num_v_heads, head_v_dim}, opts);
    auto out_b   = torch::empty({B, num_v_heads}, mixed_ba.options());
    auto out_a   = torch::empty({B, num_v_heads}, mixed_ba.options());

    auto idx = (conv_state_indices.scalar_type() == torch::kInt32 && conv_state_indices.is_contiguous())
                   ? conv_state_indices : conv_state_indices.to(torch::kInt32).contiguous();
    auto w_c = conv_weight.is_contiguous() ? conv_weight : conv_weight.contiguous();
    const hip_bfloat16* bias_ptr = nullptr;
    torch::Tensor b_c;
    if (conv_bias_opt.has_value() && conv_bias_opt.value().defined()) {
        b_c = conv_bias_opt.value().is_contiguous() ? conv_bias_opt.value() : conv_bias_opt.value().contiguous();
        bias_ptr = reinterpret_cast<const hip_bfloat16*>(b_c.data_ptr());
    }

    hipStream_t stream = (hipStream_t)c10::hip::getCurrentHIPStream().stream();
    dim3 grid((qkv_dim + 255) / 256, B);
    hipLaunchKernelGGL(
        fused_qkvzba_conv1d_w4_gfx928_kernel, grid, dim3(256), 0, stream,
        reinterpret_cast<const hip_bfloat16*>(mixed_qkvz.data_ptr()),
        reinterpret_cast<const hip_bfloat16*>(mixed_ba.data_ptr()),
        reinterpret_cast<hip_bfloat16*>(conv_state.data_ptr()),
        reinterpret_cast<const hip_bfloat16*>(w_c.data_ptr()),
        bias_ptr,
        idx.data_ptr<int32_t>(),
        reinterpret_cast<hip_bfloat16*>(out_qkv.data_ptr()),
        reinterpret_cast<hip_bfloat16*>(out_z.data_ptr()),
        reinterpret_cast<hip_bfloat16*>(out_b.data_ptr()),
        reinterpret_cast<hip_bfloat16*>(out_a.data_ptr()),
        B, qkv_dim, v_dim, num_v_heads,
        mixed_qkvz.stride(0), mixed_ba.stride(0),
        conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
        pad_slot_id, apply_silu
    );
    return std::make_tuple(out_qkv, out_z, out_b, out_a);
}

torch::Tensor gfx928_gdn_packed_decode_v2(
    torch::Tensor mixed_qkv, torch::Tensor a, torch::Tensor b,
    torch::Tensor A_log, torch::Tensor dt_bias, double scale,
    torch::Tensor ssm_states, torch::Tensor out, torch::Tensor ssm_state_indices,
    bool use_qk_l2norm
) {
    auto A_f = (A_log.scalar_type() == torch::kFloat32 && A_log.is_contiguous()) ? A_log : A_log.to(torch::kFloat32).contiguous();
    auto dt_f = (dt_bias.scalar_type() == torch::kFloat32 && dt_bias.is_contiguous()) ? dt_bias : dt_bias.to(torch::kFloat32).contiguous();
    auto idx = (ssm_state_indices.scalar_type() == torch::kInt32 && ssm_state_indices.is_contiguous())
                   ? ssm_state_indices : ssm_state_indices.to(torch::kInt32).contiguous();
    const int B  = mixed_qkv.size(0);
    const int HV = ssm_states.size(1);
    const int K  = ssm_states.size(3);
    const int V  = ssm_states.size(2);
    const int H  = (mixed_qkv.size(1) - HV * V) / (2 * K);
    hipStream_t stream = (hipStream_t)c10::hip::getCurrentHIPStream().stream();

    if (B <= 6) {
        hipLaunchKernelGGL(
            gdn_packed_decode_split4_gfx928_kernel, dim3(4, B * HV), dim3(256), 0, stream,
            reinterpret_cast<const hip_bfloat16*>(mixed_qkv.data_ptr()),
            reinterpret_cast<const hip_bfloat16*>(a.data_ptr()),
            reinterpret_cast<const hip_bfloat16*>(b.data_ptr()),
            A_f.data_ptr<float>(), dt_f.data_ptr<float>(),
            reinterpret_cast<hip_bfloat16*>(ssm_states.data_ptr()),
            idx.data_ptr<int32_t>(), reinterpret_cast<hip_bfloat16*>(out.data_ptr()),
            (float)scale, mixed_qkv.stride(0), a.stride(0), b.stride(0), ssm_states.stride(0),
            H, HV, use_qk_l2norm
        );
    } else {
        hipLaunchKernelGGL(
            gdn_packed_decode_nosplit_gfx928_kernel, dim3(B * HV), dim3(256), 0, stream,
            reinterpret_cast<const hip_bfloat16*>(mixed_qkv.data_ptr()),
            reinterpret_cast<const hip_bfloat16*>(a.data_ptr()),
            reinterpret_cast<const hip_bfloat16*>(b.data_ptr()),
            A_f.data_ptr<float>(), dt_f.data_ptr<float>(),
            reinterpret_cast<hip_bfloat16*>(ssm_states.data_ptr()),
            idx.data_ptr<int32_t>(), reinterpret_cast<hip_bfloat16*>(out.data_ptr()),
            (float)scale, mixed_qkv.stride(0), a.stride(0), b.stride(0), ssm_states.stride(0),
            H, HV, use_qk_l2norm
        );
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_qkvzba_conv1d", &gfx928_fused_qkvzba_conv1d, "fused_qkvzba_conv1d");
    m.def("gdn_packed_decode", &gfx928_gdn_packed_decode_v2, "gdn_packed_decode");
}
