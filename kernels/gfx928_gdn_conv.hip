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

// Kernel 1: Native gfx928 causal_conv1d_update (width=4, SiLU, arbitrary conv_state strides)
// Grid: ((D + 255) / 256, B), Block: (256)
__global__ void causal_conv1d_update_w4_gfx928_kernel(
    const hip_bfloat16* __restrict__ x,          // [B, D]
    hip_bfloat16*       __restrict__ conv_state, // [slots, D, 3] (strided)
    const hip_bfloat16* __restrict__ weight,     // [D, 4]
    const hip_bfloat16* __restrict__ bias,       // [D] or nullptr
    const int32_t*      __restrict__ indices,    // [B]
    hip_bfloat16*       __restrict__ out,        // [B, D]
    int B, int D, int64_t x_stride_b,
    int64_t cs_stride_s, int64_t cs_stride_d, int64_t cs_stride_w,
    bool apply_silu
) {
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int b = blockIdx.y;
    if (d >= D || b >= B) return;

    const int32_t slot = indices[b];
    if (slot < 0) {
        out[(int64_t)b * D + d] = hip_bfloat16(0.0f);
        return;
    }

    const float xv = (float)x[(int64_t)b * x_stride_b + d];
    hip_bfloat16* cs_base = conv_state + (int64_t)slot * cs_stride_s + (int64_t)d * cs_stride_d;
    const float s0 = (float)cs_base[0 * cs_stride_w];
    const float s1 = (float)cs_base[1 * cs_stride_w];
    const float s2 = (float)cs_base[2 * cs_stride_w];

    // Shift state in-place: [s1, s2, x]
    cs_base[0 * cs_stride_w] = hip_bfloat16(s1);
    cs_base[1 * cs_stride_w] = hip_bfloat16(s2);
    cs_base[2 * cs_stride_w] = hip_bfloat16(xv);

    const hip_bfloat16* w = weight + (int64_t)d * 4;
    float acc = s0 * (float)w[0] + s1 * (float)w[1] + s2 * (float)w[2] + xv * (float)w[3];
    if (bias != nullptr) {
        acc += (float)bias[d];
    }
    if (apply_silu) {
        acc = acc / (1.0f + __expf(-acc));
    }
    out[(int64_t)b * D + d] = hip_bfloat16(acc);
}

// Kernel 2: Native gfx928 Wave64 Zero-LDS GDN packed_decode (H=16, HV=32, K=128, V=128, BF16 state)
// Grid: (4, B * HV), Block: (256) = 4 Wave64 warps
// Each block handles 32 V-rows (4 warps x 8 rows/warp); each warp covers all K=128 (64 lanes x 2 bf16/lane)!
__global__ void gdn_packed_decode_bf16_gfx928_kernel(
    const hip_bfloat16* __restrict__ mixed_qkv,  // [B, stride_qkv]
    const hip_bfloat16* __restrict__ a_in,       // [B, stride_a]
    const hip_bfloat16* __restrict__ b_in,       // [B, stride_b]
    const float*        __restrict__ A_log,      // [HV]
    const float*        __restrict__ dt_bias,    // [HV]
    hip_bfloat16*       __restrict__ ssm_states, // [slots, HV, V, K]
    const int32_t*      __restrict__ indices,    // [B]
    hip_bfloat16*       __restrict__ out,        // [B, HV, V]
    float scale,
    int64_t stride_qkv, int64_t stride_a, int64_t stride_b, int64_t stride_state_slot,
    int H, int HV, bool use_l2norm
) {
    const int v_chunk = blockIdx.x;        // 0..3 (each chunk = 32 V-rows)
    const int nh      = blockIdx.y;        // 0..B*HV-1
    const int i_n     = nh / HV;
    const int i_hv    = nh % HV;
    const int i_h     = i_hv / (HV / H);

    const int warp_id = threadIdx.x >> 6;  // 0..3
    const int lane    = threadIdx.x & 63;  // 0..63
    const int k0_idx  = lane << 1;         // 0, 2, ..., 126

    const int32_t slot = indices[i_n];
    hip_bfloat16* o_head = out + ((int64_t)i_n * HV + i_hv) * 128;

    if (slot < 0) {
        const int v_start = v_chunk * 32 + warp_id * 8;
        if (lane < 8) {
            o_head[v_start + lane] = hip_bfloat16(0.0f);
        }
        return;
    }

    const hip_bfloat16* qkv_row = mixed_qkv + (int64_t)i_n * stride_qkv;
    const hip_bfloat16* q_ptr = qkv_row + i_h * 128;
    const hip_bfloat16* k_ptr = qkv_row + H * 128 + i_h * 128;
    const hip_bfloat16* v_ptr = qkv_row + 2 * H * 128 + i_hv * 128;

    // Load 2 bf16 elements of q and k per lane (coalesced 256B per warp!)
    const uint32_t q_raw = *reinterpret_cast<const uint32_t*>(q_ptr + k0_idx);
    const uint32_t k_raw = *reinterpret_cast<const uint32_t*>(k_ptr + k0_idx);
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
    q0 *= scale;
    q1 *= scale;

    // Gating scalars (identical across all lanes in warp)
    const float a_val = (float)a_in[(int64_t)i_n * stride_a + i_hv];
    const float b_val = (float)b_in[(int64_t)i_n * stride_b + i_hv];
    const float x_sp  = a_val + dt_bias[i_hv];
    const float sp_x  = (x_sp <= 20.0f) ? __logf(1.0f + __expf(x_sp)) : x_sp;
    const float exp_g = __expf(-__expf(A_log[i_hv]) * sp_x);
    // Match Triton: sigmoid(b).to(bf16).to(fp32)
    const float beta  = (float)hip_bfloat16(1.0f / (1.0f + __expf(-b_val)));

    hip_bfloat16* h_head = ssm_states + (int64_t)slot * stride_state_slot + (int64_t)i_hv * (128 * 128);
    const int v_base = v_chunk * 32 + warp_id * 8;

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int v_idx = v_base + r;
        uint32_t* h_ptr = reinterpret_cast<uint32_t*>(h_head + (int64_t)v_idx * 128 + k0_idx);
        const uint32_t h_raw = *h_ptr;
        const hip_bfloat16* h_bf = reinterpret_cast<const hip_bfloat16*>(&h_raw);

        float s0 = (float)h_bf[0] * exp_g;
        float s1 = (float)h_bf[1] * exp_g;

        const float kv_mem = wave64_sum_f32(s0 * k0 + s1 * k1);
        const float v_val  = (float)v_ptr[v_idx];
        const float delta  = (v_val - kv_mem) * beta;

        s0 += delta * k0;
        s1 += delta * k1;

        hip_bfloat16 h_out[2] = { hip_bfloat16(s0), hip_bfloat16(s1) };
        *h_ptr = *reinterpret_cast<const uint32_t*>(h_out);

        const float o_val = wave64_sum_f32(s0 * q0 + s1 * q1);
        if (lane == 0) {
            o_head[v_idx] = hip_bfloat16(o_val);
        }
    }
}

torch::Tensor gfx928_causal_conv1d_update(
    torch::Tensor x,
    torch::Tensor conv_state,
    torch::Tensor weight,
    c10::optional<torch::Tensor> bias_opt,
    torch::Tensor conv_state_indices,
    bool apply_silu
) {
    auto x_c = x.stride(-1) == 1 ? x : x.contiguous();
    auto w_c = weight.is_contiguous() ? weight : weight.contiguous();
    auto idx = (conv_state_indices.scalar_type() == torch::kInt32 && conv_state_indices.is_contiguous())
                   ? conv_state_indices : conv_state_indices.to(torch::kInt32).contiguous();

    const int B = x_c.size(0);
    const int D = x_c.size(1);
    auto out = torch::empty({B, D}, x_c.options());

    const hip_bfloat16* bias_ptr = nullptr;
    torch::Tensor b_c;
    if (bias_opt.has_value() && bias_opt.value().defined()) {
        b_c = bias_opt.value().is_contiguous() ? bias_opt.value() : bias_opt.value().contiguous();
        bias_ptr = reinterpret_cast<const hip_bfloat16*>(b_c.data_ptr());
    }

    hipStream_t stream = (hipStream_t)c10::hip::getCurrentHIPStream().stream();
    dim3 grid((D + 255) / 256, B);
    hipLaunchKernelGGL(
        causal_conv1d_update_w4_gfx928_kernel, grid, dim3(256), 0, stream,
        reinterpret_cast<const hip_bfloat16*>(x_c.data_ptr()),
        reinterpret_cast<hip_bfloat16*>(conv_state.data_ptr()),
        reinterpret_cast<const hip_bfloat16*>(w_c.data_ptr()),
        bias_ptr,
        idx.data_ptr<int32_t>(),
        reinterpret_cast<hip_bfloat16*>(out.data_ptr()),
        B, D, x_c.stride(0),
        conv_state.stride(0), conv_state.stride(1), conv_state.stride(2),
        apply_silu
    );
    return out;
}

torch::Tensor gfx928_gdn_packed_decode(
    torch::Tensor mixed_qkv,
    torch::Tensor a,
    torch::Tensor b,
    torch::Tensor A_log,
    torch::Tensor dt_bias,
    double scale,
    torch::Tensor ssm_states,
    torch::Tensor out,
    torch::Tensor ssm_state_indices,
    bool use_qk_l2norm
) {
    auto A_f = (A_log.scalar_type() == torch::kFloat32 && A_log.is_contiguous()) ? A_log : A_log.to(torch::kFloat32).contiguous();
    auto dt_f = (dt_bias.scalar_type() == torch::kFloat32 && dt_bias.is_contiguous()) ? dt_bias : dt_bias.to(torch::kFloat32).contiguous();
    auto idx = (ssm_state_indices.scalar_type() == torch::kInt32 && ssm_state_indices.is_contiguous())
                   ? ssm_state_indices : ssm_state_indices.to(torch::kInt32).contiguous();

    const int B  = mixed_qkv.size(0);
    const int HV = ssm_states.size(1);
    const int K  = ssm_states.size(3); // 128
    const int V  = ssm_states.size(2); // 128
    const int H  = (mixed_qkv.size(1) - HV * V) / (2 * K); // 16

    hipStream_t stream = (hipStream_t)c10::hip::getCurrentHIPStream().stream();
    dim3 grid(4, B * HV);
    hipLaunchKernelGGL(
        gdn_packed_decode_bf16_gfx928_kernel, grid, dim3(256), 0, stream,
        reinterpret_cast<const hip_bfloat16*>(mixed_qkv.data_ptr()),
        reinterpret_cast<const hip_bfloat16*>(a.data_ptr()),
        reinterpret_cast<const hip_bfloat16*>(b.data_ptr()),
        A_f.data_ptr<float>(),
        dt_f.data_ptr<float>(),
        reinterpret_cast<hip_bfloat16*>(ssm_states.data_ptr()),
        idx.data_ptr<int32_t>(),
        reinterpret_cast<hip_bfloat16*>(out.data_ptr()),
        (float)scale,
        mixed_qkv.stride(0), a.stride(0), b.stride(0), ssm_states.stride(0),
        H, HV, use_qk_l2norm
    );
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("causal_conv1d_update", &gfx928_causal_conv1d_update, "K100AI gfx928 native causal_conv1d_update w=4");
    m.def("gdn_packed_decode", &gfx928_gdn_packed_decode, "K100AI gfx928 native Wave64 Zero-LDS GDN packed_decode");
}
