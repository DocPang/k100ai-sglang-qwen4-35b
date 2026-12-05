#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <torch/extension.h>
#include <c10/hip/HIPStream.h>
#include <cstdint>
#include <cmath>

static __device__ __forceinline__ int32_t sdot4_i8(int32_t a, int32_t b, int32_t acc) {
    return __builtin_amdgcn_sdot4(a, b, acc, false);
}

static __device__ __forceinline__ int32_t wave64_sum_i32(int32_t v) {
    v += __shfl_down(v, 32, 64);
    v += __shfl_down(v, 16, 64);
    v += __shfl_down(v, 8, 64);
    v += __shfl_down(v, 4, 64);
    v += __shfl_down(v, 2, 64);
    v += __shfl_down(v, 1, 64);
    return v;
}

static __device__ __forceinline__ float wave64_max_f32(float v) {
    v = fmaxf(v, __shfl_xor(v, 32, 64));
    v = fmaxf(v, __shfl_xor(v, 16, 64));
    v = fmaxf(v, __shfl_xor(v, 8, 64));
    v = fmaxf(v, __shfl_xor(v, 4, 64));
    v = fmaxf(v, __shfl_xor(v, 2, 64));
    v = fmaxf(v, __shfl_xor(v, 1, 64));
    return v;
}

// Kernel 1: Fused w13 (gate + up) + SiLU + mul -> mid_f32[M*topk, inter]
// Grid: (inter / 4, M * topk), Block: (256) = 4 Wave64 warps
// Requires K % 1024 == 0 (for Qwen4-35B-A3B, K=2048 -> 2 iterations of 16B/lane!)
__global__ void moe_w13_silu_gfx928_kernel(
    const int8_t* __restrict__ a_q,       // [M, K]
    const float*  __restrict__ a_scale,   // [M]
    const int8_t* __restrict__ w13,       // [E, 2*inter, K]
    const float*  __restrict__ w13_scale, // [E, 2*inter]
    const int32_t* __restrict__ topk_ids, // [M * topk]
    float* __restrict__ mid_out,          // [M * topk, inter]
    int K, int inter, int topk
) {
    const int slot = blockIdx.y;
    const int m = slot / topk;
    const int warp_id = threadIdx.x >> 6; // 0..3
    const int lane = threadIdx.x & 63;    // 0..63
    const int r = blockIdx.x * 4 + warp_id;
    if (r >= inter) return;

    const int eid = topk_ids[slot];
    const int64_t e_off = (int64_t)eid * (2 * inter) * K;
    const int8_t* wg_ptr = w13 + e_off + (int64_t)r * K;
    const int8_t* wu_ptr = w13 + e_off + (int64_t)(r + inter) * K;
    const int8_t* x_ptr  = a_q + (int64_t)m * K;

    int32_t acc_g = 0;
    int32_t acc_u = 0;

    // 64 lanes * 16 bytes = 1024 bytes per step
    const int n_steps = K >> 10;
    for (int step = 0; step < n_steps; ++step) {
        const int off = (step << 10) + (lane << 4);
        const int4 xv = *reinterpret_cast<const int4*>(x_ptr + off);
        const int4 gv = *reinterpret_cast<const int4*>(wg_ptr + off);
        const int4 uv = *reinterpret_cast<const int4*>(wu_ptr + off);
        acc_g = sdot4_i8(xv.x, gv.x, acc_g);
        acc_g = sdot4_i8(xv.y, gv.y, acc_g);
        acc_g = sdot4_i8(xv.z, gv.z, acc_g);
        acc_g = sdot4_i8(xv.w, gv.w, acc_g);
        acc_u = sdot4_i8(xv.x, uv.x, acc_u);
        acc_u = sdot4_i8(xv.y, uv.y, acc_u);
        acc_u = sdot4_i8(xv.z, uv.z, acc_u);
        acc_u = sdot4_i8(xv.w, uv.w, acc_u);
    }

    acc_g = wave64_sum_i32(acc_g);
    acc_u = wave64_sum_i32(acc_u);

    if (lane == 0) {
        const float sa = a_scale[m];
        const int64_t s_off = (int64_t)eid * (2 * inter);
        const float g = (float)acc_g * sa * w13_scale[s_off + r];
        const float u = (float)acc_u * sa * w13_scale[s_off + r + inter];
        const float silu_g = g / (1.0f + __expf(-g));
        mid_out[(int64_t)slot * inter + r] = silu_g * u;
    }
}

// Kernel 2: Per-slot dynamic INT8 quantization of mid_f32[M*topk, inter]
// Grid: (M * topk), Block: (64) — for inter=512, each lane handles 8 floats!
__global__ void quant_mid_512_gfx928_kernel(
    const float* __restrict__ mid_in,  // [M*topk, inter]
    int8_t* __restrict__ mid_q,        // [M*topk, inter]
    float*  __restrict__ mid_scale,    // [M*topk]
    int inter
) {
    const int slot = blockIdx.x;
    const int lane = threadIdx.x; // 0..63
    const float* src = mid_in + (int64_t)slot * inter;
    int8_t* dst = mid_q + (int64_t)slot * inter;

    // inter=512 -> 8 floats = two float4 per lane
    const float4 v0 = *reinterpret_cast<const float4*>(src + lane * 8);
    const float4 v1 = *reinterpret_cast<const float4*>(src + lane * 8 + 4);
    float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    amax = wave64_max_f32(amax);
    const float scale = fmaxf(amax, 1e-8f) * (1.0f / 127.0f);
    const float inv_s = 127.0f / fmaxf(amax, 1e-8f);

    if (lane == 0) mid_scale[slot] = scale;

    auto q8 = [inv_s](float v) -> int8_t {
        float q = rintf(v * inv_s);
        q = fminf(fmaxf(q, -127.0f), 127.0f);
        return (int8_t)((int)q);
    };
    int8_t out_b[8];
    out_b[0] = q8(v0.x); out_b[1] = q8(v0.y); out_b[2] = q8(v0.z); out_b[3] = q8(v0.w);
    out_b[4] = q8(v1.x); out_b[5] = q8(v1.y); out_b[6] = q8(v1.z); out_b[7] = q8(v1.w);
    *reinterpret_cast<int2*>(dst + lane * 8) = *reinterpret_cast<const int2*>(out_b);
}

// Kernel 3: Fused w2 (down_proj) + topk_weight reduction across k=0..topk-1 (ZERO atomics!)
// Grid: (H / 4, M), Block: (256) = 4 Wave64 warps
// Requires inter == 512 (64 lanes * 8 bytes = 512 bytes in 1 step!)
__global__ void moe_w2_reduce_gfx928_kernel(
    const int8_t*  __restrict__ mid_q,        // [M, topk, 512]
    const float*   __restrict__ mid_scale,    // [M, topk]
    const int8_t*  __restrict__ w2,           // [E, H, 512]
    const float*   __restrict__ w2_scale,     // [E, H]
    const int32_t* __restrict__ topk_ids,     // [M, topk]
    const float*   __restrict__ topk_weights, // [M, topk]
    hip_bfloat16*  __restrict__ out,          // [M, H]
    int H, int inter, int topk
) {
    const int m = blockIdx.y;
    const int warp_id = threadIdx.x >> 6; // 0..3
    const int lane = threadIdx.x & 63;    // 0..63
    const int h = blockIdx.x * 4 + warp_id;
    if (h >= H) return;

    float total = 0.0f;
    const int base_slot = m * topk;
    for (int k = 0; k < topk; ++k) {
        const int slot = base_slot + k;
        const int eid = topk_ids[slot];
        const int8_t* x_ptr = mid_q + (int64_t)slot * inter + (lane << 3);
        const int8_t* w_ptr = w2 + ((int64_t)eid * H + h) * inter + (lane << 3);
        const int2 xv = *reinterpret_cast<const int2*>(x_ptr);
        const int2 wv = *reinterpret_cast<const int2*>(w_ptr);
        int32_t acc = sdot4_i8(xv.x, wv.x, 0);
        acc = sdot4_i8(xv.y, wv.y, acc);
        acc = wave64_sum_i32(acc);
        if (lane == 0) {
            total += (float)acc * mid_scale[slot] * w2_scale[(int64_t)eid * H + h] * topk_weights[slot];
        }
    }
    if (lane == 0) {
        out[(int64_t)m * H + h] = hip_bfloat16(total);
    }
}

torch::Tensor gfx928_int8_moe_forward(
    torch::Tensor a_q,          // [M, K] int8
    torch::Tensor a_scale,      // [M] or [M, 1] float32
    torch::Tensor w13,          // [E, 2*inter, K] int8
    torch::Tensor w13_scale,    // [E, 2*inter, 1] float32
    torch::Tensor w2,           // [E, H, inter] int8
    torch::Tensor w2_scale,     // [E, H, 1] float32
    torch::Tensor topk_ids,     // [M, topk] int32
    torch::Tensor topk_weights  // [M, topk] float32
) {
    const int M = a_q.size(0);
    const int K = a_q.size(1);
    const int inter = w2.size(2);
    const int H = w2.size(1);
    const int topk = topk_ids.size(1);

    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(a_q.device());
    auto opts_i8  = torch::TensorOptions().dtype(torch::kInt8).device(a_q.device());
    auto opts_bf  = torch::TensorOptions().dtype(torch::kBFloat16).device(a_q.device());

    auto mid_f32 = torch::empty({M * topk, inter}, opts_f32);
    auto mid_q   = torch::empty({M * topk, inter}, opts_i8);
    auto mid_s   = torch::empty({M * topk}, opts_f32);
    auto out     = torch::empty({M, H}, opts_bf);

    hipStream_t stream = (hipStream_t)c10::hip::getCurrentHIPStream().stream();

    dim3 grid1((inter + 3) / 4, M * topk);
    hipLaunchKernelGGL(
        moe_w13_silu_gfx928_kernel, grid1, dim3(256), 0, stream,
        a_q.data_ptr<int8_t>(),
        a_scale.data_ptr<float>(),
        w13.data_ptr<int8_t>(),
        w13_scale.data_ptr<float>(),
        topk_ids.data_ptr<int32_t>(),
        mid_f32.data_ptr<float>(),
        K, inter, topk
    );

    hipLaunchKernelGGL(
        quant_mid_512_gfx928_kernel, dim3(M * topk), dim3(64), 0, stream,
        mid_f32.data_ptr<float>(),
        mid_q.data_ptr<int8_t>(),
        mid_s.data_ptr<float>(),
        inter
    );

    dim3 grid3((H + 3) / 4, M);
    hipLaunchKernelGGL(
        moe_w2_reduce_gfx928_kernel, grid3, dim3(256), 0, stream,
        mid_q.data_ptr<int8_t>(),
        mid_s.data_ptr<float>(),
        w2.data_ptr<int8_t>(),
        w2_scale.data_ptr<float>(),
        topk_ids.data_ptr<int32_t>(),
        topk_weights.data_ptr<float>(),
        reinterpret_cast<hip_bfloat16*>(out.data_ptr()),
        H, inter, topk
    );

    return out;
}


// Kernel 0: Per-token dynamic INT8 quantization of x_bf16[M, K] (K % 512 == 0)
// Grid: (M), Block: (64) — for K=2048, 4 steps x 8 bf16/lane = 32 elems/lane (coalesced 16B loads!)
__global__ void quant_bf16_to_i8_gfx928_kernel(
    const hip_bfloat16* __restrict__ x_in, // [M, K]
    int8_t* __restrict__ a_q,              // [M, K]
    float*  __restrict__ a_scale,          // [M]
    int K
) {
    const int m = blockIdx.x;
    const int lane = threadIdx.x; // 0..63
    const hip_bfloat16* src = x_in + (int64_t)m * K;
    int8_t* dst = a_q + (int64_t)m * K;

    const int n_steps = K >> 9; // K / 512 (for K=2048 -> 4)
    float vals[32];
    float amax = 0.0f;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        if (step >= n_steps) break;
        const int off = (step << 9) + (lane << 3);
        const int4 raw = *reinterpret_cast<const int4*>(src + off);
        const hip_bfloat16* bf = reinterpret_cast<const hip_bfloat16*>(&raw);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = (float)bf[i];
            vals[step * 8 + i] = v;
            amax = fmaxf(amax, fabsf(v));
        }
    }
    amax = wave64_max_f32(amax);
    const float denom = fmaxf(amax, 1e-8f);
    const float scale = denom * (1.0f / 127.0f);
    const float inv_s = 127.0f / denom;
    if (lane == 0) a_scale[m] = scale;

    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        if (step >= n_steps) break;
        const int off = (step << 9) + (lane << 3);
        int8_t out_b[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float q = rintf(vals[step * 8 + i] * inv_s);
            q = fminf(fmaxf(q, -127.0f), 127.0f);
            out_b[i] = (int8_t)((int)q);
        }
        *reinterpret_cast<int2*>(dst + off) = *reinterpret_cast<const int2*>(out_b);
    }
}

torch::Tensor gfx928_int8_moe_forward_bf16(
    torch::Tensor x_bf16,       // [M, K] bfloat16
    torch::Tensor w13,          // [E, 2*inter, K] int8
    torch::Tensor w13_scale,    // [E, 2*inter, 1] float32
    torch::Tensor w2,           // [E, H, inter] int8
    torch::Tensor w2_scale,     // [E, H, 1] float32
    torch::Tensor topk_ids,     // [M, topk] int32 or int64
    torch::Tensor topk_weights  // [M, topk] float32
) {
    const int M = x_bf16.size(0);
    const int K = x_bf16.size(1);
    const int inter = w2.size(2);
    const int H = w2.size(1);
    const int topk = topk_ids.size(1);

    auto tids = (topk_ids.scalar_type() == torch::kInt32 && topk_ids.is_contiguous())
                    ? topk_ids
                    : topk_ids.to(torch::kInt32).contiguous();
    auto tw = (topk_weights.scalar_type() == torch::kFloat32 && topk_weights.is_contiguous())
                  ? topk_weights
                  : topk_weights.to(torch::kFloat32).contiguous();
    auto x_c = x_bf16.is_contiguous() ? x_bf16 : x_bf16.contiguous();

    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(x_c.device());
    auto opts_i8  = torch::TensorOptions().dtype(torch::kInt8).device(x_c.device());
    auto opts_bf  = torch::TensorOptions().dtype(torch::kBFloat16).device(x_c.device());

    auto a_q     = torch::empty({M, K}, opts_i8);
    auto a_scale = torch::empty({M}, opts_f32);
    auto mid_f32 = torch::empty({M * topk, inter}, opts_f32);
    auto mid_q   = torch::empty({M * topk, inter}, opts_i8);
    auto mid_s   = torch::empty({M * topk}, opts_f32);
    auto out     = torch::empty({M, H}, opts_bf);

    hipStream_t stream = (hipStream_t)c10::hip::getCurrentHIPStream().stream();

    hipLaunchKernelGGL(
        quant_bf16_to_i8_gfx928_kernel, dim3(M), dim3(64), 0, stream,
        reinterpret_cast<const hip_bfloat16*>(x_c.data_ptr()),
        a_q.data_ptr<int8_t>(),
        a_scale.data_ptr<float>(),
        K
    );

    dim3 grid1((inter + 3) / 4, M * topk);
    hipLaunchKernelGGL(
        moe_w13_silu_gfx928_kernel, grid1, dim3(256), 0, stream,
        a_q.data_ptr<int8_t>(),
        a_scale.data_ptr<float>(),
        w13.data_ptr<int8_t>(),
        w13_scale.data_ptr<float>(),
        tids.data_ptr<int32_t>(),
        mid_f32.data_ptr<float>(),
        K, inter, topk
    );

    hipLaunchKernelGGL(
        quant_mid_512_gfx928_kernel, dim3(M * topk), dim3(64), 0, stream,
        mid_f32.data_ptr<float>(),
        mid_q.data_ptr<int8_t>(),
        mid_s.data_ptr<float>(),
        inter
    );

    dim3 grid3((H + 3) / 4, M);
    hipLaunchKernelGGL(
        moe_w2_reduce_gfx928_kernel, grid3, dim3(256), 0, stream,
        mid_q.data_ptr<int8_t>(),
        mid_s.data_ptr<float>(),
        w2.data_ptr<int8_t>(),
        w2_scale.data_ptr<float>(),
        tids.data_ptr<int32_t>(),
        tw.data_ptr<float>(),
        reinterpret_cast<hip_bfloat16*>(out.data_ptr()),
        H, inter, topk
    );

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &gfx928_int8_moe_forward, "K100AI gfx928 native sdot4 INT8 MoE");
    m.def("forward_bf16", &gfx928_int8_moe_forward_bf16, "K100AI gfx928 native sdot4 INT8 MoE BF16");
}
