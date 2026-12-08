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

static __device__ __forceinline__ int32_t sub32_sum_i32(int32_t v) {
    v += __shfl_down(v, 16, 32);
    v += __shfl_down(v, 8, 32);
    v += __shfl_down(v, 4, 32);
    v += __shfl_down(v, 2, 32);
    v += __shfl_down(v, 1, 32);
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

// Kernel 0: Fast per-token BF16 -> INT8 quant for K=2048
__global__ void quant_x_2048_r21_kernel(
    const hip_bfloat16* __restrict__ x,
    int8_t* __restrict__ a_q,
    float*  __restrict__ a_scale,
    int K
) {
    const int m = blockIdx.x;
    const int lane = threadIdx.x;
    const uint4* src4 = reinterpret_cast<const uint4*>(x + (int64_t)m * K);
    int8_t* dst = a_q + (int64_t)m * K;

    float vals[32];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint4 raw = src4[lane * 4 + i];
        const hip_bfloat16* bf = reinterpret_cast<const hip_bfloat16*>(&raw);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = (float)bf[j];
            vals[i * 8 + j] = v;
            amax = fmaxf(amax, fabsf(v));
        }
    }
    amax = wave64_max_f32(amax);
    const float denom = fmaxf(amax, 1e-8f);
    const float scale = denom * (1.0f / 127.0f);
    const float inv_s = 127.0f / denom;
    if (lane == 0) a_scale[m] = scale;

    int8_t qbuf[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        float q = rintf(vals[i] * inv_s);
        q = fminf(fmaxf(q, -127.0f), 127.0f);
        qbuf[i] = (int8_t)((int)q);
    }
    *reinterpret_cast<int4*>(dst + lane * 32)      = *reinterpret_cast<const int4*>(qbuf);
    *reinterpret_cast<int4*>(dst + lane * 32 + 16) = *reinterpret_cast<const int4*>(qbuf + 16);
}

// Kernel 1A (M=1..2): 2-row/warp high-MLP LDS w13 (54.9 us at M=1!)
__global__ void moe_w13_r21_m1_kernel(
    const int8_t*  __restrict__ a_q,
    const float*   __restrict__ a_scale,
    const int8_t*  __restrict__ w13,
    const float*   __restrict__ w13_scale,
    const int32_t* __restrict__ topk_ids,
    float* __restrict__ mid_out,
    int K, int inter, int topk
) {
    const int slot = blockIdx.y;
    const int m = slot / topk;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane = tid & 63;
    const int r0 = blockIdx.x * 8 + warp_id * 2;
    const int r1 = r0 + 1;

    __shared__ int4 s_a[128];
    if (tid < 128) s_a[tid] = reinterpret_cast<const int4*>(a_q + (int64_t)m * K)[tid];
    __syncthreads();

    const int eid = topk_ids[slot];
    const int64_t e_off = (int64_t)eid * (2 * inter) * K;
    const int4* wg0 = reinterpret_cast<const int4*>(w13 + e_off + (int64_t)r0 * K);
    const int4* wu0 = reinterpret_cast<const int4*>(w13 + e_off + (int64_t)(r0 + inter) * K);
    const int4* wg1 = reinterpret_cast<const int4*>(w13 + e_off + (int64_t)r1 * K);
    const int4* wu1 = reinterpret_cast<const int4*>(w13 + e_off + (int64_t)(r1 + inter) * K);

    const int4 x0 = s_a[lane];
    const int4 x1 = s_a[64 + lane];
    const int4 g0_0 = wg0[lane], u0_0 = wu0[lane], g1_0 = wg1[lane], u1_0 = wu1[lane];
    const int4 g0_1 = wg0[64 + lane], u0_1 = wu0[64 + lane], g1_1 = wg1[64 + lane], u1_1 = wu1[64 + lane];

    int32_t ag0 = sdot4_i8(x0.x, g0_0.x, 0);
    ag0 = sdot4_i8(x0.y, g0_0.y, ag0); ag0 = sdot4_i8(x0.z, g0_0.z, ag0); ag0 = sdot4_i8(x0.w, g0_0.w, ag0);
    ag0 = sdot4_i8(x1.x, g0_1.x, ag0); ag0 = sdot4_i8(x1.y, g0_1.y, ag0); ag0 = sdot4_i8(x1.z, g0_1.z, ag0); ag0 = sdot4_i8(x1.w, g0_1.w, ag0);

    int32_t au0 = sdot4_i8(x0.x, u0_0.x, 0);
    au0 = sdot4_i8(x0.y, u0_0.y, au0); au0 = sdot4_i8(x0.z, u0_0.z, au0); au0 = sdot4_i8(x0.w, u0_0.w, au0);
    au0 = sdot4_i8(x1.x, u0_1.x, au0); au0 = sdot4_i8(x1.y, u0_1.y, au0); au0 = sdot4_i8(x1.z, u0_1.z, au0); au0 = sdot4_i8(x1.w, u0_1.w, au0);

    int32_t ag1 = sdot4_i8(x0.x, g1_0.x, 0);
    ag1 = sdot4_i8(x0.y, g1_0.y, ag1); ag1 = sdot4_i8(x0.z, g1_0.z, ag1); ag1 = sdot4_i8(x0.w, g1_0.w, ag1);
    ag1 = sdot4_i8(x1.x, g1_1.x, ag1); ag1 = sdot4_i8(x1.y, g1_1.y, ag1); ag1 = sdot4_i8(x1.z, g1_1.z, ag1); ag1 = sdot4_i8(x1.w, g1_1.w, ag1);

    int32_t au1 = sdot4_i8(x0.x, u1_0.x, 0);
    au1 = sdot4_i8(x0.y, u1_0.y, au1); au1 = sdot4_i8(x0.z, u1_0.z, au1); au1 = sdot4_i8(x0.w, u1_0.w, au1);
    au1 = sdot4_i8(x1.x, u1_1.x, au1); au1 = sdot4_i8(x1.y, u1_1.y, au1); au1 = sdot4_i8(x1.z, u1_1.z, au1); au1 = sdot4_i8(x1.w, u1_1.w, au1);

    ag0 = wave64_sum_i32(ag0); au0 = wave64_sum_i32(au0);
    ag1 = wave64_sum_i32(ag1); au1 = wave64_sum_i32(au1);

    if (lane == 0) {
        const float sa = a_scale[m];
        const int64_t s_off = (int64_t)eid * (2 * inter);
        const float gv0 = (float)ag0 * sa * w13_scale[s_off + r0];
        const float uv0 = (float)au0 * sa * w13_scale[s_off + r0 + inter];
        const float gv1 = (float)ag1 * sa * w13_scale[s_off + r1];
        const float uv1 = (float)au1 * sa * w13_scale[s_off + r1 + inter];
        mid_out[(int64_t)slot * inter + r0] = (gv0 / (1.0f + __expf(-gv0))) * uv0;
        mid_out[(int64_t)slot * inter + r1] = (gv1 / (1.0f + __expf(-gv1))) * uv1;
    }
}

// Kernel 1B (M=3..8): Low-VGPR high-occupancy 1-row/warp LDS w13 (2-step loop, half the VGPRs -> 2x occupancy!)
// Grid: (inter / 4 = 128, M * topk), Block: (256 = 4 warps)
__global__ void moe_w13_r21_lowreg_kernel(
    const int8_t*  __restrict__ a_q,
    const float*   __restrict__ a_scale,
    const int8_t*  __restrict__ w13,
    const float*   __restrict__ w13_scale,
    const int32_t* __restrict__ topk_ids,
    float* __restrict__ mid_out,
    int K, int inter, int topk
) {
    const int slot = blockIdx.y;
    const int m = slot / topk;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane = tid & 63;
    const int r = blockIdx.x * 4 + warp_id;

    __shared__ int4 s_a[128];
    if (tid < 128) s_a[tid] = reinterpret_cast<const int4*>(a_q + (int64_t)m * K)[tid];
    __syncthreads();

    const int eid = topk_ids[slot];
    const int64_t e_off = (int64_t)eid * (2 * inter) * K;
    const int4* wg = reinterpret_cast<const int4*>(w13 + e_off + (int64_t)r * K);
    const int4* wu = reinterpret_cast<const int4*>(w13 + e_off + (int64_t)(r + inter) * K);

    int32_t ag = 0, au = 0;
    #pragma unroll 1
    for (int step = 0; step < 2; ++step) {
        const int idx = (step << 6) + lane;
        const int4 xv = s_a[idx];
        const int4 gv = wg[idx];
        const int4 uv = wu[idx];
        ag = sdot4_i8(xv.x, gv.x, ag); ag = sdot4_i8(xv.y, gv.y, ag);
        ag = sdot4_i8(xv.z, gv.z, ag); ag = sdot4_i8(xv.w, gv.w, ag);
        au = sdot4_i8(xv.x, uv.x, au); au = sdot4_i8(xv.y, uv.y, au);
        au = sdot4_i8(xv.z, uv.z, au); au = sdot4_i8(xv.w, uv.w, au);
    }

    ag = wave64_sum_i32(ag);
    au = wave64_sum_i32(au);

    if (lane == 0) {
        const float sa = a_scale[m];
        const int64_t s_off = (int64_t)eid * (2 * inter);
        const float gv = (float)ag * sa * w13_scale[s_off + r];
        const float uv = (float)au * sa * w13_scale[s_off + r + inter];
        mid_out[(int64_t)slot * inter + r] = (gv / (1.0f + __expf(-gv))) * uv;
    }
}

// Kernel 2: Per-slot dynamic INT8 quantization of mid_out[M*topk, 512]
__global__ void quant_mid_512_r21_kernel(
    const float* __restrict__ mid_in,
    int8_t* __restrict__ mid_q,
    float*  __restrict__ mid_scale,
    int inter
) {
    const int slot = blockIdx.x;
    const int lane = threadIdx.x;
    const float* src = mid_in + (int64_t)slot * inter;
    int8_t* dst = mid_q + (int64_t)slot * inter;

    const float4 v0 = *reinterpret_cast<const float4*>(src + lane * 8);
    const float4 v1 = *reinterpret_cast<const float4*>(src + lane * 8 + 4);
    float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    amax = wave64_max_f32(amax);
    const float denom = fmaxf(amax, 1e-8f);
    const float scale = denom * (1.0f / 127.0f);
    const float inv_s = 127.0f / denom;
    if (lane == 0) mid_scale[slot] = scale;

    auto q8 = [inv_s](float v) -> int8_t {
        float q = rintf(v * inv_s);
        q = fminf(fmaxf(q, -127.0f), 127.0f);
        return (int8_t)((int)q);
    };
    int8_t out_b[8] = { q8(v0.x), q8(v0.y), q8(v0.z), q8(v0.w), q8(v1.x), q8(v1.y), q8(v1.z), q8(v1.w) };
    *reinterpret_cast<int2*>(dst + lane * 8) = *reinterpret_cast<const int2*>(out_b);
}

// Kernel 3: 32-lane sub-warp 128-bit int4 w2 + topk reduction (ZERO atomics, ZERO cast, ZERO memset!)
__global__ void moe_w2_sub32_r21_kernel(
    const int8_t*  __restrict__ mid_q,
    const float*   __restrict__ mid_scale,
    const int8_t*  __restrict__ w2,
    const float*   __restrict__ w2_scale,
    const int32_t* __restrict__ topk_ids,
    const float*   __restrict__ topk_weights,
    hip_bfloat16*  __restrict__ out,
    int H, int inter, int topk
) {
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int sw_id = tid >> 5;
    const int lane32 = tid & 31;
    const int h = blockIdx.x * 8 + sw_id;

    __shared__ int4 s_mid[8][32];
    __shared__ int32_t s_eid[8];
    __shared__ float s_sc[8];

    const int base_slot = m * topk;
    s_mid[sw_id][lane32] = reinterpret_cast<const int4*>(mid_q + (int64_t)(base_slot + sw_id) * inter)[lane32];
    if (tid < 8) {
        s_eid[tid] = topk_ids[base_slot + tid];
        s_sc[tid]  = mid_scale[base_slot + tid] * topk_weights[base_slot + tid];
    }
    __syncthreads();

    float total = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int eid = s_eid[k];
        const int4 xv = s_mid[k][lane32];
        const int4 wv = reinterpret_cast<const int4*>(w2 + ((int64_t)eid * H + h) * inter)[lane32];
        int32_t acc = sdot4_i8(xv.x, wv.x, 0);
        acc = sdot4_i8(xv.y, wv.y, acc);
        acc = sdot4_i8(xv.z, wv.z, acc);
        acc = sdot4_i8(xv.w, wv.w, acc);
        acc = sub32_sum_i32(acc);
        if (lane32 == 0) {
            total += (float)acc * s_sc[k] * w2_scale[(int64_t)eid * H + h];
        }
    }
    if (lane32 == 0) {
        out[(int64_t)m * H + h] = hip_bfloat16(total);
    }
}

torch::Tensor gfx928_int8_moe_r21_forward(
    torch::Tensor x_bf16,
    torch::Tensor w13,
    torch::Tensor w13_scale,
    torch::Tensor w2,
    torch::Tensor w2_scale,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights
) {
    const int M = x_bf16.size(0);
    const int K = x_bf16.size(1);
    const int inter = w2.size(2);
    const int H = w2.size(1);
    const int topk = topk_ids.size(1);

    auto x_c = x_bf16.is_contiguous() ? x_bf16 : x_bf16.contiguous();
    auto tids = (topk_ids.scalar_type() == torch::kInt32 && topk_ids.is_contiguous())
                    ? topk_ids : topk_ids.to(torch::kInt32).contiguous();
    auto tw = (topk_weights.scalar_type() == torch::kFloat32 && topk_weights.is_contiguous())
                  ? topk_weights : topk_weights.to(torch::kFloat32).contiguous();
    auto w13s = (w13_scale.scalar_type() == torch::kFloat32 && w13_scale.is_contiguous())
                    ? w13_scale : w13_scale.to(torch::kFloat32).contiguous();
    auto w2s = (w2_scale.scalar_type() == torch::kFloat32 && w2_scale.is_contiguous())
                   ? w2_scale : w2_scale.to(torch::kFloat32).contiguous();

    auto i8_opts  = x_c.options().dtype(torch::kInt8);
    auto f32_opts = x_c.options().dtype(torch::kFloat32);

    auto a_q     = torch::empty({M, K}, i8_opts);
    auto a_scale = torch::empty({M}, f32_opts);
    auto mid_f32 = torch::empty({M * topk, inter}, f32_opts);
    auto mid_q   = torch::empty({M * topk, inter}, i8_opts);
    auto mid_s   = torch::empty({M * topk}, f32_opts);
    auto out     = torch::empty({M, H}, x_c.options());

    hipStream_t stream = (hipStream_t)c10::hip::getCurrentHIPStream().stream();

    hipLaunchKernelGGL(quant_x_2048_r21_kernel, dim3(M), dim3(64), 0, stream,
        reinterpret_cast<const hip_bfloat16*>(x_c.data_ptr()),
        a_q.data_ptr<int8_t>(), a_scale.data_ptr<float>(), K);

    if (M <= 2) {
        hipLaunchKernelGGL(moe_w13_r21_m1_kernel, dim3(inter / 8, M * topk), dim3(256), 0, stream,
            a_q.data_ptr<int8_t>(), a_scale.data_ptr<float>(),
            w13.data_ptr<int8_t>(), w13s.data_ptr<float>(),
            tids.data_ptr<int32_t>(), mid_f32.data_ptr<float>(), K, inter, topk);
    } else {
        hipLaunchKernelGGL(moe_w13_r21_lowreg_kernel, dim3(inter / 4, M * topk), dim3(256), 0, stream,
            a_q.data_ptr<int8_t>(), a_scale.data_ptr<float>(),
            w13.data_ptr<int8_t>(), w13s.data_ptr<float>(),
            tids.data_ptr<int32_t>(), mid_f32.data_ptr<float>(), K, inter, topk);
    }

    hipLaunchKernelGGL(quant_mid_512_r21_kernel, dim3(M * topk), dim3(64), 0, stream,
        mid_f32.data_ptr<float>(), mid_q.data_ptr<int8_t>(), mid_s.data_ptr<float>(), inter);

    hipLaunchKernelGGL(moe_w2_sub32_r21_kernel, dim3(H / 8, M), dim3(256), 0, stream,
        mid_q.data_ptr<int8_t>(), mid_s.data_ptr<float>(),
        w2.data_ptr<int8_t>(), w2s.data_ptr<float>(),
        tids.data_ptr<int32_t>(), tw.data_ptr<float>(),
        reinterpret_cast<hip_bfloat16*>(out.data_ptr()), H, inter, topk);

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward_bf16", &gfx928_int8_moe_r21_forward, "K100AI gfx928 R21 zero-bucket LDS+sub32 int4 MoE (M=1..8)");
}
