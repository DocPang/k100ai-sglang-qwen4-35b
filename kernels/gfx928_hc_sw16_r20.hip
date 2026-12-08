#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <torch/extension.h>
#include <c10/hip/HIPStream.h>
#include <cstdint>
#include <cmath>

static __device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    uint32_t u = ((uint32_t)bits) << 16;
    return __uint_as_float(u);
}
static __device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    hip_bfloat16 b(v);
    return *reinterpret_cast<const uint16_t*>(&b);
}
static __device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}
static __device__ __forceinline__ int sw16_sum_i32(int v) {
    v += __shfl_down(v, 8, 16);
    v += __shfl_down(v, 4, 16);
    v += __shfl_down(v, 2, 16);
    v += __shfl_down(v, 1, 16);
    return v;
}
static __device__ __forceinline__ float wave64_sum_f32(float v) {
    v += __shfl_down(v, 32, 64);
    v += __shfl_down(v, 16, 64);
    v += __shfl_down(v, 8, 64);
    v += __shfl_down(v, 4, 64);
    v += __shfl_down(v, 2, 64);
    v += __shfl_down(v, 1, 64);
    return v;
}
static __device__ __forceinline__ float dot8_bf16(const uint4& a, const uint4& b) {
    float acc = 0.0f;
    acc = fmaf(bf16_to_f32(a.x & 0xFFFF), bf16_to_f32(b.x & 0xFFFF), acc);
    acc = fmaf(bf16_to_f32(a.x >> 16),    bf16_to_f32(b.x >> 16),    acc);
    acc = fmaf(bf16_to_f32(a.y & 0xFFFF), bf16_to_f32(b.y & 0xFFFF), acc);
    acc = fmaf(bf16_to_f32(a.y >> 16),    bf16_to_f32(b.y >> 16),    acc);
    acc = fmaf(bf16_to_f32(a.z & 0xFFFF), bf16_to_f32(b.z & 0xFFFF), acc);
    acc = fmaf(bf16_to_f32(a.z >> 16),    bf16_to_f32(b.z >> 16),    acc);
    acc = fmaf(bf16_to_f32(a.w & 0xFFFF), bf16_to_f32(b.w & 0xFFFF), acc);
    acc = fmaf(bf16_to_f32(a.w >> 16),    bf16_to_f32(b.w >> 16),    acc);
    return acc;
}

// Step 1: BF16 splitk8 down-proj (8192 -> 256), identical to baseline
template <int TILE_M>
__global__ void hc_down_bf16_sk8_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ w,
    float* __restrict__ partial,
    int M
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane = tid & 63;
    const int r = blockIdx.x * 4 + warp_id;
    const int sk = blockIdx.y;
    const int c_start = sk * 2;

    __shared__ uint4 s_x[TILE_M][64];
    float acc[TILE_M];
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;

    const uint4* w_row_u4 = (r < 256) ? reinterpret_cast<const uint4*>(w + (int64_t)r * 8192) : nullptr;
    for (int c = c_start; c < c_start + 2; ++c) {
        const int u4_off = c * 64;
        for (int idx = tid; idx < TILE_M * 64; idx += 256) {
            int tm = idx >> 6, col = idx & 63;
            if (tm < M) s_x[tm][col] = reinterpret_cast<const uint4*>(x + (int64_t)tm * 8192)[u4_off + col];
        }
        __syncthreads();
        if (r < 256) {
            const uint4 wv = w_row_u4[u4_off + lane];
            #pragma unroll
            for (int tm = 0; tm < TILE_M; ++tm)
                if (tm < M) acc[tm] += dot8_bf16(s_x[tm][lane], wv);
        }
        __syncthreads();
    }
    if (r >= 256) return;
    #pragma unroll
    for (int tm = 0; tm < TILE_M; ++tm) {
        if (tm < M) {
            float sum = wave64_sum_f32(acc[tm]);
            if (lane == 0) partial[((int64_t)sk * M + tm) * 256 + r] = sum;
        }
    }
}

// Step 2: Fused reduce + silu + int8 quantize mid[M, 256] (1 block per token, 256 threads)
__global__ void hc_red_silu_q_kernel(
    const float* __restrict__ partial,
    int8_t* __restrict__ mid_q,
    float* __restrict__ mid_s,
    int M
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane = tid & 63;
    float sum = 0.0f;
    #pragma unroll
    for (int sk = 0; sk < 8; ++sk) sum += partial[((int64_t)sk * M + m) * 256 + tid];
    float v = sum * 0.25f;
    float s = v * fast_sigmoid(v);
    float lmax = fabsf(s);
    for (int off = 32; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_down(lmax, off, 64));
    __shared__ float smax[4];
    if (lane == 0) smax[warp_id] = lmax;
    __syncthreads();
    if (tid == 0) {
        float gmax = fmaxf(fmaxf(smax[0], smax[1]), fmaxf(smax[2], smax[3]));
        float sc = fmaxf(gmax / 127.0f, 1e-8f);
        smax[0] = sc;
        mid_s[m] = sc;
    }
    __syncthreads();
    int q = __float2int_rn(s / smax[0]);
    mid_q[(int64_t)m * 256 + tid] = (int8_t)max(-127, min(127, q));
}

// Step 3: 16-lane sub-warp INT8 int4 sdot4 hc_mix_up!
// Each 16-lane sub-warp computes 1 hidden col h across all 4 branches.
// 1 block (256 threads) = 16 sub-warps = 16 hidden cols -> Grid = (2048/16 = 128 blocks ~ 120 CUs!)
template <int TILE_M>
__global__ void hc_mix_up_sw16_i8_kernel(
    const int8_t* __restrict__ mid_q,
    const float*  __restrict__ mid_s,
    const int8_t* __restrict__ wu_q,   // [8192, 256]
    const float*  __restrict__ wu_s,   // [8192]
    const uint16_t* __restrict__ x,    // [M, 8192]
    uint16_t* __restrict__ out,        // [M, 2048]
    int M
) {
    const int tid = threadIdx.x;
    const int sw_id = tid >> 4;   // 0..15
    const int slane = tid & 15;   // 0..15 (each reads int4 = 16 bytes -> 16*16 = 256 bytes!)
    const int h = blockIdx.x * 16 + sw_id;

    __shared__ int4 s_m[TILE_M][16];
    __shared__ float s_ms[TILE_M];
    for (int idx = tid; idx < TILE_M * 16; idx += 256) {
        int tm = idx >> 4, col = idx & 15;
        if (tm < M) s_m[tm][col] = reinterpret_cast<const int4*>(mid_q + (int64_t)tm * 256)[col];
    }
    if (tid < M) s_ms[tid] = mid_s[tid];
    __syncthreads();

    if (h >= 2048) return;
    float out_acc[TILE_M];
    #pragma unroll
    for (int tm = 0; tm < TILE_M; ++tm) out_acc[tm] = 0.0f;

    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int r = b * 2048 + h;
        const int4 wv = reinterpret_cast<const int4*>(wu_q + (int64_t)r * 256)[slane];
        const float ws = wu_s[r];
        #pragma unroll
        for (int tm = 0; tm < TILE_M; ++tm) {
            if (tm < M) {
                int4 mv = s_m[tm][slane];
                int acc = 0;
                acc = __builtin_amdgcn_sdot4(mv.x, wv.x, acc, false);
                acc = __builtin_amdgcn_sdot4(mv.y, wv.y, acc, false);
                acc = __builtin_amdgcn_sdot4(mv.z, wv.z, acc, false);
                acc = __builtin_amdgcn_sdot4(mv.w, wv.w, acc, false);
                int sum = sw16_sum_i32(acc);
                if (slane == 0) {
                    float g = fast_sigmoid((float)sum * s_ms[tm] * ws);
                    out_acc[tm] += g * bf16_to_f32(x[(int64_t)tm * 8192 + r]);
                }
            }
        }
    }
    if (slane == 0) {
        #pragma unroll
        for (int tm = 0; tm < TILE_M; ++tm)
            if (tm < M) out[(int64_t)tm * 2048 + h] = f32_to_bf16_bits(out_acc[tm] * 0.25f);
    }
}

torch::Tensor hc_mix_sw16_forward(
    torch::Tensor x, torch::Tensor wd, torch::Tensor wu_q, torch::Tensor wu_s
) {
    const int M = x.size(0);
    hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
    auto partial = torch::empty({8, M, 256}, x.options().dtype(torch::kFloat32));
    auto mid_q = torch::empty({M, 256}, x.options().dtype(torch::kInt8));
    auto mid_s = torch::empty({M}, x.options().dtype(torch::kFloat32));
    auto out = torch::empty({M, 2048}, x.options());
    const uint16_t* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
    const uint16_t* wdp = reinterpret_cast<const uint16_t*>(wd.data_ptr());
    uint16_t* op = reinterpret_cast<uint16_t*>(out.data_ptr());

    if (M == 1) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_down_bf16_sk8_kernel<1>), dim3(64, 8), dim3(256), 0, stream, xp, wdp, partial.data_ptr<float>(), M);
        hipLaunchKernelGGL(hc_red_silu_q_kernel, dim3(M), dim3(256), 0, stream, partial.data_ptr<float>(), mid_q.data_ptr<int8_t>(), mid_s.data_ptr<float>(), M);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_mix_up_sw16_i8_kernel<1>), dim3(128), dim3(256), 0, stream, mid_q.data_ptr<int8_t>(), mid_s.data_ptr<float>(), wu_q.data_ptr<int8_t>(), wu_s.data_ptr<float>(), xp, op, M);
    } else if (M <= 4) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_down_bf16_sk8_kernel<4>), dim3(64, 8), dim3(256), 0, stream, xp, wdp, partial.data_ptr<float>(), M);
        hipLaunchKernelGGL(hc_red_silu_q_kernel, dim3(M), dim3(256), 0, stream, partial.data_ptr<float>(), mid_q.data_ptr<int8_t>(), mid_s.data_ptr<float>(), M);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_mix_up_sw16_i8_kernel<4>), dim3(128), dim3(256), 0, stream, mid_q.data_ptr<int8_t>(), mid_s.data_ptr<float>(), wu_q.data_ptr<int8_t>(), wu_s.data_ptr<float>(), xp, op, M);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_down_bf16_sk8_kernel<8>), dim3(64, 8), dim3(256), 0, stream, xp, wdp, partial.data_ptr<float>(), M);
        hipLaunchKernelGGL(hc_red_silu_q_kernel, dim3(M), dim3(256), 0, stream, partial.data_ptr<float>(), mid_q.data_ptr<int8_t>(), mid_s.data_ptr<float>(), M);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_mix_up_sw16_i8_kernel<8>), dim3(128), dim3(256), 0, stream, mid_q.data_ptr<int8_t>(), mid_s.data_ptr<float>(), wu_q.data_ptr<int8_t>(), wu_s.data_ptr<float>(), xp, op, M);
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("hc_mix_sw16", &hc_mix_sw16_forward, "gfx928 16-lane sub-warp INT8 sdot4 HC mix");
}
