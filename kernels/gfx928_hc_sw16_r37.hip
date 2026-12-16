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
static __device__ __forceinline__ int wave64_sum_i32(int v) {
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

static __device__ __forceinline__ int32_t pack4_i8(int a, int b, int c, int d) {
    return (a & 0xFF) | ((b & 0xFF) << 8) | ((c & 0xFF) << 16) | ((d & 0xFF) << 24);
}

static __device__ __forceinline__ int q_i8(float v, float inv_s) {
    int q = __float2int_rn(v * inv_s);
    return max(-127, min(127, q));
}

// Step 1: Fused per-slice dynamic INT8 quant of x[M, sk*1024:(sk+1)*1024] + INT8 sdot4 down-proj (8192 -> 256)
// Grid: (64, 8), Block: (256) -> 4 warps per block, 4 output rows per block, 8 split-K slices of 1024 each
template <int TILE_M>
__global__ void hc_down_i8_sk8_kernel(
    const uint16_t* __restrict__ x,      // [M, 8192] bf16
    const int8_t*   __restrict__ wd_q,   // [256, 8192] int8
    const float*    __restrict__ wd_s,   // [256] fp32
    float*          __restrict__ partial,// [8, M, 256] fp32
    int M
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;  // 0..3
    const int lane = tid & 63;     // 0..63
    const int r = blockIdx.x * 4 + warp_id;
    const int sk = blockIdx.y;     // 0..7
    const int k_base = sk * 1024;

    __shared__ int4 s_x[TILE_M][64]; // TILE_M * 1024 bytes (6 KB for TILE_M=6)
    __shared__ float s_xs[TILE_M];

    // 4 warps cooperatively quantize TILE_M rows of 1024 bf16 -> int8 (each lane handles 16 bf16 = 2x uint4)
    for (int tm = warp_id; tm < TILE_M; tm += 4) {
        if (tm < M) {
            const uint4* src = reinterpret_cast<const uint4*>(x + (int64_t)tm * 8192 + k_base);
            const uint4 v0 = src[lane * 2];
            const uint4 v1 = src[lane * 2 + 1];
            float f[16];
            f[0]  = bf16_to_f32(v0.x & 0xFFFF); f[1]  = bf16_to_f32(v0.x >> 16);
            f[2]  = bf16_to_f32(v0.y & 0xFFFF); f[3]  = bf16_to_f32(v0.y >> 16);
            f[4]  = bf16_to_f32(v0.z & 0xFFFF); f[5]  = bf16_to_f32(v0.z >> 16);
            f[6]  = bf16_to_f32(v0.w & 0xFFFF); f[7]  = bf16_to_f32(v0.w >> 16);
            f[8]  = bf16_to_f32(v1.x & 0xFFFF); f[9]  = bf16_to_f32(v1.x >> 16);
            f[10] = bf16_to_f32(v1.y & 0xFFFF); f[11] = bf16_to_f32(v1.y >> 16);
            f[12] = bf16_to_f32(v1.z & 0xFFFF); f[13] = bf16_to_f32(v1.z >> 16);
            f[14] = bf16_to_f32(v1.w & 0xFFFF); f[15] = bf16_to_f32(v1.w >> 16);

            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(f[i]));
            amax = wave64_max_f32(amax);
            const float denom = fmaxf(amax, 1e-8f);
            const float inv_s = 127.0f / denom;
            if (lane == 0) s_xs[tm] = denom * (1.0f / 127.0f);

            int4 qv;
            qv.x = pack4_i8(q_i8(f[0], inv_s),  q_i8(f[1], inv_s),  q_i8(f[2], inv_s),  q_i8(f[3], inv_s));
            qv.y = pack4_i8(q_i8(f[4], inv_s),  q_i8(f[5], inv_s),  q_i8(f[6], inv_s),  q_i8(f[7], inv_s));
            qv.z = pack4_i8(q_i8(f[8], inv_s),  q_i8(f[9], inv_s),  q_i8(f[10], inv_s), q_i8(f[11], inv_s));
            qv.w = pack4_i8(q_i8(f[12], inv_s), q_i8(f[13], inv_s), q_i8(f[14], inv_s), q_i8(f[15], inv_s));
            s_x[tm][lane] = qv;
        }
    }
    __syncthreads();

    if (r >= 256) return;
    const int4 wv = reinterpret_cast<const int4*>(wd_q + (int64_t)r * 8192 + k_base)[lane];
    const float ws = wd_s[r];

    #pragma unroll
    for (int tm = 0; tm < TILE_M; ++tm) {
        if (tm < M) {
            const int4 xv = s_x[tm][lane];
            int acc = 0;
            acc = __builtin_amdgcn_sdot4(xv.x, wv.x, acc, false);
            acc = __builtin_amdgcn_sdot4(xv.y, wv.y, acc, false);
            acc = __builtin_amdgcn_sdot4(xv.z, wv.z, acc, false);
            acc = __builtin_amdgcn_sdot4(xv.w, wv.w, acc, false);
            int sum = wave64_sum_i32(acc);
            if (lane == 0) {
                partial[((int64_t)sk * M + tm) * 256 + r] = (float)sum * s_xs[tm] * ws;
            }
        }
    }
}

// Step 2: Fused reduce + silu + int8 quantize mid[M, 256]
__global__ void hc_red_silu_q_r37_kernel(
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
    float lmax = wave64_max_f32(fabsf(s));
    __shared__ float wmax[4];
    if (lane == 0) wmax[warp_id] = lmax;
    __syncthreads();
    float gmax = fmaxf(fmaxf(wmax[0], wmax[1]), fmaxf(wmax[2], wmax[3]));
    float denom = fmaxf(gmax, 1e-8f);
    if (tid == 0) mid_s[m] = denom * (1.0f / 127.0f);
    int q = __float2int_rn(s * (127.0f / denom));
    mid_q[(int64_t)m * 256 + tid] = (int8_t)max(-127, min(127, q));
}

// Step 3: 16-lane sub-warp INT8 sdot4 mix_up (identical math, adds TILE_M=6)
template <int TILE_M>
__global__ void hc_mix_up_sw16_i8_r37_kernel(
    const int8_t*   __restrict__ mid_q,
    const float*    __restrict__ mid_s,
    const int8_t*   __restrict__ wu_q,
    const float*    __restrict__ wu_s,
    const uint16_t* __restrict__ x,
    uint16_t*       __restrict__ out,
    int M
) {
    const int tid = threadIdx.x;
    const int sw_id = tid >> 4;   // 0..15
    const int slane = tid & 15;   // 0..15
    const int h = blockIdx.x * 16 + sw_id;

    __shared__ int4 s_m[TILE_M][16];
    __shared__ float s_ms[TILE_M];

    for (int idx = tid; idx < TILE_M * 16; idx += 256) {
        int tm = idx >> 4, col = idx & 15;
        if (tm < M) s_m[tm][col] = reinterpret_cast<const int4*>(mid_q + (int64_t)tm * 256)[col];
    }
    if (tid < TILE_M && tid < M) s_ms[tid] = mid_s[tid];
    __syncthreads();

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

torch::Tensor hc_mix_sw16_i8down_forward(
    torch::Tensor x,
    torch::Tensor wd_q, torch::Tensor wd_s,
    torch::Tensor wu_q, torch::Tensor wu_s
) {
    const int M = x.size(0);
    hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
    auto partial = torch::empty({8, M, 256}, x.options().dtype(torch::kFloat32));
    auto mid_q = torch::empty({M, 256}, x.options().dtype(torch::kInt8));
    auto mid_s = torch::empty({M}, x.options().dtype(torch::kFloat32));
    auto out = torch::empty({M, 2048}, x.options());
    const uint16_t* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
    uint16_t* op = reinterpret_cast<uint16_t*>(out.data_ptr());

    #define LAUNCH_HC_R37(TM) do {         hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_down_i8_sk8_kernel<TM>), dim3(64, 8), dim3(256), 0, stream,             xp, wd_q.data_ptr<int8_t>(), wd_s.data_ptr<float>(), partial.data_ptr<float>(), M);         hipLaunchKernelGGL(hc_red_silu_q_r37_kernel, dim3(M), dim3(256), 0, stream,             partial.data_ptr<float>(), mid_q.data_ptr<int8_t>(), mid_s.data_ptr<float>(), M);         hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_mix_up_sw16_i8_r37_kernel<TM>), dim3(128), dim3(256), 0, stream,             mid_q.data_ptr<int8_t>(), mid_s.data_ptr<float>(), wu_q.data_ptr<int8_t>(), wu_s.data_ptr<float>(), xp, op, M);     } while(0)

    if (M == 1)      { LAUNCH_HC_R37(1); }
    else if (M <= 4) { LAUNCH_HC_R37(4); }
    else if (M <= 6) { LAUNCH_HC_R37(6); }
    else             { LAUNCH_HC_R37(8); }
    #undef LAUNCH_HC_R37
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("hc_mix_sw16_i8down", &hc_mix_sw16_i8down_forward, "R37 HC mix");
}
