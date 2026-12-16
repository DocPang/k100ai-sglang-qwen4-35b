#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <torch/extension.h>
#include <c10/hip/HIPStream.h>
#include <cstdint>
#include <cmath>

static __device__ __forceinline__ int32_t sdot4_i8(int32_t a, int32_t b, int32_t acc) {
    return __builtin_amdgcn_sdot4(a, b, acc, false);
}

static __device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    uint32_t u = ((uint32_t)bits) << 16;
    return __uint_as_float(u);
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

static __device__ __forceinline__ int32_t pack4_i8(int a, int b, int c, int d) {
    return (a & 0xFF) | ((b & 0xFF) << 8) | ((c & 0xFF) << 16) | ((d & 0xFF) << 24);
}

static __device__ __forceinline__ int q_i8(float v, float inv_s) {
    int q = __float2int_rn(v * inv_s);
    return max(-127, min(127, q));
}

// =========================================================================
// Fused Single-Launch Kernel A: K == 512, M <= 8
// =========================================================================
template <int TILE_M>
__global__ void int8_linear_fused_k512_kernel(
    const uint16_t* __restrict__ x_bf16, // [M, 512]
    const int8_t*   __restrict__ w_q,    // [N, 512]
    const float*    __restrict__ w_scale,// [N]
    hip_bfloat16*   __restrict__ out,    // [M, N]
    int M, int N
) {
    __shared__ int2 smem_x[TILE_M][64];
    __shared__ float smem_s[TILE_M];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane = tid & 63;
    const int n = blockIdx.x * 4 + warp_id;

    for (int tm = warp_id; tm < TILE_M; tm += 4) {
        if (tm < M) {
            const uint4 raw = reinterpret_cast<const uint4*>(x_bf16 + (int64_t)tm * 512)[lane];
            float f[8];
            f[0] = bf16_to_f32(raw.x & 0xFFFF); f[1] = bf16_to_f32(raw.x >> 16);
            f[2] = bf16_to_f32(raw.y & 0xFFFF); f[3] = bf16_to_f32(raw.y >> 16);
            f[4] = bf16_to_f32(raw.z & 0xFFFF); f[5] = bf16_to_f32(raw.z >> 16);
            f[6] = bf16_to_f32(raw.w & 0xFFFF); f[7] = bf16_to_f32(raw.w >> 16);
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[i]));
            amax = wave64_max_f32(amax);
            const float denom = fmaxf(amax, 1e-8f);
            const float inv_s = 127.0f / denom;
            if (lane == 0) smem_s[tm] = denom * (1.0f / 127.0f);
            int2 qv;
            qv.x = pack4_i8(q_i8(f[0], inv_s), q_i8(f[1], inv_s), q_i8(f[2], inv_s), q_i8(f[3], inv_s));
            qv.y = pack4_i8(q_i8(f[4], inv_s), q_i8(f[5], inv_s), q_i8(f[6], inv_s), q_i8(f[7], inv_s));
            smem_x[tm][lane] = qv;
        }
    }
    __syncthreads();

    if (n < N) {
        const int2 wv = reinterpret_cast<const int2*>(w_q + (int64_t)n * 512)[lane];
        const float ws = w_scale[n];
        #pragma unroll
        for (int tm = 0; tm < TILE_M; ++tm) {
            if (tm < M) {
                const int2 xv = smem_x[tm][lane];
                int32_t acc = sdot4_i8(xv.x, wv.x, 0);
                acc = sdot4_i8(xv.y, wv.y, acc);
                acc = wave64_sum_i32(acc);
                if (lane == 0) {
                    out[(int64_t)tm * N + n] = hip_bfloat16((float)acc * smem_s[tm] * ws);
                }
            }
        }
    }
}

// =========================================================================
// Fused Single-Launch Kernel B: K == 2048, M <= 8
// =========================================================================
template <int TILE_M>
__global__ void int8_linear_fused_k2048_kernel(
    const uint16_t* __restrict__ x_bf16, // [M, 2048]
    const int8_t*   __restrict__ w_q,    // [N, 2048]
    const float*    __restrict__ w_scale,// [N]
    hip_bfloat16*   __restrict__ out,    // [M, N]
    int M, int N
) {
    __shared__ int4 smem_x[TILE_M][128]; // TILE_M * 2048 bytes (12 KB for TILE_M=6)
    __shared__ float smem_s[TILE_M];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane = tid & 63;
    const int n = blockIdx.x * 4 + warp_id;

    for (int tm = warp_id; tm < TILE_M; tm += 4) {
        if (tm < M) {
            const uint4* src = reinterpret_cast<const uint4*>(x_bf16 + (int64_t)tm * 2048);
            const uint4 a0 = src[lane * 2];
            const uint4 a1 = src[lane * 2 + 1];
            const uint4 b0 = src[128 + lane * 2];
            const uint4 b1 = src[128 + lane * 2 + 1];

            float f0[16], f1[16];
            f0[0]  = bf16_to_f32(a0.x & 0xFFFF); f0[1]  = bf16_to_f32(a0.x >> 16);
            f0[2]  = bf16_to_f32(a0.y & 0xFFFF); f0[3]  = bf16_to_f32(a0.y >> 16);
            f0[4]  = bf16_to_f32(a0.z & 0xFFFF); f0[5]  = bf16_to_f32(a0.z >> 16);
            f0[6]  = bf16_to_f32(a0.w & 0xFFFF); f0[7]  = bf16_to_f32(a0.w >> 16);
            f0[8]  = bf16_to_f32(a1.x & 0xFFFF); f0[9]  = bf16_to_f32(a1.x >> 16);
            f0[10] = bf16_to_f32(a1.y & 0xFFFF); f0[11] = bf16_to_f32(a1.y >> 16);
            f0[12] = bf16_to_f32(a1.z & 0xFFFF); f0[13] = bf16_to_f32(a1.z >> 16);
            f0[14] = bf16_to_f32(a1.w & 0xFFFF); f0[15] = bf16_to_f32(a1.w >> 16);

            f1[0]  = bf16_to_f32(b0.x & 0xFFFF); f1[1]  = bf16_to_f32(b0.x >> 16);
            f1[2]  = bf16_to_f32(b0.y & 0xFFFF); f1[3]  = bf16_to_f32(b0.y >> 16);
            f1[4]  = bf16_to_f32(b0.z & 0xFFFF); f1[5]  = bf16_to_f32(b0.z >> 16);
            f1[6]  = bf16_to_f32(b0.w & 0xFFFF); f1[7]  = bf16_to_f32(b0.w >> 16);
            f1[8]  = bf16_to_f32(b1.x & 0xFFFF); f1[9]  = bf16_to_f32(b1.x >> 16);
            f1[10] = bf16_to_f32(b1.y & 0xFFFF); f1[11] = bf16_to_f32(b1.y >> 16);
            f1[12] = bf16_to_f32(b1.z & 0xFFFF); f1[13] = bf16_to_f32(b1.z >> 16);
            f1[14] = bf16_to_f32(b1.w & 0xFFFF); f1[15] = bf16_to_f32(b1.w >> 16);

            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fmaxf(fabsf(f0[i]), fabsf(f1[i])));
            amax = wave64_max_f32(amax);
            const float denom = fmaxf(amax, 1e-8f);
            const float inv_s = 127.0f / denom;
            if (lane == 0) smem_s[tm] = denom * (1.0f / 127.0f);

            int4 q0, q1;
            q0.x = pack4_i8(q_i8(f0[0], inv_s),  q_i8(f0[1], inv_s),  q_i8(f0[2], inv_s),  q_i8(f0[3], inv_s));
            q0.y = pack4_i8(q_i8(f0[4], inv_s),  q_i8(f0[5], inv_s),  q_i8(f0[6], inv_s),  q_i8(f0[7], inv_s));
            q0.z = pack4_i8(q_i8(f0[8], inv_s),  q_i8(f0[9], inv_s),  q_i8(f0[10], inv_s), q_i8(f0[11], inv_s));
            q0.w = pack4_i8(q_i8(f0[12], inv_s), q_i8(f0[13], inv_s), q_i8(f0[14], inv_s), q_i8(f0[15], inv_s));

            q1.x = pack4_i8(q_i8(f1[0], inv_s),  q_i8(f1[1], inv_s),  q_i8(f1[2], inv_s),  q_i8(f1[3], inv_s));
            q1.y = pack4_i8(q_i8(f1[4], inv_s),  q_i8(f1[5], inv_s),  q_i8(f1[6], inv_s),  q_i8(f1[7], inv_s));
            q1.z = pack4_i8(q_i8(f1[8], inv_s),  q_i8(f1[9], inv_s),  q_i8(f1[10], inv_s), q_i8(f1[11], inv_s));
            q1.w = pack4_i8(q_i8(f1[12], inv_s), q_i8(f1[13], inv_s), q_i8(f1[14], inv_s), q_i8(f1[15], inv_s));

            smem_x[tm][lane] = q0;
            smem_x[tm][64 + lane] = q1;
        }
    }
    __syncthreads();

    if (n < N) {
        const int4* w_ptr = reinterpret_cast<const int4*>(w_q + (int64_t)n * 2048);
        const int4 wv0 = w_ptr[lane];
        const int4 wv1 = w_ptr[64 + lane];
        const float ws = w_scale[n];

        #pragma unroll
        for (int tm = 0; tm < TILE_M; ++tm) {
            if (tm < M) {
                const int4 x0 = smem_x[tm][lane];
                const int4 x1 = smem_x[tm][64 + lane];
                int32_t acc = sdot4_i8(x0.x, wv0.x, 0);
                acc = sdot4_i8(x0.y, wv0.y, acc);
                acc = sdot4_i8(x0.z, wv0.z, acc);
                acc = sdot4_i8(x0.w, wv0.w, acc);
                acc = sdot4_i8(x1.x, wv1.x, acc);
                acc = sdot4_i8(x1.y, wv1.y, acc);
                acc = sdot4_i8(x1.z, wv1.z, acc);
                acc = sdot4_i8(x1.w, wv1.w, acc);
                acc = wave64_sum_i32(acc);
                if (lane == 0) {
                    out[(int64_t)tm * N + n] = hip_bfloat16((float)acc * smem_s[tm] * ws);
                }
            }
        }
    }
}

// =========================================================================
// General 2-kernel path (for K > 2048, M > 8, or large N) with TILE_M=6
// =========================================================================
__global__ void quant_bf16_to_i8_r37_kernel(
    const hip_bfloat16* __restrict__ x_in,
    int8_t* __restrict__ x_q,
    float*  __restrict__ x_scale,
    int K
) {
    const int m = blockIdx.x;
    const int lane = threadIdx.x;
    const hip_bfloat16* src = x_in + (int64_t)m * K;
    int8_t* dst = x_q + (int64_t)m * K;

    const int n_steps = K >> 9;
    float amax = 0.0f;
    for (int step = 0; step < n_steps; ++step) {
        const int off = (step << 9) + (lane << 3);
        const int4 raw = *reinterpret_cast<const int4*>(src + off);
        const hip_bfloat16* bf = reinterpret_cast<const hip_bfloat16*>(&raw);
        #pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf((float)bf[i]));
    }
    amax = wave64_max_f32(amax);
    const float denom = fmaxf(amax, 1e-8f);
    const float inv_s = 127.0f / denom;
    if (lane == 0) x_scale[m] = denom * (1.0f / 127.0f);

    for (int step = 0; step < n_steps; ++step) {
        const int off = (step << 9) + (lane << 3);
        const int4 raw = *reinterpret_cast<const int4*>(src + off);
        const hip_bfloat16* bf = reinterpret_cast<const hip_bfloat16*>(&raw);
        int8_t out_b[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float q = rintf((float)bf[i] * inv_s);
            q = fmaxf(-127.0f, fminf(127.0f, q));
            out_b[i] = (int8_t)q;
        }
        *reinterpret_cast<int2*>(dst + off) = *reinterpret_cast<const int2*>(out_b);
    }
}

template <int TILE_M>
__global__ void int8_linear_k1024_r37_kernel(
    const int8_t* __restrict__ x_q,
    const float*  __restrict__ x_scale,
    const int8_t* __restrict__ w_q,
    const float*  __restrict__ w_scale,
    hip_bfloat16* __restrict__ out,
    int M, int N, int K
) {
    __shared__ int4 smem_x[TILE_M][64];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane = tid & 63;
    const int n = blockIdx.x * 4 + warp_id;
    const int m_base = blockIdx.y * TILE_M;

    int32_t acc[TILE_M];
    #pragma unroll
    for (int tm = 0; tm < TILE_M; ++tm) acc[tm] = 0;

    const int8_t* w_row = (n < N) ? (w_q + (int64_t)n * K) : nullptr;
    for (int k_off = 0; k_off < K; k_off += 1024) {
        constexpr int TOTAL_INT4 = TILE_M * 64;
        for (int idx = tid; idx < TOTAL_INT4; idx += 256) {
            const int tm = idx >> 6;
            const int l = idx & 63;
            const int m = m_base + tm;
            if (m < M) smem_x[tm][l] = *reinterpret_cast<const int4*>(x_q + (int64_t)m * K + k_off + (l << 4));
            else smem_x[tm][l] = make_int4(0, 0, 0, 0);
        }
        __syncthreads();
        if (n < N) {
            const int4 wv = *reinterpret_cast<const int4*>(w_row + k_off + (lane << 4));
            #pragma unroll
            for (int tm = 0; tm < TILE_M; ++tm) {
                const int4 xv = smem_x[tm][lane];
                acc[tm] = sdot4_i8(xv.x, wv.x, acc[tm]);
                acc[tm] = sdot4_i8(xv.y, wv.y, acc[tm]);
                acc[tm] = sdot4_i8(xv.z, wv.z, acc[tm]);
                acc[tm] = sdot4_i8(xv.w, wv.w, acc[tm]);
            }
        }
        __syncthreads();
    }
    if (n < N) {
        const float ws = w_scale[n];
        #pragma unroll
        for (int tm = 0; tm < TILE_M; ++tm) {
            int32_t s = wave64_sum_i32(acc[tm]);
            const int m = m_base + tm;
            if (lane == 0 && m < M) {
                out[(int64_t)m * N + n] = hip_bfloat16((float)s * x_scale[m] * ws);
            }
        }
    }
}

template <int TILE_M>
__global__ void int8_linear_k512_r37_kernel(
    const int8_t* __restrict__ x_q,
    const float*  __restrict__ x_scale,
    const int8_t* __restrict__ w_q,
    const float*  __restrict__ w_scale,
    hip_bfloat16* __restrict__ out,
    int M, int N
) {
    __shared__ int2 smem_x[TILE_M][64];
    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane = tid & 63;
    const int n = blockIdx.x * 4 + warp_id;
    const int m_base = blockIdx.y * TILE_M;

    constexpr int TOTAL_INT2 = TILE_M * 64;
    for (int idx = tid; idx < TOTAL_INT2; idx += 256) {
        const int tm = idx >> 6;
        const int l = idx & 63;
        const int m = m_base + tm;
        if (m < M) smem_x[tm][l] = *reinterpret_cast<const int2*>(x_q + (int64_t)m * 512 + (l << 3));
        else smem_x[tm][l] = make_int2(0, 0);
    }
    __syncthreads();
    if (n < N) {
        const int2 wv = *reinterpret_cast<const int2*>(w_q + (int64_t)n * 512 + (lane << 3));
        const float ws = w_scale[n];
        #pragma unroll
        for (int tm = 0; tm < TILE_M; ++tm) {
            const int2 xv = smem_x[tm][lane];
            int32_t acc = sdot4_i8(xv.x, wv.x, 0);
            acc = sdot4_i8(xv.y, wv.y, acc);
            acc = wave64_sum_i32(acc);
            const int m = m_base + tm;
            if (lane == 0 && m < M) {
                out[(int64_t)m * N + n] = hip_bfloat16((float)acc * x_scale[m] * ws);
            }
        }
    }
}

torch::Tensor gfx928_int8_linear_r37_forward(
    torch::Tensor x_bf16,
    torch::Tensor w_q,
    torch::Tensor w_scale
) {
    auto x_c = x_bf16.is_contiguous() ? x_bf16 : x_bf16.contiguous();
    const int M = x_c.size(0);
    const int K = x_c.size(1);
    const int N = w_q.size(0);

    auto out = torch::empty({M, N}, torch::TensorOptions().dtype(torch::kBFloat16).device(x_c.device()));
    hipStream_t stream = (hipStream_t)c10::hip::getCurrentHIPStream().stream();
    const int grid_x = (N + 3) / 4;

    // Fast single-launch fused paths for M <= 8
    if (K == 512 && M <= 6) {
        const uint16_t* xp = reinterpret_cast<const uint16_t*>(x_c.data_ptr());
        auto* op = reinterpret_cast<hip_bfloat16*>(out.data_ptr());
        if (M == 1)      hipLaunchKernelGGL(int8_linear_fused_k512_kernel<1>, dim3(grid_x, 1), dim3(256), 0, stream, xp, w_q.data_ptr<int8_t>(), w_scale.data_ptr<float>(), op, M, N);
        else if (M <= 4) hipLaunchKernelGGL(int8_linear_fused_k512_kernel<4>, dim3(grid_x, 1), dim3(256), 0, stream, xp, w_q.data_ptr<int8_t>(), w_scale.data_ptr<float>(), op, M, N);
        else if (M <= 6) hipLaunchKernelGGL(int8_linear_fused_k512_kernel<6>, dim3(grid_x, 1), dim3(256), 0, stream, xp, w_q.data_ptr<int8_t>(), w_scale.data_ptr<float>(), op, M, N);
        else             hipLaunchKernelGGL(int8_linear_fused_k512_kernel<8>, dim3(grid_x, 1), dim3(256), 0, stream, xp, w_q.data_ptr<int8_t>(), w_scale.data_ptr<float>(), op, M, N);
        return out;
    }

    if (K == 2048 && M <= 6 && N <= 1024) {
        const uint16_t* xp = reinterpret_cast<const uint16_t*>(x_c.data_ptr());
        auto* op = reinterpret_cast<hip_bfloat16*>(out.data_ptr());
        if (M == 1)      hipLaunchKernelGGL(int8_linear_fused_k2048_kernel<1>, dim3(grid_x, 1), dim3(256), 0, stream, xp, w_q.data_ptr<int8_t>(), w_scale.data_ptr<float>(), op, M, N);
        else if (M <= 4) hipLaunchKernelGGL(int8_linear_fused_k2048_kernel<4>, dim3(grid_x, 1), dim3(256), 0, stream, xp, w_q.data_ptr<int8_t>(), w_scale.data_ptr<float>(), op, M, N);
        else if (M <= 6) hipLaunchKernelGGL(int8_linear_fused_k2048_kernel<6>, dim3(grid_x, 1), dim3(256), 0, stream, xp, w_q.data_ptr<int8_t>(), w_scale.data_ptr<float>(), op, M, N);
        else             hipLaunchKernelGGL(int8_linear_fused_k2048_kernel<8>, dim3(grid_x, 1), dim3(256), 0, stream, xp, w_q.data_ptr<int8_t>(), w_scale.data_ptr<float>(), op, M, N);
        return out;
    }

    // Fallback 2-kernel path with TILE_M=6
    auto x_q = torch::empty({M, K}, torch::TensorOptions().dtype(torch::kInt8).device(x_c.device()));
    auto x_scale = torch::empty({M}, torch::TensorOptions().dtype(torch::kFloat32).device(x_c.device()));
    hipLaunchKernelGGL(quant_bf16_to_i8_r37_kernel, dim3(M), dim3(64), 0, stream,
        reinterpret_cast<const hip_bfloat16*>(x_c.data_ptr()), x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(), K);

    auto* op = reinterpret_cast<hip_bfloat16*>(out.data_ptr());
    if (K == 512) {
        hipLaunchKernelGGL(int8_linear_k512_r37_kernel<16>, dim3(grid_x, (M + 15) / 16), dim3(256), 0, stream,
            x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(), w_q.data_ptr<int8_t>(), w_scale.data_ptr<float>(), op, M, N);
    } else {
        if (M == 1)      hipLaunchKernelGGL(int8_linear_k1024_r37_kernel<1>,  dim3(grid_x, 1),           dim3(256), 0, stream, x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(), w_q.data_ptr<int8_t>(), w_scale.data_ptr<float>(), op, M, N, K);
        else if (M <= 4) hipLaunchKernelGGL(int8_linear_k1024_r37_kernel<4>,  dim3(grid_x, (M + 3)/4),   dim3(256), 0, stream, x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(), w_q.data_ptr<int8_t>(), w_scale.data_ptr<float>(), op, M, N, K);
        else if (M <= 6 && N <= 2048) hipLaunchKernelGGL(int8_linear_k1024_r37_kernel<6>,  dim3(grid_x, (M + 5)/6),   dim3(256), 0, stream, x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(), w_q.data_ptr<int8_t>(), w_scale.data_ptr<float>(), op, M, N, K);
        else if (M <= 8) hipLaunchKernelGGL(int8_linear_k1024_r37_kernel<8>,  dim3(grid_x, (M + 7)/8),   dim3(256), 0, stream, x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(), w_q.data_ptr<int8_t>(), w_scale.data_ptr<float>(), op, M, N, K);
        else             hipLaunchKernelGGL(int8_linear_k1024_r37_kernel<16>, dim3(grid_x, (M + 15)/16), dim3(256), 0, stream, x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(), w_q.data_ptr<int8_t>(), w_scale.data_ptr<float>(), op, M, N, K);
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &gfx928_int8_linear_r37_forward, "R37 INT8 Linear");
}
