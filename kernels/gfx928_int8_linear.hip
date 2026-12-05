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

// Kernel 0: Per-token dynamic INT8 quant for arbitrary K % 512 == 0 (512, 1024, 2048, 4096...)
// Grid: (M), Block: (64)
__global__ void quant_bf16_to_i8_gen_kernel(
    const hip_bfloat16* __restrict__ x_in,
    int8_t* __restrict__ x_q,
    float*  __restrict__ x_scale,
    int K
) {
    const int m = blockIdx.x;
    const int lane = threadIdx.x; // 0..63
    const hip_bfloat16* src = x_in + (int64_t)m * K;
    int8_t* dst = x_q + (int64_t)m * K;

    const int n_steps = K >> 9; // K / 512
    float amax = 0.0f;
    for (int step = 0; step < n_steps; ++step) {
        const int off = (step << 9) + (lane << 3);
        const int4 raw = *reinterpret_cast<const int4*>(src + off);
        const hip_bfloat16* bf = reinterpret_cast<const hip_bfloat16*>(&raw);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            amax = fmaxf(amax, fabsf((float)bf[i]));
        }
    }
    amax = wave64_max_f32(amax);
    const float denom = fmaxf(amax, 1e-8f);
    const float scale = denom * (1.0f / 127.0f);
    const float inv_s = 127.0f / denom;
    if (lane == 0) x_scale[m] = scale;

    for (int step = 0; step < n_steps; ++step) {
        const int off = (step << 9) + (lane << 3);
        const int4 raw = *reinterpret_cast<const int4*>(src + off);
        const hip_bfloat16* bf = reinterpret_cast<const hip_bfloat16*>(&raw);
        int8_t out_b[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float q = rintf((float)bf[i] * inv_s);
            q = fminf(fmaxf(q, -127.0f), 127.0f);
            out_b[i] = (int8_t)((int)q);
        }
        *reinterpret_cast<int2*>(dst + off) = *reinterpret_cast<const int2*>(out_b);
    }
}

// Kernel 1A: K % 1024 == 0 (K = 1024, 2048, 4096...)
// Low-VGPR Wave64 sdot4 with 1024B K-tiling in LDS (max 16KB for TILE_M=16)
// Grid: ((N + 3) / 4, (M + TILE_M - 1) / TILE_M), Block: (256) = 4 Wave64 warps
template <int TILE_M>
__global__ void int8_linear_k1024_kernel(
    const int8_t* __restrict__ x_q,     // [M, K]
    const float*  __restrict__ x_scale, // [M]
    const int8_t* __restrict__ w_q,     // [N, K]
    const float*  __restrict__ w_scale, // [N]
    hip_bfloat16* __restrict__ out,     // [M, N]
    int M, int N, int K
) {
    __shared__ int4 smem_x[TILE_M][64]; // TILE_M * 1024 bytes (<= 16 KB)

    const int tid = threadIdx.x;
    const int warp_id = tid >> 6; // 0..3
    const int lane = tid & 63;    // 0..63
    const int n = blockIdx.x * 4 + warp_id;
    const int m_base = blockIdx.y * TILE_M;

    int32_t acc[TILE_M];
    #pragma unroll
    for (int tm = 0; tm < TILE_M; ++tm) acc[tm] = 0;

    const int8_t* w_row = (n < N) ? (w_q + (int64_t)n * K) : nullptr;
    const int n_tiles = K >> 10; // K / 1024

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int k_off = tile << 10;
        // Cooperative load TILE_M * 64 int4s using 256 threads
        constexpr int TOTAL_INT4 = TILE_M * 64;
        for (int idx = tid; idx < TOTAL_INT4; idx += 256) {
            const int tm = idx >> 6;
            const int l  = idx & 63;
            const int m  = m_base + tm;
            if (m < M) {
                smem_x[tm][l] = *reinterpret_cast<const int4*>(x_q + (int64_t)m * K + k_off + (l << 4));
            } else {
                smem_x[tm][l] = make_int4(0, 0, 0, 0);
            }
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

// Kernel 1B: K == 512 (Shared Expert down_proj 512 -> 2048)
// 64 lanes * 8 bytes (int2) = 512 bytes in 1 step!
template <int TILE_M>
__global__ void int8_linear_k512_kernel(
    const int8_t* __restrict__ x_q,     // [M, 512]
    const float*  __restrict__ x_scale, // [M]
    const int8_t* __restrict__ w_q,     // [N, 512]
    const float*  __restrict__ w_scale, // [N]
    hip_bfloat16* __restrict__ out,     // [M, N]
    int M, int N
) {
    __shared__ int2 smem_x[TILE_M][64]; // TILE_M * 512 bytes (<= 8 KB)

    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane = tid & 63;
    const int n = blockIdx.x * 4 + warp_id;
    const int m_base = blockIdx.y * TILE_M;

    constexpr int TOTAL_INT2 = TILE_M * 64;
    for (int idx = tid; idx < TOTAL_INT2; idx += 256) {
        const int tm = idx >> 6;
        const int l  = idx & 63;
        const int m  = m_base + tm;
        if (m < M) {
            smem_x[tm][l] = *reinterpret_cast<const int2*>(x_q + (int64_t)m * 512 + (l << 3));
        } else {
            smem_x[tm][l] = make_int2(0, 0);
        }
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

torch::Tensor gfx928_int8_linear_forward(
    torch::Tensor x_bf16,  // [M, K] bfloat16
    torch::Tensor w_q,     // [N, K] int8
    torch::Tensor w_scale  // [N] or [N, 1] float32
) {
    auto x_c = x_bf16.is_contiguous() ? x_bf16 : x_bf16.contiguous();
    const int M = x_c.size(0);
    const int K = x_c.size(1);
    const int N = w_q.size(0);

    auto opts_i8  = torch::TensorOptions().dtype(torch::kInt8).device(x_c.device());
    auto opts_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(x_c.device());
    auto opts_bf  = torch::TensorOptions().dtype(torch::kBFloat16).device(x_c.device());

    auto x_q     = torch::empty({M, K}, opts_i8);
    auto x_scale = torch::empty({M}, opts_f32);
    auto out     = torch::empty({M, N}, opts_bf);

    hipStream_t stream = (hipStream_t)c10::hip::getCurrentHIPStream().stream();

    hipLaunchKernelGGL(
        quant_bf16_to_i8_gen_kernel, dim3(M), dim3(64), 0, stream,
        reinterpret_cast<const hip_bfloat16*>(x_c.data_ptr()),
        x_q.data_ptr<int8_t>(),
        x_scale.data_ptr<float>(),
        K
    );

    const int grid_x = (N + 3) / 4;
    if (K == 512) {
        if (M == 1) {
            hipLaunchKernelGGL(int8_linear_k512_kernel<1>, dim3(grid_x, 1), dim3(256), 0, stream,
                x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(), w_q.data_ptr<int8_t>(), w_scale.data_ptr<float>(),
                reinterpret_cast<hip_bfloat16*>(out.data_ptr()), M, N);
        } else if (M <= 4) {
            hipLaunchKernelGGL(int8_linear_k512_kernel<4>, dim3(grid_x, (M + 3) / 4), dim3(256), 0, stream,
                x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(), w_q.data_ptr<int8_t>(), w_scale.data_ptr<float>(),
                reinterpret_cast<hip_bfloat16*>(out.data_ptr()), M, N);
        } else if (M <= 8) {
            hipLaunchKernelGGL(int8_linear_k512_kernel<8>, dim3(grid_x, (M + 7) / 8), dim3(256), 0, stream,
                x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(), w_q.data_ptr<int8_t>(), w_scale.data_ptr<float>(),
                reinterpret_cast<hip_bfloat16*>(out.data_ptr()), M, N);
        } else {
            hipLaunchKernelGGL(int8_linear_k512_kernel<16>, dim3(grid_x, (M + 15) / 16), dim3(256), 0, stream,
                x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(), w_q.data_ptr<int8_t>(), w_scale.data_ptr<float>(),
                reinterpret_cast<hip_bfloat16*>(out.data_ptr()), M, N);
        }
    } else {
        if (M == 1) {
            hipLaunchKernelGGL(int8_linear_k1024_kernel<1>, dim3(grid_x, 1), dim3(256), 0, stream,
                x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(), w_q.data_ptr<int8_t>(), w_scale.data_ptr<float>(),
                reinterpret_cast<hip_bfloat16*>(out.data_ptr()), M, N, K);
        } else if (M <= 4) {
            hipLaunchKernelGGL(int8_linear_k1024_kernel<4>, dim3(grid_x, (M + 3) / 4), dim3(256), 0, stream,
                x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(), w_q.data_ptr<int8_t>(), w_scale.data_ptr<float>(),
                reinterpret_cast<hip_bfloat16*>(out.data_ptr()), M, N, K);
        } else if (M <= 8) {
            hipLaunchKernelGGL(int8_linear_k1024_kernel<8>, dim3(grid_x, (M + 7) / 8), dim3(256), 0, stream,
                x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(), w_q.data_ptr<int8_t>(), w_scale.data_ptr<float>(),
                reinterpret_cast<hip_bfloat16*>(out.data_ptr()), M, N, K);
        } else {
            hipLaunchKernelGGL(int8_linear_k1024_kernel<16>, dim3(grid_x, (M + 15) / 16), dim3(256), 0, stream,
                x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(), w_q.data_ptr<int8_t>(), w_scale.data_ptr<float>(),
                reinterpret_cast<hip_bfloat16*>(out.data_ptr()), M, N, K);
        }
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &gfx928_int8_linear_forward, "K100AI gfx928 general Wave64 sdot4 W8A8 INT8 Linear (M=1..64)");
}
