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

static __device__ __forceinline__ float dot4_bf16(const uint2& a, const uint2& b) {
    float acc = 0.0f;
    acc = fmaf(bf16_to_f32(a.x & 0xFFFF), bf16_to_f32(b.x & 0xFFFF), acc);
    acc = fmaf(bf16_to_f32(a.x >> 16),    bf16_to_f32(b.x >> 16),    acc);
    acc = fmaf(bf16_to_f32(a.y & 0xFFFF), bf16_to_f32(b.y & 0xFFFF), acc);
    acc = fmaf(bf16_to_f32(a.y >> 16),    bf16_to_f32(b.y >> 16),    acc);
    return acc;
}

// Kernel A: General BF16 GEMV for K % 512 == 0, with Split-K support.
// If SPLIT_K == 1, writes directly to out[M, N] (bf16).
// If SPLIT_K > 1, writes partial sums to partial[SPLIT_K, M, N] (f32).
template <int TILE_M, int SPLIT_K>
__global__ void bf16_gemv_k512_kernel(
    const uint16_t* __restrict__ x,     // [M, K] bf16
    const uint16_t* __restrict__ w,     // [N, K] bf16
    uint16_t* __restrict__ out,         // [M, N] bf16 (used when SPLIT_K==1)
    float* __restrict__ partial,        // [SPLIT_K, M, N] f32 (used when SPLIT_K>1)
    int M, int N, int K
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 6; // 0..3
    const int lane = tid & 63;    // 0..63
    const int r = blockIdx.x * 4 + warp_id;
    const int sk = blockIdx.y;

    const int total_chunks = K >> 9; // each chunk = 512 bf16 = 64 lanes * 8 bf16 (uint4)
    const int chunks_per_sk = (total_chunks + SPLIT_K - 1) / SPLIT_K;
    const int c_start = sk * chunks_per_sk;
    const int c_end = min(c_start + chunks_per_sk, total_chunks);

    // Tile K in chunks of 512 bf16 (64 uint4 per token -> TILE_M * 64 * 16B <= 8 KB LDS!)
    __shared__ uint4 s_x[TILE_M][64];

    float acc[TILE_M];
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;

    const uint4* w_row_u4 = (r < N) ? reinterpret_cast<const uint4*>(w + (int64_t)r * K) : nullptr;

    for (int c = c_start; c < c_end; ++c) {
        const int u4_off = c * 64;
        // Cooperative load of x[0..TILE_M-1, c*512 .. (c+1)*512] into LDS
        const int total_u4 = TILE_M * 64;
        for (int idx = tid; idx < total_u4; idx += 256) {
            int tm = idx >> 6;
            int col = idx & 63;
            if (tm < M) {
                s_x[tm][col] = reinterpret_cast<const uint4*>(x + (int64_t)tm * K)[u4_off + col];
            }
        }
        __syncthreads();

        if (r < N) {
            const uint4 wv = w_row_u4[u4_off + lane];
            #pragma unroll
            for (int tm = 0; tm < TILE_M; ++tm) {
                if (tm < M) {
                    acc[tm] += dot8_bf16(s_x[tm][lane], wv);
                }
            }
        }
        __syncthreads();
    }

    if (r >= N) return;

    #pragma unroll
    for (int tm = 0; tm < TILE_M; ++tm) {
        if (tm < M) {
            float sum = wave64_sum_f32(acc[tm]);
            if (lane == 0) {
                if constexpr (SPLIT_K == 1) {
                    out[(int64_t)tm * N + r] = f32_to_bf16_bits(sum);
                } else {
                    partial[((int64_t)sk * M + tm) * N + r] = sum;
                }
            }
        }
    }
}

// Kernel B: Fast Split-K reduction partial[SPLIT_K, M, N] -> out[M, N] (bf16)
template <int SPLIT_K>
__global__ void reduce_splitk_bf16_kernel(
    const float* __restrict__ partial,
    uint16_t* __restrict__ out,
    int MN
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= MN) return;
    float sum = 0.0f;
    #pragma unroll
    for (int sk = 0; sk < SPLIT_K; ++sk) {
        sum += partial[(int64_t)sk * MN + idx];
    }
    out[idx] = f32_to_bf16_bits(sum);
}

// Kernel C: K == 256 BF16 GEMV (e.g., HC input_mix_weight_up: 256 -> 8192)
// Each lane loads 4 bf16 (uint2). 64 lanes = 256 bf16 in 1 step!
template <int TILE_M>
__global__ void bf16_gemv_k256_kernel(
    const uint16_t* __restrict__ x,   // [M, 256]
    const uint16_t* __restrict__ w,   // [N, 256]
    uint16_t* __restrict__ out,       // [M, N]
    int M, int N
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane = tid & 63;
    const int r = blockIdx.x * 4 + warp_id;

    __shared__ uint2 s_x[TILE_M][64];
    const int total_u2 = TILE_M * 64;
    for (int idx = tid; idx < total_u2; idx += 256) {
        int tm = idx >> 6;
        int col = idx & 63;
        if (tm < M) {
            s_x[tm][col] = reinterpret_cast<const uint2*>(x + (int64_t)tm * 256)[col];
        }
    }
    __syncthreads();

    if (r >= N) return;
    const uint2 wv = reinterpret_cast<const uint2*>(w + (int64_t)r * 256)[lane];

    #pragma unroll
    for (int tm = 0; tm < TILE_M; ++tm) {
        if (tm < M) {
            float sum = wave64_sum_f32(dot4_bf16(s_x[tm][lane], wv));
            if (lane == 0) {
                out[(int64_t)tm * N + r] = f32_to_bf16_bits(sum);
            }
        }
    }
}

template <int TILE_M>
static void dispatch_k512(
    const uint16_t* x_ptr, const uint16_t* w_ptr, uint16_t* out_ptr,
    int M, int N, int K, const torch::TensorOptions& opts_f32, hipStream_t stream
) {
    const int grid_x = (N + 3) / 4;
    // Choose SPLIT_K so total blocks >= 256 when possible
    if (grid_x >= 128 || K < 2048) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(bf16_gemv_k512_kernel<TILE_M, 1>),
            dim3(grid_x, 1), dim3(256), 0, stream,
            x_ptr, w_ptr, out_ptr, nullptr, M, N, K
        );
    } else if (grid_x >= 32) {
        constexpr int SK = 8;
        auto partial = torch::empty({SK, M, N}, opts_f32);
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(bf16_gemv_k512_kernel<TILE_M, SK>),
            dim3(grid_x, SK), dim3(256), 0, stream,
            x_ptr, w_ptr, nullptr, partial.data_ptr<float>(), M, N, K
        );
        int MN = M * N;
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(reduce_splitk_bf16_kernel<SK>),
            dim3((MN + 255) / 256), dim3(256), 0, stream,
            partial.data_ptr<float>(), out_ptr, MN
        );
    } else {
        constexpr int SK = 16;
        auto partial = torch::empty({SK, M, N}, opts_f32);
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(bf16_gemv_k512_kernel<TILE_M, SK>),
            dim3(grid_x, SK), dim3(256), 0, stream,
            x_ptr, w_ptr, nullptr, partial.data_ptr<float>(), M, N, K
        );
        int MN = M * N;
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(reduce_splitk_bf16_kernel<SK>),
            dim3((MN + 255) / 256), dim3(256), 0, stream,
            partial.data_ptr<float>(), out_ptr, MN
        );
    }
}

torch::Tensor bf16_gemv_forward(torch::Tensor x, torch::Tensor w) {
    const int M = x.size(0);
    const int K = x.size(1);
    const int N = w.size(0);
    auto out = torch::empty({M, N}, x.options());
    auto opts_f32 = x.options().dtype(torch::kFloat32);
    hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();

    const uint16_t* x_ptr = reinterpret_cast<const uint16_t*>(x.data_ptr());
    const uint16_t* w_ptr = reinterpret_cast<const uint16_t*>(w.data_ptr());
    uint16_t* out_ptr = reinterpret_cast<uint16_t*>(out.data_ptr());

    if (K == 256) {
        const int grid_x = (N + 3) / 4;
        if (M == 1) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_gemv_k256_kernel<1>), dim3(grid_x), dim3(256), 0, stream, x_ptr, w_ptr, out_ptr, M, N);
        } else if (M <= 4) {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_gemv_k256_kernel<4>), dim3(grid_x), dim3(256), 0, stream, x_ptr, w_ptr, out_ptr, M, N);
        } else {
            hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_gemv_k256_kernel<8>), dim3(grid_x), dim3(256), 0, stream, x_ptr, w_ptr, out_ptr, M, N);
        }
        return out;
    }

    if (M == 1) {
        dispatch_k512<1>(x_ptr, w_ptr, out_ptr, M, N, K, opts_f32, stream);
    } else if (M <= 4) {
        dispatch_k512<4>(x_ptr, w_ptr, out_ptr, M, N, K, opts_f32, stream);
    } else {
        dispatch_k512<8>(x_ptr, w_ptr, out_ptr, M, N, K, opts_f32, stream);
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &bf16_gemv_forward, "gfx928 Wave64 BF16 GEMV/Tall-Skinny GEMM");
}
