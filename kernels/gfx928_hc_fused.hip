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

static __device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Split-K GEMV for K=8192 -> N (N=256 with SPLIT_K=8, or N=4 with SPLIT_K=16)
template <int TILE_M, int SPLIT_K>
__global__ void hc_splitk_gemv_k8192_kernel(
    const uint16_t* __restrict__ x,     // [M, 8192]
    const uint16_t* __restrict__ w,     // [N, 8192]
    float* __restrict__ partial,        // [SPLIT_K, M, N]
    int M, int N
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane = tid & 63;
    const int r = blockIdx.x * 4 + warp_id;
    const int sk = blockIdx.y;

    constexpr int TOTAL_CHUNKS = 16; // 8192 / 512
    constexpr int CHUNKS_PER_SK = TOTAL_CHUNKS / SPLIT_K;
    const int c_start = sk * CHUNKS_PER_SK;
    const int c_end = c_start + CHUNKS_PER_SK;

    __shared__ uint4 s_x[TILE_M][64];
    float acc[TILE_M];
    #pragma unroll
    for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;

    const uint4* w_row_u4 = (r < N) ? reinterpret_cast<const uint4*>(w + (int64_t)r * 8192) : nullptr;

    for (int c = c_start; c < c_end; ++c) {
        const int u4_off = c * 64;
        const int total_u4 = TILE_M * 64;
        for (int idx = tid; idx < total_u4; idx += 256) {
            int tm = idx >> 6;
            int col = idx & 63;
            if (tm < M) {
                s_x[tm][col] = reinterpret_cast<const uint4*>(x + (int64_t)tm * 8192)[u4_off + col];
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
                partial[((int64_t)sk * M + tm) * N + r] = sum;
            }
        }
    }
}

// Reduce Split-K=8 partial[8, M, 256] -> silu(sum / 4.0) -> mid[M, 256] (bf16)
__global__ void hc_reduce_div4_silu_kernel(
    const float* __restrict__ partial,
    uint16_t* __restrict__ mid,
    int MN
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= MN) return;
    float sum = 0.0f;
    #pragma unroll
    for (int sk = 0; sk < 8; ++sk) {
        sum += partial[(int64_t)sk * MN + idx];
    }
    float v = sum * 0.25f;
    float s = v * fast_sigmoid(v);
    mid[idx] = f32_to_bf16_bits(s);
}

// Fused Up-proj (256 -> 8192) + sigmoid + mul(hyper_input_normed) + mean(hc=4) -> out[M, 2048]
// Grid: (2048 / 4 = 512), Block: (256 = 4 warps). Each warp computes 1 hidden col h across all 4 branches!
template <int TILE_M>
__global__ void hc_mix_up_fuse_kernel(
    const uint16_t* __restrict__ mid,                // [M, 256]
    const uint16_t* __restrict__ w_up,               // [8192, 256]
    const uint16_t* __restrict__ hyper_input_normed, // [M, 8192]
    uint16_t* __restrict__ out,                      // [M, 2048]
    int M
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane = tid & 63;
    const int h = blockIdx.x * 4 + warp_id;

    __shared__ uint2 s_m[TILE_M][64];
    const int total_u2 = TILE_M * 64;
    for (int idx = tid; idx < total_u2; idx += 256) {
        int tm = idx >> 6;
        int col = idx & 63;
        if (tm < M) {
            s_m[tm][col] = reinterpret_cast<const uint2*>(mid + (int64_t)tm * 256)[col];
        }
    }
    __syncthreads();

    if (h >= 2048) return;

    float out_acc[TILE_M];
    #pragma unroll
    for (int tm = 0; tm < TILE_M; ++tm) out_acc[tm] = 0.0f;

    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int r = b * 2048 + h;
        const uint2 wv = reinterpret_cast<const uint2*>(w_up + (int64_t)r * 256)[lane];
        #pragma unroll
        for (int tm = 0; tm < TILE_M; ++tm) {
            if (tm < M) {
                float d = wave64_sum_f32(dot4_bf16(s_m[tm][lane], wv));
                if (lane == 0) {
                    float g = fast_sigmoid(d);
                    float xval = bf16_to_f32(hyper_input_normed[(int64_t)tm * 8192 + r]);
                    out_acc[tm] += g * xval;
                }
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int tm = 0; tm < TILE_M; ++tm) {
            if (tm < M) {
                out[(int64_t)tm * 2048 + h] = f32_to_bf16_bits(out_acc[tm] * 0.25f);
            }
        }
    }
}

// Fused Combine Apply: reduces partial[16, M, 4] -> 2*sigmoid(sum/4) -> residual + block_out * gate
// Grid: (M * 1024 / 256 = M * 4) where each thread processes 8 bf16 (uint4)!
template <int TILE_M>
__global__ void hc_combine_apply_kernel(
    const float* __restrict__ partial,      // [16, M, 4]
    const uint16_t* __restrict__ block_out, // [M, 2048]
    const uint16_t* __restrict__ residual,  // [M, 8192]
    uint16_t* __restrict__ out,             // [M, 8192]
    int M
) {
    __shared__ float s_g[TILE_M][4];
    const int tid = threadIdx.x;
    if (tid < TILE_M * 4) {
        int tm = tid >> 2;
        int b = tid & 3;
        if (tm < M) {
            float sum = 0.0f;
            #pragma unroll
            for (int sk = 0; sk < 16; ++sk) {
                sum += partial[((int64_t)sk * M + tm) * 4 + b];
            }
            s_g[tm][b] = 2.0f * fast_sigmoid(sum * 0.25f);
        }
    }
    __syncthreads();

    // Each thread handles 1 uint4 (8 bf16) out of M * 1024 uint4s
    const int idx = blockIdx.x * blockDim.x + tid;
    if (idx >= M * 1024) return;
    const int tm = idx >> 10;       // 0..M-1
    const int col_u4 = idx & 1023;  // 0..1023 (8192 / 8)
    const int b = col_u4 >> 8;      // 0..3 (each branch = 256 uint4 = 2048 bf16)
    const int h_u4 = col_u4 & 255;  // 0..255

    const float g = s_g[tm][b];
    const uint4 rv = reinterpret_cast<const uint4*>(residual)[idx];
    const uint4 bv = reinterpret_cast<const uint4*>(block_out + (int64_t)tm * 2048)[h_u4];

    auto fuse_pair = [g](uint32_t r_p, uint32_t b_p) -> uint32_t {
        uint16_t lo = f32_to_bf16_bits(fmaf(bf16_to_f32(b_p & 0xFFFF), g, bf16_to_f32(r_p & 0xFFFF)));
        uint16_t hi = f32_to_bf16_bits(fmaf(bf16_to_f32(b_p >> 16),    g, bf16_to_f32(r_p >> 16)));
        return (uint32_t)lo | ((uint32_t)hi << 16);
    };

    uint4 ov;
    ov.x = fuse_pair(rv.x, bv.x);
    ov.y = fuse_pair(rv.y, bv.y);
    ov.z = fuse_pair(rv.z, bv.z);
    ov.w = fuse_pair(rv.w, bv.w);
    reinterpret_cast<uint4*>(out)[idx] = ov;
}

torch::Tensor hc_mix_fused(
    torch::Tensor hyper_input_normed, // [M, 8192] bf16
    torch::Tensor w_down,             // [256, 8192] bf16
    torch::Tensor w_up                // [8192, 256] bf16
) {
    const int M = hyper_input_normed.size(0);
    auto opts_bf = hyper_input_normed.options();
    auto opts_f32 = opts_bf.dtype(torch::kFloat32);
    auto partial = torch::empty({8, M, 256}, opts_f32);
    auto mid = torch::empty({M, 256}, opts_bf);
    auto out = torch::empty({M, 2048}, opts_bf);

    hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
    const uint16_t* x_ptr = reinterpret_cast<const uint16_t*>(hyper_input_normed.data_ptr());
    const uint16_t* wd_ptr = reinterpret_cast<const uint16_t*>(w_down.data_ptr());
    const uint16_t* wu_ptr = reinterpret_cast<const uint16_t*>(w_up.data_ptr());
    uint16_t* mid_ptr = reinterpret_cast<uint16_t*>(mid.data_ptr());
    uint16_t* out_ptr = reinterpret_cast<uint16_t*>(out.data_ptr());

    if (M == 1) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_splitk_gemv_k8192_kernel<1, 8>), dim3(64, 8), dim3(256), 0, stream, x_ptr, wd_ptr, partial.data_ptr<float>(), M, 256);
        hipLaunchKernelGGL(hc_reduce_div4_silu_kernel, dim3((M * 256 + 255) / 256), dim3(256), 0, stream, partial.data_ptr<float>(), mid_ptr, M * 256);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_mix_up_fuse_kernel<1>), dim3(512), dim3(256), 0, stream, mid_ptr, wu_ptr, x_ptr, out_ptr, M);
    } else if (M <= 4) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_splitk_gemv_k8192_kernel<4, 8>), dim3(64, 8), dim3(256), 0, stream, x_ptr, wd_ptr, partial.data_ptr<float>(), M, 256);
        hipLaunchKernelGGL(hc_reduce_div4_silu_kernel, dim3((M * 256 + 255) / 256), dim3(256), 0, stream, partial.data_ptr<float>(), mid_ptr, M * 256);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_mix_up_fuse_kernel<4>), dim3(512), dim3(256), 0, stream, mid_ptr, wu_ptr, x_ptr, out_ptr, M);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_splitk_gemv_k8192_kernel<8, 8>), dim3(64, 8), dim3(256), 0, stream, x_ptr, wd_ptr, partial.data_ptr<float>(), M, 256);
        hipLaunchKernelGGL(hc_reduce_div4_silu_kernel, dim3((M * 256 + 255) / 256), dim3(256), 0, stream, partial.data_ptr<float>(), mid_ptr, M * 256);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_mix_up_fuse_kernel<8>), dim3(512), dim3(256), 0, stream, mid_ptr, wu_ptr, x_ptr, out_ptr, M);
    }
    return out;
}

torch::Tensor hc_combine_fused(
    torch::Tensor block_output,    // [M, 2048] bf16
    torch::Tensor residual,        // [M, 8192] bf16
    torch::Tensor normed_residual, // [M, 8192] bf16
    torch::Tensor w_inject         // [4, 8192] bf16
) {
    const int M = block_output.size(0);
    auto opts_bf = residual.options();
    auto opts_f32 = opts_bf.dtype(torch::kFloat32);
    auto partial = torch::empty({16, M, 4}, opts_f32);
    auto out = torch::empty({M, 8192}, opts_bf);

    hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
    const uint16_t* bo_ptr = reinterpret_cast<const uint16_t*>(block_output.data_ptr());
    const uint16_t* r_ptr  = reinterpret_cast<const uint16_t*>(residual.data_ptr());
    const uint16_t* nr_ptr = reinterpret_cast<const uint16_t*>(normed_residual.data_ptr());
    const uint16_t* wi_ptr = reinterpret_cast<const uint16_t*>(w_inject.data_ptr());
    uint16_t* out_ptr = reinterpret_cast<uint16_t*>(out.data_ptr());

    const int blocks_apply = (M * 1024 + 255) / 256;
    if (M == 1) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_splitk_gemv_k8192_kernel<1, 16>), dim3(1, 16), dim3(256), 0, stream, nr_ptr, wi_ptr, partial.data_ptr<float>(), M, 4);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_combine_apply_kernel<1>), dim3(blocks_apply), dim3(256), 0, stream, partial.data_ptr<float>(), bo_ptr, r_ptr, out_ptr, M);
    } else if (M <= 4) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_splitk_gemv_k8192_kernel<4, 16>), dim3(1, 16), dim3(256), 0, stream, nr_ptr, wi_ptr, partial.data_ptr<float>(), M, 4);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_combine_apply_kernel<4>), dim3(blocks_apply), dim3(256), 0, stream, partial.data_ptr<float>(), bo_ptr, r_ptr, out_ptr, M);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_splitk_gemv_k8192_kernel<8, 16>), dim3(1, 16), dim3(256), 0, stream, nr_ptr, wi_ptr, partial.data_ptr<float>(), M, 4);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_combine_apply_kernel<8>), dim3(blocks_apply), dim3(256), 0, stream, partial.data_ptr<float>(), bo_ptr, r_ptr, out_ptr, M);
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("hc_mix", &hc_mix_fused, "gfx928 fused HyperConnection mix");
    m.def("hc_combine", &hc_combine_fused, "gfx928 fused HyperConnection combine");
}
