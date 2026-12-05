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

static __device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Fused div4 + SiLU for hipBLAS hc_mix path: in[M, 256] bf16 -> out[M, 256] bf16
__global__ void hc_div4_silu_bf16_kernel(const uint16_t* __restrict__ in, uint16_t* __restrict__ out, int N) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float v = bf16_to_f32(in[idx]) * 0.25f;
    out[idx] = f32_to_bf16_bits(v * fast_sigmoid(v));
}

// Fused sigmoid(g[M, 8192]) * x[M, 8192] -> mean over 4 branches -> out[M, 2048] bf16
// Grid: (M * 256 / 256 = M), Block: (256) where each thread handles 8 hidden cols (uint4)!
__global__ void hc_sigmoid_mul_mean4_kernel(
    const uint16_t* __restrict__ g_in, // [M, 8192]
    const uint16_t* __restrict__ x_in, // [M, 8192]
    uint16_t* __restrict__ out,        // [M, 2048]
    int M
) {
    const int m = blockIdx.x;
    const int h_u4 = threadIdx.x; // 0..255 (256 * 8 = 2048)
    if (m >= M) return;

    float acc[8] = {0,0,0,0,0,0,0,0};
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int64_t off_u4 = (int64_t)m * 1024 + b * 256 + h_u4;
        const uint4 gv = reinterpret_cast<const uint4*>(g_in)[off_u4];
        const uint4 xv = reinterpret_cast<const uint4*>(x_in)[off_u4];
        auto add_pair = [](float& a0, float& a1, uint32_t gp, uint32_t xp) {
            a0 += fast_sigmoid(bf16_to_f32(gp & 0xFFFF)) * bf16_to_f32(xp & 0xFFFF);
            a1 += fast_sigmoid(bf16_to_f32(gp >> 16))    * bf16_to_f32(xp >> 16);
        };
        add_pair(acc[0], acc[1], gv.x, xv.x);
        add_pair(acc[2], acc[3], gv.y, xv.y);
        add_pair(acc[4], acc[5], gv.z, xv.z);
        add_pair(acc[6], acc[7], gv.w, xv.w);
    }
    uint4 ov;
    auto pack2 = [](float v0, float v1) -> uint32_t {
        return (uint32_t)f32_to_bf16_bits(v0 * 0.25f) | ((uint32_t)f32_to_bf16_bits(v1 * 0.25f) << 16);
    };
    ov.x = pack2(acc[0], acc[1]);
    ov.y = pack2(acc[2], acc[3]);
    ov.z = pack2(acc[4], acc[5]);
    ov.w = pack2(acc[6], acc[7]);
    reinterpret_cast<uint4*>(out + (int64_t)m * 2048)[h_u4] = ov;
}

// Bug-free multi-batch Split-K=16 GEMV for hc_combine (K=8192, N=4, arbitrary M via blockIdx.z!)
template <int TILE_M>
__global__ void hc_combine_gemv_k8192_kernel(
    const uint16_t* __restrict__ x,     // [M, 8192]
    const uint16_t* __restrict__ w,     // [4, 8192]
    float* __restrict__ partial,        // [16, M, 4]
    int M
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 6; // 0..3 -> row r = warp_id
    const int lane = tid & 63;
    const int r = warp_id;
    const int sk = blockIdx.y; // 0..15
    const int m_base = blockIdx.z * TILE_M;

    __shared__ uint4 s_x[TILE_M][64];
    const int u4_off = sk * 64;
    const int total_u4 = TILE_M * 64;
    for (int idx = tid; idx < total_u4; idx += 256) {
        int tm = idx >> 6;
        int col = idx & 63;
        int m = m_base + tm;
        if (m < M) {
            s_x[tm][col] = reinterpret_cast<const uint4*>(x + (int64_t)m * 8192)[u4_off + col];
        }
    }
    __syncthreads();

    const uint4 wv = reinterpret_cast<const uint4*>(w + (int64_t)r * 8192)[u4_off + lane];
    #pragma unroll
    for (int tm = 0; tm < TILE_M; ++tm) {
        int m = m_base + tm;
        if (m < M) {
            float sum = wave64_sum_f32(dot8_bf16(s_x[tm][lane], wv));
            if (lane == 0) {
                partial[((int64_t)sk * M + m) * 4 + r] = sum;
            }
        }
    }
}

// Bug-free combine apply for arbitrary M (1 block per token, 4*256 = 1024 uint4 per token -> 4 loops per thread!)
// Grid: (M), Block: (256)
__global__ void hc_combine_apply_v2_kernel(
    const float* __restrict__ partial,      // [16, M, 4]
    const uint16_t* __restrict__ block_out, // [M, 2048]
    const uint16_t* __restrict__ residual,  // [M, 8192]
    uint16_t* __restrict__ out,             // [M, 8192]
    int M
) {
    const int m = blockIdx.x;
    const int tid = threadIdx.x; // 0..255 (1 uint4 per hidden col h_u4)
    if (m >= M) return;

    __shared__ float s_g[4];
    if (tid < 4) {
        float sum = 0.0f;
        #pragma unroll
        for (int sk = 0; sk < 16; ++sk) {
            sum += partial[((int64_t)sk * M + m) * 4 + tid];
        }
        s_g[tid] = 2.0f * fast_sigmoid(sum * 0.25f);
    }
    __syncthreads();

    const uint4 bv = reinterpret_cast<const uint4*>(block_out + (int64_t)m * 2048)[tid];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float g = s_g[b];
        const int64_t off_u4 = (int64_t)m * 1024 + b * 256 + tid;
        const uint4 rv = reinterpret_cast<const uint4*>(residual)[off_u4];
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
        reinterpret_cast<uint4*>(out)[off_u4] = ov;
    }
}

torch::Tensor hc_div4_silu_bf16(torch::Tensor in) {
    auto out = torch::empty_like(in);
    int N = in.numel();
    hipStream_t stream = (hipStream_t)c10::hip::getCurrentHIPStream().stream();
    hipLaunchKernelGGL(hc_div4_silu_bf16_kernel, dim3((N + 255) / 256), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(in.data_ptr()),
        reinterpret_cast<uint16_t*>(out.data_ptr()), N);
    return out;
}

torch::Tensor hc_sigmoid_mul_mean4(torch::Tensor g_in, torch::Tensor x_in) {
    int M = x_in.size(0);
    auto out = torch::empty({M, 2048}, x_in.options());
    hipStream_t stream = (hipStream_t)c10::hip::getCurrentHIPStream().stream();
    hipLaunchKernelGGL(hc_sigmoid_mul_mean4_kernel, dim3(M), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(g_in.data_ptr()),
        reinterpret_cast<const uint16_t*>(x_in.data_ptr()),
        reinterpret_cast<uint16_t*>(out.data_ptr()), M);
    return out;
}

torch::Tensor hc_combine_v2(
    torch::Tensor block_output,
    torch::Tensor residual,
    torch::Tensor normed_residual,
    torch::Tensor w_inject
) {
    const int M = block_output.size(0);
    auto opts_bf = residual.options();
    auto opts_f32 = opts_bf.dtype(torch::kFloat32);
    auto partial = torch::empty({16, M, 4}, opts_f32);
    auto out = torch::empty({M, 8192}, opts_bf);

    hipStream_t stream = (hipStream_t)c10::hip::getCurrentHIPStream().stream();
    const uint16_t* bo_ptr = reinterpret_cast<const uint16_t*>(block_output.data_ptr());
    const uint16_t* r_ptr  = reinterpret_cast<const uint16_t*>(residual.data_ptr());
    const uint16_t* nr_ptr = reinterpret_cast<const uint16_t*>(normed_residual.data_ptr());
    const uint16_t* wi_ptr = reinterpret_cast<const uint16_t*>(w_inject.data_ptr());
    uint16_t* out_ptr = reinterpret_cast<uint16_t*>(out.data_ptr());

    if (M == 1) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_combine_gemv_k8192_kernel<1>), dim3(1, 16, 1), dim3(256), 0, stream, nr_ptr, wi_ptr, partial.data_ptr<float>(), M);
    } else if (M <= 4) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_combine_gemv_k8192_kernel<4>), dim3(1, 16, 1), dim3(256), 0, stream, nr_ptr, wi_ptr, partial.data_ptr<float>(), M);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_combine_gemv_k8192_kernel<8>), dim3(1, 16, (M + 7) / 8), dim3(256), 0, stream, nr_ptr, wi_ptr, partial.data_ptr<float>(), M);
    }
    hipLaunchKernelGGL(hc_combine_apply_v2_kernel, dim3(M), dim3(256), 0, stream,
        partial.data_ptr<float>(), bo_ptr, r_ptr, out_ptr, M);
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("hc_div4_silu_bf16", &hc_div4_silu_bf16, "fused div4+silu");
    m.def("hc_sigmoid_mul_mean4", &hc_sigmoid_mul_mean4, "fused sigmoid*x mean4");
    m.def("hc_combine_v2", &hc_combine_v2, "bug-free M=1..64 fused hc_combine");
}
