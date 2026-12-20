#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <torch/extension.h>
#include <c10/hip/HIPStream.h>
#include <cstdint>

// ============================================================================
// R39 v2 Pure BF16 MMAC Vocabulary Projection (LM Head) for Hygon K100AI (gfx928)
// - ZERO weight modification, ZERO quantization, ZERO offline repacking!
// - 100%-COALESCED uint4 HBM loads of W[64, 32] (1 uint4/thread -> 4 KB LDS!)
// - Streams W[N, K] ONCE across all M=1..64 tokens in a single pass!
// ============================================================================

typedef short v4s __attribute__((ext_vector_type(4)));
typedef float v4f __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = __float_as_uint(v);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

// Grid: (N / 64), Block: (256 = 4 Wave64s, each warp handles 16 output columns)
// K_TILE = 32 bf16 (2 MMAC steps per LDS load), N % 64 == 0, K % 32 == 0
template <int M_TILES>
__global__ void bf16_mmac_linear_r39_v2_kernel(
    const uint16_t* __restrict__ x,   // [M, K] bf16
    const uint16_t* __restrict__ w,   // [N, K] bf16 (row-major, zero repack!)
    uint16_t*       __restrict__ out, // [M, N] bf16
    int M, int N, int K
) {
    const int tid      = threadIdx.x; // 0..255
    const int warp_id  = tid >> 6;    // 0..3
    const int lane     = tid & 63;    // 0..63
    const int lane_row = lane & 15;   // 0..15
    const int lane_grp = lane >> 4;   // 0..3

    const int n_blk  = blockIdx.x * 64;
    const int n_base = n_blk + warp_id * 16;

    // LDS: s_x[M_TILES*16][36] (3.45 KB for M<=48) + s_w[64][36] (4.6 KB) = ~8 KB total!
    __shared__ uint16_t s_x[M_TILES * 16][36];
    __shared__ uint16_t s_w[64][36];

    v4f acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) acc[mt] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int k_off_lane = lane_grp * 4;
    const int total_x_u4 = M_TILES * 16 * 4; // 4 uint4 (32 bf16) per row
    const int w_load_row = tid >> 2;         // 0..63
    const int w_load_c8  = (tid & 3) << 3;   // 0, 8, 16, 24
    const int k_tiles    = K >> 5;           // K / 32

    const uint16_t* w_gptr = w + (int64_t)(n_blk + w_load_row) * K + w_load_c8;

    for (int kt = 0; kt < k_tiles; ++kt) {
        const int k = kt << 5;
        // 100%-coalesced uint4 load of W[64, 32]: 1 uint4 per thread!
        *reinterpret_cast<uint4*>(&s_w[w_load_row][w_load_c8]) =
            *reinterpret_cast<const uint4*>(w_gptr + k);

        // Coalesced uint4 load of X[M, 32]
        for (int idx = tid; idx < total_x_u4; idx += 256) {
            int row = idx >> 2;
            int c8  = (idx & 3) << 3;
            if (row < M) {
                *reinterpret_cast<uint4*>(&s_x[row][c8]) =
                    *reinterpret_cast<const uint4*>(x + (int64_t)row * K + k + c8);
            } else {
                *reinterpret_cast<uint4*>(&s_x[row][c8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        const int sw_row = warp_id * 16 + lane_row;
        const uint2 wv0 = *reinterpret_cast<const uint2*>(&s_w[sw_row][k_off_lane]);
        const uint2 wv1 = *reinterpret_cast<const uint2*>(&s_w[sw_row][16 + k_off_lane]);
        const v4s b0 = {(short)(wv0.x & 0xFFFF), (short)(wv0.x >> 16), (short)(wv0.y & 0xFFFF), (short)(wv0.y >> 16)};
        const v4s b1 = {(short)(wv1.x & 0xFFFF), (short)(wv1.x >> 16), (short)(wv1.y & 0xFFFF), (short)(wv1.y >> 16)};

        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint2 xv0 = *reinterpret_cast<const uint2*>(&s_x[mt * 16 + lane_row][k_off_lane]);
            const v4s a0 = {(short)(xv0.x & 0xFFFF), (short)(xv0.x >> 16), (short)(xv0.y & 0xFFFF), (short)(xv0.y >> 16)};
            acc[mt] = __builtin_amdgcn_mmac_f32_16x16x16bf16(a0, b0, acc[mt]);

            const uint2 xv1 = *reinterpret_cast<const uint2*>(&s_x[mt * 16 + lane_row][16 + k_off_lane]);
            const v4s a1 = {(short)(xv1.x & 0xFFFF), (short)(xv1.x >> 16), (short)(xv1.y & 0xFFFF), (short)(xv1.y >> 16)};
            acc[mt] = __builtin_amdgcn_mmac_f32_16x16x16bf16(a1, b1, acc[mt]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int m_idx = mt * 16 + lane_row;
        if (m_idx < M) {
            uint16_t* dst = out + (int64_t)m_idx * N + n_base;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                dst[lane_grp + j * 4] = f32_to_bf16_bits(acc[mt][j]);
            }
        }
    }
}

torch::Tensor bf16_mmac_linear_r39(torch::Tensor x, torch::Tensor w) {
    auto xc = x.is_contiguous() ? x : x.contiguous();
    auto wc = w.is_contiguous() ? w : w.contiguous();
    const int M = (int)xc.size(0);
    const int K = (int)xc.size(1);
    const int N = (int)wc.size(0);
    auto out = torch::empty({M, N}, xc.options());
    hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();

    const uint16_t* xp = reinterpret_cast<const uint16_t*>(xc.data_ptr());
    const uint16_t* wp = reinterpret_cast<const uint16_t*>(wc.data_ptr());
    uint16_t* op       = reinterpret_cast<uint16_t*>(out.data_ptr());

    if (M <= 16) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_mmac_linear_r39_v2_kernel<1>), dim3(N / 64), dim3(256), 0, stream, xp, wp, op, M, N, K);
    } else if (M <= 32) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_mmac_linear_r39_v2_kernel<2>), dim3(N / 64), dim3(256), 0, stream, xp, wp, op, M, N, K);
    } else if (M <= 48) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_mmac_linear_r39_v2_kernel<3>), dim3(N / 64), dim3(256), 0, stream, xp, wp, op, M, N, K);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(bf16_mmac_linear_r39_v2_kernel<4>), dim3(N / 64), dim3(256), 0, stream, xp, wp, op, M, N, K);
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bf16_mmac_linear", &bf16_mmac_linear_r39, "R39 v2 Coalesced Pure BF16 MMAC Linear / LM Head (M=1..64)");
}
