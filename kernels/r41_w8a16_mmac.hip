#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <torch/extension.h>
#include <c10/hip/HIPStream.h>
#include <cstdint>
#include <cmath>

typedef short v4s __attribute__((ext_vector_type(4)));
typedef float v4f __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ short f32_to_bf16_s(float v) {
    uint32_t u = __float_as_uint(v);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (short)(u >> 16);
}

static __device__ __forceinline__ float bf16_s_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16);
}

static __device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

static __device__ __forceinline__ v4s unpack_i8x4_to_bf16x4(int32_t packed) {
    v4s res;
    res[0] = f32_to_bf16_s((float)(int8_t)(packed & 0xFF));
    res[1] = f32_to_bf16_s((float)(int8_t)((packed >> 8) & 0xFF));
    res[2] = f32_to_bf16_s((float)(int8_t)((packed >> 16) & 0xFF));
    res[3] = f32_to_bf16_s((float)(int8_t)((packed >> 24) & 0xFF));
    return res;
}

// Offline pack w_q[N, K] (N%16==0, K%64==0) -> w_pack[N/16, K/64, 64] int4
// Every Wave64 lane 0..63 loads ONE int4 (16B) = 1024 CONTIGUOUS BYTES covering K_TILE=64 (4 MMAC steps)!
__global__ void pack_w8_k64_kernel(
    const int8_t* __restrict__ w_q,
    int4*         __restrict__ w_pack,
    int N, int K
) {
    const int n_tile = blockIdx.x; // 0..N/16-1
    const int k_tile = blockIdx.y; // 0..K/64-1
    const int lane   = threadIdx.x; // 0..63
    const int lane_row = lane & 15;
    const int lane_grp = lane >> 4;
    const int r = n_tile * 16 + lane_row;
    const int k_base = k_tile * 64 + lane_grp * 4;
    const int8_t* row_ptr = w_q + (int64_t)r * K;
    int4 v;
    v.x = *reinterpret_cast<const int32_t*>(row_ptr + k_base);
    v.y = *reinterpret_cast<const int32_t*>(row_ptr + k_base + 16);
    v.z = *reinterpret_cast<const int32_t*>(row_ptr + k_base + 32);
    v.w = *reinterpret_cast<const int32_t*>(row_ptr + k_base + 48);
    w_pack[((int64_t)n_tile * (K / 64) + k_tile) * 64 + lane] = v;
}

// K_TILE=64 int4-vectorized W8A16 BF16-MMAC Linear (4x fewer barriers, 1024B/wave coalesced HBM!)
// Grid: (N / 64), Block: (256 = 4 warps)
template <int M_TILES>
__global__ void w8a16_k64_mmac_linear_kernel(
    const uint16_t* __restrict__ x,      // [M, K] bf16
    const int4*     __restrict__ w_pack, // [N/16, K/64, 64] int4
    const float*    __restrict__ w_s,    // [N] f32
    uint16_t*       __restrict__ out,    // [M, N] bf16
    int M, int N, int K
) {
    const int tid      = threadIdx.x;
    const int warp_id  = tid >> 6;
    const int lane     = tid & 63;
    const int lane_row = lane & 15;
    const int lane_grp = lane >> 4;

    const int n_tile = blockIdx.x * 4 + warp_id;
    const int n_base = n_tile * 16;
    const int k_tiles = K >> 6; // K / 64
    const int4* wp = w_pack + (int64_t)n_tile * k_tiles * 64;

    // s_x: M_TILES*16 rows x 64 bf16 (padded to 68 for bank conflict free) = 2.2KB / 4.4KB
    __shared__ uint16_t s_x[M_TILES * 16][68];

    v4f acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) acc[mt] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int k_off_lane = lane_grp * 4;
    const int total_u4 = M_TILES * 16 * 8; // 8 uint4 (8 bf16 each = 64 bf16) per row!

    for (int kt = 0; kt < k_tiles; ++kt) {
        const int k = kt << 6;
        for (int idx = tid; idx < total_u4; idx += 256) {
            int row = idx >> 3;
            int c8  = (idx & 7) << 3;
            if (row < M) {
                *reinterpret_cast<uint4*>(&s_x[row][c8]) = *reinterpret_cast<const uint4*>(x + (int64_t)row * K + k + c8);
            } else {
                *reinterpret_cast<uint4*>(&s_x[row][c8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // Single 1024B coalesced Wave64 int4 load for 4 consecutive K=16 MMAC tiles!
        const int4 wv = wp[kt * 64 + lane];
        const int32_t ws_arr[4] = {wv.x, wv.y, wv.z, wv.w};

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            v4s b_frag = unpack_i8x4_to_bf16x4(ws_arr[ks]);
            const int col_base = ks * 16 + k_off_lane;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                uint2 xv = *reinterpret_cast<const uint2*>(&s_x[mt * 16 + lane_row][col_base]);
                v4s a_frag = {(short)(xv.x & 0xFFFF), (short)(xv.x >> 16), (short)(xv.y & 0xFFFF), (short)(xv.y >> 16)};
                acc[mt] = __builtin_amdgcn_mmac_f32_16x16x16bf16(a_frag, b_frag, acc[mt]);
            }
        }
        __syncthreads();
    }

    float sc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) sc[j] = w_s[n_base + lane_grp + j * 4];

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m_idx = mt * 16 + lane_row;
        if (m_idx < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int gn = n_base + lane_grp + j * 4;
                out[(int64_t)m_idx * N + gn] = (uint16_t)f32_to_bf16_s(acc[mt][j] * sc[j]);
            }
        }
    }
}

// Split-K=8 K_TILE=64 int4 W8A16 MMAC for hc_down (K=8192 -> N=256)
// Grid: (4, 8), Block: (256) -> 128 k_tiles / 8 = 16 k_tiles per split!
template <int M_TILES>
__global__ void hc_down_k64_mmac_splitk8_kernel(
    const uint16_t* __restrict__ x,       // [M, 8192] bf16
    const int4*     __restrict__ wd_pack, // [16, 128, 64] int4
    const float*    __restrict__ wd_s,    // [256] f32
    float*          __restrict__ partial, // [8, M, 256] f32
    int M
) {
    const int tid      = threadIdx.x;
    const int warp_id  = tid >> 6;
    const int lane     = tid & 63;
    const int lane_row = lane & 15;
    const int lane_grp = lane >> 4;

    const int n_tile = blockIdx.x * 4 + warp_id;
    const int n_base = n_tile * 16;
    const int sk     = blockIdx.y;
    const int kt_start = sk * 16;
    const int kt_end   = kt_start + 16;
    const int4* wp     = wd_pack + (int64_t)n_tile * 128 * 64;

    __shared__ uint16_t s_x[M_TILES * 16][68];
    v4f acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) acc[mt] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int k_off_lane = lane_grp * 4;
    const int total_u4 = M_TILES * 16 * 8;

    for (int kt = kt_start; kt < kt_end; ++kt) {
        const int k = kt << 6;
        for (int idx = tid; idx < total_u4; idx += 256) {
            int row = idx >> 3;
            int c8  = (idx & 7) << 3;
            if (row < M) {
                *reinterpret_cast<uint4*>(&s_x[row][c8]) = *reinterpret_cast<const uint4*>(x + (int64_t)row * 8192 + k + c8);
            } else {
                *reinterpret_cast<uint4*>(&s_x[row][c8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        const int4 wv = wp[kt * 64 + lane];
        const int32_t ws_arr[4] = {wv.x, wv.y, wv.z, wv.w};

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            v4s b_frag = unpack_i8x4_to_bf16x4(ws_arr[ks]);
            const int col_base = ks * 16 + k_off_lane;
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                uint2 xv = *reinterpret_cast<const uint2*>(&s_x[mt * 16 + lane_row][col_base]);
                v4s a_frag = {(short)(xv.x & 0xFFFF), (short)(xv.x >> 16), (short)(xv.y & 0xFFFF), (short)(xv.y >> 16)};
                acc[mt] = __builtin_amdgcn_mmac_f32_16x16x16bf16(a_frag, b_frag, acc[mt]);
            }
        }
        __syncthreads();
    }

    float sc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) sc[j] = wd_s[n_base + lane_grp + j * 4];

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m_idx = mt * 16 + lane_row;
        if (m_idx < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int gn = n_base + lane_grp + j * 4;
                partial[((int64_t)sk * M + m_idx) * 256 + gn] = acc[mt][j] * sc[j];
            }
        }
    }
}

__global__ void hc_reduce8_div4_silu_v3_kernel(const float* __restrict__ partial, uint16_t* __restrict__ mid, int MN) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= MN) return;
    float sum = 0.0f;
    #pragma unroll
    for (int sk = 0; sk < 8; ++sk) sum += partial[(int64_t)sk * MN + idx];
    float v = sum * 0.25f;
    mid[idx] = (uint16_t)f32_to_bf16_s(v * fast_sigmoid(v));
}

// K_TILE=64 int4 W8A16 MMAC for hc_up + sigmoid + mul(x) + mean(4)
// Grid: (32), Block: (256 = 4 warps)
template <int M_TILES>
__global__ void hc_up_k64_mmac_kernel(
    const uint16_t* __restrict__ mid,     // [M, 256] bf16
    const int4*     __restrict__ wu_pack, // [512, 4, 64] int4
    const float*    __restrict__ wu_s,    // [8192] f32
    const uint16_t* __restrict__ x_in,    // [M, 8192] bf16
    uint16_t*       __restrict__ out,     // [M, 2048] bf16
    int M
) {
    const int tid      = threadIdx.x;
    const int warp_id  = tid >> 6;
    const int lane     = tid & 63;
    const int lane_row = lane & 15;
    const int lane_grp = lane >> 4;

    const int h_tile = blockIdx.x * 4 + warp_id;
    const int h_base = h_tile * 16;

    __shared__ uint16_t s_mid[M_TILES * 16][256];
    const int total_u4 = M_TILES * 16 * 32; // 32 uint4 = 256 bf16 per row
    for (int idx = tid; idx < total_u4; idx += 256) {
        int row = idx >> 5;
        int c8  = (idx & 31) << 3;
        if (row < M) {
            *reinterpret_cast<uint4*>(&s_mid[row][c8]) = *reinterpret_cast<const uint4*>(mid + (int64_t)row * 256 + c8);
        } else {
            *reinterpret_cast<uint4*>(&s_mid[row][c8]) = make_uint4(0, 0, 0, 0);
        }
    }
    __syncthreads();

    float sum_out[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
        for (int j = 0; j < 4; ++j) sum_out[mt][j] = 0.0f;

    const int k_off_lane = lane_grp * 4;

    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const int n_tile = b * 128 + h_tile;
        const int n_base = n_tile * 16;
        const int4* wp = wu_pack + (int64_t)n_tile * 4 * 64;
        v4f acc[M_TILES];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) acc[mt] = {0.0f, 0.0f, 0.0f, 0.0f};

        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const int4 wv = wp[kt * 64 + lane];
            const int32_t ws_arr[4] = {wv.x, wv.y, wv.z, wv.w};
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                v4s b_frag = unpack_i8x4_to_bf16x4(ws_arr[ks]);
                const int col_base = kt * 64 + ks * 16 + k_off_lane;
                #pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    uint2 xv = *reinterpret_cast<const uint2*>(&s_mid[mt * 16 + lane_row][col_base]);
                    v4s a_frag = {(short)(xv.x & 0xFFFF), (short)(xv.x >> 16), (short)(xv.y & 0xFFFF), (short)(xv.y >> 16)};
                    acc[mt] = __builtin_amdgcn_mmac_f32_16x16x16bf16(a_frag, b_frag, acc[mt]);
                }
            }
        }
        float sc[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) sc[j] = wu_s[n_base + lane_grp + j * 4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            int m_idx = mt * 16 + lane_row;
            if (m_idx < M) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int gn = n_base + lane_grp + j * 4;
                    float g = fast_sigmoid(acc[mt][j] * sc[j]);
                    float xv = bf16_s_to_f32(x_in[(int64_t)m_idx * 8192 + gn]);
                    sum_out[mt][j] += g * xv;
                }
            }
        }
    }

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        int m_idx = mt * 16 + lane_row;
        if (m_idx < M) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int col = lane_grp + j * 4;
                out[(int64_t)m_idx * 2048 + h_base + col] = (uint16_t)f32_to_bf16_s(sum_out[mt][j] * 0.25f);
            }
        }
    }
}


static __device__ __forceinline__ uint2 i8x4_dequant_to_bf16x4_u2(int32_t packed, float sc) {
    uint16_t b0 = (uint16_t)f32_to_bf16_s((float)(int8_t)(packed & 0xFF) * sc);
    uint16_t b1 = (uint16_t)f32_to_bf16_s((float)(int8_t)((packed >> 8) & 0xFF) * sc);
    uint16_t b2 = (uint16_t)f32_to_bf16_s((float)(int8_t)((packed >> 16) & 0xFF) * sc);
    uint16_t b3 = (uint16_t)f32_to_bf16_s((float)(int8_t)((packed >> 24) & 0xFF) * sc);
    uint2 res;
    res.x = (uint32_t)b0 | ((uint32_t)b1 << 16);
    res.y = (uint32_t)b2 | ((uint32_t)b3 << 16);
    return res;
}

// Direct unpack + dequant from w_pack[N/16, K/64, 64] int4 into pre-allocated out[N, K] bf16
// 4 warps (256 threads) cover 16 rows x 256 cols (512B contiguous per row -> 32 threads/row coalesced uint4!)
__global__ void unpack_dequant_w8_k64_into_kernel(
    const int4*  __restrict__ w_pack,
    const float* __restrict__ w_s,
    uint16_t*    __restrict__ out_bf16,
    int N, int K
) {
    __shared__ uint16_t s_tile[16][256];
    const int tid      = threadIdx.x;
    const int warp_id  = tid >> 6;  // 0..3
    const int lane     = tid & 63;  // 0..63
    const int n_tile   = blockIdx.y; // 0..N/16-1
    const int k_tile   = blockIdx.x * 4 + warp_id; // 0..K/64-1
    const int lane_row = lane & 15;
    const int lane_grp = lane >> 4;
    const int r = n_tile * 16 + lane_row;
    const int k_local = warp_id * 64 + lane_grp * 4;
    const int4 v = w_pack[((int64_t)n_tile * (K >> 6) + k_tile) * 64 + lane];
    const float sc = w_s[r];
    *reinterpret_cast<uint2*>(&s_tile[lane_row][k_local])      = i8x4_dequant_to_bf16x4_u2(v.x, sc);
    *reinterpret_cast<uint2*>(&s_tile[lane_row][k_local + 16]) = i8x4_dequant_to_bf16x4_u2(v.y, sc);
    *reinterpret_cast<uint2*>(&s_tile[lane_row][k_local + 32]) = i8x4_dequant_to_bf16x4_u2(v.z, sc);
    *reinterpret_cast<uint2*>(&s_tile[lane_row][k_local + 48]) = i8x4_dequant_to_bf16x4_u2(v.w, sc);
    __syncthreads();
    // 16 rows x 32 uint4 (256 bf16 = 512B/row) = 512 uint4 -> 2 passes x 256 threads
    const int k_global = blockIdx.x * 256;
    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        int idx = pass * 256 + tid; // 0..511
        int sr  = idx >> 5;         // 0..15
        int sc8 = (idx & 31) << 3;  // 0,8,...,248
        *reinterpret_cast<uint4*>(out_bf16 + (int64_t)(n_tile * 16 + sr) * K + k_global + sc8) =
            *reinterpret_cast<const uint4*>(&s_tile[sr][sc8]);
    }
}

// Vectorized 16B->32B dequant from plain w_i8[N, K] into pre-allocated out[N, K] bf16 (K % 16 == 0)
__global__ void dequant_i8_into_kernel(
    const int8_t* __restrict__ w_i8,
    const float*  __restrict__ w_s,
    uint16_t*     __restrict__ out_bf16,
    int N, int K
) {
    const int r = blockIdx.y;
    const int vec_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = vec_idx << 4;
    if (r >= N || col >= K) return;
    const int4 v = *reinterpret_cast<const int4*>(w_i8 + (int64_t)r * K + col);
    const float sc = w_s[r];
    uint2 u0 = i8x4_dequant_to_bf16x4_u2(v.x, sc);
    uint2 u1 = i8x4_dequant_to_bf16x4_u2(v.y, sc);
    uint2 u2 = i8x4_dequant_to_bf16x4_u2(v.z, sc);
    uint2 u3 = i8x4_dequant_to_bf16x4_u2(v.w, sc);
    uint16_t* dst = out_bf16 + (int64_t)r * K + col;
    *reinterpret_cast<uint4*>(dst)     = make_uint4(u0.x, u0.y, u1.x, u1.y);
    *reinterpret_cast<uint4*>(dst + 8) = make_uint4(u2.x, u2.y, u3.x, u3.y);
}

torch::Tensor pack_w8_k64(torch::Tensor w_q) {
    const int N = w_q.size(0);
    const int K = w_q.size(1);
    auto out = torch::empty({N / 16, K / 64, 64, 4}, w_q.options().dtype(torch::kInt32));
    hipStream_t stream = (hipStream_t)c10::hip::getCurrentHIPStream().stream();
    hipLaunchKernelGGL(pack_w8_k64_kernel, dim3(N / 16, K / 64), dim3(64), 0, stream,
        w_q.data_ptr<int8_t>(), reinterpret_cast<int4*>(out.data_ptr()), N, K);
    return out;
}

torch::Tensor w8a16_k64_linear(torch::Tensor x, torch::Tensor w_pack, torch::Tensor w_s) {
    auto xc = x.is_contiguous() ? x : x.contiguous();
    const int M = xc.size(0);
    const int K = xc.size(1);
    const int N = w_s.size(0);
    auto out = torch::empty({M, N}, xc.options());
    hipStream_t stream = (hipStream_t)c10::hip::getCurrentHIPStream().stream();
    if (M <= 16) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(w8a16_k64_mmac_linear_kernel<1>), dim3(N / 64), dim3(256), 0, stream,
            reinterpret_cast<const uint16_t*>(xc.data_ptr()), reinterpret_cast<const int4*>(w_pack.data_ptr()),
            w_s.data_ptr<float>(), reinterpret_cast<uint16_t*>(out.data_ptr()), M, N, K);
    } else if (M <= 32) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(w8a16_k64_mmac_linear_kernel<2>), dim3(N / 64), dim3(256), 0, stream,
            reinterpret_cast<const uint16_t*>(xc.data_ptr()), reinterpret_cast<const int4*>(w_pack.data_ptr()),
            w_s.data_ptr<float>(), reinterpret_cast<uint16_t*>(out.data_ptr()), M, N, K);
    } else if (M <= 48) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(w8a16_k64_mmac_linear_kernel<3>), dim3(N / 64), dim3(256), 0, stream,
            reinterpret_cast<const uint16_t*>(xc.data_ptr()), reinterpret_cast<const int4*>(w_pack.data_ptr()),
            w_s.data_ptr<float>(), reinterpret_cast<uint16_t*>(out.data_ptr()), M, N, K);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(w8a16_k64_mmac_linear_kernel<4>), dim3(N / 64), dim3(256), 0, stream,
            reinterpret_cast<const uint16_t*>(xc.data_ptr()), reinterpret_cast<const int4*>(w_pack.data_ptr()),
            w_s.data_ptr<float>(), reinterpret_cast<uint16_t*>(out.data_ptr()), M, N, K);
    }
    return out;
}

void unpack_dequant_w8_k64_into(torch::Tensor w_pack, torch::Tensor w_s, torch::Tensor out_bf16, int N, int K) {
    hipStream_t stream = (hipStream_t)c10::hip::getCurrentHIPStream().stream();
    hipLaunchKernelGGL(unpack_dequant_w8_k64_into_kernel, dim3(K / 256, N / 16), dim3(256), 0, stream,
        reinterpret_cast<const int4*>(w_pack.data_ptr()), w_s.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(out_bf16.data_ptr()), N, K);
}

void dequant_i8_into(torch::Tensor w_i8, torch::Tensor w_s, torch::Tensor out_bf16) {
    const int N = w_i8.size(0);
    const int K = w_i8.size(1);
    hipStream_t stream = (hipStream_t)c10::hip::getCurrentHIPStream().stream();
    int vec_per_row = K >> 4;
    hipLaunchKernelGGL(dequant_i8_into_kernel, dim3((vec_per_row + 63) / 64, N), dim3(64), 0, stream,
        w_i8.data_ptr<int8_t>(), w_s.data_ptr<float>(),
        reinterpret_cast<uint16_t*>(out_bf16.data_ptr()), N, K);
}

torch::Tensor hc_mix_k64_w8a16(
    torch::Tensor x,
    torch::Tensor wd_pack, torch::Tensor wd_s,
    torch::Tensor wu_pack, torch::Tensor wu_s
) {
    const int M = x.size(0);
    auto opts_bf = x.options();
    auto opts_f32 = opts_bf.dtype(torch::kFloat32);
    auto partial = torch::empty({8, M, 256}, opts_f32);
    auto mid     = torch::empty({M, 256}, opts_bf);
    auto out     = torch::empty({M, 2048}, opts_bf);
    hipStream_t stream = (hipStream_t)c10::hip::getCurrentHIPStream().stream();
    if (M <= 16) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_down_k64_mmac_splitk8_kernel<1>), dim3(4, 8), dim3(256), 0, stream,
            reinterpret_cast<const uint16_t*>(x.data_ptr()), reinterpret_cast<const int4*>(wd_pack.data_ptr()),
            wd_s.data_ptr<float>(), partial.data_ptr<float>(), M);
        hipLaunchKernelGGL(hc_reduce8_div4_silu_v3_kernel, dim3((M * 256 + 255) / 256), dim3(256), 0, stream,
            partial.data_ptr<float>(), reinterpret_cast<uint16_t*>(mid.data_ptr()), M * 256);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_up_k64_mmac_kernel<1>), dim3(32), dim3(256), 0, stream,
            reinterpret_cast<const uint16_t*>(mid.data_ptr()), reinterpret_cast<const int4*>(wu_pack.data_ptr()),
            wu_s.data_ptr<float>(), reinterpret_cast<const uint16_t*>(x.data_ptr()), reinterpret_cast<uint16_t*>(out.data_ptr()), M);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_down_k64_mmac_splitk8_kernel<2>), dim3(4, 8), dim3(256), 0, stream,
            reinterpret_cast<const uint16_t*>(x.data_ptr()), reinterpret_cast<const int4*>(wd_pack.data_ptr()),
            wd_s.data_ptr<float>(), partial.data_ptr<float>(), M);
        hipLaunchKernelGGL(hc_reduce8_div4_silu_v3_kernel, dim3((M * 256 + 255) / 256), dim3(256), 0, stream,
            partial.data_ptr<float>(), reinterpret_cast<uint16_t*>(mid.data_ptr()), M * 256);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_up_k64_mmac_kernel<2>), dim3(32), dim3(256), 0, stream,
            reinterpret_cast<const uint16_t*>(mid.data_ptr()), reinterpret_cast<const int4*>(wu_pack.data_ptr()),
            wu_s.data_ptr<float>(), reinterpret_cast<const uint16_t*>(x.data_ptr()), reinterpret_cast<uint16_t*>(out.data_ptr()), M);
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack_w8_k64", &pack_w8_k64, "Pack W8 to 1024B/wave int4 MMAC layout");
    m.def("w8a16_linear", &w8a16_k64_linear, "K_TILE=64 int4 W8A16 MMAC Linear (M=1..64)");
    m.def("hc_mix_w8a16", &hc_mix_k64_w8a16, "K_TILE=64 int4 W8A16 MMAC fused HC mix (M=1..32)");
    m.def("unpack_dequant_w8_k64_into", &unpack_dequant_w8_k64_into, "Direct unpack+dequant W8 K64 into BF16 buffer");
    m.def("dequant_i8_into", &dequant_i8_into, "Direct vectorized INT8->BF16 dequant into BF16 buffer");
}
