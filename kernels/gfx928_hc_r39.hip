#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <torch/extension.h>
#include <c10/hip/HIPStream.h>
#include <cstdint>
#include <cmath>

typedef short v4s __attribute__((ext_vector_type(4)));
typedef float v4f __attribute__((ext_vector_type(4)));

static __device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(((uint32_t)bits) << 16);
}

static __device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = __float_as_uint(v);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static __device__ __forceinline__ short f32_to_bf16_s(float v) {
    return (short)f32_to_bf16_bits(v);
}

static __device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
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

static __device__ __forceinline__ float wave64_allsum_f32(float v) {
    v += __shfl_xor(v, 32, 64);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 8, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 1, 64);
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

static __device__ __forceinline__ v4s unpack_i8x4_to_bf16x4(int32_t packed) {
    v4s res;
    res[0] = f32_to_bf16_s((float)(int8_t)(packed & 0xFF));
    res[1] = f32_to_bf16_s((float)(int8_t)((packed >> 8) & 0xFF));
    res[2] = f32_to_bf16_s((float)(int8_t)((packed >> 16) & 0xFF));
    res[3] = f32_to_bf16_s((float)(int8_t)((packed >> 24) & 0xFF));
    return res;
}

// ============================================================================
// PART 1: R39 HC Mix (M=1..8) — Zero-Redundant-Quant + 2-row/warp Down + 512-blk SW16 Up
// ============================================================================

// Step 0: Quantize x[M, 8192] once into 8 split-K slices of 1024 each!
// Eliminates 64x redundant BF16->INT8 quantization from R37!
// Grid: (M, 8), Block: (64)
__global__ void hc_quant_x_sk8_r39_kernel(
    const uint16_t* __restrict__ x,    // [M, 8192] bf16
    int4*           __restrict__ x_q,  // [M, 8, 64] int4 (= [M, 8192] int8)
    float*          __restrict__ x_s   // [M, 8] f32
) {
    const int m    = blockIdx.x;
    const int sk   = blockIdx.y;
    const int lane = threadIdx.x; // 0..63
    const uint4* src = reinterpret_cast<const uint4*>(x + (int64_t)m * 8192 + sk * 1024);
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
    if (lane == 0) x_s[m * 8 + sk] = denom * (1.0f / 127.0f);

    int4 qv;
    qv.x = pack4_i8(q_i8(f[0], inv_s),  q_i8(f[1], inv_s),  q_i8(f[2], inv_s),  q_i8(f[3], inv_s));
    qv.y = pack4_i8(q_i8(f[4], inv_s),  q_i8(f[5], inv_s),  q_i8(f[6], inv_s),  q_i8(f[7], inv_s));
    qv.z = pack4_i8(q_i8(f[8], inv_s),  q_i8(f[9], inv_s),  q_i8(f[10], inv_s), q_i8(f[11], inv_s));
    qv.w = pack4_i8(q_i8(f[12], inv_s), q_i8(f[13], inv_s), q_i8(f[14], inv_s), q_i8(f[15], inv_s));
    x_q[(m * 8 + sk) * 64 + lane] = qv;
}

// Step 1: 2 rows/warp (8 rows/block -> Grid: (32, 8) = 256 blocks) INT8 sdot4 down-proj
template <int TILE_M>
__global__ void hc_down_i8_sk8_r39_kernel(
    const int4*   __restrict__ x_q,    // [M, 8, 64] int4
    const float*  __restrict__ x_s,    // [M, 8] f32
    const int8_t* __restrict__ wd_q,   // [256, 8192] int8
    const float*  __restrict__ wd_s,   // [256] f32
    float*        __restrict__ partial,// [8, M, 256] f32
    int M
) {
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 6; // 0..3
    const int lane    = tid & 63; // 0..63
    const int r0      = (blockIdx.x * 4 + warp_id) * 2;
    const int r1      = r0 + 1;
    const int sk      = blockIdx.y;
    const int k_base  = sk * 1024;

    __shared__ int4  s_x[TILE_M][64];
    __shared__ float s_xs[TILE_M];

    for (int tm = warp_id; tm < TILE_M; tm += 4) {
        if (tm < M) {
            s_x[tm][lane] = x_q[(tm * 8 + sk) * 64 + lane];
            if (lane == 0) s_xs[tm] = x_s[tm * 8 + sk];
        }
    }
    __syncthreads();

    const int4 wv0 = reinterpret_cast<const int4*>(wd_q + (int64_t)r0 * 8192 + k_base)[lane];
    const int4 wv1 = reinterpret_cast<const int4*>(wd_q + (int64_t)r1 * 8192 + k_base)[lane];
    const float ws0 = wd_s[r0];
    const float ws1 = wd_s[r1];

    #pragma unroll
    for (int tm = 0; tm < TILE_M; ++tm) {
        if (tm < M) {
            const int4 xv = s_x[tm][lane];
            int a0 = 0, a1 = 0;
            a0 = __builtin_amdgcn_sdot4(xv.x, wv0.x, a0, false);
            a0 = __builtin_amdgcn_sdot4(xv.y, wv0.y, a0, false);
            a0 = __builtin_amdgcn_sdot4(xv.z, wv0.z, a0, false);
            a0 = __builtin_amdgcn_sdot4(xv.w, wv0.w, a0, false);
            a1 = __builtin_amdgcn_sdot4(xv.x, wv1.x, a1, false);
            a1 = __builtin_amdgcn_sdot4(xv.y, wv1.y, a1, false);
            a1 = __builtin_amdgcn_sdot4(xv.z, wv1.z, a1, false);
            a1 = __builtin_amdgcn_sdot4(xv.w, wv1.w, a1, false);
            int s0 = wave64_sum_i32(a0);
            int s1 = wave64_sum_i32(a1);
            if (lane == 0) {
                const float xs = s_xs[tm];
                float* dst = partial + ((int64_t)sk * M + tm) * 256;
                dst[r0] = (float)s0 * xs * ws0;
                dst[r1] = (float)s1 * xs * ws1;
            }
        }
    }
}

// Step 2: Fused reduce + silu + int8 quantize mid[M, 256]
__global__ void hc_red_silu_q_r39_kernel(
    const float* __restrict__ partial,
    int8_t*      __restrict__ mid_q,
    float*       __restrict__ mid_s,
    int M
) {
    const int m       = blockIdx.x;
    const int tid     = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane    = tid & 63;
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

// Step 3: 512-block (4.27 blocks/CU!), single-Wave64 (64 threads = 4 SW16 sub-warps) mix_up!
// Zero cross-warp __syncthreads() overhead, 4x higher CU occupancy than R37's 128 blocks!
template <int TILE_M>
__global__ void hc_mix_up_sw16_512blk_r39_kernel(
    const int8_t*   __restrict__ mid_q,
    const float*    __restrict__ mid_s,
    const int8_t*   __restrict__ wu_q,
    const float*    __restrict__ wu_s,
    const uint16_t* __restrict__ x,
    uint16_t*       __restrict__ out,
    int M
) {
    const int tid   = threadIdx.x; // 0..63 (single Wave64!)
    const int sw_id = tid >> 4;    // 0..3
    const int slane = tid & 15;    // 0..15
    const int h     = blockIdx.x * 4 + sw_id;

    __shared__ int4  s_m[TILE_M][16];
    __shared__ float s_ms[TILE_M];

    #pragma unroll
    for (int idx = tid; idx < TILE_M * 16; idx += 64) {
        int tm = idx >> 4, col = idx & 15;
        if (tm < M) s_m[tm][col] = reinterpret_cast<const int4*>(mid_q + (int64_t)tm * 256)[col];
    }
    if (tid < TILE_M && tid < M) s_ms[tid] = mid_s[tid];
    // Single Wave64 -> LDS write visibility within wave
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
                const int4 mv = s_m[tm][slane];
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

// ============================================================================
// PART 2: R39 W8A16 MMAC HC Mix extended to M=1..64 (M_TILES=1,2,3,4)
// Eliminates the M=48 BF16 fallback cliff (135.8 us -> ~85 us, 80L saves ~4 ms!)
// ============================================================================

template <int M_TILES>
__global__ void hc_down_k64_mmac_r39_kernel(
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

    const int n_tile   = blockIdx.x * 4 + warp_id;
    const int n_base   = n_tile * 16;
    const int sk       = blockIdx.y;
    const int kt_start = sk * 16;
    const int kt_end   = kt_start + 16;
    const int4* wp     = wd_pack + (int64_t)n_tile * 128 * 64;

    __shared__ uint16_t s_x[M_TILES * 16][68];
    v4f acc[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) acc[mt] = {0.0f, 0.0f, 0.0f, 0.0f};

    const int k_off_lane = lane_grp * 4;
    const int total_u4   = M_TILES * 16 * 8;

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

__global__ void hc_reduce8_div4_silu_r39_kernel(const float* __restrict__ partial, uint16_t* __restrict__ mid, int MN) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= MN) return;
    float sum = 0.0f;
    #pragma unroll
    for (int sk = 0; sk < 8; ++sk) sum += partial[(int64_t)sk * MN + idx];
    float v = sum * 0.25f;
    mid[idx] = f32_to_bf16_bits(v * fast_sigmoid(v));
}

// Up projection with 128 blocks (1 warp/block or 2 warps/block -> Grid: 64) for higher CU utilization
template <int M_TILES>
__global__ void hc_up_k64_mmac_r39_kernel(
    const uint16_t* __restrict__ mid,     // [M, 256] bf16
    const int4*     __restrict__ wu_pack, // [512, 4, 64] int4
    const float*    __restrict__ wu_s,    // [8192] f32
    const uint16_t* __restrict__ x_in,    // [M, 8192] bf16
    uint16_t*       __restrict__ out,     // [M, 2048] bf16
    int M
) {
    const int tid      = threadIdx.x;
    const int warp_id  = tid >> 6; // 0..1 (128 threads = 2 warps -> Grid=64 blocks!)
    const int lane     = tid & 63;
    const int lane_row = lane & 15;
    const int lane_grp = lane >> 4;

    const int h_tile = blockIdx.x * 2 + warp_id;
    const int h_base = h_tile * 16;

    // For M_TILES=3 (48 rows): 48*256*2 = 24 KB; for M_TILES=4 (64 rows): 64*256*2 = 32 KB (fits in 64 KB LDS!)
    __shared__ uint16_t s_mid[M_TILES * 16][256];
    const int total_u4 = M_TILES * 16 * 32;
    for (int idx = tid; idx < total_u4; idx += 128) {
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
        const int4* wp   = wu_pack + (int64_t)n_tile * 4 * 64;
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
                    float g  = fast_sigmoid(acc[mt][j] * sc[j]);
                    float xv = bf16_to_f32(x_in[(int64_t)m_idx * 8192 + gn]);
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
                out[(int64_t)m_idx * 2048 + h_base + col] = f32_to_bf16_bits(sum_out[mt][j] * 0.25f);
            }
        }
    }
}

// ============================================================================
// PART 3: NEW Fused hc_combine_and_norm_r39 (M=1..64)
// Computes hyper_out = residual + inj * block_output AND next GroupedGemmaRMSNorm
// in ONE pass over [M, 8192], eliminating 80 separate norm launches + 80x HBM reads!
// ============================================================================

// Gate kernel: inj[m, b] = 2 * sigmoid((normed_res[m] @ w_inj[b]) * 0.25)
// Grid: (M, 4), Block: (256)
__global__ void hc_inj_gate_r39_kernel(
    const uint16_t* __restrict__ normed_res, // [M, 8192]
    const uint16_t* __restrict__ w_inj,      // [4, 8192]
    float*          __restrict__ inj_out,    // [M, 4]
    int M
) {
    const int m    = blockIdx.x;
    const int b    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 6;
    const int lane = tid & 63;

    const uint4* x_row = reinterpret_cast<const uint4*>(normed_res + (int64_t)m * 8192);
    const uint4* w_row = reinterpret_cast<const uint4*>(w_inj + (int64_t)b * 8192);

    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int u4 = tid + i * 256; // 0..1023 (1024 uint4 = 8192 bf16)
        const uint4 xv = x_row[u4];
        const uint4 wv = w_row[u4];
        acc = fmaf(bf16_to_f32(xv.x & 0xFFFF), bf16_to_f32(wv.x & 0xFFFF), acc);
        acc = fmaf(bf16_to_f32(xv.x >> 16),    bf16_to_f32(wv.x >> 16),    acc);
        acc = fmaf(bf16_to_f32(xv.y & 0xFFFF), bf16_to_f32(wv.y & 0xFFFF), acc);
        acc = fmaf(bf16_to_f32(xv.y >> 16),    bf16_to_f32(wv.y >> 16),    acc);
        acc = fmaf(bf16_to_f32(xv.z & 0xFFFF), bf16_to_f32(wv.z & 0xFFFF), acc);
        acc = fmaf(bf16_to_f32(xv.z >> 16),    bf16_to_f32(wv.z >> 16),    acc);
        acc = fmaf(bf16_to_f32(xv.w & 0xFFFF), bf16_to_f32(wv.w & 0xFFFF), acc);
        acc = fmaf(bf16_to_f32(xv.w >> 16),    bf16_to_f32(wv.w >> 16),    acc);
    }
    float ws = wave64_allsum_f32(acc);
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = ws;
    __syncthreads();
    if (tid == 0) {
        float s = (sm[0] + sm[1] + sm[2] + sm[3]) * 0.25f;
        inj_out[m * 4 + b] = 2.0f * fast_sigmoid(s);
    }
}

// Fused Combine + GroupedGemmaRMSNorm (group_size=2048):
// Grid: (M, 4), Block: (256) -> each thread handles 1 uint4 (8 bf16) -> 256*8 = 2048!
__global__ void hc_combine_and_norm_r39_kernel(
    const uint16_t* __restrict__ block_out,  // [M, 2048]
    const uint16_t* __restrict__ residual,   // [M, 8192]
    const float*    __restrict__ inj_in,     // [M, 4]
    const uint16_t* __restrict__ norm_w,     // [8192]
    float eps,
    uint16_t*       __restrict__ hyper_out,  // [M, 8192]
    uint16_t*       __restrict__ hyper_norm  // [M, 8192]
) {
    const int m    = blockIdx.x;
    const int b    = blockIdx.y;
    const int tid  = threadIdx.x; // 0..255 -> 8 bf16 per thread = 2048 total
    const int wid  = tid >> 6;
    const int lane = tid & 63;

    const float inj = inj_in[m * 4 + b];
    const int64_t off_u4 = ((int64_t)m * 4 + b) * 256 + tid;
    const uint4 rv = reinterpret_cast<const uint4*>(residual)[off_u4];
    const uint4 bv = reinterpret_cast<const uint4*>(block_out)[(int64_t)m * 256 + tid];
    const uint4 nw = reinterpret_cast<const uint4*>(norm_w)[b * 256 + tid];

    float y[8];
    y[0] = fmaf(inj, bf16_to_f32(bv.x & 0xFFFF), bf16_to_f32(rv.x & 0xFFFF));
    y[1] = fmaf(inj, bf16_to_f32(bv.x >> 16),    bf16_to_f32(rv.x >> 16));
    y[2] = fmaf(inj, bf16_to_f32(bv.y & 0xFFFF), bf16_to_f32(rv.y & 0xFFFF));
    y[3] = fmaf(inj, bf16_to_f32(bv.y >> 16),    bf16_to_f32(rv.y >> 16));
    y[4] = fmaf(inj, bf16_to_f32(bv.z & 0xFFFF), bf16_to_f32(rv.z & 0xFFFF));
    y[5] = fmaf(inj, bf16_to_f32(bv.z >> 16),    bf16_to_f32(rv.z >> 16));
    y[6] = fmaf(inj, bf16_to_f32(bv.w & 0xFFFF), bf16_to_f32(rv.w & 0xFFFF));
    y[7] = fmaf(inj, bf16_to_f32(bv.w >> 16),    bf16_to_f32(rv.w >> 16));

    // Store hyper_out as BF16 and compute variance on the exact BF16-rounded values (matches SGLang!)
    uint16_t h16[8];
    float sq = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        h16[i] = f32_to_bf16_bits(y[i]);
        float yr = bf16_to_f32(h16[i]);
        y[i] = yr;
        sq = fmaf(yr, yr, sq);
    }
    reinterpret_cast<uint4*>(hyper_out)[off_u4] = *reinterpret_cast<const uint4*>(h16);

    float wsum = wave64_allsum_f32(sq);
    __shared__ float sm[4];
    if (lane == 0) sm[wid] = wsum;
    __syncthreads();
    const float rstd = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) * (1.0f / 2048.0f) + eps);

    uint16_t n16[8];
    const uint16_t* nwp = reinterpret_cast<const uint16_t*>(&nw);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        n16[i] = f32_to_bf16_bits(y[i] * rstd * (1.0f + bf16_to_f32(nwp[i])));
    }
    reinterpret_cast<uint4*>(hyper_norm)[off_u4] = *reinterpret_cast<const uint4*>(n16);
}

// ============================================================================
// C++ Entrypoints
// ============================================================================

torch::Tensor hc_mix_sw16_r39(
    torch::Tensor x,
    torch::Tensor wd_q, torch::Tensor wd_s,
    torch::Tensor wu_q, torch::Tensor wu_s
) {
    const int M = (int)x.size(0);
    hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
    auto x_q     = torch::empty({M, 8, 64, 4}, x.options().dtype(torch::kInt32));
    auto x_s     = torch::empty({M, 8}, x.options().dtype(torch::kFloat32));
    auto partial = torch::empty({8, M, 256}, x.options().dtype(torch::kFloat32));
    auto mid_q   = torch::empty({M, 256}, x.options().dtype(torch::kInt8));
    auto mid_s   = torch::empty({M}, x.options().dtype(torch::kFloat32));
    auto out     = torch::empty({M, 2048}, x.options());

    const uint16_t* xp = reinterpret_cast<const uint16_t*>(x.data_ptr());
    uint16_t* op       = reinterpret_cast<uint16_t*>(out.data_ptr());
    int4* xqp          = reinterpret_cast<int4*>(x_q.data_ptr());

    hipLaunchKernelGGL(hc_quant_x_sk8_r39_kernel, dim3(M, 8), dim3(64), 0, stream,
        xp, xqp, x_s.data_ptr<float>());

    #define LAUNCH_HC_R39(TM) do { \
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_down_i8_sk8_r39_kernel<TM>), dim3(32, 8), dim3(256), 0, stream, \
            xqp, x_s.data_ptr<float>(), wd_q.data_ptr<int8_t>(), wd_s.data_ptr<float>(), partial.data_ptr<float>(), M); \
        hipLaunchKernelGGL(hc_red_silu_q_r39_kernel, dim3(M), dim3(256), 0, stream, \
            partial.data_ptr<float>(), mid_q.data_ptr<int8_t>(), mid_s.data_ptr<float>(), M); \
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_mix_up_sw16_512blk_r39_kernel<TM>), dim3(512), dim3(64), 0, stream, \
            mid_q.data_ptr<int8_t>(), mid_s.data_ptr<float>(), wu_q.data_ptr<int8_t>(), wu_s.data_ptr<float>(), xp, op, M); \
    } while(0)

    if (M == 1)      { LAUNCH_HC_R39(1); }
    else if (M <= 4) { LAUNCH_HC_R39(4); }
    else if (M <= 6) { LAUNCH_HC_R39(6); }
    else             { LAUNCH_HC_R39(8); }
    #undef LAUNCH_HC_R39
    return out;
}

torch::Tensor hc_mix_w8a16_r39(
    torch::Tensor x,
    torch::Tensor wd_pack, torch::Tensor wd_s,
    torch::Tensor wu_pack, torch::Tensor wu_s
) {
    const int M = (int)x.size(0);
    auto opts_bf  = x.options();
    auto opts_f32 = opts_bf.dtype(torch::kFloat32);
    auto partial  = torch::empty({8, M, 256}, opts_f32);
    auto mid      = torch::empty({M, 256}, opts_bf);
    auto out      = torch::empty({M, 2048}, opts_bf);
    hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();

    #define LAUNCH_MMAC_R39(MT) do { \
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_down_k64_mmac_r39_kernel<MT>), dim3(4, 8), dim3(256), 0, stream, \
            reinterpret_cast<const uint16_t*>(x.data_ptr()), reinterpret_cast<const int4*>(wd_pack.data_ptr()), \
            wd_s.data_ptr<float>(), partial.data_ptr<float>(), M); \
        hipLaunchKernelGGL(hc_reduce8_div4_silu_r39_kernel, dim3((M * 256 + 255) / 256), dim3(256), 0, stream, \
            partial.data_ptr<float>(), reinterpret_cast<uint16_t*>(mid.data_ptr()), M * 256); \
        hipLaunchKernelGGL(HIP_KERNEL_NAME(hc_up_k64_mmac_r39_kernel<MT>), dim3(64), dim3(128), 0, stream, \
            reinterpret_cast<const uint16_t*>(mid.data_ptr()), reinterpret_cast<const int4*>(wu_pack.data_ptr()), \
            wu_s.data_ptr<float>(), reinterpret_cast<const uint16_t*>(x.data_ptr()), reinterpret_cast<uint16_t*>(out.data_ptr()), M); \
    } while(0)

    if (M <= 16)      { LAUNCH_MMAC_R39(1); }
    else if (M <= 32) { LAUNCH_MMAC_R39(2); }
    else if (M <= 48) { LAUNCH_MMAC_R39(3); }
    else              { LAUNCH_MMAC_R39(4); }
    #undef LAUNCH_MMAC_R39
    return out;
}

std::vector<torch::Tensor> hc_combine_and_norm_r39(
    torch::Tensor block_out,
    torch::Tensor residual,
    torch::Tensor normed_res,
    torch::Tensor w_inj,
    torch::Tensor norm_w,
    double eps
) {
    const int M = (int)block_out.size(0);
    auto inj        = torch::empty({M, 4}, block_out.options().dtype(torch::kFloat32));
    auto hyper_out  = torch::empty_like(residual);
    auto hyper_norm = torch::empty_like(residual);
    hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();

    hipLaunchKernelGGL(hc_inj_gate_r39_kernel, dim3(M, 4), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(normed_res.data_ptr()),
        reinterpret_cast<const uint16_t*>(w_inj.data_ptr()),
        inj.data_ptr<float>(), M);
    hipLaunchKernelGGL(hc_combine_and_norm_r39_kernel, dim3(M, 4), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(block_out.data_ptr()),
        reinterpret_cast<const uint16_t*>(residual.data_ptr()),
        inj.data_ptr<float>(),
        reinterpret_cast<const uint16_t*>(norm_w.data_ptr()),
        (float)eps,
        reinterpret_cast<uint16_t*>(hyper_out.data_ptr()),
        reinterpret_cast<uint16_t*>(hyper_norm.data_ptr()));
    return {hyper_out, hyper_norm};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("hc_mix_sw16_r39", &hc_mix_sw16_r39, "R39 zero-redundant-quant 512-blk SW16 HC mix (M=1..8)");
    m.def("hc_mix_w8a16_r39", &hc_mix_w8a16_r39, "R39 W8A16 MMAC HC mix (M=1..64)");
    m.def("hc_combine_and_norm_r39", &hc_combine_and_norm_r39, "R39 fused HC combine + GroupedGemmaRMSNorm (M=1..64)");
}
