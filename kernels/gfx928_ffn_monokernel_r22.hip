#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <torch/extension.h>
#include <c10/hip/HIPStream.h>
#include <cstdint>
#include <cmath>

// ============================================================================
// R22 v3 Persistent FFN Monokernel for Qwen4-35B-A3B on Hygon K100_AI (gfx928)
// - 240 persistent blocks (2 blocks/CU = 960 Wave64s, __launch_bounds__(256, 2))
// - P4: Pure-register Wave64 Softmax+Top8+Renorm (4 experts/lane, zero __syncthreads!)
//       running all M tokens in parallel on Block 0, overlapped with Shared Expert W13
// - P7: 16-lane sub-warp 2x int4 (128-bit) balanced W2 + Shared W2*sgate + HC Combine
//       (zero 2nd iteration load imbalance, zero atomicAdd!)
// ============================================================================

static constexpr int NBLK = 240;
static constexpr int BLOCK_THREADS = 256;
static constexpr int WARPS_PER_BLK = 4;
static constexpr int TOTAL_WARPS = NBLK * WARPS_PER_BLK; // 960
static constexpr int H_DIM = 2048;
static constexpr int HC_CNT = 4;
static constexpr int HC_DIM = 8192;
static constexpr int HC_LR = 256;
static constexpr int NUM_EXPERTS = 256;
static constexpr int TOPK = 8;
static constexpr int INTER = 512;

static __device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    uint32_t u = ((uint32_t)bits) << 16;
    return __uint_as_float(u);
}

static __device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    hip_bfloat16 b(v);
    return *reinterpret_cast<const uint16_t*>(&b);
}

static __device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

static __device__ __forceinline__ int32_t sdot4_i8(int32_t a, int32_t b, int32_t acc) {
    return __builtin_amdgcn_sdot4(a, b, acc, false);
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

static __device__ __forceinline__ float wave64_allsum_f32(float v) {
    v += __shfl_xor(v, 32, 64);
    v += __shfl_xor(v, 16, 64);
    v += __shfl_xor(v, 8, 64);
    v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 2, 64);
    v += __shfl_xor(v, 1, 64);
    return v;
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

static __device__ __forceinline__ int32_t sw16_sum_i32(int32_t v) {
    v += __shfl_down(v, 8, 16);
    v += __shfl_down(v, 4, 16);
    v += __shfl_down(v, 2, 16);
    v += __shfl_down(v, 1, 16);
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

static __device__ __forceinline__ int32_t wave64_scan_incl(int32_t v, int lane) {
    int32_t t;
    t = __shfl_up(v, 1, 64);  if (lane >= 1)  v += t;
    t = __shfl_up(v, 2, 64);  if (lane >= 2)  v += t;
    t = __shfl_up(v, 4, 64);  if (lane >= 4)  v += t;
    t = __shfl_up(v, 8, 64);  if (lane >= 8)  v += t;
    t = __shfl_up(v, 16, 64); if (lane >= 16) v += t;
    t = __shfl_up(v, 32, 64); if (lane >= 32) v += t;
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

static __device__ __forceinline__ void grid_barrier(volatile int* counter, int phase) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        int target = (phase + 1) * NBLK;
        atomicAdd((int*)counter, 1);
        while (atomicAdd((int*)counter, 0) < target) {
            __builtin_amdgcn_s_sleep(1);
        }
        __threadfence();
    }
    __syncthreads();
}

struct MonoWS {
    int*      barrier_cnt;
    uint16_t* normed;
    float*    inj;
    float*    mid_f32;
    uint16_t* mixed_x;
    int8_t*   a_q;
    float*    a_scale;
    float*    router_logits;
    float*    sgate;
    int32_t*  topk_ids;
    float*    topk_w;
    int32_t*  unique_e;
    int32_t*  group_start;
    int32_t*  group_len;
    int32_t*  sorted_slots;
    int32_t*  num_unique;
    float*    moe_mid_f32;
    int8_t*   moe_mid_q;
    float*    moe_mid_s;
    float*    s_mid_f32;
    int8_t*   s_mid_q;
    float*    s_mid_s;
};

static __host__ __device__ __forceinline__ MonoWS make_ws(uint8_t* base) {
    MonoWS w;
    size_t off = 0;
    auto alloc = [&](size_t bytes) -> uint8_t* {
        uint8_t* p = base + off;
        off = (off + bytes + 127) & ~((size_t)127);
        return p;
    };
    w.barrier_cnt   = (int*)alloc(4);
    w.normed        = (uint16_t*)alloc(8 * 8192 * 2);
    w.inj           = (float*)alloc(8 * 4 * 4);
    w.mid_f32       = (float*)alloc(8 * 256 * 4);
    w.mixed_x       = (uint16_t*)alloc(8 * 2048 * 2);
    w.a_q           = (int8_t*)alloc(8 * 2048);
    w.a_scale       = (float*)alloc(8 * 4);
    w.router_logits = (float*)alloc(8 * 256 * 4);
    w.sgate         = (float*)alloc(8 * 4);
    w.topk_ids      = (int32_t*)alloc(64 * 4);
    w.topk_w        = (float*)alloc(64 * 4);
    w.unique_e      = (int32_t*)alloc(256 * 4);
    w.group_start   = (int32_t*)alloc(256 * 4);
    w.group_len     = (int32_t*)alloc(256 * 4);
    w.sorted_slots  = (int32_t*)alloc(64 * 4);
    w.num_unique    = (int32_t*)alloc(4);
    w.moe_mid_f32   = (float*)alloc(64 * 512 * 4);
    w.moe_mid_q     = (int8_t*)alloc(64 * 512);
    w.moe_mid_s     = (float*)alloc(64 * 4);
    w.s_mid_f32     = (float*)alloc(8 * 512 * 4);
    w.s_mid_q       = (int8_t*)alloc(8 * 512);
    w.s_mid_s       = (float*)alloc(8 * 4);
    return w;
}

template <int TILE_M>
__global__ __launch_bounds__(256, 2)
void ffn_monokernel_r22(
    const uint16_t* __restrict__ hyper_in,
    const uint16_t* __restrict__ hc_norm_w,
    float eps,
    const uint16_t* __restrict__ w_down,
    const int8_t*   __restrict__ w_up_q,
    const float*    __restrict__ w_up_s,
    const uint16_t* __restrict__ w_inj,
    const uint16_t* __restrict__ w_router,
    const uint16_t* __restrict__ w_sgate,
    const int8_t*   __restrict__ w_s13_q,
    const float*    __restrict__ w_s13_s,
    const int8_t*   __restrict__ w_s2_q,
    const float*    __restrict__ w_s2_s,
    const int8_t*   __restrict__ w13_q,
    const float*    __restrict__ w13_s,
    const int8_t*   __restrict__ w2_q,
    const float*    __restrict__ w2_s,
    uint16_t*       __restrict__ hyper_out,
    uint8_t*        __restrict__ ws_raw,
    int M
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;
    const int gwid = bid * WARPS_PER_BLK + wid;
    MonoWS ws = make_ws(ws_raw);

    __shared__ union {
        struct {
            float warp_sum[4][TILE_M];
        } p1;
        struct {
            int8_t mid_q[TILE_M][256];
            float  mid_s[TILE_M];
        } p2;
        struct {
            int32_t cnt[256];
            int32_t pos[256];
            int32_t wcnt[4];
            int32_t wnz[4];
        } p4;
    } smem;

    // PHASE 0: GroupedGemmaRMSNorm (4 groups of 2048 per token)
    if (bid < M) {
        const int m = bid;
        const int b = wid;
        const int base = b * H_DIM;
        const uint4* src4 = reinterpret_cast<const uint4*>(hyper_in + (int64_t)m * HC_DIM + base);
        const uint4* nw4  = reinterpret_cast<const uint4*>(hc_norm_w + base);
        uint4* dst4       = reinterpret_cast<uint4*>(ws.normed + (int64_t)m * HC_DIM + base);

        uint4 xv[4];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            xv[k] = src4[k * 64 + lane];
            float v0 = bf16_to_f32(xv[k].x & 0xFFFF); float v1 = bf16_to_f32(xv[k].x >> 16);
            float v2 = bf16_to_f32(xv[k].y & 0xFFFF); float v3 = bf16_to_f32(xv[k].y >> 16);
            float v4 = bf16_to_f32(xv[k].z & 0xFFFF); float v5 = bf16_to_f32(xv[k].z >> 16);
            float v6 = bf16_to_f32(xv[k].w & 0xFFFF); float v7 = bf16_to_f32(xv[k].w >> 16);
            sum_sq = fmaf(v0, v0, sum_sq); sum_sq = fmaf(v1, v1, sum_sq);
            sum_sq = fmaf(v2, v2, sum_sq); sum_sq = fmaf(v3, v3, sum_sq);
            sum_sq = fmaf(v4, v4, sum_sq); sum_sq = fmaf(v5, v5, sum_sq);
            sum_sq = fmaf(v6, v6, sum_sq); sum_sq = fmaf(v7, v7, sum_sq);
        }
        sum_sq = wave64_sum_f32(sum_sq);
        float rms = __shfl(rsqrtf(sum_sq * (1.0f / 2048.0f) + eps), 0, 64);

        auto norm_pair = [rms](uint32_t xp, uint32_t wp) -> uint32_t {
            float x0 = bf16_to_f32(xp & 0xFFFF) * rms * (1.0f + bf16_to_f32(wp & 0xFFFF));
            float x1 = bf16_to_f32(xp >> 16)    * rms * (1.0f + bf16_to_f32(wp >> 16));
            return (uint32_t)f32_to_bf16_bits(x0) | ((uint32_t)f32_to_bf16_bits(x1) << 16);
        };
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint4 wv = nw4[k * 64 + lane];
            uint4 ov;
            ov.x = norm_pair(xv[k].x, wv.x);
            ov.y = norm_pair(xv[k].y, wv.y);
            ov.z = norm_pair(xv[k].z, wv.z);
            ov.w = norm_pair(xv[k].w, wv.w);
            dst4[k * 64 + lane] = ov;
        }
    }
    grid_barrier(ws.barrier_cnt, 0);

    // PHASE 1: HC Down-Proj (256x8192 BF16) || HC Inject (4x8192 BF16)
    for (int r = bid; r < HC_LR + HC_CNT; r += NBLK) {
        const uint4* w_row = (r < HC_LR)
            ? reinterpret_cast<const uint4*>(w_down + (int64_t)r * HC_DIM)
            : reinterpret_cast<const uint4*>(w_inj + (int64_t)(r - HC_LR) * HC_DIM);
        float acc[TILE_M];
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;

        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int u4_idx = k * 256 + tid;
            const uint4 wv = w_row[u4_idx];
            #pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                if (m < M) {
                    const uint4 xv = reinterpret_cast<const uint4*>(ws.normed + (int64_t)m * HC_DIM)[u4_idx];
                    acc[m] += dot8_bf16(xv, wv);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            if (m < M) {
                float s = wave64_sum_f32(acc[m]);
                if (lane == 0) smem.p1.warp_sum[wid][m] = s;
            }
        }
        __syncthreads();
        if (tid < M) {
            float total = smem.p1.warp_sum[0][tid] + smem.p1.warp_sum[1][tid]
                        + smem.p1.warp_sum[2][tid] + smem.p1.warp_sum[3][tid];
            float v = total * 0.25f;
            if (r < HC_LR) {
                ws.mid_f32[tid * HC_LR + r] = v * fast_sigmoid(v);
            } else {
                ws.inj[tid * HC_CNT + (r - HC_LR)] = 2.0f * fast_sigmoid(v);
            }
        }
        __syncthreads();
    }
    grid_barrier(ws.barrier_cnt, 1);

    // PHASE 2: Quant mid_f32 -> LDS mid_q + HC Up-Proj (16-lane sub-warp INT8 sdot4) + Mean-4 Mix
    if (wid == 0) {
        for (int m = 0; m < M; ++m) {
            const float4 v = reinterpret_cast<const float4*>(ws.mid_f32 + m * 256)[lane];
            float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
            amax = wave64_max_f32(amax);
            float scale = fmaxf(amax, 1e-8f) * (1.0f / 127.0f);
            float inv_s = 127.0f / fmaxf(amax, 1e-8f);
            if (lane == 0) smem.p2.mid_s[m] = scale;
            auto q8 = [inv_s](float x) -> int8_t {
                float q = rintf(x * inv_s);
                return (int8_t)((int)fminf(fmaxf(q, -127.0f), 127.0f));
            };
            int8_t qb[4] = { q8(v.x), q8(v.y), q8(v.z), q8(v.w) };
            *reinterpret_cast<int32_t*>(&smem.p2.mid_q[m][lane * 4]) = *reinterpret_cast<const int32_t*>(qb);
        }
    }
    __syncthreads();

    {
        const int sw_id = tid >> 4;
        const int slane = tid & 15;
        // 240 blocks * 16 = 3840 sub-warps > 2048 -> map 9 sub-warps/block so ZERO 2nd iteration!
        if (sw_id < 9) {
            const int h = bid * 9 + sw_id;
            if (h < H_DIM) {
                float acc_mix[TILE_M];
                #pragma unroll
                for (int m = 0; m < TILE_M; ++m) acc_mix[m] = 0.0f;

                #pragma unroll
                for (int b = 0; b < HC_CNT; ++b) {
                    const int row = b * H_DIM + h;
                    const int4 wv = *reinterpret_cast<const int4*>(w_up_q + (int64_t)row * 256 + (slane << 4));
                    const float sw = w_up_s[row];
                    #pragma unroll
                    for (int m = 0; m < TILE_M; ++m) {
                        if (m < M) {
                            const int4 mv = *reinterpret_cast<const int4*>(&smem.p2.mid_q[m][slane << 4]);
                            int32_t dot = 0;
                            dot = sdot4_i8(mv.x, wv.x, dot);
                            dot = sdot4_i8(mv.y, wv.y, dot);
                            dot = sdot4_i8(mv.z, wv.z, dot);
                            dot = sdot4_i8(mv.w, wv.w, dot);
                            dot = sw16_sum_i32(dot);
                            if (slane == 0) {
                                float g = fast_sigmoid((float)dot * smem.p2.mid_s[m] * sw);
                                float xval = bf16_to_f32(ws.normed[(int64_t)m * HC_DIM + row]);
                                acc_mix[m] = fmaf(g, xval, acc_mix[m]);
                            }
                        }
                    }
                }
                if (slane == 0) {
                    #pragma unroll
                    for (int m = 0; m < TILE_M; ++m) {
                        if (m < M) {
                            ws.mixed_x[(int64_t)m * H_DIM + h] = f32_to_bf16_bits(acc_mix[m] * 0.25f);
                        }
                    }
                }
            }
        }
    }
    grid_barrier(ws.barrier_cnt, 2);

    // PHASE 3: Router GEMV (256x2048 BF16) || Shared Gate (1x2048) || Quant mixed_x -> a_q
    if (gwid < NUM_EXPERTS) {
        const int e = gwid;
        const uint4* w_row = reinterpret_cast<const uint4*>(w_router + (int64_t)e * H_DIM);
        float acc[TILE_M];
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int u4_idx = k * 64 + lane;
            const uint4 wv = w_row[u4_idx];
            #pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                if (m < M) {
                    const uint4 xv = reinterpret_cast<const uint4*>(ws.mixed_x + (int64_t)m * H_DIM)[u4_idx];
                    acc[m] += dot8_bf16(xv, wv);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            if (m < M) {
                float s = wave64_sum_f32(acc[m]);
                if (lane == 0) ws.router_logits[m * NUM_EXPERTS + e] = s;
            }
        }
    } else if (gwid == NUM_EXPERTS) {
        const uint4* w_row = reinterpret_cast<const uint4*>(w_sgate);
        float acc[TILE_M];
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int u4_idx = k * 64 + lane;
            const uint4 wv = w_row[u4_idx];
            #pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                if (m < M) {
                    const uint4 xv = reinterpret_cast<const uint4*>(ws.mixed_x + (int64_t)m * H_DIM)[u4_idx];
                    acc[m] += dot8_bf16(xv, wv);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            if (m < M) {
                float s = wave64_sum_f32(acc[m]);
                if (lane == 0) ws.sgate[m] = fast_sigmoid(s);
            }
        }
    } else if (gwid >= NUM_EXPERTS + 1 && gwid < NUM_EXPERTS + 1 + M) {
        const int m = gwid - (NUM_EXPERTS + 1);
        const uint16_t* src = ws.mixed_x + (int64_t)m * H_DIM;
        int8_t* dst = ws.a_q + (int64_t)m * H_DIM;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            amax = fmaxf(amax, fabsf(bf16_to_f32(src[lane * 32 + i])));
        }
        amax = wave64_max_f32(amax);
        const float scale = fmaxf(amax, 1e-8f) * (1.0f / 127.0f);
        const float inv_s = 127.0f / fmaxf(amax, 1e-8f);
        if (lane == 0) ws.a_scale[m] = scale;
        for (int blk = 0; blk < 2; ++blk) {
            int8_t qbuf[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float q = rintf(bf16_to_f32(src[lane * 32 + blk * 16 + i]) * inv_s);
                qbuf[i] = (int8_t)((int)fminf(fmaxf(q, -127.0f), 127.0f));
            }
            *reinterpret_cast<int4*>(dst + lane * 32 + blk * 16) = *reinterpret_cast<const int4*>(qbuf);
        }
    }
    grid_barrier(ws.barrier_cnt, 3);

    // PHASE 4: Block 0: Pure-register Wave64 Softmax + Top-8 + Renorm (4 warps handle M tokens in parallel!)
    //                   + Wave64 Bucketer!
    //          Blocks 1..239 (956 warps): Shared Expert W13 + SiLU (512 rows, 1 row/warp -> 1 pass!)
    if (bid == 0) {
        // Each warp handles tokens m = wid, wid + 4 (1 pass for M<=4, 2 passes for M<=8!)
        // 64 lanes * 4 experts/lane = 256 experts -> ZERO __syncthreads() during Softmax+Top8!
        for (int m = wid; m < M; m += 4) {
            float v[4];
            const float* lp = ws.router_logits + m * NUM_EXPERTS;
            float lmax = -1e30f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] = lp[lane * 4 + j];
                lmax = fmaxf(lmax, v[j]);
            }
            float gmax = wave64_max_f32(lmax);
            float lsum = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[j] = __expf(v[j] - gmax);
                lsum += v[j];
            }
            float inv_sum = 1.0f / wave64_allsum_f32(lsum);
            #pragma unroll
            for (int j = 0; j < 4; ++j) v[j] *= inv_sum;

            float topk_sum = 0.0f;
            float tk_w[TOPK];
            int   tk_i[TOPK];
            for (int k = 0; k < TOPK; ++k) {
                // Local max among 4 elements in this lane
                float bv = v[0]; int bi = lane * 4;
                #pragma unroll
                for (int j = 1; j < 4; ++j) {
                    if (v[j] > bv) { bv = v[j]; bi = lane * 4 + j; }
                }
                // Wave64 argmax
                #pragma unroll
                for (int off = 32; off >= 1; off >>= 1) {
                    float ov = __shfl_xor(bv, off, 64);
                    int   oi = __shfl_xor(bi, off, 64);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                tk_w[k] = bv;
                tk_i[k] = bi;
                topk_sum += bv;
                if ((bi >> 2) == lane) {
                    v[bi & 3] = -1.0f;
                }
            }
            if (lane < TOPK) {
                ws.topk_ids[m * TOPK + lane] = tk_i[lane];
                ws.topk_w[m * TOPK + lane]   = tk_w[lane] / fmaxf(topk_sum, 1e-8f);
            }
        }
        __syncthreads();

        // Wave64 parallel bucketer (all 256 threads of Block 0)
        const int total_slots = M * TOPK;
        smem.p4.cnt[tid] = 0;
        __syncthreads();
        for (int i = tid; i < total_slots; i += 256) {
            atomicAdd(&smem.p4.cnt[ws.topk_ids[i]], 1);
        }
        __syncthreads();
        const int c = smem.p4.cnt[tid];
        const int nz = (c > 0) ? 1 : 0;
        const int p_incl = wave64_scan_incl(c, lane);
        const int g_incl = wave64_scan_incl(nz, lane);
        if (lane == 63) { smem.p4.wcnt[wid] = p_incl; smem.p4.wnz[wid] = g_incl; }
        __syncthreads();
        int p_base = 0, g_base = 0;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < wid) { p_base += smem.p4.wcnt[w]; g_base += smem.p4.wnz[w]; }
        }
        const int pos_excl = p_base + (p_incl - c);
        const int g_excl   = g_base + (g_incl - nz);
        smem.p4.pos[tid] = pos_excl;
        if (nz) {
            ws.unique_e[g_excl]    = tid;
            ws.group_start[g_excl] = pos_excl;
            ws.group_len[g_excl]   = c;
        }
        if (tid == 255) { ws.num_unique[0] = g_base + g_incl; }
        __syncthreads();
        for (int i = tid; i < total_slots; i += 256) {
            int dst = atomicAdd(&smem.p4.pos[ws.topk_ids[i]], 1);
            ws.sorted_slots[dst] = i;
        }
    } else {
        // Blocks 1..239 (956 warps > 512 rows -> 1 single pass for Shared Expert W13!)
        const int r = (bid - 1) * WARPS_PER_BLK + wid;
        if (r < INTER) {
            const int8_t* wg_ptr = w_s13_q + (int64_t)r * H_DIM;
            const int8_t* wu_ptr = w_s13_q + (int64_t)(r + INTER) * H_DIM;
            const float swg = w_s13_s[r];
            const float swu = w_s13_s[r + INTER];

            int32_t ag[TILE_M], au[TILE_M];
            #pragma unroll
            for (int m = 0; m < TILE_M; ++m) { ag[m] = 0; au[m] = 0; }

            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int off = (step << 10) + (lane << 4);
                const int4 gv = *reinterpret_cast<const int4*>(wg_ptr + off);
                const int4 uv = *reinterpret_cast<const int4*>(wu_ptr + off);
                #pragma unroll
                for (int m = 0; m < TILE_M; ++m) {
                    if (m < M) {
                        const int4 xv = *reinterpret_cast<const int4*>(ws.a_q + (int64_t)m * H_DIM + off);
                        ag[m] = sdot4_i8(xv.x, gv.x, ag[m]); ag[m] = sdot4_i8(xv.y, gv.y, ag[m]);
                        ag[m] = sdot4_i8(xv.z, gv.z, ag[m]); ag[m] = sdot4_i8(xv.w, gv.w, ag[m]);
                        au[m] = sdot4_i8(xv.x, uv.x, au[m]); au[m] = sdot4_i8(xv.y, uv.y, au[m]);
                        au[m] = sdot4_i8(xv.z, uv.z, au[m]); au[m] = sdot4_i8(xv.w, uv.w, au[m]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                if (m < M) {
                    int32_t sg = wave64_sum_i32(ag[m]);
                    int32_t su = wave64_sum_i32(au[m]);
                    if (lane == 0) {
                        const float sa = ws.a_scale[m];
                        const float gval = (float)sg * sa * swg;
                        const float uval = (float)su * sa * swu;
                        ws.s_mid_f32[m * INTER + r] = (gval * fast_sigmoid(gval)) * uval;
                    }
                }
            }
        }
    }
    grid_barrier(ws.barrier_cnt, 4);

    // PHASE 5: Routed Experts W13 + SiLU (U * 512 tasks across 960 warps)
    //          + First M warps quantize Shared Expert s_mid_f32 -> s_mid_q
    if (gwid < M) {
        const int m = gwid;
        const float* src = ws.s_mid_f32 + m * INTER;
        int8_t* dst = ws.s_mid_q + m * INTER;
        const float4 v0 = *reinterpret_cast<const float4*>(src + lane * 8);
        const float4 v1 = *reinterpret_cast<const float4*>(src + lane * 8 + 4);
        float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        amax = wave64_max_f32(amax);
        const float scale = fmaxf(amax, 1e-8f) * (1.0f / 127.0f);
        const float inv_s = 127.0f / fmaxf(amax, 1e-8f);
        if (lane == 0) ws.s_mid_s[m] = scale;
        auto q8 = [inv_s](float v) -> int8_t {
            float q = rintf(v * inv_s);
            return (int8_t)((int)fminf(fmaxf(q, -127.0f), 127.0f));
        };
        int8_t ob[8] = { q8(v0.x), q8(v0.y), q8(v0.z), q8(v0.w), q8(v1.x), q8(v1.y), q8(v1.z), q8(v1.w) };
        *reinterpret_cast<int2*>(dst + lane * 8) = *reinterpret_cast<const int2*>(ob);
    }

    const int U = ws.num_unique[0];
    const int total_w13_tasks = U * INTER;
    for (int task = gwid; task < total_w13_tasks; task += TOTAL_WARPS) {
        const int g = task / INTER;
        const int r = task - g * INTER;
        const int eid   = ws.unique_e[g];
        const int start = ws.group_start[g];
        const int len   = ws.group_len[g];
        const int64_t e_off = (int64_t)eid * (2 * INTER) * H_DIM;
        const int8_t* wg_ptr = w13_q + e_off + (int64_t)r * H_DIM;
        const int8_t* wu_ptr = w13_q + e_off + (int64_t)(r + INTER) * H_DIM;
        const int64_t s_off  = (int64_t)eid * (2 * INTER);
        const float swg = w13_s[s_off + r];
        const float swu = w13_s[s_off + r + INTER];

        for (int base = 0; base < len; base += 4) {
            const int cnt = (len - base < 4) ? (len - base) : 4;
            int slots[4], ms[4];
            for (int i = 0; i < cnt; ++i) {
                slots[i] = ws.sorted_slots[start + base + i];
                ms[i]    = slots[i] / TOPK;
            }
            int32_t ag[4] = {0, 0, 0, 0};
            int32_t au[4] = {0, 0, 0, 0};

            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int off = (step << 10) + (lane << 4);
                const int4 gv = *reinterpret_cast<const int4*>(wg_ptr + off);
                const int4 uv = *reinterpret_cast<const int4*>(wu_ptr + off);
                for (int i = 0; i < cnt; ++i) {
                    const int4 xv = *reinterpret_cast<const int4*>(ws.a_q + (int64_t)ms[i] * H_DIM + off);
                    ag[i] = sdot4_i8(xv.x, gv.x, ag[i]); ag[i] = sdot4_i8(xv.y, gv.y, ag[i]);
                    ag[i] = sdot4_i8(xv.z, gv.z, ag[i]); ag[i] = sdot4_i8(xv.w, gv.w, ag[i]);
                    au[i] = sdot4_i8(xv.x, uv.x, au[i]); au[i] = sdot4_i8(xv.y, uv.y, au[i]);
                    au[i] = sdot4_i8(xv.z, uv.z, au[i]); au[i] = sdot4_i8(xv.w, uv.w, au[i]);
                }
            }
            for (int i = 0; i < cnt; ++i) {
                int32_t sg = wave64_sum_i32(ag[i]);
                int32_t su = wave64_sum_i32(au[i]);
                if (lane == 0) {
                    const float sa = ws.a_scale[ms[i]];
                    const float gval = (float)sg * sa * swg;
                    const float uval = (float)su * sa * swu;
                    ws.moe_mid_f32[(int64_t)slots[i] * INTER + r] = (gval * fast_sigmoid(gval)) * uval;
                }
            }
        }
    }
    grid_barrier(ws.barrier_cnt, 5);

    // PHASE 6: Quantize Routed Experts moe_mid_f32 -> moe_mid_q
    const int total_slots = M * TOPK;
    if (gwid < total_slots) {
        const int slot = gwid;
        const float* src = ws.moe_mid_f32 + (int64_t)slot * INTER;
        int8_t* dst = ws.moe_mid_q + (int64_t)slot * INTER;
        const float4 v0 = *reinterpret_cast<const float4*>(src + lane * 8);
        const float4 v1 = *reinterpret_cast<const float4*>(src + lane * 8 + 4);
        float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        amax = wave64_max_f32(amax);
        const float scale = fmaxf(amax, 1e-8f) * (1.0f / 127.0f);
        const float inv_s = 127.0f / fmaxf(amax, 1e-8f);
        if (lane == 0) ws.moe_mid_s[slot] = scale;
        auto q8 = [inv_s](float v) -> int8_t {
            float q = rintf(v * inv_s);
            return (int8_t)((int)fminf(fmaxf(q, -127.0f), 127.0f));
        };
        int8_t ob[8] = { q8(v0.x), q8(v0.y), q8(v0.z), q8(v0.w), q8(v1.x), q8(v1.y), q8(v1.z), q8(v1.w) };
        *reinterpret_cast<int2*>(dst + lane * 8) = *reinterpret_cast<const int2*>(ob);
    }
    grid_barrier(ws.barrier_cnt, 6);

    // PHASE 7: Balanced 16-lane sub-warp 2x int4 (128-bit!) Routed W2 + Shared W2*sgate + HC Combine
    // 240 blocks * 9 sub-warps = 2160 >= 2048 -> EVERY h gets 1 dedicated sub-warp, ZERO 2nd iteration!
    {
        const int sw16_in_blk = tid >> 4;  // 0..15
        const int slane16     = tid & 15;  // 0..15
        if (sw16_in_blk < 9) {
            const int h = bid * 9 + sw16_in_blk;
            if (h < H_DIM) {
                float acc[TILE_M];
                #pragma unroll
                for (int m = 0; m < TILE_M; ++m) acc[m] = 0.0f;

                const int off0 = slane16 << 4;        // 0..240
                const int off1 = 256 + (slane16 << 4); // 256..496

                for (int g = 0; g < U; ++g) {
                    const int eid   = ws.unique_e[g];
                    const int start = ws.group_start[g];
                    const int len   = ws.group_len[g];
                    const int8_t* wptr = w2_q + ((int64_t)eid * H_DIM + h) * INTER;
                    const int4 wv0  = *reinterpret_cast<const int4*>(wptr + off0);
                    const int4 wv1  = *reinterpret_cast<const int4*>(wptr + off1);
                    const float sw2 = w2_s[(int64_t)eid * H_DIM + h];
                    for (int i = 0; i < len; ++i) {
                        const int slot = ws.sorted_slots[start + i];
                        const int m    = slot / TOPK;
                        const int8_t* xptr = ws.moe_mid_q + (int64_t)slot * INTER;
                        const int4 xv0 = *reinterpret_cast<const int4*>(xptr + off0);
                        const int4 xv1 = *reinterpret_cast<const int4*>(xptr + off1);
                        int32_t dot = sdot4_i8(xv0.x, wv0.x, 0);
                        dot = sdot4_i8(xv0.y, wv0.y, dot);
                        dot = sdot4_i8(xv0.z, wv0.z, dot);
                        dot = sdot4_i8(xv0.w, wv0.w, dot);
                        dot = sdot4_i8(xv1.x, wv1.x, dot);
                        dot = sdot4_i8(xv1.y, wv1.y, dot);
                        dot = sdot4_i8(xv1.z, wv1.z, dot);
                        dot = sdot4_i8(xv1.w, wv1.w, dot);
                        dot = sw16_sum_i32(dot);
                        if (slane16 == 0) {
                            acc[m] += (float)dot * ws.moe_mid_s[slot] * sw2 * ws.topk_w[slot];
                        }
                    }
                }

                {
                    const int8_t* wptr = w_s2_q + (int64_t)h * INTER;
                    const int4 wv0  = *reinterpret_cast<const int4*>(wptr + off0);
                    const int4 wv1  = *reinterpret_cast<const int4*>(wptr + off1);
                    const float sw2 = w_s2_s[h];
                    #pragma unroll
                    for (int m = 0; m < TILE_M; ++m) {
                        if (m < M) {
                            const int8_t* xptr = ws.s_mid_q + (int64_t)m * INTER;
                            const int4 xv0 = *reinterpret_cast<const int4*>(xptr + off0);
                            const int4 xv1 = *reinterpret_cast<const int4*>(xptr + off1);
                            int32_t dot = sdot4_i8(xv0.x, wv0.x, 0);
                            dot = sdot4_i8(xv0.y, wv0.y, dot);
                            dot = sdot4_i8(xv0.z, wv0.z, dot);
                            dot = sdot4_i8(xv0.w, wv0.w, dot);
                            dot = sdot4_i8(xv1.x, wv1.x, dot);
                            dot = sdot4_i8(xv1.y, wv1.y, dot);
                            dot = sdot4_i8(xv1.z, wv1.z, dot);
                            dot = sdot4_i8(xv1.w, wv1.w, dot);
                            dot = sw16_sum_i32(dot);
                            if (slane16 == 0) {
                                acc[m] += ws.sgate[m] * ((float)dot * ws.s_mid_s[m] * sw2);
                            }
                        }
                    }
                }

                if (slane16 == 0) {
                    #pragma unroll
                    for (int m = 0; m < TILE_M; ++m) {
                        if (m < M) {
                            const float fv = acc[m];
                            #pragma unroll
                            for (int b = 0; b < HC_CNT; ++b) {
                                const int64_t idx = (int64_t)m * HC_DIM + b * H_DIM + h;
                                float rv = bf16_to_f32(hyper_in[idx]);
                                hyper_out[idx] = f32_to_bf16_bits(fmaf(ws.inj[m * HC_CNT + b], fv, rv));
                            }
                        }
                    }
                }
            }
        }
    }

    grid_barrier(ws.barrier_cnt, 7);
    if (bid == 0 && tid == 0) {
        *ws.barrier_cnt = 0;
    }
}

static torch::Tensor g_ws;

int get_mono_nblk(int M) { return NBLK; }

torch::Tensor ffn_monokernel_forward(
    torch::Tensor hyper_in,
    torch::Tensor hc_norm_w,
    double eps,
    torch::Tensor w_down,
    torch::Tensor w_up_q,
    torch::Tensor w_up_s,
    torch::Tensor w_inj,
    torch::Tensor w_router,
    torch::Tensor w_sgate,
    torch::Tensor w_s13_q,
    torch::Tensor w_s13_s,
    torch::Tensor w_s2_q,
    torch::Tensor w_s2_s,
    torch::Tensor w13_q,
    torch::Tensor w13_s,
    torch::Tensor w2_q,
    torch::Tensor w2_s
) {
    const int M = hyper_in.size(0);
    TORCH_CHECK(M >= 1 && M <= 8, "ffn_monokernel_r22 supports 1 <= M <= 8");
    if (!g_ws.defined() || g_ws.device() != hyper_in.device()) {
        g_ws = torch::zeros({512 * 1024}, hyper_in.options().dtype(torch::kUInt8));
    }
    auto out = torch::empty_like(hyper_in);
    auto stream = at::hip::getCurrentHIPStream().stream();

    #define LAUNCH_MONO(TM) \
        hipLaunchKernelGGL((ffn_monokernel_r22<TM>), dim3(NBLK), dim3(BLOCK_THREADS), 0, stream, \
            reinterpret_cast<const uint16_t*>(hyper_in.data_ptr()), \
            reinterpret_cast<const uint16_t*>(hc_norm_w.data_ptr()), \
            (float)eps, \
            reinterpret_cast<const uint16_t*>(w_down.data_ptr()), \
            w_up_q.data_ptr<int8_t>(), w_up_s.data_ptr<float>(), \
            reinterpret_cast<const uint16_t*>(w_inj.data_ptr()), \
            reinterpret_cast<const uint16_t*>(w_router.data_ptr()), \
            reinterpret_cast<const uint16_t*>(w_sgate.data_ptr()), \
            w_s13_q.data_ptr<int8_t>(), w_s13_s.data_ptr<float>(), \
            w_s2_q.data_ptr<int8_t>(), w_s2_s.data_ptr<float>(), \
            w13_q.data_ptr<int8_t>(), w13_s.data_ptr<float>(), \
            w2_q.data_ptr<int8_t>(), w2_s.data_ptr<float>(), \
            reinterpret_cast<uint16_t*>(out.data_ptr()), \
            g_ws.data_ptr<uint8_t>(), M)

    if (M == 1)      { LAUNCH_MONO(1); }
    else if (M <= 2) { LAUNCH_MONO(2); }
    else if (M <= 4) { LAUNCH_MONO(4); }
    else             { LAUNCH_MONO(8); }
    #undef LAUNCH_MONO
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("ffn_monokernel_forward", &ffn_monokernel_forward, "R22 v3 Persistent FFN Monokernel (M=1..8)");
    m.def("get_mono_nblk", &get_mono_nblk, "Get persistent block count");
}
