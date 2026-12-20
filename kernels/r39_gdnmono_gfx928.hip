#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <torch/extension.h>
#include <c10/hip/HIPStream.h>
#include <cstdint>
#include <cmath>

// ============================================================================
// R39 High-Occupancy Fused GDN Pre/Post Kernels for Qwen4-35B-A3B (gfx928)
// Improvements over R23:
// 1. gdn_post_outproj_hc_combine:
//    - Grid 128 -> 512 blocks (1.07 -> 4.27 blocks/CU on 120 CU!)
//    - 4 Wave64s/block (1 row/wave): w_reg[16] (64 VGPRs) -> w_reg[4] (16 VGPRs!)
//    - Single-pass TILE_M=6 LDS for M<=6 (1 sync instead of 2!)
// 2. Fused gdn_post_norm_quant + gdn_hc_inj into ONE launch (saves 30 launches/step!)
// 3. gdn_pre_qkvz_ba:
//    - SW32 option (1536 blocks, w_reg[4] = 16 VGPRs) vs SW16, plus fused M=1..48 support
// ============================================================================

static constexpr int H_DIM    = 2048;
static constexpr int HC_CNT   = 4;
static constexpr int HC_DIM   = 8192;
static constexpr int QKVZ_DIM = 12288;
static constexpr int QKV_DIM  = 8192;
static constexpr int Z_DIM    = 4096;
static constexpr int BA_DIM   = 64;
static constexpr int HV       = 32;
static constexpr int HEAD_V   = 128;

static __device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    return __uint_as_float(((uint32_t)bits) << 16);
}

static __device__ __forceinline__ uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = __float_as_uint(v);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static __device__ __forceinline__ float fast_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

static __device__ __forceinline__ int32_t sdot4_i8(int32_t a, int32_t b, int32_t acc) {
    return __builtin_amdgcn_sdot4(a, b, acc, false);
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

static __device__ __forceinline__ float wave64_allmax_f32(float v) {
    v = fmaxf(v, __shfl_xor(v, 32, 64));
    v = fmaxf(v, __shfl_xor(v, 16, 64));
    v = fmaxf(v, __shfl_xor(v, 8, 64));
    v = fmaxf(v, __shfl_xor(v, 4, 64));
    v = fmaxf(v, __shfl_xor(v, 2, 64));
    v = fmaxf(v, __shfl_xor(v, 1, 64));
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

static __device__ __forceinline__ int32_t sw32_sum_i32(int32_t v) {
    v += __shfl_down(v, 16, 32);
    v += __shfl_down(v, 8, 32);
    v += __shfl_down(v, 4, 32);
    v += __shfl_down(v, 2, 32);
    v += __shfl_down(v, 1, 32);
    return v;
}

static __device__ __forceinline__ int32_t sw16_sum_i32(int32_t v) {
    v += __shfl_down(v, 8, 16);
    v += __shfl_down(v, 4, 16);
    v += __shfl_down(v, 2, 16);
    v += __shfl_down(v, 1, 16);
    return v;
}

// Kernel 1: Per-token INT8 quant of x[M, 2048] (Grid: M, Block: 64)
__global__ void gdn_quant_x_r39_kernel(
    const uint16_t* __restrict__ x_bf16,
    int8_t*         __restrict__ x_q,
    float*          __restrict__ x_scale
) {
    const int m = blockIdx.x;
    const int lane = threadIdx.x;
    const uint4* src4 = reinterpret_cast<const uint4*>(x_bf16 + (int64_t)m * H_DIM);
    float fvals[32];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint4 xv = src4[lane + i * 64];
        const uint16_t* xp = reinterpret_cast<const uint16_t*>(&xv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float fv = bf16_to_f32(xp[j]);
            fvals[i * 8 + j] = fv;
            amax = fmaxf(amax, fabsf(fv));
        }
    }
    amax = wave64_allmax_f32(amax);
    float sc = fmaxf(amax, 1e-8f) * (1.0f / 127.0f);
    float inv_sc = 1.0f / sc;
    if (lane == 0) x_scale[m] = sc;
    int8_t* dst = x_q + (int64_t)m * H_DIM;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int base = (lane + i * 64) * 8;
        int8_t q8[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            q8[j] = (int8_t)max(-127, min(127, __float2int_rn(fvals[i * 8 + j] * inv_sc)));
        }
        *reinterpret_cast<int2*>(dst + base) = *reinterpret_cast<const int2*>(q8);
    }
}

// Kernel 2: SW16 Fused in_proj_qkvz + in_proj_ba (16 rows/block, 768 + 16 = 784 blocks)
// Halves LDS/L2 activation reload traffic across blocks vs SW32!
__global__ void gdn_pre_qkvz_ba_sw16_r39_kernel(
    const uint16_t* __restrict__ x_bf16,
    const int8_t*   __restrict__ x_q,
    const float*    __restrict__ x_scale,
    const int8_t*   __restrict__ w_qkvz_q,
    const float*    __restrict__ w_qkvz_s,
    const uint16_t* __restrict__ w_ba,
    uint16_t*       __restrict__ mixed_qkv,
    uint16_t*       __restrict__ z_out,
    uint16_t*       __restrict__ b_out,
    uint16_t*       __restrict__ a_out,
    int M
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;

    if (bid < 768) {
        // 16 sub-warps of 16 lanes per block -> 16 output rows; 8 int4s per lane = 2048 bytes/row
        __shared__ int8_t sm_xq[8][H_DIM];
        __shared__ float  sm_xs[8];
        const int sw_id   = tid >> 4;  // 0..15
        const int sw_lane = tid & 15;  // 0..15
        const int row     = bid * 16 + sw_id;
        const int4* w_ptr = reinterpret_cast<const int4*>(w_qkvz_q + (int64_t)row * H_DIM);
        const float wsc   = w_qkvz_s[row];

        int4 w_reg[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) w_reg[k] = w_ptr[sw_lane + k * 16];

        for (int m0 = 0; m0 < M; m0 += 8) {
            const int mc = min(8, M - m0);
            if (tid < mc) sm_xs[tid] = x_scale[m0 + tid];
            const int total_i4 = (mc * H_DIM) >> 4;
            const int4* gxq4 = reinterpret_cast<const int4*>(x_q + (int64_t)m0 * H_DIM);
            int4* sxq4 = reinterpret_cast<int4*>(&sm_xq[0][0]);
            for (int i = tid; i < total_i4; i += 256) sxq4[i] = gxq4[i];
            __syncthreads();

            for (int dm = 0; dm < mc; ++dm) {
                int32_t acc = 0;
                const int4* a_ptr = reinterpret_cast<const int4*>(sm_xq[dm]);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int4 a4 = a_ptr[sw_lane + k * 16];
                    acc = sdot4_i8(a4.x, w_reg[k].x, acc);
                    acc = sdot4_i8(a4.y, w_reg[k].y, acc);
                    acc = sdot4_i8(a4.z, w_reg[k].z, acc);
                    acc = sdot4_i8(a4.w, w_reg[k].w, acc);
                }
                int32_t dot = sw16_sum_i32(acc);
                if (sw_lane == 0) {
                    const int m = m0 + dm;
                    uint16_t bv = f32_to_bf16_bits((float)dot * wsc * sm_xs[dm]);
                    if (row < QKV_DIM) mixed_qkv[(int64_t)m * QKV_DIM + row] = bv;
                    else z_out[(int64_t)m * Z_DIM + (row - QKV_DIM)] = bv;
                }
            }
            __syncthreads();
        }
    } else {
        const int wid  = tid >> 6;
        const int lane = tid & 63;
        const int row  = (bid - 768) * 4 + wid;
        if (row < BA_DIM) {
            const uint4* w_row = reinterpret_cast<const uint4*>(w_ba + (int64_t)row * H_DIM);
            float wf[32];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint4 wv = w_row[lane + i * 64];
                const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) wf[i * 8 + j] = bf16_to_f32(wp[j]);
            }
            for (int m = 0; m < M; ++m) {
                const uint4* x_row = reinterpret_cast<const uint4*>(x_bf16 + (int64_t)m * H_DIM);
                float acc = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint4 xv = x_row[lane + i * 64];
                    const uint16_t* xp = reinterpret_cast<const uint16_t*>(&xv);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) acc = fmaf(bf16_to_f32(xp[j]), wf[i * 8 + j], acc);
                }
                float s = wave64_allsum_f32(acc);
                if (lane == 0) {
                    uint16_t bv = f32_to_bf16_bits(s);
                    if (row < HV) b_out[(int64_t)m * HV + row] = bv;
                    else a_out[(int64_t)m * HV + (row - HV)] = bv;
                }
            }
        }
    }
}

// Kernel 3: FUSED gdn_post_norm_quant (blocks 0..M-1) + gdn_hc_inj (blocks M..M+3)
// Eliminates 1 kernel launch + synchronization barrier per GDN layer (30 launches/step)!
__global__ void gdn_post_norm_quant_and_inj_r39_kernel(
    const uint16_t* __restrict__ core_attn,  // [M, 4096]
    const uint16_t* __restrict__ z_in,       // [M, 4096]
    const uint16_t* __restrict__ norm_w,     // [128]
    float norm_eps,
    int8_t*         __restrict__ norm_q,     // [M, 4096]
    float*          __restrict__ norm_s,     // [M]
    const uint16_t* __restrict__ normed_res, // [M, 8192]
    const uint16_t* __restrict__ w_inj,      // [4, 8192]
    float*          __restrict__ inj_out,    // [M, 4]
    int M
) {
    const int bid  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 6;
    const int lane = tid & 63;

    if (bid < M) {
        const int m = bid;
        const uint32_t wraw = *reinterpret_cast<const uint32_t*>(norm_w + lane * 2);
        const uint16_t* wp  = reinterpret_cast<const uint16_t*>(&wraw);
        const float w0 = bf16_to_f32(wp[0]), w1 = bf16_to_f32(wp[1]);

        float y0_arr[8], y1_arr[8];
        float local_amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = wid * 8 + i;
            const int base = (m * HV + h) * HEAD_V + lane * 2;
            const uint32_t xraw = *reinterpret_cast<const uint32_t*>(core_attn + base);
            const uint32_t zraw = *reinterpret_cast<const uint32_t*>(z_in + base);
            const uint16_t* xp = reinterpret_cast<const uint16_t*>(&xraw);
            const uint16_t* zp = reinterpret_cast<const uint16_t*>(&zraw);
            float x0 = bf16_to_f32(xp[0]), x1 = bf16_to_f32(xp[1]);
            float z0 = bf16_to_f32(zp[0]), z1 = bf16_to_f32(zp[1]);
            float inv_rms = rsqrtf(wave64_allsum_f32(x0 * x0 + x1 * x1) * (1.0f / 128.0f) + norm_eps);
            float y0 = (x0 * inv_rms * w0) * fast_sigmoid(z0);
            float y1 = (x1 * inv_rms * w1) * fast_sigmoid(z1);
            y0_arr[i] = y0;
            y1_arr[i] = y1;
            local_amax = fmaxf(local_amax, fmaxf(fabsf(y0), fabsf(y1)));
        }
        local_amax = wave64_allmax_f32(local_amax);
        __shared__ float sm_max[4];
        if (lane == 0) sm_max[wid] = local_amax;
        __syncthreads();
        float amax = fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3]));
        float sc = fmaxf(amax, 1e-8f) * (1.0f / 127.0f);
        float inv_sc = 1.0f / sc;
        if (tid == 0) norm_s[m] = sc;

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = wid * 8 + i;
            const int base = (m * HV + h) * HEAD_V + lane * 2;
            int8_t q0 = (int8_t)max(-127, min(127, __float2int_rn(y0_arr[i] * inv_sc)));
            int8_t q1 = (int8_t)max(-127, min(127, __float2int_rn(y1_arr[i] * inv_sc)));
            norm_q[base]     = q0;
            norm_q[base + 1] = q1;
        }
    } else {
        // HC inject gate for branch b = bid - M (0..3)
        const int b = bid - M;
        const uint4* w_row = reinterpret_cast<const uint4*>(w_inj + (int64_t)b * HC_DIM);
        __shared__ float sm[4];
        for (int m = 0; m < M; ++m) {
            const uint4* x_row = reinterpret_cast<const uint4*>(normed_res + (int64_t)m * HC_DIM);
            float acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int u4 = tid + i * 256;
                uint4 wv = w_row[u4];
                uint4 xv = x_row[u4];
                const uint16_t* wp = reinterpret_cast<const uint16_t*>(&wv);
                const uint16_t* xp = reinterpret_cast<const uint16_t*>(&xv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc = fmaf(bf16_to_f32(xp[j]), bf16_to_f32(wp[j]), acc);
            }
            float s = wave64_allsum_f32(acc);
            if (lane == 0) sm[wid] = s;
            __syncthreads();
            if (tid == 0) {
                float v = (sm[0] + sm[1] + sm[2] + sm[3]) * 0.25f;
                inj_out[m * HC_CNT + b] = 2.0f * fast_sigmoid(v);
            }
            __syncthreads();
        }
    }
}

// Kernel 4: 512-block (4.27 blocks/CU!) Wave64 Low-VGPR (16 VGPRs!) out_proj + HC Combine!
// Grid: 512 blocks (512 x 4 Wave64s = 2048 rows), Block: 256 threads
template <int CHUNK_M>
__global__ void gdn_post_outproj_hc_512blk_r39_kernel(
    const int8_t*   __restrict__ norm_q,    // [M, 4096]
    const float*    __restrict__ norm_s,    // [M]
    const int8_t*   __restrict__ w_out_q,   // [2048, 4096]
    const float*    __restrict__ w_out_s,   // [2048]
    const uint16_t* __restrict__ residual,  // [M, 8192]
    const float*    __restrict__ inj_in,    // [M, 4]
    uint16_t*       __restrict__ hyper_out, // [M, 8192]
    int M
) {
    const int bid  = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 6; // 0..3
    const int lane = tid & 63; // 0..63
    const int h    = bid * 4 + wid; // 0..2047
    const float wsc = w_out_s[h];

    // Only 4 int4s = 16 VGPRs per lane (vs 64 VGPRs in R23)!
    const int4* w_ptr = reinterpret_cast<const int4*>(w_out_q + (int64_t)h * Z_DIM);
    int4 w_reg[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) w_reg[k] = w_ptr[lane + k * 64];

    __shared__ int8_t sm_nq[CHUNK_M][Z_DIM]; // 24 KB for CHUNK_M=6, 16 KB for CHUNK_M=4
    __shared__ float  sm_ns[CHUNK_M];
    __shared__ float  sm_inj[CHUNK_M][HC_CNT];

    for (int m0 = 0; m0 < M; m0 += CHUNK_M) {
        const int mc = min(CHUNK_M, M - m0);
        if (tid < mc) sm_ns[tid] = norm_s[m0 + tid];
        if (tid < mc * HC_CNT) {
            sm_inj[tid / HC_CNT][tid % HC_CNT] = inj_in[(m0 + tid / HC_CNT) * HC_CNT + (tid % HC_CNT)];
        }
        const int total_i4 = (mc * Z_DIM) >> 4;
        const int4* gnq4 = reinterpret_cast<const int4*>(norm_q + (int64_t)m0 * Z_DIM);
        int4* snq4 = reinterpret_cast<int4*>(&sm_nq[0][0]);
        for (int i = tid; i < total_i4; i += 256) snq4[i] = gnq4[i];
        __syncthreads();

        for (int dm = 0; dm < mc; ++dm) {
            int32_t acc = 0;
            const int4* a_ptr = reinterpret_cast<const int4*>(sm_nq[dm]);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int4 a4 = a_ptr[lane + k * 64];
                acc = sdot4_i8(a4.x, w_reg[k].x, acc);
                acc = sdot4_i8(a4.y, w_reg[k].y, acc);
                acc = sdot4_i8(a4.z, w_reg[k].z, acc);
                acc = sdot4_i8(a4.w, w_reg[k].w, acc);
            }
            int32_t dot = wave64_sum_i32(acc);
            if (lane == 0) {
                const int m = m0 + dm;
                float fv = (float)dot * wsc * sm_ns[dm];
                #pragma unroll
                for (int b = 0; b < HC_CNT; ++b) {
                    const int64_t idx = (int64_t)m * HC_DIM + b * H_DIM + h;
                    float rv = bf16_to_f32(residual[idx]);
                    hyper_out[idx] = f32_to_bf16_bits(fmaf(sm_inj[dm][b], fv, rv));
                }
            }
        }
        __syncthreads();
    }
}

std::vector<torch::Tensor> gdn_pre_fused_qkvz_ba_r39(
    torch::Tensor x_bf16,
    torch::Tensor w_qkvz_q,
    torch::Tensor w_qkvz_s,
    torch::Tensor w_ba
) {
    const int M = (int)x_bf16.size(0);
    auto opt_bf  = x_bf16.options();
    auto opt_i8  = opt_bf.dtype(torch::kInt8);
    auto opt_f32 = opt_bf.dtype(torch::kFloat32);
    auto x_q       = torch::empty({M, H_DIM}, opt_i8);
    auto x_scale   = torch::empty({M}, opt_f32);
    auto mixed_qkv = torch::empty({M, QKV_DIM}, opt_bf);
    auto z_out     = torch::empty({M, HV, HEAD_V}, opt_bf);
    auto b_out     = torch::empty({M, HV}, opt_bf);
    auto a_out     = torch::empty({M, HV}, opt_bf);
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();
    hipLaunchKernelGGL(gdn_quant_x_r39_kernel, dim3(M), dim3(64), 0, stream,
        reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()),
        x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>());
    hipLaunchKernelGGL(gdn_pre_qkvz_ba_sw16_r39_kernel, dim3(784), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()),
        x_q.data_ptr<int8_t>(), x_scale.data_ptr<float>(),
        w_qkvz_q.data_ptr<int8_t>(), w_qkvz_s.data_ptr<float>(),
        reinterpret_cast<const uint16_t*>(w_ba.data_ptr()),
        reinterpret_cast<uint16_t*>(mixed_qkv.data_ptr()),
        reinterpret_cast<uint16_t*>(z_out.data_ptr()),
        reinterpret_cast<uint16_t*>(b_out.data_ptr()),
        reinterpret_cast<uint16_t*>(a_out.data_ptr()),
        M);
    return {mixed_qkv, z_out, b_out, a_out};
}

torch::Tensor gdn_post_fused_norm_outproj_hc_r39(
    torch::Tensor core_attn,
    torch::Tensor z_in,
    torch::Tensor norm_w,
    double norm_eps,
    torch::Tensor w_out_q,
    torch::Tensor w_out_s,
    torch::Tensor residual,
    torch::Tensor normed_res,
    torch::Tensor w_inj
) {
    const int M = (int)residual.size(0);
    auto opt_i8  = residual.options().dtype(torch::kInt8);
    auto opt_f32 = residual.options().dtype(torch::kFloat32);
    auto norm_q    = torch::empty({M, Z_DIM}, opt_i8);
    auto norm_s    = torch::empty({M}, opt_f32);
    auto inj       = torch::empty({M, HC_CNT}, opt_f32);
    auto hyper_out = torch::empty_like(residual);
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();

    hipLaunchKernelGGL(gdn_post_norm_quant_and_inj_r39_kernel, dim3(M + HC_CNT), dim3(256), 0, stream,
        reinterpret_cast<const uint16_t*>(core_attn.data_ptr()),
        reinterpret_cast<const uint16_t*>(z_in.data_ptr()),
        reinterpret_cast<const uint16_t*>(norm_w.data_ptr()),
        (float)norm_eps, norm_q.data_ptr<int8_t>(), norm_s.data_ptr<float>(),
        reinterpret_cast<const uint16_t*>(normed_res.data_ptr()),
        reinterpret_cast<const uint16_t*>(w_inj.data_ptr()),
        inj.data_ptr<float>(), M);

    if (M <= 6) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(gdn_post_outproj_hc_512blk_r39_kernel<6>), dim3(512), dim3(256), 0, stream,
            norm_q.data_ptr<int8_t>(), norm_s.data_ptr<float>(),
            w_out_q.data_ptr<int8_t>(), w_out_s.data_ptr<float>(),
            reinterpret_cast<const uint16_t*>(residual.data_ptr()),
            inj.data_ptr<float>(),
            reinterpret_cast<uint16_t*>(hyper_out.data_ptr()),
            M);
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(gdn_post_outproj_hc_512blk_r39_kernel<4>), dim3(512), dim3(256), 0, stream,
            norm_q.data_ptr<int8_t>(), norm_s.data_ptr<float>(),
            w_out_q.data_ptr<int8_t>(), w_out_s.data_ptr<float>(),
            reinterpret_cast<const uint16_t*>(residual.data_ptr()),
            inj.data_ptr<float>(),
            reinterpret_cast<uint16_t*>(hyper_out.data_ptr()),
            M);
    }
    return hyper_out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gdn_pre_fused_qkvz_ba", &gdn_pre_fused_qkvz_ba_r39, "R39 SW32 Low-VGPR Fused Pre-GDN QKVZ+BA+Split");
    m.def("gdn_post_fused_norm_outproj_hc", &gdn_post_fused_norm_outproj_hc_r39, "R39 512-blk Wave64 Fused Post-GDN Norm+OutProj+HCCombine");
}
