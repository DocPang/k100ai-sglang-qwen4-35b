#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <torch/extension.h>
#include <c10/hip/HIPStream.h>
#include <cstdint>
#include <cmath>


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

// Kernel 0: Quantize BF16 x[M, K=2048] -> INT8 a_q[M, 2048] + a_scale[M]
// AND zero out_f32[M, 2048] in the same pass (eliminates hipMemsetAsync!)
__global__ void quant_x_and_zero_out_2048_kernel(
    const hip_bfloat16* __restrict__ x,
    int8_t* __restrict__ a_q,
    float*  __restrict__ a_scale,
    float*  __restrict__ out_f32,
    int K
) {
    const int m = blockIdx.x;
    const int lane = threadIdx.x; // 0..63
    const hip_bfloat16* src = x + (int64_t)m * K;
    int8_t* dst = a_q + (int64_t)m * K;
    float4* dst_z = reinterpret_cast<float4*>(out_f32 + (int64_t)m * K);

    float vals[32];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint4 raw = reinterpret_cast<const uint4*>(src)[lane * 4 + i];
        const hip_bfloat16* bf = reinterpret_cast<const hip_bfloat16*>(&raw);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = (float)bf[j];
            vals[i * 8 + j] = v;
            amax = fmaxf(amax, fabsf(v));
        }
    }
    // Zero 32 floats per lane = 8 float4s per lane = 2048 floats total
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst_z[lane * 8 + i] = z4;
    }

    amax = wave64_max_f32(amax);
    const float denom = fmaxf(amax, 1e-8f);
    const float scale = denom * (1.0f / 127.0f);
    const float inv_s = 127.0f / denom;
    if (lane == 0) a_scale[m] = scale;

    int8_t qbuf[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        float q = rintf(vals[i] * inv_s);
        q = fminf(fmaxf(q, -127.0f), 127.0f);
        qbuf[i] = (int8_t)((int)q);
    }
    *reinterpret_cast<int4*>(dst + lane * 32)      = *reinterpret_cast<const int4*>(qbuf);
    *reinterpret_cast<int4*>(dst + lane * 32 + 16) = *reinterpret_cast<const int4*>(qbuf + 16);
}

// Kernel 1: 1-block (256 threads) deterministic expert bucketer for E=256, total_slots <= 512
__global__ void bucket_experts_256_v3_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ unique_e,
    int32_t* __restrict__ group_start,
    int32_t* __restrict__ group_len,
    int32_t* __restrict__ sorted_slots,
    int32_t* __restrict__ num_unique,
    int total_slots
) {
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_pos[256];
    __shared__ int32_t s_warp_cnt[4];
    __shared__ int32_t s_warp_nz[4];
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;
    s_cnt[tid] = 0;
    __syncthreads();
    for (int i = tid; i < total_slots; i += 256) {
        atomicAdd(&s_cnt[topk_ids[i]], 1);
    }
    __syncthreads();
    const int c = s_cnt[tid];
    const int nz = (c > 0) ? 1 : 0;
    const int p_incl = wave64_scan_incl(c, lane);
    const int g_incl = wave64_scan_incl(nz, lane);
    if (lane == 63) { s_warp_cnt[wid] = p_incl; s_warp_nz[wid] = g_incl; }
    __syncthreads();
    int p_base = 0, g_base = 0;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (w < wid) { p_base += s_warp_cnt[w]; g_base += s_warp_nz[w]; }
    }
    const int pos_excl = p_base + (p_incl - c);
    const int g_excl   = g_base + (g_incl - nz);
    s_pos[tid] = pos_excl;
    if (nz) { unique_e[g_excl] = tid; group_start[g_excl] = pos_excl; group_len[g_excl] = c; }
    if (tid == 255) { num_unique[0] = g_base + g_incl; }
    __syncthreads();
    for (int i = tid; i < total_slots; i += 256) {
        int dst = atomicAdd(&s_pos[topk_ids[i]], 1);
        sorted_slots[dst] = i;
    }

}

// Kernel 2: Expert-Grouped w13 + SiLU with:
//   - 8-token register weight reuse (reads w13 ONCE for up to 8 tokens!)
//   - LDS-shared a_q across all 4 warps in block (4x less a_q global traffic!)
//   - 2 rows per warp (8 rows per block -> grid.x = 64, 2x fewer blocks!)
// Grid: (inter / 8 = 64, total_slots), Block: (256 = 4 warps)
__global__ void moe_w13_v3_kernel(
    const int8_t*  __restrict__ a_q,
    const float*   __restrict__ a_scale,
    const int8_t*  __restrict__ w13,
    const float*   __restrict__ w13_scale,
    const int32_t* __restrict__ unique_e,
    const int32_t* __restrict__ group_start,
    const int32_t* __restrict__ group_len,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ num_unique,
    float* __restrict__ mid_out,
    int K, int inter, int topk
) {
    const int g = blockIdx.y;
    if (g >= num_unique[0]) return;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane    = tid & 63;
    const int r0      = blockIdx.x * 8 + warp_id * 2;
    const int r1      = r0 + 1;

    const int eid   = unique_e[g];
    const int start = group_start[g];
    const int len   = group_len[g];
    const int64_t e_off = (int64_t)eid * (2 * inter) * K;
    const int8_t* wg0 = w13 + e_off + (int64_t)r0 * K;
    const int8_t* wu0 = w13 + e_off + (int64_t)(r0 + inter) * K;
    const int8_t* wg1 = w13 + e_off + (int64_t)r1 * K;
    const int8_t* wu1 = w13 + e_off + (int64_t)(r1 + inter) * K;
    const int64_t s_off = (int64_t)eid * (2 * inter);
    const float swg0 = w13_scale[s_off + r0];
    const float swu0 = w13_scale[s_off + r0 + inter];
    const float swg1 = w13_scale[s_off + r1];
    const float swu1 = w13_scale[s_off + r1 + inter];

    // LDS for up to 8 tokens x 1024B = 8 KB per step (K=2048 -> 2 steps of 1024B)
    __shared__ int4 s_x[8][64];
    __shared__ int s_slots[8];
    __shared__ int s_ms[8];

    const int n_steps = K >> 10;

    for (int base = 0; base < len; base += 8) {
        const int cnt = (len - base < 8) ? (len - base) : 8;
        if (tid < cnt) {
            int sl = sorted_slots[start + base + tid];
            s_slots[tid] = sl;
            s_ms[tid] = sl / topk;
        }
        __syncthreads();

        int32_t ag0[8] = {0,0,0,0,0,0,0,0};
        int32_t au0[8] = {0,0,0,0,0,0,0,0};
        int32_t ag1[8] = {0,0,0,0,0,0,0,0};
        int32_t au1[8] = {0,0,0,0,0,0,0,0};

        for (int step = 0; step < n_steps; ++step) {
            const int off = (step << 10) + (lane << 4);
            // Cooperatively load cnt * 64 int4s into LDS
            const int total_i4 = cnt * 64;
            for (int idx = tid; idx < total_i4; idx += 256) {
                int ti = idx >> 6;
                int col = idx & 63;
                s_x[ti][col] = reinterpret_cast<const int4*>(a_q + (int64_t)s_ms[ti] * K + (step << 10))[col];
            }
            __syncthreads();

            const int4 g0 = *reinterpret_cast<const int4*>(wg0 + off);
            const int4 u0 = *reinterpret_cast<const int4*>(wu0 + off);
            const int4 g1 = *reinterpret_cast<const int4*>(wg1 + off);
            const int4 u1 = *reinterpret_cast<const int4*>(wu1 + off);

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (i < cnt) {
                    const int4 xv = s_x[i][lane];
                    ag0[i] = sdot4_i8(xv.x, g0.x, ag0[i]);
                    ag0[i] = sdot4_i8(xv.y, g0.y, ag0[i]);
                    ag0[i] = sdot4_i8(xv.z, g0.z, ag0[i]);
                    ag0[i] = sdot4_i8(xv.w, g0.w, ag0[i]);
                    au0[i] = sdot4_i8(xv.x, u0.x, au0[i]);
                    au0[i] = sdot4_i8(xv.y, u0.y, au0[i]);
                    au0[i] = sdot4_i8(xv.z, u0.z, au0[i]);
                    au0[i] = sdot4_i8(xv.w, u0.w, au0[i]);
                    ag1[i] = sdot4_i8(xv.x, g1.x, ag1[i]);
                    ag1[i] = sdot4_i8(xv.y, g1.y, ag1[i]);
                    ag1[i] = sdot4_i8(xv.z, g1.z, ag1[i]);
                    ag1[i] = sdot4_i8(xv.w, g1.w, ag1[i]);
                    au1[i] = sdot4_i8(xv.x, u1.x, au1[i]);
                    au1[i] = sdot4_i8(xv.y, u1.y, au1[i]);
                    au1[i] = sdot4_i8(xv.z, u1.z, au1[i]);
                    au1[i] = sdot4_i8(xv.w, u1.w, au1[i]);
                }
            }
            __syncthreads();
        }

        for (int i = 0; i < cnt; ++i) {
            int32_t sg0 = wave64_sum_i32(ag0[i]);
            int32_t su0 = wave64_sum_i32(au0[i]);
            int32_t sg1 = wave64_sum_i32(ag1[i]);
            int32_t su1 = wave64_sum_i32(au1[i]);
            if (lane == 0) {
                const int sl = s_slots[i];
                const float sa = a_scale[s_ms[i]];
                const float gv0 = (float)sg0 * sa * swg0;
                const float uv0 = (float)su0 * sa * swu0;
                const float gv1 = (float)sg1 * sa * swg1;
                const float uv1 = (float)su1 * sa * swu1;
                mid_out[(int64_t)sl * inter + r0] = (gv0 / (1.0f + __expf(-gv0))) * uv0;
                mid_out[(int64_t)sl * inter + r1] = (gv1 / (1.0f + __expf(-gv1))) * uv1;
            }
        }
        __syncthreads();
    }
}

// Kernel 3: Quantize mid_out[total_slots, 512] -> mid_q[total_slots, 512]
__global__ void quant_mid_512_v3_kernel(
    const float* __restrict__ mid_in,
    int8_t* __restrict__ mid_q,
    float*  __restrict__ mid_scale,
    int inter
) {
    const int slot = blockIdx.x;
    const int lane = threadIdx.x;
    const float* src = mid_in + (int64_t)slot * inter;
    int8_t* dst = mid_q + (int64_t)slot * inter;

    const float4 v0 = *reinterpret_cast<const float4*>(src + lane * 8);
    const float4 v1 = *reinterpret_cast<const float4*>(src + lane * 8 + 4);
    float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    amax = wave64_max_f32(amax);
    const float denom = fmaxf(amax, 1e-8f);
    const float scale = denom * (1.0f / 127.0f);
    const float inv_s = 127.0f / denom;
    if (lane == 0) mid_scale[slot] = scale;

    auto q8 = [inv_s](float v) -> int8_t {
        float q = rintf(v * inv_s);
        q = fminf(fmaxf(q, -127.0f), 127.0f);
        return (int8_t)((int)q);
    };
    int8_t out_b[8] = { q8(v0.x), q8(v0.y), q8(v0.z), q8(v0.w), q8(v1.x), q8(v1.y), q8(v1.z), q8(v1.w) };
    *reinterpret_cast<int2*>(dst + lane * 8) = *reinterpret_cast<const int2*>(out_b);
}

// Kernel 4: Expert-Grouped w2 with 4 rows per warp (16 rows per block -> grid.x = 128, 4x fewer blocks!)
// AND LDS-shared mid_q across all 4 warps!
// Grid: (H / 16 = 128, total_slots), Block: (256 = 4 warps)
__global__ void moe_w2_v3_kernel(
    const int8_t*  __restrict__ mid_q,
    const float*   __restrict__ mid_scale,
    const int8_t*  __restrict__ w2,
    const float*   __restrict__ w2_scale,
    const float*   __restrict__ topk_weights,
    const int32_t* __restrict__ unique_e,
    const int32_t* __restrict__ group_start,
    const int32_t* __restrict__ group_len,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ num_unique,
    float* __restrict__ out_f32,
    int H, int inter, int topk
) {
    const int g = blockIdx.y;
    if (g >= num_unique[0]) return;

    const int tid     = threadIdx.x;
    const int warp_id = tid >> 6;
    const int lane    = tid & 63;
    const int h_base  = blockIdx.x * 16 + warp_id * 4;

    const int eid   = unique_e[g];
    const int start = group_start[g];
    const int len   = group_len[g];

    const int64_t w_base = ((int64_t)eid * H + h_base) * inter + (lane << 3);
    const int2 w0 = *reinterpret_cast<const int2*>(w2 + w_base);
    const int2 w1 = *reinterpret_cast<const int2*>(w2 + w_base + inter);
    const int2 w2v = *reinterpret_cast<const int2*>(w2 + w_base + 2 * inter);
    const int2 w3 = *reinterpret_cast<const int2*>(w2 + w_base + 3 * inter);
    const float sw0 = w2_scale[(int64_t)eid * H + h_base];
    const float sw1 = w2_scale[(int64_t)eid * H + h_base + 1];
    const float sw2 = w2_scale[(int64_t)eid * H + h_base + 2];
    const float sw3 = w2_scale[(int64_t)eid * H + h_base + 3];

    // LDS for up to 8 slots x 512B = 4 KB!
    __shared__ int2 s_m[8][64];
    __shared__ float s_sc[8];
    __shared__ int s_tok[8];

    for (int base = 0; base < len; base += 8) {
        const int cnt = (len - base < 8) ? (len - base) : 8;
        if (tid < cnt) {
            int sl = sorted_slots[start + base + tid];
            s_tok[tid] = sl / topk;
            s_sc[tid]  = mid_scale[sl] * topk_weights[sl];
        }
        const int total_i2 = cnt * 64;
        for (int idx = tid; idx < total_i2; idx += 256) {
            int ti = idx >> 6;
            int col = idx & 63;
            int sl = sorted_slots[start + base + ti];
            s_m[ti][col] = reinterpret_cast<const int2*>(mid_q + (int64_t)sl * inter)[col];
        }
        __syncthreads();

        for (int i = 0; i < cnt; ++i) {
            const int2 xv = s_m[i][lane];
            int32_t a0 = wave64_sum_i32(sdot4_i8(xv.y, w0.y, sdot4_i8(xv.x, w0.x, 0)));
            int32_t a1 = wave64_sum_i32(sdot4_i8(xv.y, w1.y, sdot4_i8(xv.x, w1.x, 0)));
            int32_t a2 = wave64_sum_i32(sdot4_i8(xv.y, w2v.y, sdot4_i8(xv.x, w2v.x, 0)));
            int32_t a3 = wave64_sum_i32(sdot4_i8(xv.y, w3.y, sdot4_i8(xv.x, w3.x, 0)));
            if (lane == 0) {
                const int m = s_tok[i];
                const float sc = s_sc[i];
                float* dst = out_f32 + (int64_t)m * H + h_base;
                atomicAdd(dst,     (float)a0 * sc * sw0);
                atomicAdd(dst + 1, (float)a1 * sc * sw1);
                atomicAdd(dst + 2, (float)a2 * sc * sw2);
                atomicAdd(dst + 3, (float)a3 * sc * sw3);
            }
        }
        __syncthreads();
    }
}

__global__ void cast_f32_to_bf16_v3_kernel(const float* __restrict__ in, hip_bfloat16* __restrict__ out, int N) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < N) out[i] = hip_bfloat16(in[i]);
}

torch::Tensor gfx928_int8_moe_v3_forward(
    torch::Tensor x,
    torch::Tensor w13,
    torch::Tensor w13_scale,
    torch::Tensor w2,
    torch::Tensor w2_scale,
    torch::Tensor topk_ids,
    torch::Tensor topk_weights
) {
    const int M = x.size(0);
    const int K = x.size(1);
    const int inter = w2.size(2);
    const int topk = topk_ids.size(1);
    const int total_slots = M * topk;

    auto x_c = x.is_contiguous() ? x : x.contiguous();
    auto ids_c = (topk_ids.scalar_type() == torch::kInt32 && topk_ids.is_contiguous())
                     ? topk_ids : topk_ids.to(torch::kInt32).contiguous();
    auto wts_c = (topk_weights.scalar_type() == torch::kFloat32 && topk_weights.is_contiguous())
                     ? topk_weights : topk_weights.to(torch::kFloat32).contiguous();
    auto w13s_c = (w13_scale.scalar_type() == torch::kFloat32 && w13_scale.is_contiguous())
                     ? w13_scale : w13_scale.to(torch::kFloat32).contiguous();
    auto w2s_c  = (w2_scale.scalar_type() == torch::kFloat32 && w2_scale.is_contiguous())
                     ? w2_scale : w2_scale.to(torch::kFloat32).contiguous();

    auto i8_opts  = x.options().dtype(torch::kInt8);
    auto f32_opts = x.options().dtype(torch::kFloat32);
    auto i32_opts = x.options().dtype(torch::kInt32);

    auto a_q       = torch::empty({M, K}, i8_opts);
    auto a_scale   = torch::empty({M}, f32_opts);
    auto mid_out   = torch::empty({total_slots, inter}, f32_opts);
    auto mid_q     = torch::empty({total_slots, inter}, i8_opts);
    auto mid_scale = torch::empty({total_slots}, f32_opts);
    auto unique_e     = torch::empty({total_slots}, i32_opts);
    auto group_start  = torch::empty({total_slots}, i32_opts);
    auto group_len    = torch::empty({total_slots}, i32_opts);
    auto sorted_slots = torch::empty({total_slots}, i32_opts);
    auto num_unique   = torch::empty({1}, i32_opts);
    auto out_f32      = torch::empty({M, K}, f32_opts); // zeroed inside quant_x_and_zero_out!
    auto out_bf16     = torch::empty({M, K}, x.options());

    hipStream_t stream = (hipStream_t)c10::hip::getCurrentHIPStream().stream();

    hipLaunchKernelGGL(quant_x_and_zero_out_2048_kernel, dim3(M), dim3(64), 0, stream,
        reinterpret_cast<const hip_bfloat16*>(x_c.data_ptr()), a_q.data_ptr<int8_t>(),
        a_scale.data_ptr<float>(), out_f32.data_ptr<float>(), K);

    hipLaunchKernelGGL(bucket_experts_256_v3_kernel, dim3(1), dim3(256), 0, stream,
        ids_c.data_ptr<int32_t>(), unique_e.data_ptr<int32_t>(), group_start.data_ptr<int32_t>(),
        group_len.data_ptr<int32_t>(), sorted_slots.data_ptr<int32_t>(), num_unique.data_ptr<int32_t>(), total_slots);

    // Cap grid_y at min(total_slots, 256) since E=256!
    const int max_g = (total_slots < 256) ? total_slots : 256;

    hipLaunchKernelGGL(moe_w13_v3_kernel, dim3(inter / 8, max_g), dim3(256), 0, stream,
        a_q.data_ptr<int8_t>(), a_scale.data_ptr<float>(),
        w13.data_ptr<int8_t>(), w13s_c.data_ptr<float>(),
        unique_e.data_ptr<int32_t>(), group_start.data_ptr<int32_t>(), group_len.data_ptr<int32_t>(),
        sorted_slots.data_ptr<int32_t>(), num_unique.data_ptr<int32_t>(),
        mid_out.data_ptr<float>(), K, inter, topk);

    hipLaunchKernelGGL(quant_mid_512_v3_kernel, dim3(total_slots), dim3(64), 0, stream,
        mid_out.data_ptr<float>(), mid_q.data_ptr<int8_t>(), mid_scale.data_ptr<float>(), inter);

    hipLaunchKernelGGL(moe_w2_v3_kernel, dim3(K / 16, max_g), dim3(256), 0, stream,
        mid_q.data_ptr<int8_t>(), mid_scale.data_ptr<float>(),
        w2.data_ptr<int8_t>(), w2s_c.data_ptr<float>(), wts_c.data_ptr<float>(),
        unique_e.data_ptr<int32_t>(), group_start.data_ptr<int32_t>(), group_len.data_ptr<int32_t>(),
        sorted_slots.data_ptr<int32_t>(), num_unique.data_ptr<int32_t>(),
        out_f32.data_ptr<float>(), K, inter, topk);

    const int N_out = M * K;
    hipLaunchKernelGGL(cast_f32_to_bf16_v3_kernel, dim3((N_out + 255) / 256), dim3(256), 0, stream,
        out_f32.data_ptr<float>(), reinterpret_cast<hip_bfloat16*>(out_bf16.data_ptr()), N_out);

    return out_bf16;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward_bf16", &gfx928_int8_moe_v3_forward, "K100AI gfx928 MoE v3 (LDS a_q + 8-tok reuse + 4-row/warp w2)");
}
