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

// Quantize BF16 x[M, K=2048] -> INT8 a_q[M, 2048] + a_scale[M]
// R38: Fuse float4 zero-clear of out_f32[M, 2048] to eliminate 40 torch::zeros launches/step
__global__ void quant_x_2048_gfx928_kernel(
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
    float* out_row = out_f32 + (int64_t)m * K;

    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        reinterpret_cast<float4*>(out_row + lane * 32)[i] = z4;
    }

    float vals[32];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        float v = (float)src[lane * 32 + i];
        vals[i] = v;
        amax = fmaxf(amax, fabsf(v));
    }
    amax = wave64_max_f32(amax);
    const float scale = fmaxf(amax, 1e-8f) * (1.0f / 127.0f);
    const float inv_s = 127.0f / fmaxf(amax, 1e-8f);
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

// 1-block (256 threads) deterministic expert bucketer for E=256, total_slots <= 512
__global__ void bucket_experts_256_kernel(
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

// Expert-Grouped w13 + SiLU: reads each unique expert weight ONCE for up to 4 tokens!
__global__ void moe_w13_grouped_gfx928_kernel(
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

    const int warp_id = threadIdx.x >> 6;
    const int lane    = threadIdx.x & 63;
    const int r       = blockIdx.x * 4 + warp_id;
    if (r >= inter) return;

    const int eid   = unique_e[g];
    const int start = group_start[g];
    const int len   = group_len[g];
    const int64_t e_off = (int64_t)eid * (2 * inter) * K;
    const int8_t* wg_ptr = w13 + e_off + (int64_t)r * K;
    const int8_t* wu_ptr = w13 + e_off + (int64_t)(r + inter) * K;
    const int64_t s_off  = (int64_t)eid * (2 * inter);
    const float swg = w13_scale[s_off + r];
    const float swu = w13_scale[s_off + r + inter];
    const int n_steps = K >> 10;

    for (int base = 0; base < len; base += 4) {
        const int cnt = (len - base < 4) ? (len - base) : 4;
        int slots[4], ms[4];
        for (int i = 0; i < cnt; ++i) {
            slots[i] = sorted_slots[start + base + i];
            ms[i]    = slots[i] / topk;
        }
        int32_t ag[4] = {0, 0, 0, 0};
        int32_t au[4] = {0, 0, 0, 0};

        for (int step = 0; step < n_steps; ++step) {
            const int off = (step << 10) + (lane << 4);
            const int4 gv = *reinterpret_cast<const int4*>(wg_ptr + off);
            const int4 uv = *reinterpret_cast<const int4*>(wu_ptr + off);
            for (int i = 0; i < cnt; ++i) {
                const int4 xv = *reinterpret_cast<const int4*>(a_q + (int64_t)ms[i] * K + off);
                ag[i] = sdot4_i8(xv.x, gv.x, ag[i]);
                ag[i] = sdot4_i8(xv.y, gv.y, ag[i]);
                ag[i] = sdot4_i8(xv.z, gv.z, ag[i]);
                ag[i] = sdot4_i8(xv.w, gv.w, ag[i]);
                au[i] = sdot4_i8(xv.x, uv.x, au[i]);
                au[i] = sdot4_i8(xv.y, uv.y, au[i]);
                au[i] = sdot4_i8(xv.z, uv.z, au[i]);
                au[i] = sdot4_i8(xv.w, uv.w, au[i]);
            }
        }
        for (int i = 0; i < cnt; ++i) {
            int32_t sg = wave64_sum_i32(ag[i]);
            int32_t su = wave64_sum_i32(au[i]);
            if (lane == 0) {
                const float sa = a_scale[ms[i]];
                const float gval = (float)sg * sa * swg;
                const float uval = (float)su * sa * swu;
                mid_out[(int64_t)slots[i] * inter + r] = (gval / (1.0f + __expf(-gval))) * uval;
            }
        }
    }
}

__global__ void quant_mid_512_gfx928_kernel(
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
    const float scale = fmaxf(amax, 1e-8f) * (1.0f / 127.0f);
    const float inv_s = 127.0f / fmaxf(amax, 1e-8f);
    if (lane == 0) mid_scale[slot] = scale;

    auto q8 = [inv_s](float v) -> int8_t {
        float q = rintf(v * inv_s);
        q = fminf(fmaxf(q, -127.0f), 127.0f);
        return (int8_t)((int)q);
    };
    int8_t out_b[8] = { q8(v0.x), q8(v0.y), q8(v0.z), q8(v0.w), q8(v1.x), q8(v1.y), q8(v1.z), q8(v1.w) };
    *reinterpret_cast<int2*>(dst + lane * 8) = *reinterpret_cast<const int2*>(out_b);
}

// Expert-Grouped w2: loads w2[eid, h] ONCE from HBM and dots against ALL tokens hitting eid!
__global__ void moe_w2_grouped_gfx928_kernel(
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

    const int warp_id = threadIdx.x >> 6;
    const int lane    = threadIdx.x & 63;
    const int h       = blockIdx.x * 4 + warp_id;
    if (h >= H) return;

    const int eid   = unique_e[g];
    const int start = group_start[g];
    const int len   = group_len[g];
    const int2 wv   = *reinterpret_cast<const int2*>(w2 + ((int64_t)eid * H + h) * inter + (lane << 3));
    const float sw2 = w2_scale[(int64_t)eid * H + h];

    for (int i = 0; i < len; ++i) {
        const int slot = sorted_slots[start + i];
        const int m    = slot / topk;
        const int2 xv  = *reinterpret_cast<const int2*>(mid_q + (int64_t)slot * inter + (lane << 3));
        int32_t acc = sdot4_i8(xv.x, wv.x, 0);
        acc = sdot4_i8(xv.y, wv.y, acc);
        acc = wave64_sum_i32(acc);
        if (lane == 0) {
            const float val = (float)acc * mid_scale[slot] * sw2 * topk_weights[slot];
            atomicAdd(&out_f32[(int64_t)m * H + h], val);
        }
    }
}

__global__ void cast_f32_to_bf16_kernel(const float* __restrict__ in, hip_bfloat16* __restrict__ out, int N) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < N) out[i] = hip_bfloat16(in[i]);
}

torch::Tensor gfx928_int8_moe_v2_forward(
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
    auto out_f32      = torch::empty({M, K}, f32_opts);
    auto out_bf16     = torch::empty({M, K}, x.options());

    hipStream_t stream = (hipStream_t)c10::hip::getCurrentHIPStream().stream();

    hipLaunchKernelGGL(quant_x_2048_gfx928_kernel, dim3(M), dim3(64), 0, stream,
        reinterpret_cast<const hip_bfloat16*>(x_c.data_ptr()), a_q.data_ptr<int8_t>(), a_scale.data_ptr<float>(),
        out_f32.data_ptr<float>(), K);

    hipLaunchKernelGGL(bucket_experts_256_kernel, dim3(1), dim3(256), 0, stream,
        ids_c.data_ptr<int32_t>(), unique_e.data_ptr<int32_t>(), group_start.data_ptr<int32_t>(),
        group_len.data_ptr<int32_t>(), sorted_slots.data_ptr<int32_t>(), num_unique.data_ptr<int32_t>(), total_slots);

    hipLaunchKernelGGL(moe_w13_grouped_gfx928_kernel, dim3((inter + 3) / 4, total_slots), dim3(256), 0, stream,
        a_q.data_ptr<int8_t>(), a_scale.data_ptr<float>(),
        w13.data_ptr<int8_t>(), w13s_c.data_ptr<float>(),
        unique_e.data_ptr<int32_t>(), group_start.data_ptr<int32_t>(), group_len.data_ptr<int32_t>(),
        sorted_slots.data_ptr<int32_t>(), num_unique.data_ptr<int32_t>(),
        mid_out.data_ptr<float>(), K, inter, topk);

    hipLaunchKernelGGL(quant_mid_512_gfx928_kernel, dim3(total_slots), dim3(64), 0, stream,
        mid_out.data_ptr<float>(), mid_q.data_ptr<int8_t>(), mid_scale.data_ptr<float>(), inter);

    hipLaunchKernelGGL(moe_w2_grouped_gfx928_kernel, dim3((K + 3) / 4, total_slots), dim3(256), 0, stream,
        mid_q.data_ptr<int8_t>(), mid_scale.data_ptr<float>(),
        w2.data_ptr<int8_t>(), w2s_c.data_ptr<float>(), wts_c.data_ptr<float>(),
        unique_e.data_ptr<int32_t>(), group_start.data_ptr<int32_t>(), group_len.data_ptr<int32_t>(),
        sorted_slots.data_ptr<int32_t>(), num_unique.data_ptr<int32_t>(),
        out_f32.data_ptr<float>(), K, inter, topk);

    const int N_out = M * K;
    hipLaunchKernelGGL(cast_f32_to_bf16_kernel, dim3((N_out + 255) / 256), dim3(256), 0, stream,
        out_f32.data_ptr<float>(), reinterpret_cast<hip_bfloat16*>(out_bf16.data_ptr()), N_out);

    return out_bf16;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward_bf16", &gfx928_int8_moe_v2_forward, "forward_bf16");
}
