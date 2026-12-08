#include <torch/extension.h>
#include <hip/hip_runtime.h>
#include <c10/hip/HIPStream.h>
#include <cstdint>

// Persistent grid-stride kernel: launch exactly 480 blocks (4 blocks/CU on 120 CUs)
// Each block processes contiguous 4KB chunks of (layer, req) sequentially with uint4 (16B) loads/stores,
// completely avoiding 368k-block launch overhead and power-of-2 HBM bank camping.
__global__ void mamba_scatter_fast_kernel(
    const uint8_t* __restrict__ src,
    uint8_t* __restrict__ dst,
    const int32_t* __restrict__ dst_ids,
    const int32_t* __restrict__ step_ids,
    const int32_t* __restrict__ src_ids,
    int64_t vec16_per_entry,
    int64_t src_layer_stride_b,
    int64_t src_req_stride_b,
    int64_t src_step_stride_b,
    int64_t dst_layer_stride_b,
    int64_t dst_req_stride_b,
    int64_t src_req_size,
    int64_t src_step_size,
    int64_t dst_req_size,
    int32_t total_requests,
    int32_t num_layers
) {
    const int32_t total_pairs = total_requests * num_layers;
    // Swizzle: iterate layers inner or outer; 256 threads * 16B = 4KB per iter
    const int32_t tiles_per_entry = (int32_t)((vec16_per_entry + 255) / 256);
    const int64_t total_tiles = (int64_t)total_pairs * tiles_per_entry;

    for (int64_t tile = blockIdx.x; tile < total_tiles; tile += gridDim.x) {
        int32_t pair = (int32_t)(tile / tiles_per_entry);
        int32_t t_idx = (int32_t)(tile - (int64_t)pair * tiles_per_entry);
        int32_t req = pair % total_requests;
        int32_t layer = pair / total_requests;

        int64_t step = (int64_t)step_ids[req];
        if (step < 0 || step >= src_step_size) continue;
        int64_t dst_idx = (int64_t)dst_ids[req];
        int64_t src_idx = (int64_t)src_ids[req];
        if (dst_idx < 0 || dst_idx >= dst_req_size || src_idx < 0 || src_idx >= src_req_size) continue;

        int64_t vec_idx = (int64_t)t_idx * 256 + threadIdx.x;
        if (vec_idx < vec16_per_entry) {
            const uint4* __restrict__ s_ptr = reinterpret_cast<const uint4*>(
                src + (int64_t)layer * src_layer_stride_b + src_idx * src_req_stride_b + step * src_step_stride_b
            );
            uint4* __restrict__ d_ptr = reinterpret_cast<uint4*>(
                dst + (int64_t)layer * dst_layer_stride_b + dst_idx * dst_req_stride_b
            );
            d_ptr[vec_idx] = s_ptr[vec_idx];
        }
    }
}

void mamba_state_scatter_fast(
    torch::Tensor dst,
    torch::Tensor src,
    torch::Tensor dst_ids,
    torch::Tensor step_ids,
    torch::Tensor src_ids
) {
    int32_t total_requests = (int32_t)step_ids.size(0);
    if (total_requests == 0) return;
    int32_t num_layers = (int32_t)dst.size(0);
    int64_t elem_size = dst.element_size();
    int64_t elem_per_entry = dst.numel() / ((int64_t)dst.size(0) * dst.size(1));
    int64_t bytes_per_entry = elem_per_entry * elem_size;
    TORCH_CHECK(bytes_per_entry % 16 == 0, "bytes_per_entry must be 16-byte aligned");
    int64_t vec16_per_entry = bytes_per_entry / 16;

    int32_t tiles_per_entry = (int32_t)((vec16_per_entry + 255) / 256);
    int64_t total_tiles = (int64_t)total_requests * num_layers * tiles_per_entry;
    int32_t grid_x = (int32_t)std::min<int64_t>(total_tiles, 960);

    hipStream_t stream = c10::hip::getCurrentHIPStream().stream();
    mamba_scatter_fast_kernel<<<dim3(grid_x), dim3(256), 0, stream>>>(
        reinterpret_cast<const uint8_t*>(src.data_ptr()),
        reinterpret_cast<uint8_t*>(dst.data_ptr()),
        dst_ids.data_ptr<int32_t>(),
        step_ids.data_ptr<int32_t>(),
        src_ids.data_ptr<int32_t>(),
        vec16_per_entry,
        src.stride(0) * elem_size, src.stride(1) * elem_size, src.stride(2) * elem_size,
        dst.stride(0) * elem_size, dst.stride(1) * elem_size,
        src.size(1), src.size(2), dst.size(1),
        total_requests, num_layers
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mamba_state_scatter_fast", &mamba_state_scatter_fast, "Fast persistent uint4 Mamba state scatter for gfx928");
}
