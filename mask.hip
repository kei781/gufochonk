#include <hip/hip_runtime.h>
#include <cstdint>

namespace nano {
// The mask is an input of the scheduled graph on ROCm0. Write the half bits
// directly, including the unused columns at the right of each padded row.
__global__ void causal_mask_kernel(uint16_t *dst, int window, int start) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (col < window)
        dst[size_t(row)*window + col] = col <= start + row ? 0 : 0xfc00;
}

const char *fill_device_mask(void *dst, int window, int rows, int start) {
    auto status = hipSetDevice(0);
    if (status != hipSuccess) return hipGetErrorString(status);
    hipLaunchKernelGGL(causal_mask_kernel, dim3((window+255)/256, rows), dim3(256),
                       0, hipStreamPerThread, static_cast<uint16_t *>(dst), window, start);
    status = hipGetLastError();
    // GGML uses its own stream. Finish this input before handing over the graph.
    if (status == hipSuccess) status = hipStreamSynchronize(hipStreamPerThread);
    return status == hipSuccess ? nullptr : hipGetErrorString(status);
}
}
