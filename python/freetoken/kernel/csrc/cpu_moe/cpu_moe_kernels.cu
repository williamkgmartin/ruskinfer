// Device kernels for `_cpu_moe` (locked fetch + GPU<->CPU kernel IO).
// Compiled to PTX (-arch=compute_75) and loaded at runtime via the CUDA driver API
// (`libcuda.so.1`) on Linux CUDA so `_cpu_moe.so` has zero `libcudart.so.N` NEEDED entries.

#include <cstdint>

__device__ inline int64_t ft_clamp_rows(const int64_t* num_indices, int max_rows) {
  const int64_t n = *num_indices;
  return n < 0 ? 0 : (n > max_rows ? max_rows : n);
}

__device__ inline float ft_bf16_bits_to_float(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

// Round to nearest even, the same rounding as a torch bf16 add.
__device__ inline uint16_t ft_float_to_bf16_bits(float f) {
  const uint32_t u = __float_as_uint(f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// Locked-layer fetch publish kernel: writes min(*num_indices, max_rows) and that many src rows
// into mapped meta, then done = 0 and ready = task. Empty step writes done = 1 and rings nothing.
extern "C" __global__ void ft_locked_publish_kernel(const int64_t* num_indices, const int32_t* src_indices, int max_rows,
                                                    int64_t* meta_count, int32_t* meta_rows, volatile int64_t* ready,
                                                    volatile int64_t* done, int64_t task) {
  const int64_t n = ft_clamp_rows(num_indices, max_rows);
  if (n == 0) {
    if (threadIdx.x == 0) {
      *done = 1;
      __threadfence_system();
    }
    return;
  }
  for (int64_t i = threadIdx.x; i < n; i += blockDim.x) meta_rows[i] = src_indices[i];
  if (threadIdx.x == 0) *meta_count = n;
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    *done = 0;
    __threadfence_system();
    *ready = task;
    __threadfence_system();
  }
}

// CPU MoE kernel IO publish kernel: copies x/ids/w into IO rows, then done = 0 and ready = task.
// A step without a CPU route writes done = 1 and rings nothing.
extern "C" __global__ void ft_cpu_moe_publish_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ ids,
                                                     const float* __restrict__ w, int64_t n_x, int64_t n_ids, uint16_t* io_x,
                                                     int32_t* io_ids, float* io_w, volatile int64_t* ready,
                                                     volatile int64_t* done, int64_t task, int32_t* has_cpu) {
  __shared__ int any;
  if (threadIdx.x == 0) any = 0;
  __syncthreads();
  for (int64_t i = threadIdx.x; i < n_ids; i += blockDim.x)
    if (ids[i] >= 0) any = 1;
  __syncthreads();
  if (!any) {
    if (threadIdx.x == 0) {
      *has_cpu = 0;
      *done = 1;
      __threadfence_system();
    }
    return;
  }
  const bool vec = (reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(io_x)) % 16 == 0 && n_x % 8 == 0;
  if (vec) {
    for (int64_t i = threadIdx.x; i < n_x / 8; i += blockDim.x)
      reinterpret_cast<uint4*>(io_x)[i] = reinterpret_cast<const uint4*>(x)[i];
  } else {
    for (int64_t i = threadIdx.x; i < n_x; i += blockDim.x) io_x[i] = x[i];
  }
  for (int64_t i = threadIdx.x; i < n_ids; i += blockDim.x) {
    io_ids[i] = ids[i];
    io_w[i] = w[i];
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    *has_cpu = 1;
    *done = 0;
    __threadfence_system();
    *ready = task;
    __threadfence_system();
  }
}

// out = CPU rows, or out += CPU rows with accumulate != 0; a step publish skipped contributes zeros.
// io_y is volatile: the same host rows hold a new step on every call.
extern "C" __global__ void ft_cpu_moe_combine_kernel(uint16_t* out, const volatile uint16_t* io_y, const int32_t* has_cpu,
                                                     int64_t n, int accumulate) {
  const bool on = *has_cpu != 0;
  if (accumulate && !on) return;
  for (int64_t i = blockIdx.x * static_cast<int64_t>(blockDim.x) + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    float v = accumulate ? ft_bf16_bits_to_float(out[i]) : 0.0f;
    if (on) v += ft_bf16_bits_to_float(io_y[i]);
    out[i] = ft_float_to_bf16_bits(v);
  }
}
