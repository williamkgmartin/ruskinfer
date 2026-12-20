// PTX + CUDA Driver API launcher for `_cpu_moe`'s 3 tiny handshake kernels on Linux CUDA.
//
// Compiled as plain C++ with -DFREETOKEN_DYN_CUDART (no nvcc host wrapper, no libcudart.so.N
// NEEDED entry). Kernels are compiled to forward-compatible `compute_75` PTX at build time,
// embedded in `cpu_moe_ptx_embedded.h`, loaded once per device via `libcuda.so.1`, and launched
// with `cuLaunchKernel` (which is natively CUDA-graph capturable).

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>

#include <freetoken/hip_compat.h>

#include "cpu_moe_ptx_embedded.h"
#include "gpu_sync_io.h"
#include "locked_fetch_io.h"

namespace freetoken::cpu_moe {
namespace {

using CUresult = int;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUjit_option = int;

static constexpr CUresult kCudaSuccess = 0;
static constexpr CUjit_option kCuJitErrorLogBuffer = 5;
static constexpr CUjit_option kCuJitErrorLogBufferSizeBytes = 6;

using cuModuleLoadDataEx_fn = CUresult (*)(CUmodule*, const void*, unsigned int, CUjit_option*, void**);
using cuModuleGetFunction_fn = CUresult (*)(CUfunction*, CUmodule, const char*);
using cuLaunchKernel_fn = CUresult (*)(CUfunction, unsigned int, unsigned int, unsigned int, unsigned int, unsigned int,
                                       unsigned int, unsigned int, CUstream, void**, void**);
using cuGetErrorString_fn = CUresult (*)(CUresult, const char**);

struct DriverApi {
  cuModuleLoadDataEx_fn module_load_data_ex = nullptr;
  cuModuleGetFunction_fn module_get_function = nullptr;
  cuLaunchKernel_fn launch_kernel = nullptr;
  cuGetErrorString_fn get_error_string = nullptr;
};

static const DriverApi& driver_api() {
  static const DriverApi api = []() -> DriverApi {
    void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (h == nullptr) h = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
    if (h == nullptr) {
      throw std::runtime_error("CPU MoE PTX loader: could not open libcuda.so.1");
    }
    DriverApi a;
    a.module_load_data_ex = reinterpret_cast<cuModuleLoadDataEx_fn>(dlsym(h, "cuModuleLoadDataEx"));
    a.module_get_function = reinterpret_cast<cuModuleGetFunction_fn>(dlsym(h, "cuModuleGetFunction"));
    a.launch_kernel = reinterpret_cast<cuLaunchKernel_fn>(dlsym(h, "cuLaunchKernel"));
    a.get_error_string = reinterpret_cast<cuGetErrorString_fn>(dlsym(h, "cuGetErrorString"));
    if (!a.module_load_data_ex || !a.module_get_function || !a.launch_kernel) {
      throw std::runtime_error("CPU MoE PTX loader: missing required CUDA driver symbols in libcuda.so.1");
    }
    return a;
  }();
  return api;
}

static std::string cu_error_str(CUresult rc) {
  const auto& api = driver_api();
  if (api.get_error_string) {
    const char* msg = nullptr;
    if (api.get_error_string(rc, &msg) == kCudaSuccess && msg != nullptr) {
      return std::string(msg) + " (CUresult=" + std::to_string(rc) + ")";
    }
  }
  return "CUresult=" + std::to_string(rc);
}

struct DeviceKernels {
  CUmodule mod = nullptr;
  CUfunction locked_publish = nullptr;
  CUfunction publish = nullptr;
  CUfunction combine = nullptr;
};

static std::mutex g_kernels_mtx;
static std::unordered_map<int, DeviceKernels> g_kernels_by_dev;

// Must NOT be called during CUDA graph capture. Eagerly called in KernelIo::KernelIo,
// KernelIo::probe, and LockedFetch::LockedFetch before any capture begins.
static const DeviceKernels& ensure_kernels_loaded() {
  // Ensure PyTorch's primary CUDA context is active on this thread/device.
  const cudaError_t init_rc = cudaFree(nullptr);
  if (init_rc != cudaSuccess) {
    throw std::runtime_error(std::string("CPU MoE PTX loader: cudaFree(nullptr) failed: ") + cudaGetErrorString(init_rc));
  }
  int dev = 0;
  const cudaError_t dev_rc = cudaGetDevice(&dev);
  if (dev_rc != cudaSuccess) {
    throw std::runtime_error(std::string("CPU MoE PTX loader: cudaGetDevice failed: ") + cudaGetErrorString(dev_rc));
  }

  std::lock_guard<std::mutex> lk(g_kernels_mtx);
  auto it = g_kernels_by_dev.find(dev);
  if (it != g_kernels_by_dev.end()) return it->second;

  const auto& api = driver_api();
  char err_buf[4096];
  std::memset(err_buf, 0, sizeof(err_buf));
  CUjit_option opts[2] = {kCuJitErrorLogBuffer, kCuJitErrorLogBufferSizeBytes};
  void* opt_vals[2] = {err_buf, reinterpret_cast<void*>(static_cast<uintptr_t>(sizeof(err_buf)))};

  DeviceKernels dk;
  const CUresult load_rc = api.module_load_data_ex(&dk.mod, kCpuMoeKernelsPtx, 2, opts, opt_vals);
  if (load_rc != kCudaSuccess) {
    std::string detail = cu_error_str(load_rc);
    if (err_buf[0] != '\0') detail += std::string(": ") + err_buf;
    throw std::runtime_error("CPU MoE PTX loader: cuModuleLoadDataEx failed: " + detail);
  }

  auto get_fn = [&](const char* name) -> CUfunction {
    CUfunction fn = nullptr;
    const CUresult rc = api.module_get_function(&fn, dk.mod, name);
    if (rc != kCudaSuccess) {
      throw std::runtime_error(std::string("CPU MoE PTX loader: cuModuleGetFunction(") + name + ") failed: " + cu_error_str(rc));
    }
    return fn;
  };
  dk.locked_publish = get_fn("ft_locked_publish_kernel");
  dk.publish = get_fn("ft_cpu_moe_publish_kernel");
  dk.combine = get_fn("ft_cpu_moe_combine_kernel");

  return g_kernels_by_dev.emplace(dev, dk).first->second;
}

static const DeviceKernels& get_kernels_for_current_device() {
  int dev = 0;
  const cudaError_t dev_rc = cudaGetDevice(&dev);
  if (dev_rc != cudaSuccess) {
    throw std::runtime_error(std::string("CPU MoE PTX loader: cudaGetDevice failed: ") + cudaGetErrorString(dev_rc));
  }
  {
    std::lock_guard<std::mutex> lk(g_kernels_mtx);
    auto it = g_kernels_by_dev.find(dev);
    if (it != g_kernels_by_dev.end()) return it->second;
  }
  return ensure_kernels_loaded();
}

static CUresult launch_locked_publish(CUfunction fn, cudaStream_t stream, const int64_t* num_indices,
                                      const int32_t* src_indices, int max_rows, int64_t* meta_count, int32_t* meta_rows,
                                      volatile int64_t* ready, volatile int64_t* done, int64_t task) {
  void* args[] = {&num_indices, &src_indices, &max_rows, &meta_count, &meta_rows, &ready, &done, &task};
  return driver_api().launch_kernel(fn, 1, 1, 1, 256, 1, 1, 0, stream, args, nullptr);
}

static CUresult launch_publish(CUfunction fn, cudaStream_t stream, const uint16_t* x, const int32_t* ids, const float* w,
                               int64_t n_x, int64_t n_ids, uint16_t* io_x, int32_t* io_ids, float* io_w,
                               volatile int64_t* ready, volatile int64_t* done, int64_t task, int32_t* has_cpu) {
  void* args[] = {&x, &ids, &w, &n_x, &n_ids, &io_x, &io_ids, &io_w, &ready, &done, &task, &has_cpu};
  return driver_api().launch_kernel(fn, 1, 1, 1, 256, 1, 1, 0, stream, args, nullptr);
}

static CUresult launch_combine(CUfunction fn, cudaStream_t stream, uint16_t* out, const uint16_t* io_y, const int32_t* has_cpu,
                               int64_t n, int accumulate) {
  if (n == 0) return kCudaSuccess;
  const auto blocks = static_cast<unsigned int>(std::min<int64_t>((n + 255) / 256, 1024));
  void* args[] = {&out, &io_y, &has_cpu, &n, &accumulate};
  return driver_api().launch_kernel(fn, blocks, 1, 1, 256, 1, 1, 0, stream, args, nullptr);
}

static void check(cudaError_t rc, const char* what) {
  if (rc != cudaSuccess) throw std::runtime_error(std::string("CPU MoE kernel IO: ") + what + ": " + cudaGetErrorString(rc));
}

static void check_cu(CUresult rc, const char* what) {
  if (rc != kCudaSuccess) throw std::runtime_error(std::string("CPU MoE kernel IO: ") + what + ": " + cu_error_str(rc));
}

template <typename T>
static T* device_address(const void* host) {
  void* dev = nullptr;
  check(cudaHostGetDevicePointer(&dev, const_cast<void*>(host), 0), "device address of the IO rows");
  return static_cast<T*>(dev);
}

}  // namespace

void ensure_locked_fetch_kernels_loaded() { (void)ensure_kernels_loaded(); }

void locked_publish(uintptr_t stream, const int64_t* num_indices, const int32_t* src_indices, int max_rows, int64_t* meta_count,
                    int32_t* meta_rows, volatile int64_t* ready, volatile int64_t* done, int64_t task) {
  const auto& dk = get_kernels_for_current_device();
  const CUresult rc = launch_locked_publish(dk.locked_publish, reinterpret_cast<cudaStream_t>(stream), num_indices, src_indices,
                                            max_rows, meta_count, meta_rows, ready, done, task);
  if (rc != kCudaSuccess) {
    throw std::runtime_error("locked fetch: publish launch: " + cu_error_str(rc));
  }
}

KernelIo::KernelIo(uintptr_t ready, uintptr_t done, const void* x, const int32_t* ids, const float* w, const void* y, int hidden,
                   int top_k)
    : ready_(reinterpret_cast<volatile int64_t*>(ready)),
      done_(reinterpret_cast<volatile int64_t*>(done)),
      x_(device_address<uint16_t>(x)),
      ids_(device_address<int32_t>(ids)),
      w_(device_address<float>(w)),
      y_(device_address<const uint16_t>(y)),
      hidden_(hidden),
      top_k_(top_k) {
  (void)ensure_kernels_loaded();
  check(cudaMalloc(reinterpret_cast<void**>(&has_cpu_), sizeof(int32_t)), "has_cpu allocation");
  const cudaError_t rc = cudaMemset(has_cpu_, 0, sizeof(int32_t));
  if (rc != cudaSuccess) {
    (void)cudaFree(has_cpu_);
    check(rc, "has_cpu reset");
  }
}

KernelIo::~KernelIo() { (void)cudaFree(has_cpu_); }

void KernelIo::publish(uintptr_t stream, const void* x, const int32_t* ids, const float* w, int num_tokens, uint64_t task) {
  const auto& dk = get_kernels_for_current_device();
  check_cu(launch_publish(dk.publish, reinterpret_cast<cudaStream_t>(stream), static_cast<const uint16_t*>(x), ids, w,
                          static_cast<int64_t>(num_tokens) * hidden_, static_cast<int64_t>(num_tokens) * top_k_, x_, ids_, w_,
                          ready_, done_, static_cast<int64_t>(task), has_cpu_),
           "publish launch");
}

void KernelIo::combine(uintptr_t stream, void* out, int num_tokens, bool accumulate) {
  const auto& dk = get_kernels_for_current_device();
  check_cu(launch_combine(dk.combine, reinterpret_cast<cudaStream_t>(stream), static_cast<uint16_t*>(out), y_, has_cpu_,
                          static_cast<int64_t>(num_tokens) * hidden_, accumulate ? 1 : 0),
           "combine launch");
}

// A ringing step, its combine and a skipped step on scratch mapped memory, checking every word they write.
std::string KernelIo::probe(uintptr_t stream_handle) {
  const DeviceKernels* dk = nullptr;
  try {
    dk = &ensure_kernels_loaded();
  } catch (const std::exception& exc) {
    return exc.what();
  }
  struct alignas(16) Area {
    int64_t ready, done;
    int32_t has_cpu, pad[3];
    uint16_t x[8], io_x[8], io_y[8], out[8];
    int32_t ids[2], io_ids[2];
    float w[2], io_w[2];
  };
  const auto stream = reinterpret_cast<cudaStream_t>(stream_handle);
  void* host = nullptr;
  void* dev = nullptr;
  if (cudaHostAlloc(&host, sizeof(Area), cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess)
    return "pinned scratch allocation failed";
  std::string reason;
  auto ok = [&](cudaError_t rc, const char* what) {
    if (rc != cudaSuccess && reason.empty()) reason = std::string(what) + ": " + cudaGetErrorString(rc);
    return rc == cudaSuccess;
  };
  auto ok_cu = [&](CUresult rc, const char* what) {
    if (rc != kCudaSuccess && reason.empty()) reason = std::string(what) + ": " + cu_error_str(rc);
    return rc == kCudaSuccess;
  };
  auto fail = [&](const char* why) {
    if (reason.empty()) reason = why;
  };
  if (ok(cudaHostGetDevicePointer(&dev, host, 0), "device address of the scratch")) {
    auto* h = static_cast<Area*>(host);
    auto* d = static_cast<Area*>(dev);
    std::memset(h, 0, sizeof(Area));
    for (int i = 0; i < 8; ++i) {
      h->x[i] = static_cast<uint16_t>(0x3f80 + i);
      h->io_y[i] = 0x3f80;  // 1.0
      h->out[i] = 0x4000;   // 2.0
    }
    h->ids[0] = 3;
    h->ids[1] = -1;
    h->w[0] = 0.25f;
    h->w[1] = 0.75f;
    auto publish = [&] {
      return launch_publish(dk->publish, stream, d->x, d->ids, d->w, 8, 2, d->io_x, d->io_ids, d->io_w, &d->ready, &d->done, 5,
                            &d->has_cpu);
    };

    if (ok_cu(publish(), "publish launch") && ok(cudaStreamSynchronize(stream), "publish")) {
      if (h->ready != 5 || h->done != 0 || h->has_cpu != 1) fail("publish wrote wrong handshake words");
      if (std::memcmp(h->io_x, h->x, sizeof(h->x)) || std::memcmp(h->io_ids, h->ids, sizeof(h->ids)) ||
          std::memcmp(h->io_w, h->w, sizeof(h->w)))
        fail("publish wrote wrong IO rows");
    }
    if (reason.empty() && ok_cu(launch_combine(dk->combine, stream, d->out, d->io_y, &d->has_cpu, 8, 1), "combine launch") &&
        ok(cudaStreamSynchronize(stream), "combine")) {
      for (int i = 0; i < 8; ++i)
        if (h->out[i] != 0x4040) fail("combine returned a wrong sum");  // 3.0
    }
    if (reason.empty()) {
      h->ready = 0;
      h->ids[0] = -1;
      if (ok_cu(publish(), "skip launch") &&
          ok_cu(launch_combine(dk->combine, stream, d->out, d->io_y, &d->has_cpu, 8, 0), "skip combine launch") &&
          ok(cudaStreamSynchronize(stream), "skipped step")) {
        bool zeros = true;
        for (int i = 0; i < 8; ++i) zeros = zeros && h->out[i] == 0;
        if (h->ready != 0 || h->done != 1 || h->has_cpu != 0 || !zeros) fail("a skipped step wrote wrong words");
      }
    }
  }
  (void)cudaFreeHost(host);
  return reason;
}

}  // namespace freetoken::cpu_moe
