#pragma once

// Dynamic loader for CUDA Runtime API symbols used by RuskInfer's C++ extensions
// (`_pinned_tensor` and `_cpu_moe`) on Linux CUDA.
//
// Why this exists:
//   Linking directly against `libcudart.so.N` pins a wheel to a single CUDA major
//   (e.g. `cu130` wheels fail to import under `torch+cu126` on WSL2 drivers r550-r575).
//   Resolving the symbols from the `libcudart.so.*` PyTorch already loaded in the
//   process lets a single PyPI wheel work seamlessly on both CUDA 12.x and CUDA 13.x.
//
// Note on RTLD_LOCAL:
//   Python loads extension modules (including torch's libtorch_cuda.so / libcudart.so.*)
//   with RTLD_LOCAL, so `dlsym(RTLD_DEFAULT, ...)` alone does not see them. We scan
//   already-loaded objects with `dl_iterate_phdr` and re-open the matching handle with
//   RTLD_NOLOAD before falling back to explicit soname lookups.

#if defined(FREETOKEN_DYN_CUDART) && !defined(__HIP_PLATFORM_AMD__) && !defined(USE_ROCM) && !defined(_WIN32)

#include <cstddef>
#include <cstring>
#include <dlfcn.h>
#include <link.h>
#include <stdexcept>
#include <string>

using cudaError_t = int;
using cudaStream_t = void*;
using cudaHostFn_t = void (*)(void*);

#ifndef CUDART_CB
#define CUDART_CB
#endif

static constexpr cudaError_t cudaSuccess = 0;

static constexpr unsigned int cudaHostAllocPortable = 0x01;
static constexpr unsigned int cudaHostAllocMapped = 0x02;
static constexpr unsigned int cudaHostRegisterPortable = 0x01;
static constexpr unsigned int cudaHostRegisterMapped = 0x02;

static constexpr int cudaDevAttrUnifiedAddressing = 41;
static constexpr int cudaDevAttrCanUseHostPointerForRegisteredMem = 91;

namespace freetoken::cudart_dyn {

struct DlSearchCtx {
  void* handle = nullptr;
};

inline bool is_libcudart_path(const char* path) {
  if (path == nullptr || path[0] == '\0') return false;
  const char* slash = std::strrchr(path, '/');
  const char* base = slash ? (slash + 1) : path;
  return std::strncmp(base, "libcudart.so", 12) == 0;
}

inline int find_loaded_cudart_cb(struct dl_phdr_info* info, size_t /*size*/, void* data) {
  auto* ctx = static_cast<DlSearchCtx*>(data);
  if (is_libcudart_path(info->dlpi_name)) {
    void* h = dlopen(info->dlpi_name, RTLD_LAZY | RTLD_NOLOAD | RTLD_LOCAL);
    if (h != nullptr) {
      ctx->handle = h;
      return 1;
    }
  }
  return 0;
}

inline void* cudart_handle() {
  static void* handle = []() -> void* {
    // 1. Scan already-loaded shared objects (handles RTLD_LOCAL torch/nvidia wheels).
    DlSearchCtx ctx;
    dl_iterate_phdr(find_loaded_cudart_cb, &ctx);
    if (ctx.handle != nullptr) return ctx.handle;

    // 2. Try NOLOAD by known sonames (already mapped by another loader).
    for (const char* name : {"libcudart.so.13", "libcudart.so.12", "libcudart.so.14", "libcudart.so"}) {
      if (void* h = dlopen(name, RTLD_LAZY | RTLD_NOLOAD | RTLD_LOCAL)) {
        return h;
      }
    }

    // 3. Check RTLD_DEFAULT (in case the host process linked libcudart globally).
    if (dlsym(RTLD_DEFAULT, "cudaGetErrorString") != nullptr) {
      return RTLD_DEFAULT;
    }

    // 4. Final fallback: load by major soname if available on library search path.
    for (const char* name : {"libcudart.so.13", "libcudart.so.12"}) {
      if (void* h = dlopen(name, RTLD_LAZY | RTLD_LOCAL)) {
        return h;
      }
    }
    return nullptr;
  }();
  return handle;
}

template <typename Fn>
inline Fn resolve_symbol(const char* name) {
  void* h = cudart_handle();
  if (h == nullptr) {
    throw std::runtime_error(
        std::string("Failed to resolve CUDA runtime symbol ") + name +
        "; ensure a CUDA build of PyTorch is imported");
  }
  void* sym = dlsym(h, name);
  if (sym == nullptr) {
    throw std::runtime_error(
        std::string("Failed to resolve CUDA runtime symbol ") + name +
        "; ensure a CUDA build of PyTorch is imported");
  }
  return reinterpret_cast<Fn>(sym);
}

template <typename Fn>
inline Fn try_resolve_symbol(const char* name) {
  void* h = cudart_handle();
  if (h == nullptr) return nullptr;
  return reinterpret_cast<Fn>(dlsym(h, name));
}

}  // namespace freetoken::cudart_dyn

inline cudaError_t cudaMallocHost(void** ptr, size_t size) {
  using Fn = cudaError_t (*)(void**, size_t);
  static Fn fn = freetoken::cudart_dyn::resolve_symbol<Fn>("cudaMallocHost");
  return fn(ptr, size);
}

inline cudaError_t cudaHostAlloc(void** pHost, size_t size, unsigned int flags) {
  using Fn = cudaError_t (*)(void**, size_t, unsigned int);
  static Fn fn = freetoken::cudart_dyn::resolve_symbol<Fn>("cudaHostAlloc");
  return fn(pHost, size, flags);
}

inline cudaError_t cudaFreeHost(void* ptr) {
  using Fn = cudaError_t (*)(void*);
  static Fn fn = freetoken::cudart_dyn::resolve_symbol<Fn>("cudaFreeHost");
  return fn(ptr);
}

inline cudaError_t cudaHostRegister(void* ptr, size_t size, unsigned int flags) {
  using Fn = cudaError_t (*)(void*, size_t, unsigned int);
  static Fn fn = freetoken::cudart_dyn::resolve_symbol<Fn>("cudaHostRegister");
  return fn(ptr, size, flags);
}

inline cudaError_t cudaHostUnregister(void* ptr) {
  using Fn = cudaError_t (*)(void*);
  static Fn fn = freetoken::cudart_dyn::resolve_symbol<Fn>("cudaHostUnregister");
  return fn(ptr);
}

inline cudaError_t cudaHostGetDevicePointer(void** pDevice, void* pHost, unsigned int flags) {
  using Fn = cudaError_t (*)(void**, void*, unsigned int);
  static Fn fn = freetoken::cudart_dyn::resolve_symbol<Fn>("cudaHostGetDevicePointer");
  return fn(pDevice, pHost, flags);
}

inline cudaError_t cudaGetDevice(int* device) {
  using Fn = cudaError_t (*)(int*);
  static Fn fn = freetoken::cudart_dyn::resolve_symbol<Fn>("cudaGetDevice");
  return fn(device);
}

inline cudaError_t cudaDeviceGetAttribute(int* value, int attr, int device) {
  using Fn = cudaError_t (*)(int*, int, int);
  static Fn fn = freetoken::cudart_dyn::resolve_symbol<Fn>("cudaDeviceGetAttribute");
  return fn(value, attr, device);
}

inline cudaError_t cudaDriverGetVersion(int* driverVersion) {
  using Fn = cudaError_t (*)(int*);
  static Fn fn = freetoken::cudart_dyn::resolve_symbol<Fn>("cudaDriverGetVersion");
  return fn(driverVersion);
}

inline cudaError_t cudaGetLastError() {
  using Fn = cudaError_t (*)();
  static Fn fn = freetoken::cudart_dyn::resolve_symbol<Fn>("cudaGetLastError");
  return fn();
}

inline const char* cudaGetErrorString(cudaError_t error) {
  using Fn = const char* (*)(cudaError_t);
  static Fn fn = freetoken::cudart_dyn::try_resolve_symbol<Fn>("cudaGetErrorString");
  if (fn == nullptr) {
    return "CUDA runtime library (libcudart) not loaded";
  }
  return fn(error);
}

inline cudaError_t cudaMalloc(void** devPtr, size_t size) {
  using Fn = cudaError_t (*)(void**, size_t);
  static Fn fn = freetoken::cudart_dyn::resolve_symbol<Fn>("cudaMalloc");
  return fn(devPtr, size);
}

inline cudaError_t cudaFree(void* devPtr) {
  using Fn = cudaError_t (*)(void*);
  static Fn fn = freetoken::cudart_dyn::resolve_symbol<Fn>("cudaFree");
  return fn(devPtr);
}

inline cudaError_t cudaMemset(void* devPtr, int value, size_t count) {
  using Fn = cudaError_t (*)(void*, int, size_t);
  static Fn fn = freetoken::cudart_dyn::resolve_symbol<Fn>("cudaMemset");
  return fn(devPtr, value, count);
}

inline cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
  using Fn = cudaError_t (*)(cudaStream_t);
  static Fn fn = freetoken::cudart_dyn::resolve_symbol<Fn>("cudaStreamSynchronize");
  return fn(stream);
}

inline cudaError_t cudaLaunchHostFunc(cudaStream_t stream, cudaHostFn_t fn, void* userData) {
  using Fn = cudaError_t (*)(cudaStream_t, cudaHostFn_t, void*);
  static Fn sym = freetoken::cudart_dyn::resolve_symbol<Fn>("cudaLaunchHostFunc");
  return sym(stream, fn, userData);
}

#endif  // FREETOKEN_DYN_CUDART
