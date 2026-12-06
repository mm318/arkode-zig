/*
 * -----------------------------------------------------------------
 * Vulkan NVECTOR implementation using Kompute and Slang (slangc).
 * NOTE: This backend mirrors the CUDA API but executes on Vulkan.
 * -----------------------------------------------------------------
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <new>
#include <random>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>

#include <kompute/Kompute.hpp>
#include <nvector/nvector_vulkan.h>
#include <sundials/priv/sundials_context_impl.h>
#include <sundials/priv/sundials_errors_impl.h>
#include <sundials/sundials_core.h>
#include <sundials/sundials_errors.h>
#include <sunmemory/sunmemory_vulkan.h>

#include "sundials_vulkan.h"

#define ZERO   SUN_RCONST(0.0)
#define HALF   SUN_RCONST(0.5)
#define ONE    SUN_RCONST(1.0)
#define ONEPT5 SUN_RCONST(1.5)
#define TWO    SUN_RCONST(2.0)

using namespace sundials;
using namespace sundials::vulkan;

// Macros to access vector content
#define NVEC_VULKAN_CONTENT(x) ((N_VectorContent_Vulkan)((x)->content))
#define NVEC_VULKAN_LENGTH(x)  (NVEC_VULKAN_CONTENT(x)->length)

// The shaders, push constant layouts and literals assume double precision.
static_assert(std::is_same_v<sunrealtype, double>,
              "The Vulkan N_Vector requires double precision sunrealtype");

// One compute dispatch. The shader is identified by address: built-in shaders
// are function statics; application kernels are tracked through a weak
// reference, and entries whose kernel was destroyed are dropped before any
// lookup, so a reused address cannot match a stale entry. (Kompute's Algorithm
// keeps its own copy of the SPIR-V.)
struct DispatchStage
{
  const std::vector<uint32_t>* shader = nullptr;
  std::weak_ptr<const std::vector<uint32_t>> kernel;
  bool user_kernel = false;
  std::vector<std::shared_ptr<kp::Memory>> buffers;
  kp::Workgroup groups;
  std::vector<uint8_t> push;
  // Push block size the pipeline was built with. Part of the key: a cached
  // pipeline only accepts push data of that size.
  size_t push_size = 0;
};

// A recorded sequence of dispatches (and an optional download) that is
// replayed when the same shaders, buffers and group counts are used again.
struct CachedDispatch
{
  std::vector<DispatchStage> stages; // push bytes are not part of the key, their size is
  std::vector<std::shared_ptr<kp::Memory>> downloads;
  std::vector<std::shared_ptr<kp::Algorithm>> algorithms;
  std::vector<std::shared_ptr<kp::OpBase>> ops;
  std::shared_ptr<kp::Sequence> sequence;
};

struct PrivateVectorContent_Vulkan
{
  std::vector<CachedDispatch> dispatches;
  std::shared_ptr<kp::Manager> manager; // shared Kompute manager for queues/tensors
  kp::Memory::MemoryTypes tensor_memory_type = kp::Memory::MemoryTypes::eDevice;

  std::variant<sunrealtype*, std::vector<sunrealtype>> host_data = nullptr;
  bool host_needs_update = false; // device is newer and must be copied to host

  std::shared_ptr<kp::Sequence> upload, download;
  std::shared_ptr<kp::Tensor> device_data; // device buffer that backs the vector

  // Device scratch owned by this vector: partial sums of combinations with
  // more than eight inputs, and per-workgroup partial results of reductions.
  std::shared_ptr<kp::Tensor> combination_scratch;
  std::shared_ptr<kp::Tensor> real_partial, real_result;
  std::shared_ptr<kp::Tensor> flag_partial, flag_result;
  std::shared_ptr<kp::Tensor> found_partial, found_result; // N_VMinQuotient
};

#define NVEC_VULKAN_PRIVATE(x) \
  (static_cast<PrivateVectorContent_Vulkan*>(NVEC_VULKAN_CONTENT(x)->priv))

static bool UsesSharedMemory(const PrivateVectorContent_Vulkan* priv)
{
  return priv->tensor_memory_type == kp::Memory::MemoryTypes::eDeviceAndHost;
}

// +infinity as a Slang expression: minimum reductions start from it, so the
// result is +inf (as with the serial vector) when every value is +inf.
static constexpr const char* kSlangInfinity = "asdouble(0u, 0x7FF00000u)";

static const vk::PhysicalDeviceLimits& DeviceLimits()
{
  static const vk::PhysicalDeviceLimits limits =
    SUNDIALS_VK_GetManager()->getDeviceProperties().limits;
  return limits;
}

// Clamp a 1D workgroup count to the device limit. Shaders that use this
// iterate with a grid stride, so fewer groups only means more work per thread.
static uint32_t ClampGroups(uint32_t groups)
{
  const uint32_t limit = DeviceLimits().maxComputeWorkGroupCount[0];
  return std::max<uint32_t>(1, std::min(groups, limit));
}

// The physical device behind SUNDIALS_VK_GetManager(), which Kompute's default
// constructor creates on device index 0.
static vk::PhysicalDevice ManagerPhysicalDevice()
{
  return SUNDIALS_VK_GetManager()->listDevices().at(0);
}

// Longest vector a buffer can hold: Kompute stores byte sizes in 32 bits, and
// shaders bind the whole buffer, which must fit maxStorageBufferRange.
static sunindextype MaxVectorLength()
{
  const uint64_t bytes =
    std::min<uint64_t>(UINT32_MAX, DeviceLimits().maxStorageBufferRange);
  return static_cast<sunindextype>(bytes / sizeof(sunrealtype));
}

static bool LengthFits(sunindextype length)
{
  return length >= 0 && length <= MaxVectorLength();
}

// The shaders are compiled with 256-thread workgroups; Vulkan only guarantees
// 128.
static bool WorkgroupSizeSupported()
{
  const auto& limits = DeviceLimits();
  return limits.maxComputeWorkGroupSize[0] >= kLocalSizes[0] &&
         limits.maxComputeWorkGroupInvocations >= kLocalSizes[0];
}

// Vulkan, Kompute and slangc report failures as C++ exceptions. Public entry
// points catch them, report SUN_ERR_EXT_FAIL through the SUNDIALS error
// handler of the vector's context, and return a value that signals failure:
// NaN for reductions, SUNFALSE for tests, NULL for constructors and
// SUN_ERR_EXT_FAIL for operations returning an error code. (Kompute builds
// pipelines and fences in noexcept constructors, so failures there still
// terminate the process.)
static void ReportFailure(SUNContext ctx, const char* func, const char* what)
{
  if (ctx == nullptr)
  {
    fprintf(stderr, "%s: Vulkan N_Vector: %s\n", func, what);
    return;
  }
  SUNHandleErrWithFmtMsg(__LINE__, func, __FILE__, "Vulkan N_Vector: %s",
                         SUN_ERR_EXT_FAIL, ctx, what);
}

template<class R, class Ctx, class F>
static R Guarded(const char* func, Ctx&& ctx, R fallback, F&& body)
{
  try
  {
    return body();
  }
  catch (const std::exception& e)
  {
    ReportFailure(ctx(), func, e.what());
  }
  catch (...)
  {
    ReportFailure(ctx(), func, "unknown exception");
  }
  return fallback;
}

template<class Ctx, class F>
static void GuardedVoid(const char* func, Ctx&& ctx, F&& body)
{
  Guarded(func, std::forward<Ctx>(ctx), 0,
          [&]
          {
            body();
            return 0;
          });
}

// Finish building a new vector with `fill`; on an exception, report it,
// destroy the vector and return NULL.
template<class F>
static N_Vector FinishConstruction(N_Vector v, const char* func, F&& fill)
{
  if (v == NULL) { return NULL; }
  try
  {
    fill();
    return v;
  }
  catch (const std::exception& e)
  {
    ReportFailure(v->sunctx, func, e.what());
  }
  catch (...)
  {
    ReportFailure(v->sunctx, func, "unknown exception");
  }
  N_VDestroy(v);
  return NULL;
}

static constexpr sunrealtype kFailedReduction =
  std::numeric_limits<sunrealtype>::quiet_NaN();

// (Re)allocate a scratch tensor with `count` elements. A replaced tensor is
// destroyed right away, which also retires cache entries that used it.
static std::shared_ptr<kp::Tensor> Scratch(PrivateVectorContent_Vulkan* priv,
                                           std::shared_ptr<kp::Tensor>& slot,
                                           uint32_t count, bool flags)
{
  if (!slot || slot->size() != count)
  {
    if (slot) { slot->destroy(); }
    slot = flags ? priv->manager->tensor(nullptr, count, sizeof(uint32_t),
                                         kp::Memory::dataType<uint32_t>(),
                                         priv->tensor_memory_type)
                 : priv->manager->tensor(nullptr, count, sizeof(sunrealtype),
                                         kp::Memory::dataType<sunrealtype>(),
                                         priv->tensor_memory_type);
  }
  return slot;
}

static kp::Memory::MemoryTypes DetectTensorMemoryType(
  const std::shared_ptr<kp::Manager>& manager)
{
  static std::atomic<int> cached_mode{-1}; // -1 unknown, 0 eDevice, 1 eDeviceAndHost
  const int cached = cached_mode.load(std::memory_order_acquire);
  if (cached == 0) { return kp::Memory::MemoryTypes::eDevice; }
  if (cached == 1) { return kp::Memory::MemoryTypes::eDeviceAndHost; }

  kp::Memory::MemoryTypes memory_type = kp::Memory::MemoryTypes::eDevice;
  // NVECTOR_VULKAN_MEMORY=device forces device-local buffers with staging
  // copies (also used to test that path on GPUs whose device memory is host
  // visible); "shared" forces host-visible device memory.
  const char* forced = std::getenv("NVECTOR_VULKAN_MEMORY");
  if (forced && std::strcmp(forced, "device") == 0)
  {
    cached_mode.store(0, std::memory_order_release);
    return kp::Memory::MemoryTypes::eDevice;
  }
  if (forced && std::strcmp(forced, "shared") == 0)
  {
    cached_mode.store(1, std::memory_order_release);
    return kp::Memory::MemoryTypes::eDeviceAndHost;
  }
  // Host-visible device memory avoids staging copies, but only use it when
  // its heap holds at least half the device-local memory (integrated GPUs,
  // discrete GPUs with resizable BAR). Without resizable BAR it lives in a
  // ~256 MiB window that large vectors would exhaust.
  try
  {
    // The C entry point, not vulkan.hpp: this file is built with NDEBUG and
    // Kompute may not be, and vulkan.hpp's dispatcher differs between the two.
    VkPhysicalDeviceMemoryProperties memory;
    vkGetPhysicalDeviceMemoryProperties(static_cast<VkPhysicalDevice>(
                                          ManagerPhysicalDevice()),
                                        &memory);
    VkDeviceSize largestDeviceLocal = 0;
    for (uint32_t h = 0; h < memory.memoryHeapCount; ++h)
    {
      if (memory.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
      {
        largestDeviceLocal = std::max(largestDeviceLocal,
                                      memory.memoryHeaps[h].size);
      }
    }
    const VkMemoryPropertyFlags shared = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (uint32_t t = 0; t < memory.memoryTypeCount; ++t)
    {
      const auto& type = memory.memoryTypes[t];
      if ((type.propertyFlags & shared) == shared &&
          memory.memoryHeaps[type.heapIndex].size >= largestDeviceLocal / 2)
      {
        memory_type = kp::Memory::MemoryTypes::eDeviceAndHost;
        break;
      }
    }
  }
  catch (const std::exception&)
  {
    memory_type = kp::Memory::MemoryTypes::eDevice;
  }
  cached_mode.store(memory_type == kp::Memory::MemoryTypes::eDeviceAndHost ? 1 : 0,
                    std::memory_order_release);

  return memory_type;
}

static inline std::span<sunrealtype> HostData(N_Vector v)
{
  return {N_VGetHostArrayPointer_Vulkan(v),
          static_cast<size_t>(NVEC_VULKAN_LENGTH(v))};
}

// Ensure host_data has at least new_length capacity.
// If current storage is sufficient, just updates the nvector length.
// Otherwise: pointer -> convert to vector; vector -> resize.
static void EnsureHostDataLength(N_Vector v, sunindextype new_length)
{
  auto* priv = NVEC_VULKAN_PRIVATE(v);

  if (auto* vec = std::get_if<std::vector<sunrealtype>>(&priv->host_data))
  {
    if (vec->size() >= static_cast<size_t>(new_length))
    {
      // Sufficient storage - just update length
      NVEC_VULKAN_LENGTH(v) = new_length;
    }
    else
    {
      // Need to resize the vector
      vec->resize(new_length);
      NVEC_VULKAN_LENGTH(v) = new_length;
    }
  }
  else if (auto* ptr = std::get_if<sunrealtype*>(&priv->host_data))
  {
    // It's a pointer - we don't know its allocated size
    // If we need more than current length, convert to vector
    sunindextype old_length = NVEC_VULKAN_LENGTH(v);
    if (new_length <= old_length)
    {
      // Assume pointer has at least old_length capacity
      NVEC_VULKAN_LENGTH(v) = new_length;
    }
    else
    {
      // Need more storage - convert to vector
      std::vector<sunrealtype> new_vec(new_length);
      if (*ptr && old_length > 0)
      {
        std::copy(*ptr, *ptr + old_length, new_vec.begin());
      }
      priv->host_data       = std::move(new_vec);
      NVEC_VULKAN_LENGTH(v) = new_length;
    }
  }
}

static void EnsureTensor(N_Vector v)
{
  auto* priv = NVEC_VULKAN_PRIVATE(v);
  if (!priv->device_data)
  {
    if (!LengthFits(NVEC_VULKAN_LENGTH(v)))
    {
      throw std::length_error(
        "vector length " + std::to_string(NVEC_VULKAN_LENGTH(v)) +
        " exceeds the device limit of " + std::to_string(MaxVectorLength()));
    }
    const auto memory_type = priv->tensor_memory_type;
    priv->device_data =
      priv->manager->tensor(nullptr, static_cast<uint32_t>(NVEC_VULKAN_LENGTH(v)),
                            sizeof(sunrealtype),
                            kp::Memory::dataType<sunrealtype>(), memory_type);
  }
}

void N_VSetHostArrayPointer_Vulkan(sunrealtype* h_vdata, N_Vector v)
{
  GuardedVoid(
    __func__, [&] { return v->sunctx; },
    [&]
    {
      auto* priv = NVEC_VULKAN_PRIVATE(v);

      if (h_vdata == nullptr)
      {
        priv->host_data = std::vector(NVEC_VULKAN_LENGTH(v),
                                      static_cast<sunrealtype>(ZERO));
      }
      else
      {
        // Check if h_vdata points to our internal vector's data - if so, don't
        // replace the variant (which would destroy the vector and make h_vdata
        // a dangling pointer)
        if (auto* vec = std::get_if<std::vector<sunrealtype>>(&priv->host_data))
        {
          if (vec->data() != h_vdata) { priv->host_data = h_vdata; }
        }
        else
        {
          priv->host_data = h_vdata;
        }
      }

      N_VMarkDeviceNeedsUpdate_Vulkan(v);
    });
}

sunrealtype* N_VGetHostArrayPointer_Vulkan(N_Vector x)
{
  PrivateVectorContent_Vulkan* priv = NVEC_VULKAN_PRIVATE(x);
  if (sunrealtype* const* ptr = std::get_if<sunrealtype*>(&priv->host_data))
  {
    return *ptr;
  }
  else if (std::vector<sunrealtype>* data =
             std::get_if<std::vector<sunrealtype>>(&priv->host_data))
  {
    assert(data->size() >= static_cast<size_t>(NVEC_VULKAN_LENGTH(x)));
    return data->data();
  }
  else { return nullptr; }
}

sunrealtype* N_VGetDeviceArrayPointer_Vulkan(N_Vector x)
{
  return N_VGetDeviceData_Vulkan(x);
}

nvvulkanrealtype* N_VGetDeviceData_Vulkan(N_Vector x)
{
  return Guarded(
    __func__, [&] { return x->sunctx; }, static_cast<nvvulkanrealtype*>(nullptr),
    [&]() -> nvvulkanrealtype*
    {
      EnsureTensor(x);
      auto* priv = NVEC_VULKAN_PRIVATE(x);
      return static_cast<nvvulkanrealtype*>(priv->device_data->rawData());
    });
}

// Host/device copies; may throw (public wrappers report the failure).
static void CopyToDevice(N_Vector v)
{
  auto* priv = NVEC_VULKAN_PRIVATE(v);
  EnsureTensor(v);
  // For eDeviceAndHost this maps the shared buffer; for eDevice this maps staging.
  auto src = HostData(v);
  std::memcpy(priv->device_data->rawData(), src.data(), src.size_bytes());
  if (!UsesSharedMemory(priv))
  {
    if (!priv->upload)
    {
      priv->upload = priv->manager->sequence();
      priv->upload->record<kp::OpSyncDevice>({priv->device_data});
    }
    priv->upload->eval();
  }
  priv->host_needs_update   = false;
}

static void CopyFromDevice(N_Vector v)
{
  auto* priv = NVEC_VULKAN_PRIVATE(v);
  if (!priv->host_needs_update) { return; }
  EnsureTensor(v);
  if (!UsesSharedMemory(priv))
  {
    if (!priv->download)
    {
      priv->download = priv->manager->sequence();
      priv->download->record<kp::OpSyncLocal>({priv->device_data});
    }
    priv->download->eval();
  }
  std::memcpy(HostData(v).data(), priv->device_data->rawData(),
              NVEC_VULKAN_LENGTH(v) * sizeof(sunrealtype));
  priv->host_needs_update   = false;
}

void N_VCopyToDevice_Vulkan(N_Vector v)
{
  GuardedVoid(__func__, [&] { return v->sunctx; }, [&] { CopyToDevice(v); });
}

void N_VCopyFromDevice_Vulkan(N_Vector v)
{
  GuardedVoid(__func__, [&] { return v->sunctx; }, [&] { CopyFromDevice(v); });
}

void N_VMarkDeviceNeedsUpdate_Vulkan(N_Vector v)
{
  NVEC_VULKAN_PRIVATE(v)->host_needs_update   = false;
}

void N_VMarkHostNeedsUpdate_Vulkan(N_Vector v)
{
  NVEC_VULKAN_PRIVATE(v)->host_needs_update = true;
}

// ---------------------------------------------------------------------------
// Slang compilation helpers
// ---------------------------------------------------------------------------

// Element-wise shader
static const std::string ElementwiseShaderSource()
{
  const char* real = (sizeof(nvvulkanrealtype) == sizeof(double)) ? "double"
                                                                  : "float";

  std::string src = fmt::format(R"(
// Elementwise operations controlled via push constants.
struct Params {{
    double a;
    double b;
    uint op;
    uint n;
    uint stride; // threads in the dispatch
    uint pad;
}};

[[vk::push_constant]]
ConstantBuffer<Params> params;

[[vk::binding(0,0)]] RWStructuredBuffer<{}> X;
[[vk::binding(1,0)]] RWStructuredBuffer<{}> Y;
[[vk::binding(2,0)]] RWStructuredBuffer<{}> Z;

[numthreads(LOCAL_SIZE_X, LOCAL_SIZE_Y, LOCAL_SIZE_Z)]
void main(uint3 dtid : SV_DispatchThreadID)
{{
    {} a = ({})(params.a);
    {} b = ({})(params.b);

    for (uint i = dtid.x; i < params.n; i += params.stride)
    {{
    switch (params.op)
    {{
    case 0: Z[i] = a * X[i] + b * Y[i]; break; // linear sum
    case 1: Z[i] = a; break; // const
    case 2: Z[i] = X[i] * Y[i]; break; // prod
    case 3: Z[i] = X[i] / Y[i]; break; // div
    case 4: Z[i] = a * X[i]; break; // scale
    case 5: Z[i] = abs(X[i]); break; // abs
    case 6: Z[i] = ({})(1.0L) / X[i]; break; // inv
    case 7: Z[i] = X[i] + a; break; // add const
    case 8: Z[i] = (abs(X[i]) >= a) 
                    ? ({})(1.0L)
                    : ({})(0.0L);
                    break; // compare
    default: Z[i] = X[i]; break;
    }}
    }}
}}
                  )",
                                real, real, real, real, real, real, real, real,
                                real, real);

  return src;
}

// Dot product shader
static const std::string DotProdShaderSource()
{
  const char* real = (sizeof(nvvulkanrealtype) == sizeof(double)) ? "double"
                                                                  : "float";

  // Parallel reduction shader for dot product.
  // Each workgroup computes a partial sum using shared memory reduction.
  // Each thread processes two elements, then we reduce within the workgroup.
  std::string src = fmt::format(R"(
struct Params {{
    uint n;
    uint numGroups;
    uint pad1;
    uint pad2;
}};

[[vk::push_constant]]
ConstantBuffer<Params> params;

[[vk::binding(0,0)]] RWStructuredBuffer<{0}> X;
[[vk::binding(1,0)]] RWStructuredBuffer<{0}> Y;
[[vk::binding(2,0)]] RWStructuredBuffer<{0}> partialSums;

groupshared {0} sdata[LOCAL_SIZE_X];

[numthreads(LOCAL_SIZE_X, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{{
    uint tid = gtid.x;
    uint i = gid.x * (LOCAL_SIZE_X * 2) + tid;
    uint gridSize = LOCAL_SIZE_X * 2 * params.numGroups;

    // Grid-stride loop to handle arbitrarily large inputs
    {0} sum = ({0})0.0L;
    while (i < params.n) {{
        sum += X[i] * Y[i];
        if (i + LOCAL_SIZE_X < params.n) {{
            sum += X[i + LOCAL_SIZE_X] * Y[i + LOCAL_SIZE_X];
        }}
        i += gridSize;
    }}
    sdata[tid] = sum;
    GroupMemoryBarrierWithGroupSync();

    // Reduction in shared memory
    // All invocations must participate in every workgroup barrier.
    for (uint stride = LOCAL_SIZE_X / 2; stride > 0; stride >>= 1) {{
        if (tid < stride) {{
            sdata[tid] += sdata[tid + stride];
        }}
        GroupMemoryBarrierWithGroupSync();
    }}

    // Thread 0 writes this workgroup's partial sum
    if (tid == 0) {{
        partialSums[gid.x] = sdata[0];
    }}
}}
)",
                                real);

  return src;
}

// MaxNorm reduction shader (computes max(abs(x)))
static const std::string MaxNormShaderSource()
{
  const char* real = (sizeof(nvvulkanrealtype) == sizeof(double)) ? "double"
                                                                  : "float";

  std::string src = fmt::format(R"(
struct Params {{
    uint n;
    uint numGroups;
    uint pad1;
    uint pad2;
}};

[[vk::push_constant]]
ConstantBuffer<Params> params;

[[vk::binding(0,0)]] RWStructuredBuffer<{0}> X;
[[vk::binding(1,0)]] RWStructuredBuffer<{0}> partialMax;

groupshared {0} sdata[LOCAL_SIZE_X];

[numthreads(LOCAL_SIZE_X, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{{
    uint tid = gtid.x;
    uint i = gid.x * (LOCAL_SIZE_X * 2) + tid;
    uint gridSize = LOCAL_SIZE_X * 2 * params.numGroups;

    // Grid-stride loop to find max absolute value
    {0} maxVal = ({0})0.0L;
    while (i < params.n) {{
        {0} val = abs(X[i]);
        if (val > maxVal) maxVal = val;
        if (i + LOCAL_SIZE_X < params.n) {{
            val = abs(X[i + LOCAL_SIZE_X]);
            if (val > maxVal) maxVal = val;
        }}
        i += gridSize;
    }}
    sdata[tid] = maxVal;
    GroupMemoryBarrierWithGroupSync();

    // Reduction in shared memory using max
    // All invocations must participate in every workgroup barrier.
    for (uint stride = LOCAL_SIZE_X / 2; stride > 0; stride >>= 1) {{
        if (tid < stride) {{
            if (sdata[tid + stride] > sdata[tid]) sdata[tid] = sdata[tid + stride];
        }}
        GroupMemoryBarrierWithGroupSync();
    }}

    if (tid == 0) {{
        partialMax[gid.x] = sdata[0];
    }}
}}
)",
                                real);

  return src;
}

// Weighted squared sum reduction shader (for WrmsNorm, WL2Norm, WSqrSum)
static const std::string WSqrSumShaderSource()
{
  const char* real = (sizeof(nvvulkanrealtype) == sizeof(double)) ? "double"
                                                                  : "float";

  std::string src = fmt::format(R"(
struct Params {{
    uint n;
    uint numGroups;
    uint useMask;  // 0 = no mask, 1 = use mask
    uint pad;
}};

[[vk::push_constant]]
ConstantBuffer<Params> params;

[[vk::binding(0,0)]] RWStructuredBuffer<{0}> X;
[[vk::binding(1,0)]] RWStructuredBuffer<{0}> W;
[[vk::binding(2,0)]] RWStructuredBuffer<{0}> ID;  // mask (only used if useMask=1)
[[vk::binding(3,0)]] RWStructuredBuffer<{0}> partialSums;

groupshared {0} sdata[LOCAL_SIZE_X];

[numthreads(LOCAL_SIZE_X, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{{
    uint tid = gtid.x;
    uint i = gid.x * (LOCAL_SIZE_X * 2) + tid;
    uint gridSize = LOCAL_SIZE_X * 2 * params.numGroups;

    {0} sum = ({0})0.0L;
    while (i < params.n) {{
        if (params.useMask == 0 || ID[i] > ({0})0.0L) {{
            {0} v = X[i] * W[i];
            sum += v * v;
        }}
        if (i + LOCAL_SIZE_X < params.n) {{
            if (params.useMask == 0 || ID[i + LOCAL_SIZE_X] > ({0})0.0L) {{
                {0} v = X[i + LOCAL_SIZE_X] * W[i + LOCAL_SIZE_X];
                sum += v * v;
            }}
        }}
        i += gridSize;
    }}
    sdata[tid] = sum;
    GroupMemoryBarrierWithGroupSync();

    // All invocations must participate in every workgroup barrier.
    for (uint stride = LOCAL_SIZE_X / 2; stride > 0; stride >>= 1) {{
        if (tid < stride) {{
            sdata[tid] += sdata[tid + stride];
        }}
        GroupMemoryBarrierWithGroupSync();
    }}

    if (tid == 0) {{
        partialSums[gid.x] = sdata[0];
    }}
}}
)",
                                real);

  return src;
}

// Min quotient reduction shader (finds min(num/denom) where denom != 0)
static const std::string MinQuotientShaderSource()
{
  const char* real = (sizeof(nvvulkanrealtype) == sizeof(double)) ? "double"
                                                                  : "float";
  const std::string big = kSlangInfinity;

  std::string src = fmt::format(R"(
struct Params {{
    uint n;
    uint numGroups;
    uint pad1;
    uint pad2;
}};

[[vk::push_constant]]
ConstantBuffer<Params> params;

[[vk::binding(0,0)]] RWStructuredBuffer<{0}> Num;
[[vk::binding(1,0)]] RWStructuredBuffer<{0}> Denom;
[[vk::binding(2,0)]] RWStructuredBuffer<{0}> partialMin;
[[vk::binding(3,0)]] RWStructuredBuffer<uint> partialFound; // any nonzero denominator

groupshared {0} sdata[LOCAL_SIZE_X];
groupshared uint sFound;

[numthreads(LOCAL_SIZE_X, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{{
    uint tid = gtid.x;
    uint i = gid.x * (LOCAL_SIZE_X * 2) + tid;
    uint gridSize = LOCAL_SIZE_X * 2 * params.numGroups;

    if (tid == 0) sFound = 0;
    GroupMemoryBarrierWithGroupSync();

    {0} minVal = ({0}){1};
    uint found = 0;
    while (i < params.n) {{
        if (Denom[i] != ({0})0.0L) {{
            {0} q = Num[i] / Denom[i];
            if (q < minVal) minVal = q;
            found = 1;
        }}
        if (i + LOCAL_SIZE_X < params.n && Denom[i + LOCAL_SIZE_X] != ({0})0.0L) {{
            {0} q = Num[i + LOCAL_SIZE_X] / Denom[i + LOCAL_SIZE_X];
            if (q < minVal) minVal = q;
            found = 1;
        }}
        i += gridSize;
    }}
    if (found != 0) InterlockedOr(sFound, 1);
    sdata[tid] = minVal;
    GroupMemoryBarrierWithGroupSync();

    // All invocations must participate in every workgroup barrier.
    for (uint stride = LOCAL_SIZE_X / 2; stride > 0; stride >>= 1) {{
        if (tid < stride) {{
            if (sdata[tid + stride] < sdata[tid]) sdata[tid] = sdata[tid + stride];
        }}
        GroupMemoryBarrierWithGroupSync();
    }}

    if (tid == 0) {{
        partialMin[gid.x] = sdata[0];
        partialFound[gid.x] = sFound;
    }}
}}
)",
                                real, big);

  return src;
}

// InvTest shader (computes z = 1/x, returns flag if any x == 0)
static const std::string InvTestShaderSource()
{
  const char* real = (sizeof(nvvulkanrealtype) == sizeof(double)) ? "double"
                                                                  : "float";

  std::string src = fmt::format(R"(
struct Params {{
    uint n;
    uint numGroups;
    uint pad1;
    uint pad2;
}};

[[vk::push_constant]]
ConstantBuffer<Params> params;

[[vk::binding(0,0)]] RWStructuredBuffer<{0}> X;
[[vk::binding(1,0)]] RWStructuredBuffer<{0}> Z;
[[vk::binding(2,0)]] RWStructuredBuffer<uint> hasZero;  // per-workgroup flag

groupshared uint sHasZero;

[numthreads(LOCAL_SIZE_X, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uint3 dtid : SV_DispatchThreadID)
{{
    uint tid = gtid.x;
    uint i = dtid.x;

    if (tid == 0) sHasZero = 0;
    GroupMemoryBarrierWithGroupSync();

    for (; i < params.n; i += LOCAL_SIZE_X * params.numGroups) {{
        if (X[i] == ({0})0.0L) {{
            Z[i] = ({0})0.0L;
            InterlockedOr(sHasZero, 1);
        }} else {{
            Z[i] = ({0})1.0L / X[i];
        }}
    }}
    GroupMemoryBarrierWithGroupSync();

    if (tid == 0) {{
        hasZero[gid.x] = sHasZero;
    }}
}}
)",
                                real);

  return src;
}

// ConstrMask shader (checks constraints and sets mask)
static const std::string ConstrMaskShaderSource()
{
  const char* real = (sizeof(nvvulkanrealtype) == sizeof(double)) ? "double"
                                                                  : "float";

  std::string src = fmt::format(R"(
struct Params {{
    uint n;
    uint numGroups;
    uint pad1;
    uint pad2;
}};

[[vk::push_constant]]
ConstantBuffer<Params> params;

[[vk::binding(0,0)]] RWStructuredBuffer<{0}> C;  // constraints
[[vk::binding(1,0)]] RWStructuredBuffer<{0}> X;  // values
[[vk::binding(2,0)]] RWStructuredBuffer<{0}> M;  // mask output
[[vk::binding(3,0)]] RWStructuredBuffer<uint> hasViolation;

groupshared uint sViolation;

[numthreads(LOCAL_SIZE_X, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID, uint3 dtid : SV_DispatchThreadID)
{{
    uint tid = gtid.x;
    uint i = dtid.x;

    if (tid == 0) sViolation = 0;
    GroupMemoryBarrierWithGroupSync();

    for (; i < params.n; i += LOCAL_SIZE_X * params.numGroups) {{
        M[i] = ({0})0.0L;

        {0} c = C[i];
        {0} x = X[i];

        if (c != ({0})0.0L) {{
            {0} absC = abs(c);
            {0} prod = x * c;
            // |c| > 1.5L means c = +/-2: strict inequality (x*c must be > 0)
            // |c| > 0.5L means c = +/-1 or +/-2: non-strict (x*c must be >= 0)
            bool violated = (absC > ({0})1.5L && prod <= ({0})0.0L) ||
                           (absC > ({0})0.5L && prod < ({0})0.0L);
            if (violated) {{
                M[i] = ({0})1.0L;
                InterlockedOr(sViolation, 1);
            }}
        }}
    }}
    GroupMemoryBarrierWithGroupSync();

    if (tid == 0) {{
        hasViolation[gid.x] = sViolation;
    }}
}}
)",
                                real);

  return src;
}

// Linear combination shader (z = sum of c[i] * X[i])
static const std::string LinearCombShaderSource()
{
  const char* real = (sizeof(nvvulkanrealtype) == sizeof(double)) ? "double"
                                                                  : "float";

  // This shader handles up to 8 vectors. N_VLinearCombination chains passes
  // through a scratch vector for more.
  std::string src = fmt::format(R"(
struct Params {{
    double c0, c1, c2, c3, c4, c5, c6, c7;
    uint n;
    uint nvec;
    uint stride; // threads in the dispatch
    uint pad;
}};

[[vk::push_constant]]
ConstantBuffer<Params> params;

[[vk::binding(0,0)]] RWStructuredBuffer<{0}> X0;
[[vk::binding(1,0)]] RWStructuredBuffer<{0}> X1;
[[vk::binding(2,0)]] RWStructuredBuffer<{0}> X2;
[[vk::binding(3,0)]] RWStructuredBuffer<{0}> X3;
[[vk::binding(4,0)]] RWStructuredBuffer<{0}> X4;
[[vk::binding(5,0)]] RWStructuredBuffer<{0}> X5;
[[vk::binding(6,0)]] RWStructuredBuffer<{0}> X6;
[[vk::binding(7,0)]] RWStructuredBuffer<{0}> X7;
[[vk::binding(8,0)]] RWStructuredBuffer<{0}> Z;

[numthreads(LOCAL_SIZE_X, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{{
    // Each thread reads all inputs at an index before writing Z there, so Z
    // may alias any input.
    for (uint i = dtid.x; i < params.n; i += params.stride) {{
        {0} sum = ({0})params.c0 * X0[i];
        if (params.nvec > 1) sum += ({0})params.c1 * X1[i];
        if (params.nvec > 2) sum += ({0})params.c2 * X2[i];
        if (params.nvec > 3) sum += ({0})params.c3 * X3[i];
        if (params.nvec > 4) sum += ({0})params.c4 * X4[i];
        if (params.nvec > 5) sum += ({0})params.c5 * X5[i];
        if (params.nvec > 6) sum += ({0})params.c6 * X6[i];
        if (params.nvec > 7) sum += ({0})params.c7 * X7[i];
        Z[i] = sum;
    }}
}}
)",
                                real);

  return src;
}

// First pass of N_VMin (minimum) or N_VL1Norm (sum of absolute values):
// one partial result per workgroup, combined by the final min or sum shader.
static const std::string UnaryReduceShaderSource(bool minimum)
{
  const std::string init     = minimum ? kSlangInfinity : "0.0L";
  const char* accumulate     = minimum ? "acc = min(acc, X[i]);"
                                       : "acc += abs(X[i]);";
  const char* accumulateNext = minimum ? "acc = min(acc, X[i + LOCAL_SIZE_X]);"
                                       : "acc += abs(X[i + LOCAL_SIZE_X]);";
  const char* combine        = minimum
                                 ? "sdata[tid] = min(sdata[tid], sdata[tid + stride]);"
                                 : "sdata[tid] += sdata[tid + stride];";

  return fmt::format(R"(
struct Params {{
    uint n;
    uint numGroups;
    uint pad1;
    uint pad2;
}};

[[vk::push_constant]]
ConstantBuffer<Params> params;

[[vk::binding(0,0)]] RWStructuredBuffer<double> X;
[[vk::binding(1,0)]] RWStructuredBuffer<double> partial;

groupshared double sdata[LOCAL_SIZE_X];

[numthreads(LOCAL_SIZE_X, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{{
    uint tid = gtid.x;
    uint i = gid.x * (LOCAL_SIZE_X * 2) + tid;
    uint gridSize = LOCAL_SIZE_X * 2 * params.numGroups;

    double acc = (double){0};
    while (i < params.n) {{
        {1}
        if (i + LOCAL_SIZE_X < params.n) {{
            {2}
        }}
        i += gridSize;
    }}
    sdata[tid] = acc;
    GroupMemoryBarrierWithGroupSync();

    // All invocations must participate in every workgroup barrier.
    for (uint stride = LOCAL_SIZE_X / 2; stride > 0; stride >>= 1) {{
        if (tid < stride) {{
            {3}
        }}
        GroupMemoryBarrierWithGroupSync();
    }}

    if (tid == 0) {{
        partial[gid.x] = sdata[0];
    }}
}}
)",
                     init, accumulate, accumulateNext, combine);
}

// Final max reduction shader: finds max of partial results
static const std::string FinalMaxReduceShaderSource()
{
  const char* real = (sizeof(nvvulkanrealtype) == sizeof(double)) ? "double"
                                                                  : "float";

  std::string src = fmt::format(R"(
struct Params {{
    uint n;
    uint pad0;
    uint pad1;
    uint pad2;
}};

[[vk::push_constant]]
ConstantBuffer<Params> params;

[[vk::binding(0,0)]] RWStructuredBuffer<{0}> partialMax;
[[vk::binding(1,0)]] RWStructuredBuffer<{0}> result;

groupshared {0} sdata[LOCAL_SIZE_X];

[numthreads(LOCAL_SIZE_X, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID)
{{
    uint tid = gtid.x;

    // Load partial max values into shared memory
    {0} maxVal = ({0})0.0L;
    if (tid < params.n) {{
        maxVal = partialMax[tid];
    }}
    for (uint i = tid + LOCAL_SIZE_X; i < params.n; i += LOCAL_SIZE_X) {{
        if (partialMax[i] > maxVal) maxVal = partialMax[i];
    }}
    sdata[tid] = maxVal;
    GroupMemoryBarrierWithGroupSync();

    // Reduction using max
    // All invocations must participate in every workgroup barrier.
    for (uint stride = LOCAL_SIZE_X / 2; stride > 0; stride >>= 1) {{
        if (tid < stride) {{
            if (sdata[tid + stride] > sdata[tid]) sdata[tid] = sdata[tid + stride];
        }}
        GroupMemoryBarrierWithGroupSync();
    }}

    if (tid == 0) {{
        result[0] = sdata[0];
    }}
}}
)",
                                real);

  return src;
}

static const std::string FinalMinReduceShaderSource()
{
  const char* real = (sizeof(nvvulkanrealtype) == sizeof(double)) ? "double"
                                                                  : "float";
  const std::string big = kSlangInfinity;

  std::string src = fmt::format(R"(
struct Params {{
    uint n;
    uint pad0;
    uint pad1;
    uint pad2;
}};

[[vk::push_constant]]
ConstantBuffer<Params> params;

[[vk::binding(0,0)]] RWStructuredBuffer<{0}> partialMin;
[[vk::binding(1,0)]] RWStructuredBuffer<{0}> result;

groupshared {0} sdata[LOCAL_SIZE_X];

[numthreads(LOCAL_SIZE_X, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID)
{{
    uint tid = gtid.x;

    {0} minVal = ({0}){1};
    if (tid < params.n) {{
        minVal = partialMin[tid];
    }}
    for (uint i = tid + LOCAL_SIZE_X; i < params.n; i += LOCAL_SIZE_X) {{
        if (partialMin[i] < minVal) minVal = partialMin[i];
    }}
    sdata[tid] = minVal;
    GroupMemoryBarrierWithGroupSync();

    // All invocations must participate in every workgroup barrier.
    for (uint stride = LOCAL_SIZE_X / 2; stride > 0; stride >>= 1) {{
        if (tid < stride) {{
            if (sdata[tid + stride] < sdata[tid]) sdata[tid] = sdata[tid + stride];
        }}
        GroupMemoryBarrierWithGroupSync();
    }}

    if (tid == 0) {{
        result[0] = sdata[0];
    }}
}}
)",
                                real, big);

  return src;
}

// Reduction shader: sums partial results from first pass
static const std::string FinalSumReduceShaderSource()
{
  const char* real = (sizeof(nvvulkanrealtype) == sizeof(double)) ? "double"
                                                                  : "float";

  std::string src = fmt::format(R"(
struct Params {{
    uint n;        // number of partial sums to reduce
    uint pad0;
    uint pad1;
    uint pad2;
}};

[[vk::push_constant]]
ConstantBuffer<Params> params;

[[vk::binding(0,0)]] RWStructuredBuffer<{0}> partialSums;
[[vk::binding(1,0)]] RWStructuredBuffer<{0}> result;

groupshared {0} sdata[LOCAL_SIZE_X];

[numthreads(LOCAL_SIZE_X, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID)
{{
    uint tid = gtid.x;

    // Load partial sums into shared memory
    {0} sum = ({0})0.0L;
    if (tid < params.n) {{
        sum = partialSums[tid];
    }}
    // Handle case where we have more partial sums than threads
    for (uint i = tid + LOCAL_SIZE_X; i < params.n; i += LOCAL_SIZE_X) {{
        sum += partialSums[i];
    }}
    sdata[tid] = sum;
    GroupMemoryBarrierWithGroupSync();

    // Reduction in shared memory
    // All invocations must participate in every workgroup barrier.
    for (uint stride = LOCAL_SIZE_X / 2; stride > 0; stride >>= 1) {{
        if (tid < stride) {{
            sdata[tid] += sdata[tid + stride];
        }}
        GroupMemoryBarrierWithGroupSync();
    }}

    // Thread 0 writes final result
    if (tid == 0) {{
        result[0] = sdata[0];
    }}
}}
)",
                                real);

  return src;
}

static const std::string FinalOrReduceShaderSource()
{
  std::string src = R"(
struct Params {
    uint n;
    uint pad0;
    uint pad1;
    uint pad2;
};

[[vk::push_constant]]
ConstantBuffer<Params> params;

[[vk::binding(0,0)]] RWStructuredBuffer<uint> flags;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> result;

groupshared uint sdata[LOCAL_SIZE_X];

[numthreads(LOCAL_SIZE_X, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID)
{
    uint tid = gtid.x;

    uint val = 0;
    if (tid < params.n) {
        val = flags[tid];
    }
    for (uint i = tid + LOCAL_SIZE_X; i < params.n; i += LOCAL_SIZE_X) {
        val |= flags[i];
    }
    sdata[tid] = val;
    GroupMemoryBarrierWithGroupSync();

    // All invocations must participate in every workgroup barrier.
    for (uint stride = LOCAL_SIZE_X / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            sdata[tid] |= sdata[tid + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (tid == 0) {
        result[0] = sdata[0];
    }
}
)";

  return src;
}

static std::vector<uint32_t> CompileSlangToSpirv(
  const std::string& source, const std::string& entry,
  const std::array<uint32_t, 3>& localSizes)
{
  std::filesystem::path tmpdir = std::filesystem::temp_directory_path();
  static std::atomic<unsigned> serial{0};
  const auto base = tmpdir;
  do
  {
    tmpdir = base / ("nvector-vulkan-" + std::to_string(std::random_device{}()) +
                     "-" + std::to_string(serial++));
  }
  while (!std::filesystem::create_directory(tmpdir));

  struct Cleanup
  {
    std::filesystem::path dir;

    ~Cleanup()
    {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  } cleanup{tmpdir};

  std::filesystem::path src = tmpdir / "kernel.slang";
  std::filesystem::path spv = tmpdir / "kernel.spv";

  {
    std::ofstream out(src);
    out << source;
  }

  std::stringstream cmd;
  cmd << "slangc -target spirv -profile cs_6_2 -entry " << entry << " "
      << "-DLOCAL_SIZE_X=" << localSizes[0] << " "
      << "-DLOCAL_SIZE_Y=" << localSizes[1] << " "
      << "-DLOCAL_SIZE_Z=" << localSizes[2] << " "
      << "-o " << spv << " " << src;

  int rc = std::system(cmd.str().c_str());
  if (rc != 0)
  {
    throw std::runtime_error(
      "slangc failed when compiling Vulkan NVECTOR shaders");
  }

  std::ifstream spv_in(spv, std::ios::binary);
  std::vector<char> spirv_bytes((std::istreambuf_iterator<char>(spv_in)),
                                std::istreambuf_iterator<char>());

  // Cleanup temp files
  // std::filesystem::remove(src);
  // std::filesystem::remove(spv);

  // convert byte stream to uint32_t vector
  std::vector<uint32_t> words;
  words.resize(spirv_bytes.size() / sizeof(uint32_t));
  std::memcpy(words.data(), spirv_bytes.data(), spirv_bytes.size());
  return words;
}

static const std::vector<uint32_t>& GetElementwiseSpirv()
{
  static std::vector<uint32_t> spirv =
    CompileSlangToSpirv(ElementwiseShaderSource(), "main", kLocalSizes);
  return spirv;
}

static const std::vector<uint32_t>& GetDotProdSpirv()
{
  static std::vector<uint32_t> spirv =
    CompileSlangToSpirv(DotProdShaderSource(), "main", kLocalSizes);
  return spirv;
}

static const std::vector<uint32_t>& GetMaxNormSpirv()
{
  static std::vector<uint32_t> spirv =
    CompileSlangToSpirv(MaxNormShaderSource(), "main", {256, 1, 1});
  return spirv;
}

static const std::vector<uint32_t>& GetMinQuotientSpirv()
{
  static std::vector<uint32_t> spirv =
    CompileSlangToSpirv(MinQuotientShaderSource(), "main", {256, 1, 1});
  return spirv;
}

static const std::vector<uint32_t>& GetInvTestSpirv()
{
  static std::vector<uint32_t> spirv =
    CompileSlangToSpirv(InvTestShaderSource(), "main", {256, 1, 1});
  return spirv;
}

static const std::vector<uint32_t>& GetWSqrSumSpirv()
{
  static std::vector<uint32_t> spirv =
    CompileSlangToSpirv(WSqrSumShaderSource(), "main", {256, 1, 1});
  return spirv;
}

static const std::vector<uint32_t>& GetConstrMaskSpirv()
{
  static std::vector<uint32_t> spirv =
    CompileSlangToSpirv(ConstrMaskShaderSource(), "main", {256, 1, 1});
  return spirv;
}

static const std::vector<uint32_t>& GetFinalMaxReduceSpirv()
{
  static std::vector<uint32_t> spirv =
    CompileSlangToSpirv(FinalMaxReduceShaderSource(), "main", {256, 1, 1});
  return spirv;
}

static const std::vector<uint32_t>& GetFinalMinReduceSpirv()
{
  static std::vector<uint32_t> spirv =
    CompileSlangToSpirv(FinalMinReduceShaderSource(), "main", {256, 1, 1});
  return spirv;
}

static const std::vector<uint32_t>& GetFinalSumReduceSpirv()
{
  static std::vector<uint32_t> spirv =
    CompileSlangToSpirv(FinalSumReduceShaderSource(), "main", kLocalSizes);
  return spirv;
}

static const std::vector<uint32_t>& GetMinReduceSpirv()
{
  static std::vector<uint32_t> spirv =
    CompileSlangToSpirv(UnaryReduceShaderSource(true), "main", kLocalSizes);
  return spirv;
}

static const std::vector<uint32_t>& GetAbsSumReduceSpirv()
{
  static std::vector<uint32_t> spirv =
    CompileSlangToSpirv(UnaryReduceShaderSource(false), "main", kLocalSizes);
  return spirv;
}

static const std::vector<uint32_t>& GetLinearCombSpirv()
{
  static std::vector<uint32_t> spirv =
    CompileSlangToSpirv(LinearCombShaderSource(), "main", kLocalSizes);
  return spirv;
}

static const std::vector<uint32_t>& GetFinalOrReduceSpirv()
{
  static std::vector<uint32_t> spirv =
    CompileSlangToSpirv(FinalOrReduceShaderSource(), "main", {256, 1, 1});
  return spirv;
}

// ---------------------------------------------------------------------------
// Kompute dispatch helpers
// ---------------------------------------------------------------------------

enum class ElementwiseOp : uint32_t
{
  LinearSum = 0,
  Const     = 1,
  Prod      = 2,
  Div       = 3,
  Scale     = 4,
  Abs       = 5,
  Inv       = 6,
  AddConst  = 7,
  Compare   = 8
};

static bool SameStages(const CachedDispatch& entry,
                       const std::vector<DispatchStage>& stages,
                       const std::vector<std::shared_ptr<kp::Memory>>& downloads)
{
  if (entry.stages.size() != stages.size() || entry.downloads != downloads)
  {
    return false;
  }
  for (size_t i = 0; i < stages.size(); ++i)
  {
    const auto& a = entry.stages[i];
    const auto& b = stages[i];
    if (a.shader != b.shader || a.buffers != b.buffers ||
        !(a.groups == b.groups) || a.push_size != b.push.size())
    {
      return false;
    }
  }
  return true;
}

// An entry is retired once any of its buffers has been destroyed (e.g. its
// vector was destroyed) or its application kernel has been destroyed.
static bool IsStale(const CachedDispatch& entry)
{
  for (const auto& stage : entry.stages)
  {
    if (stage.user_kernel && stage.kernel.expired()) { return true; }
    for (const auto& buffer : stage.buffers)
    {
      if (!buffer->isInit()) { return true; }
    }
  }
  for (const auto& buffer : entry.downloads)
  {
    if (!buffer->isInit()) { return true; }
  }
  return false;
}

// Run `stages` in order in one submission (Kompute records a barrier before
// each dispatch), then download `downloads` to their host-visible staging
// buffers. The recorded sequence is cached on `owner` and replayed with new
// push constants when the same shaders, buffers and group counts recur.
static void RunCached(N_Vector owner, std::vector<DispatchStage> stages,
                      std::vector<std::shared_ptr<kp::Memory>> downloads = {})
{
  auto* priv = NVEC_VULKAN_PRIVATE(owner);
  if (UsesSharedMemory(priv)) { downloads.clear(); }

  std::erase_if(priv->dispatches, IsStale);

  for (auto& entry : priv->dispatches)
  {
    if (!SameStages(entry, stages, downloads)) { continue; }
    for (size_t i = 0; i < stages.size(); ++i)
    {
      if (!stages[i].push.empty())
      {
        entry.algorithms[i]->setPushConstants(stages[i].push);
      }
    }
    // Push constants are captured at record time, so record again.
    entry.sequence->clear();
    for (const auto& op : entry.ops) { entry.sequence->record(op); }
    entry.sequence->eval();
    return;
  }

  CachedDispatch entry;
  entry.sequence = priv->manager->sequence();
  for (auto& stage : stages)
  {
    auto algorithm =
      priv->manager->algorithm(stage.buffers, *stage.shader, stage.groups,
                               std::vector<uint32_t>{}, stage.push);
    auto op = std::make_shared<kp::OpAlgoDispatch>(algorithm);
    entry.sequence->record(op);
    entry.algorithms.push_back(std::move(algorithm));
    entry.ops.push_back(std::move(op));
    stage.push_size = stage.push.size();
    stage.push.clear();
  }
  if (!downloads.empty())
  {
    auto op = std::make_shared<kp::OpSyncLocal>(downloads);
    entry.sequence->record(op);
    entry.ops.push_back(std::move(op));
  }
  entry.sequence->eval();
  entry.stages    = std::move(stages);
  entry.downloads = std::move(downloads);
  priv->dispatches.push_back(std::move(entry));
}

template<class Push>
static std::vector<uint8_t> PushBytes(const Push& push)
{
  std::vector<uint8_t> bytes(sizeof(Push));
  std::memcpy(bytes.data(), &push, sizeof(Push));
  return bytes;
}

static DispatchStage Stage(const std::vector<uint32_t>& shader,
                           std::vector<std::shared_ptr<kp::Memory>> buffers,
                           uint32_t groups, std::vector<uint8_t> push)
{
  DispatchStage stage;
  stage.shader  = &shader;
  stage.buffers = std::move(buffers);
  stage.groups  = kp::Workgroup({groups, 1, 1});
  stage.push    = std::move(push);
  return stage;
}

// Workgroup counts for the element-wise shaders (one element per thread before
// clamping) and for the reduction shaders (two elements per thread).
static uint32_t StreamGroups(N_Vector v)
{
  auto* policy = NVEC_VULKAN_CONTENT(v)->stream_exec_policy;
  const auto n = static_cast<size_t>(NVEC_VULKAN_LENGTH(v));
  assert(policy->blockSize(n) == kLocalSizes[0] &&
         "stream_exec_policy blockSize must match shader LOCAL_SIZE_X");
  return ClampGroups(policy->gridSize(n));
}

static uint32_t ReduceGroups(N_Vector v)
{
  auto* policy = NVEC_VULKAN_CONTENT(v)->reduce_exec_policy;
  const auto n = static_cast<size_t>(NVEC_VULKAN_LENGTH(v));
  assert(policy->blockSize(n) == kLocalSizes[0] &&
         "reduce_exec_policy blockSize must match shader LOCAL_SIZE_X");
  return ClampGroups(policy->gridSize(n));
}

static std::shared_ptr<kp::Memory> Device(N_Vector v)
{
  EnsureTensor(v);
  return NVEC_VULKAN_PRIVATE(v)->device_data;
}

static void DispatchElementwise(ElementwiseOp op, sunrealtype a, sunrealtype b,
                                N_Vector x, N_Vector y, N_Vector z)
{
  struct Push
  {
    double a, b;
    uint32_t op, n, stride, pad;
  };

  const uint32_t groups = StreamGroups(z);
  Push push{a,
            b,
            static_cast<uint32_t>(op),
            static_cast<uint32_t>(NVEC_VULKAN_LENGTH(z)),
            groups * kLocalSizes[0],
            0};
  RunCached(z, {Stage(GetElementwiseSpirv(),
                      {Device(x), Device(y ? y : x), Device(z)}, groups,
                      PushBytes(push))});
  N_VMarkHostNeedsUpdate_Vulkan(z);
}

// Two-pass reduction: `first` writes one partial result per workgroup into
// the owner's scratch, `final` combines them into a single value, and only
// that value is downloaded.
struct FinalPush
{
  uint32_t n, pad0, pad1, pad2;
};

static void RunReduction(N_Vector owner, const std::vector<uint32_t>& first,
                         std::vector<std::shared_ptr<kp::Memory>> inputs,
                         std::vector<uint8_t> firstPush, uint32_t groups,
                         const std::vector<uint32_t>& final,
                         const std::shared_ptr<kp::Tensor>& partial,
                         const std::shared_ptr<kp::Tensor>& result)
{
  FinalPush finalPush{groups, 0, 0, 0};

  inputs.push_back(partial);
  RunCached(owner,
            {Stage(first, std::move(inputs), groups, std::move(firstPush)),
             Stage(final, {partial, result}, 1, PushBytes(finalPush))},
            {result});
}

struct ReducePush
{
  uint32_t n, numGroups, useMask, pad;
};

// Reduction of real values; returns the combined result.
static sunrealtype ReduceReal(N_Vector owner, const std::vector<uint32_t>& first,
                              std::vector<std::shared_ptr<kp::Memory>> inputs,
                              const std::vector<uint32_t>& final,
                              bool useMask = false)
{
  auto* priv            = NVEC_VULKAN_PRIVATE(owner);
  const uint32_t groups = ReduceGroups(owner);
  auto partial          = Scratch(priv, priv->real_partial, groups, false);
  auto result           = Scratch(priv, priv->real_result, 1, false);
  ReducePush push{static_cast<uint32_t>(NVEC_VULKAN_LENGTH(owner)), groups,
                  useMask ? 1u : 0u, 0};
  RunReduction(owner, first, std::move(inputs), PushBytes(push), groups, final,
               partial, result);
  return result->data<sunrealtype>()[0];
}

// Element-wise pass that also raises a flag (any zero, any violation);
// returns whether the flag was raised anywhere.
static bool ReduceFlag(N_Vector owner, const std::vector<uint32_t>& first,
                       std::vector<std::shared_ptr<kp::Memory>> inputs)
{
  auto* priv            = NVEC_VULKAN_PRIVATE(owner);
  const uint32_t groups = StreamGroups(owner);
  auto partial          = Scratch(priv, priv->flag_partial, groups, true);
  auto result           = Scratch(priv, priv->flag_result, 1, true);
  ReducePush push{static_cast<uint32_t>(NVEC_VULKAN_LENGTH(owner)), groups, 0, 0};
  RunReduction(owner, first, std::move(inputs), PushBytes(push), groups,
               GetFinalOrReduceSpirv(), partial, result);
  return result->data<uint32_t>()[0] != 0;
}

static sunrealtype DispatchDotProdReduction(N_Vector x, N_Vector y)
{
  return ReduceReal(x, GetDotProdSpirv(), {Device(x), Device(y)},
                    GetFinalSumReduceSpirv());
}

static sunrealtype DispatchMaxNormReduction(N_Vector x)
{
  return ReduceReal(x, GetMaxNormSpirv(), {Device(x)}, GetFinalMaxReduceSpirv());
}

// Weighted squared sum (used by WrmsNorm, WL2Norm, WSqrSum). Without a mask
// the shader ignores its mask binding, so X is bound there.
static sunrealtype DispatchWSqrSumReduction(N_Vector x, N_Vector w, N_Vector id,
                                            bool useMask)
{
  return ReduceReal(x, GetWSqrSumSpirv(),
                    {Device(x), Device(w), Device(useMask ? id : x)},
                    GetFinalSumReduceSpirv(), useMask);
}

// Like the serial vector: SUN_BIG_REAL when every denominator is zero,
// otherwise the smallest quotient (which may be +inf).
static sunrealtype DispatchMinQuotientReduction(N_Vector num, N_Vector denom)
{
  auto* priv            = NVEC_VULKAN_PRIVATE(num);
  const uint32_t groups = ReduceGroups(num);
  auto partial          = Scratch(priv, priv->real_partial, groups, false);
  auto result           = Scratch(priv, priv->real_result, 1, false);
  auto partialFound     = Scratch(priv, priv->found_partial, groups, true);
  auto found            = Scratch(priv, priv->found_result, 1, true);
  ReducePush push{static_cast<uint32_t>(NVEC_VULKAN_LENGTH(num)), groups, 0, 0};
  FinalPush finalPush{groups, 0, 0, 0};
  RunCached(num,
            {Stage(GetMinQuotientSpirv(),
                   {Device(num), Device(denom), partial, partialFound}, groups,
                   PushBytes(push)),
             Stage(GetFinalMinReduceSpirv(), {partial, result}, 1,
                   PushBytes(finalPush)),
             Stage(GetFinalOrReduceSpirv(), {partialFound, found}, 1,
                   PushBytes(finalPush))},
            {result, found});
  return found->data<uint32_t>()[0] != 0 ? result->data<sunrealtype>()[0]
                                         : SUN_BIG_REAL;
}

// z = 1/x; returns false if any x == 0
static sunbooleantype DispatchInvTest(N_Vector x, N_Vector z)
{
  const bool hasZero = ReduceFlag(x, GetInvTestSpirv(), {Device(x), Device(z)});
  N_VMarkHostNeedsUpdate_Vulkan(z);
  return hasZero ? SUNFALSE : SUNTRUE;
}

static sunbooleantype DispatchConstrMask(N_Vector c, N_Vector x, N_Vector m)
{
  const bool hasViolation = ReduceFlag(x, GetConstrMaskSpirv(),
                                       {Device(c), Device(x), Device(m)});
  N_VMarkHostNeedsUpdate_Vulkan(m);
  return hasViolation ? SUNFALSE : SUNTRUE;
}

// GPU-accelerated scale-add (Z = c * X + Y)
static void DispatchScaleAdd(sunrealtype c, N_Vector x, N_Vector y, N_Vector z)
{
  DispatchElementwise(ElementwiseOp::LinearSum, c, ONE, x, y, z);
}

// ---------------------------------------------------------------------------
// Constructors and destructors
// ---------------------------------------------------------------------------

N_Vector N_VNewEmpty_Vulkan(SUNContext sunctx)
{
  if (!N_VSupportsDouble_Vulkan())
  {
    fprintf(stderr, "Vulkan N_Vector requires shaderFloat64 on this device\n");
    return nullptr;
  }
  if (!WorkgroupSizeSupported())
  {
    SUNHandleErrWithFmtMsg(__LINE__, __func__, __FILE__,
                           "Vulkan N_Vector needs %u-thread workgroups, which "
                           "this device does not support",
                           SUN_ERR_EXT_FAIL, sunctx, kLocalSizes[0]);
    return nullptr;
  }
  N_Vector v = N_VNewEmpty(sunctx);
  if (v == NULL) { return NULL; }

  // Zeroed so N_VDestroy is safe if a later allocation fails.
  v->content = (N_VectorContent_Vulkan)calloc(1, sizeof(_N_VectorContent_Vulkan));
  if (v->content == NULL)
  {
    N_VDestroy(v);
    return NULL;
  }

  auto* priv = new (std::nothrow) PrivateVectorContent_Vulkan();
  if (priv == nullptr)
  {
    N_VDestroy(v);
    return NULL;
  }
  NVEC_VULKAN_CONTENT(v)->priv = priv;

  NVEC_VULKAN_LENGTH(v) = 0;
  v                     = FinishConstruction(v, __func__,
                                             [&]
                                             {
                           NVEC_VULKAN_CONTENT(v)->stream_exec_policy =
                             new ExecPolicy(256);
                           NVEC_VULKAN_CONTENT(v)->reduce_exec_policy =
                             new AtomicReduceExecPolicy(256);
                           priv->manager = SUNDIALS_VK_GetSharedManager();
                           priv->tensor_memory_type =
                             DetectTensorMemoryType(priv->manager);
                         });
  if (v == NULL) { return NULL; }

  // Attach operations
  v->ops->nvgetvectorid           = N_VGetVectorID_Vulkan;
  v->ops->nvclone                 = N_VClone_Vulkan;
  v->ops->nvcloneempty            = N_VCloneEmpty_Vulkan;
  v->ops->nvdestroy               = N_VDestroy_Vulkan;
  v->ops->nvspace                 = N_VSpace_Vulkan;
  v->ops->nvgetlength             = N_VGetLength_Vulkan;
  v->ops->nvgetlocallength        = N_VGetLength_Vulkan;
  v->ops->nvgetarraypointer       = N_VGetHostArrayPointer_Vulkan;
  v->ops->nvgetdevicearraypointer = N_VGetDeviceArrayPointer_Vulkan;
  v->ops->nvsetarraypointer       = N_VSetHostArrayPointer_Vulkan;

  v->ops->nvlinearsum    = N_VLinearSum_Vulkan;
  v->ops->nvconst        = N_VConst_Vulkan;
  v->ops->nvprod         = N_VProd_Vulkan;
  v->ops->nvdiv          = N_VDiv_Vulkan;
  v->ops->nvscale        = N_VScale_Vulkan;
  v->ops->nvabs          = N_VAbs_Vulkan;
  v->ops->nvinv          = N_VInv_Vulkan;
  v->ops->nvaddconst     = N_VAddConst_Vulkan;
  v->ops->nvdotprod      = N_VDotProd_Vulkan;
  v->ops->nvmaxnorm      = N_VMaxNorm_Vulkan;
  v->ops->nvmin          = N_VMin_Vulkan;
  v->ops->nvl1norm       = N_VL1Norm_Vulkan;
  v->ops->nvinvtest      = N_VInvTest_Vulkan;
  v->ops->nvconstrmask   = N_VConstrMask_Vulkan;
  v->ops->nvminquotient  = N_VMinQuotient_Vulkan;
  v->ops->nvwrmsnorm     = N_VWrmsNorm_Vulkan;
  v->ops->nvwrmsnormmask = N_VWrmsNormMask_Vulkan;
  v->ops->nvwl2norm      = N_VWL2Norm_Vulkan;
  v->ops->nvcompare      = N_VCompare_Vulkan;

  // fused ops
  v->ops->nvlinearcombination = N_VLinearCombination_Vulkan;
  v->ops->nvscaleaddmulti     = N_VScaleAddMulti_Vulkan;
  v->ops->nvdotprodmulti      = N_VDotProdMulti_Vulkan;

  // vector array operations
  v->ops->nvlinearsumvectorarray     = N_VLinearSumVectorArray_Vulkan;
  v->ops->nvscalevectorarray         = N_VScaleVectorArray_Vulkan;
  v->ops->nvconstvectorarray         = N_VConstVectorArray_Vulkan;
  v->ops->nvscaleaddmultivectorarray = N_VScaleAddMultiVectorArray_Vulkan;
  v->ops->nvlinearcombinationvectorarray = N_VLinearCombinationVectorArray_Vulkan;
  v->ops->nvwrmsnormvectorarray     = N_VWrmsNormVectorArray_Vulkan;
  v->ops->nvwrmsnormmaskvectorarray = N_VWrmsNormMaskVectorArray_Vulkan;

  // optional reductions
  v->ops->nvwsqrsumlocal     = N_VWSqrSumLocal_Vulkan;
  v->ops->nvwsqrsummasklocal = N_VWSqrSumMaskLocal_Vulkan;

  // XBraid support
  v->ops->nvbufsize   = N_VBufSize_Vulkan;
  v->ops->nvbufpack   = N_VBufPack_Vulkan;
  v->ops->nvbufunpack = N_VBufUnpack_Vulkan;

  v->ops->nvprint     = N_VPrint_Vulkan;
  v->ops->nvprintfile = N_VPrintFile_Vulkan;

  return v;
}

// Reports a length the device cannot hold; returns whether it fits.
static bool CheckNewLength(sunindextype length, SUNContext sunctx,
                           const char* func)
{
  if (LengthFits(length)) { return true; }
  SUNHandleErrWithFmtMsg(__LINE__, func, __FILE__,
                         "vector length %lld is outside [0, %lld] for this "
                         "device",
                         SUN_ERR_ARG_OUTOFRANGE, sunctx,
                         static_cast<long long>(length),
                         static_cast<long long>(MaxVectorLength()));
  return false;
}

N_Vector N_VNew_Vulkan(sunindextype length, SUNContext sunctx)
{
  if (!N_VSupportsDouble_Vulkan() || !CheckNewLength(length, sunctx, __func__))
  {
    return NULL;
  }
  N_Vector v = N_VNewEmpty_Vulkan(sunctx);
  return FinishConstruction(v, __func__,
                            [&]
                            {
                              NVEC_VULKAN_LENGTH(v) = length;
                              NVEC_VULKAN_PRIVATE(v)->host_data =
                                std::vector(length,
                                            static_cast<sunrealtype>(ZERO));
                            });
}

N_Vector N_VMake_Vulkan(sunindextype length, sunrealtype* h_vdata,
                        sunrealtype* d_vdata, SUNContext sunctx)
{
  if (!N_VSupportsDouble_Vulkan() || !CheckNewLength(length, sunctx, __func__))
  {
    return NULL;
  }
  N_Vector v = N_VNewEmpty_Vulkan(sunctx);
  return FinishConstruction(v, __func__,
                            [&]
                            {
                              NVEC_VULKAN_LENGTH(v) = length;

                              // Set up host buffer
                              if (h_vdata != nullptr)
                              {
                                NVEC_VULKAN_PRIVATE(v)->host_data =
                                  std::vector(h_vdata, h_vdata + length);
                                N_VMarkDeviceNeedsUpdate_Vulkan(v);
                              }
                              else
                              {
                                NVEC_VULKAN_PRIVATE(v)->host_data =
                                  std::vector(length,
                                              static_cast<sunrealtype>(ZERO));
                              }

                              if (d_vdata != NULL)
                              {
                                auto* priv = NVEC_VULKAN_PRIVATE(v);
                                const auto memory_type = priv->tensor_memory_type;
                                priv->device_data =
                                  priv->manager
                                    ->tensor(d_vdata,
                                             static_cast<uint32_t>(length),
                                             sizeof(sunrealtype),
                                             kp::Memory::dataType<sunrealtype>(),
                                             memory_type);
                                // The initial data lands in the staging buffer of a device-local tensor.
                                if (!UsesSharedMemory(priv))
                                {
                                  priv->upload = priv->manager->sequence();
                                  priv->upload->record<kp::OpSyncDevice>(
                                    {priv->device_data});
                                  priv->upload->eval();
                                }
                                // Without host data the mirror is zero and the device copy is newer.
                                if (h_vdata == nullptr)
                                {
                                  priv->host_needs_update = true;
                                }
                              }
                              else if (h_vdata != nullptr) { CopyToDevice(v); }
                            });
}

SUNErrCode N_VSetKernelExecPolicy_Vulkan(N_Vector x,
                                         SUNVulkanExecPolicy* stream_exec_policy,
                                         SUNVulkanExecPolicy* reduce_exec_policy)
{
  if (stream_exec_policy == NULL || reduce_exec_policy == NULL)
  {
    return SUN_ERR_ARG_OUTOFRANGE;
  }

  delete NVEC_VULKAN_CONTENT(x)->stream_exec_policy;
  delete NVEC_VULKAN_CONTENT(x)->reduce_exec_policy;

  NVEC_VULKAN_CONTENT(x)->stream_exec_policy = stream_exec_policy->clone();
  NVEC_VULKAN_CONTENT(x)->reduce_exec_policy = reduce_exec_policy->clone();
  return SUN_SUCCESS;
}

N_Vector N_VCloneEmpty_Vulkan(N_Vector w)
{
  N_Vector v = N_VNewEmpty_Vulkan(w->sunctx);
  if (v == NULL) { return NULL; }

  NVEC_VULKAN_LENGTH(v)           = NVEC_VULKAN_LENGTH(w);
  NVEC_VULKAN_PRIVATE(v)->manager = NVEC_VULKAN_PRIVATE(w)->manager;
  NVEC_VULKAN_PRIVATE(v)->tensor_memory_type =
    NVEC_VULKAN_PRIVATE(w)->tensor_memory_type;

  return v;
}

N_Vector N_VClone_Vulkan(N_Vector w)
{
  N_Vector v = N_VCloneEmpty_Vulkan(w);
  return FinishConstruction(v, __func__,
                            [&]
                            {
                              NVEC_VULKAN_PRIVATE(v)->host_data =
                                std::vector<sunrealtype>(NVEC_VULKAN_LENGTH(w));
                            });
}

void N_VDestroy_Vulkan(N_Vector v)
{
  if (v == NULL) { return; }
  if (v->content)
  {
    auto* priv = NVEC_VULKAN_PRIVATE(v);
    // Other vectors' cached dispatches may still hold this buffer; destroying
    // it frees the device memory now and retires those entries.
    if (priv && priv->device_data) { priv->device_data->destroy(); }
    delete priv;

    delete NVEC_VULKAN_CONTENT(v)->stream_exec_policy;
    delete NVEC_VULKAN_CONTENT(v)->reduce_exec_policy;

    free(v->content);
  }
  N_VFreeEmpty(v);
}

void N_VSpace_Vulkan(N_Vector v, sunindextype* lrw, sunindextype* liw)
{
  *lrw = NVEC_VULKAN_LENGTH(v);
  *liw = 0;
}

// ---------------------------------------------------------------------------
// Core vector operations
// ---------------------------------------------------------------------------

void N_VLinearSum_Vulkan(sunrealtype a, N_Vector x, sunrealtype b, N_Vector y,
                         N_Vector z)
{
  GuardedVoid(
    __func__, [&] { return z->sunctx; },
    [&] { DispatchElementwise(ElementwiseOp::LinearSum, a, b, x, y, z); });
}

void N_VConst_Vulkan(sunrealtype c, N_Vector z)
{
  GuardedVoid(
    __func__, [&] { return z->sunctx; },
    [&] { DispatchElementwise(ElementwiseOp::Const, c, 0.0, z, nullptr, z); });
}

void N_VProd_Vulkan(N_Vector x, N_Vector y, N_Vector z)
{
  GuardedVoid(
    __func__, [&] { return z->sunctx; },
    [&] { DispatchElementwise(ElementwiseOp::Prod, 0.0, 0.0, x, y, z); });
}

void N_VDiv_Vulkan(N_Vector x, N_Vector y, N_Vector z)
{
  GuardedVoid(
    __func__, [&] { return z->sunctx; },
    [&] { DispatchElementwise(ElementwiseOp::Div, 0.0, 0.0, x, y, z); });
}

void N_VScale_Vulkan(sunrealtype c, N_Vector x, N_Vector z)
{
  GuardedVoid(
    __func__, [&] { return z->sunctx; },
    [&] { DispatchElementwise(ElementwiseOp::Scale, c, 0.0, x, nullptr, z); });
}

void N_VAbs_Vulkan(N_Vector x, N_Vector z)
{
  GuardedVoid(
    __func__, [&] { return z->sunctx; },
    [&] { DispatchElementwise(ElementwiseOp::Abs, 0.0, 0.0, x, nullptr, z); });
}

void N_VInv_Vulkan(N_Vector x, N_Vector z)
{
  GuardedVoid(
    __func__, [&] { return z->sunctx; },
    [&] { DispatchElementwise(ElementwiseOp::Inv, 0.0, 0.0, x, nullptr, z); });
}

void N_VAddConst_Vulkan(N_Vector x, sunrealtype b, N_Vector z)
{
  GuardedVoid(
    __func__, [&] { return z->sunctx; }, [&]
    { DispatchElementwise(ElementwiseOp::AddConst, b, 0.0, x, nullptr, z); });
}

sunrealtype N_VDotProd_Vulkan(N_Vector x, N_Vector y)
{
  return Guarded(
    __func__, [&] { return x->sunctx; }, kFailedReduction,
    [&]() -> sunrealtype { return DispatchDotProdReduction(x, y); });
}

sunrealtype N_VMaxNorm_Vulkan(N_Vector x)
{
  return Guarded(
    __func__, [&] { return x->sunctx; }, kFailedReduction,
    [&]() -> sunrealtype { return DispatchMaxNormReduction(x); });
}

sunrealtype N_VWrmsNorm_Vulkan(N_Vector x, N_Vector w)
{
  return Guarded(
    __func__, [&] { return x->sunctx; }, kFailedReduction,
    [&]() -> sunrealtype
    {
      sunrealtype sum = DispatchWSqrSumReduction(x, w, nullptr, false);
      return std::sqrt(sum / NVEC_VULKAN_LENGTH(x));
    });
}

sunrealtype N_VWrmsNormMask_Vulkan(N_Vector x, N_Vector w, N_Vector id)
{
  return Guarded(
    __func__, [&] { return x->sunctx; }, kFailedReduction,
    [&]() -> sunrealtype
    {
      sunrealtype sum = DispatchWSqrSumReduction(x, w, id, true);
      return std::sqrt(sum / NVEC_VULKAN_LENGTH(x));
    });
}

sunrealtype N_VMin_Vulkan(N_Vector x)
{
  return Guarded(
    __func__, [&] { return x->sunctx; }, kFailedReduction,
    [&]() -> sunrealtype
    {
      return ReduceReal(x, GetMinReduceSpirv(), {Device(x)},
                        GetFinalMinReduceSpirv());
    });
}

sunrealtype N_VWL2Norm_Vulkan(N_Vector x, N_Vector w)
{
  return Guarded(
    __func__, [&] { return x->sunctx; }, kFailedReduction,
    [&]() -> sunrealtype
    {
      sunrealtype sum = DispatchWSqrSumReduction(x, w, nullptr, false);
      return std::sqrt(sum);
    });
}

sunrealtype N_VL1Norm_Vulkan(N_Vector x)
{
  return Guarded(
    __func__, [&] { return x->sunctx; }, kFailedReduction,
    [&]() -> sunrealtype
    {
      return ReduceReal(x, GetAbsSumReduceSpirv(), {Device(x)},
                        GetFinalSumReduceSpirv());
    });
}

void N_VCompare_Vulkan(sunrealtype c, N_Vector x, N_Vector z)
{
  GuardedVoid(
    __func__, [&] { return z->sunctx; }, [&]
    { DispatchElementwise(ElementwiseOp::Compare, c, 0.0, x, nullptr, z); });
}

sunbooleantype N_VInvTest_Vulkan(N_Vector x, N_Vector z)
{
  return Guarded(
    __func__, [&] { return x->sunctx; }, static_cast<sunbooleantype>(SUNFALSE),
    [&]() -> sunbooleantype
    {
      EnsureHostDataLength(z, NVEC_VULKAN_LENGTH(x));
      return DispatchInvTest(x, z);
    });
}

sunbooleantype N_VConstrMask_Vulkan(N_Vector c, N_Vector x, N_Vector m)
{
  return Guarded(
    __func__, [&] { return x->sunctx; }, static_cast<sunbooleantype>(SUNFALSE),
    [&]() -> sunbooleantype
    {
      EnsureHostDataLength(m, NVEC_VULKAN_LENGTH(x));
      return DispatchConstrMask(c, x, m);
    });
}

sunrealtype N_VMinQuotient_Vulkan(N_Vector num, N_Vector denom)
{
  return Guarded(
    __func__, [&] { return num->sunctx; }, kFailedReduction,
    [&]() -> sunrealtype { return DispatchMinQuotientReduction(num, denom); });
}

// ---------------------------------------------------------------------------
// Fused ops
// ---------------------------------------------------------------------------

// One pass of the linear combination shader over 1 to 8 terms.
using CombinationTerm = std::pair<sunrealtype, std::shared_ptr<kp::Memory>>;

static DispatchStage LinearCombStage(const std::vector<CombinationTerm>& terms,
                                     std::shared_ptr<kp::Memory> out,
                                     uint32_t n, uint32_t groups)
{
  struct Push
  {
    double c[8];
    uint32_t n, nvec, stride, pad;
  } push{};

  assert(!terms.empty() && terms.size() <= 8);
  push.n      = n;
  push.nvec   = static_cast<uint32_t>(terms.size());
  push.stride = groups * kLocalSizes[0];
  std::vector<std::shared_ptr<kp::Memory>> buffers;
  for (size_t j = 0; j < 8; ++j)
  {
    // Unused bindings repeat the first input; the shader ignores them.
    buffers.push_back(terms[j < terms.size() ? j : 0].second);
    if (j < terms.size()) { push.c[j] = terms[j].first; }
  }
  buffers.push_back(std::move(out));
  return Stage(GetLinearCombSpirv(), std::move(buffers), groups, PushBytes(push));
}

SUNErrCode N_VLinearCombination_Vulkan(int nvec, sunrealtype* c, N_Vector* X,
                                       N_Vector Z)
{
  return Guarded(
    __func__, [&] { return Z->sunctx; },
    static_cast<SUNErrCode>(SUN_ERR_EXT_FAIL),
    [&]() -> SUNErrCode
    {
      if (nvec <= 0 || c == NULL || X == NULL)
      {
        return SUN_ERR_ARG_OUTOFRANGE;
      }

      std::vector<CombinationTerm> terms;
      terms.reserve(nvec);
      for (int j = 0; j < nvec; ++j) { terms.emplace_back(c[j], Device(X[j])); }

      auto* privZ           = NVEC_VULKAN_PRIVATE(Z);
      const auto out        = Device(Z);
      const uint32_t n      = static_cast<uint32_t>(NVEC_VULKAN_LENGTH(Z));
      const uint32_t groups = StreamGroups(Z);
      std::vector<DispatchStage> stages;
      if (nvec <= 8)
      {
        stages.push_back(LinearCombStage(terms, out, n, groups));
      }
      else
      {
        // Accumulate in Z's scratch, which never aliases an input, and write Z
        // only in the last pass, so Z may alias any input.
        auto scratch = Scratch(privZ, privZ->combination_scratch, n, false);
        stages.push_back(LinearCombStage({terms.begin(), terms.begin() + 8},
                                         scratch, n, groups));
        size_t next = 8;
        while (terms.size() - next > 7)
        {
          std::vector<CombinationTerm> chunk{{ONE, scratch}};
          chunk.insert(chunk.end(), terms.begin() + next,
                       terms.begin() + next + 7);
          stages.push_back(LinearCombStage(chunk, scratch, n, groups));
          next += 7;
        }
        std::vector<CombinationTerm> last{{ONE, scratch}};
        last.insert(last.end(), terms.begin() + next, terms.end());
        stages.push_back(LinearCombStage(last, out, n, groups));
      }
      RunCached(Z, std::move(stages));
      N_VMarkHostNeedsUpdate_Vulkan(Z);
      return SUN_SUCCESS;
    });
}

SUNErrCode N_VScaleAddMulti_Vulkan(int nvec, sunrealtype* c, N_Vector X,
                                   N_Vector* Y, N_Vector* Z)
{
  return Guarded(
    __func__, [&] { return X->sunctx; },
    static_cast<SUNErrCode>(SUN_ERR_EXT_FAIL),
    [&]() -> SUNErrCode
    {
      if (nvec <= 0) { return SUN_ERR_ARG_OUTOFRANGE; }

      // Use GPU-accelerated scale-add for each vector pair
      for (int j = 0; j < nvec; j++)
      {
        EnsureHostDataLength(Z[j], NVEC_VULKAN_LENGTH(X));
        DispatchScaleAdd(c[j], X, Y[j], Z[j]);
      }
      return SUN_SUCCESS;
    });
}

SUNErrCode N_VDotProdMulti_Vulkan(int nvec, N_Vector x, N_Vector* Y,
                                  sunrealtype* dotprods)
{
  return Guarded(
    __func__, [&] { return x->sunctx; },
    static_cast<SUNErrCode>(SUN_ERR_EXT_FAIL),
    [&]() -> SUNErrCode
    {
      // Use GPU-accelerated dot product for each vector pair
      for (int j = 0; j < nvec; j++)
      {
        dotprods[j] = DispatchDotProdReduction(x, Y[j]);
      }
      return SUN_SUCCESS;
    });
}

// ---------------------------------------------------------------------------
// Vector array operations
// ---------------------------------------------------------------------------

SUNErrCode N_VLinearSumVectorArray_Vulkan(int nvec, sunrealtype a, N_Vector* X,
                                          sunrealtype b, N_Vector* Y, N_Vector* Z)
{
  return Guarded(
    __func__, [&] { return X[0]->sunctx; },
    static_cast<SUNErrCode>(SUN_ERR_EXT_FAIL),
    [&]() -> SUNErrCode
    {
      for (int j = 0; j < nvec; j++)
      {
        N_VLinearSum_Vulkan(a, X[j], b, Y[j], Z[j]);
      }
      return SUN_SUCCESS;
    });
}

SUNErrCode N_VScaleVectorArray_Vulkan(int nvec, sunrealtype* c, N_Vector* X,
                                      N_Vector* Z)
{
  return Guarded(
    __func__, [&] { return X[0]->sunctx; },
    static_cast<SUNErrCode>(SUN_ERR_EXT_FAIL),
    [&]() -> SUNErrCode
    {
      for (int j = 0; j < nvec; j++) { N_VScale_Vulkan(c[j], X[j], Z[j]); }
      return SUN_SUCCESS;
    });
}

SUNErrCode N_VConstVectorArray_Vulkan(int nvec, sunrealtype c, N_Vector* Z)
{
  return Guarded(
    __func__, [&] { return Z[0]->sunctx; },
    static_cast<SUNErrCode>(SUN_ERR_EXT_FAIL),
    [&]() -> SUNErrCode
    {
      for (int j = 0; j < nvec; j++) { N_VConst_Vulkan(c, Z[j]); }
      return SUN_SUCCESS;
    });
}

SUNErrCode N_VScaleAddMultiVectorArray_Vulkan(int nvec, int nsum,
                                              sunrealtype* a, N_Vector* X,
                                              N_Vector** Y, N_Vector** Z)
{
  return Guarded(
    __func__, [&] { return X[0]->sunctx; },
    static_cast<SUNErrCode>(SUN_ERR_EXT_FAIL),
    [&]() -> SUNErrCode
    {
      if (nvec < 1 || nsum < 1) { return SUN_ERR_ARG_OUTOFRANGE; }

      for (int i = 0; i < nvec; ++i)
        for (int j = 0; j < nsum; ++j)
          N_VLinearSum_Vulkan(a[j], X[i], ONE, Y[j][i], Z[j][i]);
      return SUN_SUCCESS;
    });
}

SUNErrCode N_VLinearCombinationVectorArray_Vulkan(int nvec, int nsum,
                                                  sunrealtype* c, N_Vector** X,
                                                  N_Vector* Z)
{
  return Guarded(
    __func__, [&] { return Z[0]->sunctx; },
    static_cast<SUNErrCode>(SUN_ERR_EXT_FAIL),
    [&]() -> SUNErrCode
    {
      if (nvec < 1 || nsum < 1) { return SUN_ERR_ARG_OUTOFRANGE; }

      std::vector<N_Vector> inputs(nsum);
      for (int j = 0; j < nvec; ++j)
      {
        for (int i = 0; i < nsum; ++i) inputs[i] = X[i][j];
        auto code = N_VLinearCombination_Vulkan(nsum, c, inputs.data(), Z[j]);
        if (code != SUN_SUCCESS) return code;
      }
      return SUN_SUCCESS;
    });
}

SUNErrCode N_VWrmsNormVectorArray_Vulkan(int nvec, N_Vector* X, N_Vector* W,
                                         sunrealtype* nrm)
{
  return Guarded(
    __func__, [&] { return X[0]->sunctx; },
    static_cast<SUNErrCode>(SUN_ERR_EXT_FAIL),
    [&]() -> SUNErrCode
    {
      for (int j = 0; j < nvec; j++)
      {
        nrm[j] = N_VWrmsNorm_Vulkan(X[j], W[j]);
      }
      return SUN_SUCCESS;
    });
}

SUNErrCode N_VWrmsNormMaskVectorArray_Vulkan(int nvec, N_Vector* X, N_Vector* W,
                                             N_Vector id, sunrealtype* nrm)
{
  return Guarded(
    __func__, [&] { return X[0]->sunctx; },
    static_cast<SUNErrCode>(SUN_ERR_EXT_FAIL),
    [&]() -> SUNErrCode
    {
      for (int j = 0; j < nvec; j++)
      {
        nrm[j] = N_VWrmsNormMask_Vulkan(X[j], W[j], id);
      }
      return SUN_SUCCESS;
    });
}

// ---------------------------------------------------------------------------
// Local reductions
// ---------------------------------------------------------------------------

sunrealtype N_VWSqrSumLocal_Vulkan(N_Vector x, N_Vector w)
{
  return Guarded(
    __func__, [&] { return x->sunctx; }, kFailedReduction, [&]() -> sunrealtype
    { return DispatchWSqrSumReduction(x, w, nullptr, false); });
}

sunrealtype N_VWSqrSumMaskLocal_Vulkan(N_Vector x, N_Vector w, N_Vector id)
{
  return Guarded(
    __func__, [&] { return x->sunctx; }, kFailedReduction,
    [&]() -> sunrealtype { return DispatchWSqrSumReduction(x, w, id, true); });
}

// ---------------------------------------------------------------------------
// XBraid buffer ops (host copies)
// ---------------------------------------------------------------------------

SUNErrCode N_VBufSize_Vulkan(N_Vector x, sunindextype* size)
{
  *size = NVEC_VULKAN_LENGTH(x) * sizeof(sunrealtype);
  return SUN_SUCCESS;
}

SUNErrCode N_VBufPack_Vulkan(N_Vector x, void* buf)
{
  return Guarded(
    __func__, [&] { return x->sunctx; },
    static_cast<SUNErrCode>(SUN_ERR_EXT_FAIL),
    [&]() -> SUNErrCode
    {
      CopyFromDevice(x);
      const auto hx = HostData(x);
      std::memcpy(buf, hx.data(), hx.size() * sizeof(sunrealtype));
      return SUN_SUCCESS;
    });
}

SUNErrCode N_VBufUnpack_Vulkan(N_Vector x, void* buf)
{
  return Guarded(
    __func__, [&] { return x->sunctx; },
    static_cast<SUNErrCode>(SUN_ERR_EXT_FAIL),
    [&]() -> SUNErrCode
    {
      EnsureHostDataLength(x, NVEC_VULKAN_LENGTH(x));
      auto hx = HostData(x);
      std::memcpy(hx.data(), buf, hx.size() * sizeof(sunrealtype));
      N_VMarkDeviceNeedsUpdate_Vulkan(x);
      CopyToDevice(x);

      return SUN_SUCCESS;
    });
}

// ---------------------------------------------------------------------------
// Debug print
// ---------------------------------------------------------------------------

void N_VPrint_Vulkan(N_Vector v) { N_VPrintFile_Vulkan(v, stdout); }

void N_VPrintFile_Vulkan(N_Vector v, FILE* outfile)
{
  GuardedVoid(
    __func__, [&] { return v->sunctx; },
    [&]
    {
      CopyFromDevice(v);
      const auto hv = HostData(v);
      for (auto val : hv) { fprintf(outfile, "%g ", val); }
      fprintf(outfile, "\n");
    });
}

// ---------------------------------------------------------------------------
// Enable fused ops (all implemented)
// ---------------------------------------------------------------------------

SUNErrCode N_VEnableFusedOps_Vulkan(N_Vector /*v*/, sunbooleantype /*tf*/)
{
  return SUN_SUCCESS;
}

SUNErrCode N_VEnableLinearCombination_Vulkan(N_Vector /*v*/, sunbooleantype /*tf*/)
{
  return SUN_SUCCESS;
}

SUNErrCode N_VEnableScaleAddMulti_Vulkan(N_Vector /*v*/, sunbooleantype /*tf*/)
{
  return SUN_SUCCESS;
}

SUNErrCode N_VEnableDotProdMulti_Vulkan(N_Vector /*v*/, sunbooleantype /*tf*/)
{
  return SUN_SUCCESS;
}

SUNErrCode N_VEnableLinearSumVectorArray_Vulkan(N_Vector /*v*/,
                                                sunbooleantype /*tf*/)
{
  return SUN_SUCCESS;
}

SUNErrCode N_VEnableScaleVectorArray_Vulkan(N_Vector /*v*/, sunbooleantype /*tf*/)
{
  return SUN_SUCCESS;
}

SUNErrCode N_VEnableConstVectorArray_Vulkan(N_Vector /*v*/, sunbooleantype /*tf*/)
{
  return SUN_SUCCESS;
}

SUNErrCode N_VEnableWrmsNormVectorArray_Vulkan(N_Vector /*v*/,
                                               sunbooleantype /*tf*/)
{
  return SUN_SUCCESS;
}

SUNErrCode N_VEnableWrmsNormMaskVectorArray_Vulkan(N_Vector /*v*/,
                                                   sunbooleantype /*tf*/)
{
  return SUN_SUCCESS;
}

SUNErrCode N_VEnableScaleAddMultiVectorArray_Vulkan(N_Vector /*v*/,
                                                    sunbooleantype /*tf*/)
{
  return SUN_SUCCESS;
}

SUNErrCode N_VEnableLinearCombinationVectorArray_Vulkan(N_Vector /*v*/,
                                                        sunbooleantype /*tf*/)
{
  return SUN_SUCCESS;
}

struct _N_VulkanKernel
{
  // Cache entries hold weak references; destroying the kernel retires them.
  std::shared_ptr<const std::vector<uint32_t>> words;
};

int N_VSupportsDouble_Vulkan(void)
{
  try
  {
    return SUNDIALS_VK_GetManager()->supportsShaderFloat64();
  }
  catch (const std::exception& e)
  {
    fprintf(stderr, "Vulkan: %s\n", e.what());
    return 0;
  }
}

int N_VGetNumCachedDispatches_Vulkan(N_Vector v)
{
  auto* priv = NVEC_VULKAN_PRIVATE(v);
  std::erase_if(priv->dispatches, IsStale);
  return static_cast<int>(priv->dispatches.size());
}

N_VulkanKernel N_VKernelCreate_Vulkan(const uint32_t* words, size_t count)
{
  // A SPIR-V module starts with a five-word header beginning with the magic
  // number. Malformed modules are otherwise only caught when the pipeline is
  // built, where Kompute cannot report errors.
  constexpr uint32_t spirvMagic = 0x07230203u;
  if (!words || count < 5 || words[0] != spirvMagic)
  {
    fprintf(stderr, "Vulkan kernel: not a SPIR-V module\n");
    return nullptr;
  }
  try
  {
    return new _N_VulkanKernel{
      std::make_shared<const std::vector<uint32_t>>(words, words + count)};
  }
  catch (...)
  {
    return nullptr;
  }
}

void N_VKernelDestroy_Vulkan(N_VulkanKernel kernel) { delete kernel; }

int N_VKernelRun_Vulkan(N_VulkanKernel kernel, int count, N_Vector* vectors,
                        const uint32_t* groups, const void* push,
                        size_t push_size, uint64_t written_mask)
{
  if (!kernel || count <= 0 || count > 64 || !vectors || !groups ||
      (push_size && !push))
    return -1;
  try
  {
    const auto& limits = DeviceLimits();
    if (push_size % 4 != 0 || push_size > limits.maxPushConstantsSize)
    {
      fprintf(stderr,
              "Vulkan kernel: push constants must be a multiple of 4 bytes "
              "and at most %u bytes, got %zu\n",
              limits.maxPushConstantsSize, push_size);
      return -1;
    }
    for (int d = 0; d < 3; ++d)
    {
      if (groups[d] == 0 || groups[d] > limits.maxComputeWorkGroupCount[d])
      {
        fprintf(stderr,
                "Vulkan kernel: group count %u in dimension %d must be "
                "between 1 and %u\n",
                groups[d], d, limits.maxComputeWorkGroupCount[d]);
        return -1;
      }
    }

    DispatchStage stage;
    stage.shader      = kernel->words.get();
    stage.kernel      = kernel->words;
    stage.user_kernel = true;
    stage.groups = kp::Workgroup({groups[0], groups[1], groups[2]});
    int owner    = 0;
    for (int i = 0; i < count; ++i)
    {
      if (!vectors[i]) return -1;
      stage.buffers.push_back(Device(vectors[i]));
      if (written_mask & (uint64_t(1) << i)) owner = i;
    }
    stage.push.resize(push_size);
    if (push_size) std::memcpy(stage.push.data(), push, push_size);
    RunCached(vectors[owner], {std::move(stage)});
    for (int i = 0; i < count; ++i)
      if (written_mask & (uint64_t(1) << i))
        N_VMarkHostNeedsUpdate_Vulkan(vectors[i]);
    return 0;
  }
  catch (const std::exception& e)
  {
    fprintf(stderr, "Vulkan kernel: %s\n", e.what());
    return -1;
  }
}
