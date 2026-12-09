/* -----------------------------------------------------------------
 * Programmer(s): David J. Gardner @ LLNL
 * -----------------------------------------------------------------
 * SUNDIALS Copyright Start
 * Copyright (c) 2025, Lawrence Livermore National Security,
 * University of Maryland Baltimore County, and the SUNDIALS contributors.
 * Copyright (c) 2013-2025, Lawrence Livermore National Security
 * and Southern Methodist University.
 * Copyright (c) 2002-2013, Lawrence Livermore National Security.
 * All rights reserved.
 *
 * See the top-level LICENSE and NOTICE files for details.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 * SUNDIALS Copyright End
 * -----------------------------------------------------------------
 * This is the testing routine to check the Vulkan NVECTOR module
 * implementation.
 * -----------------------------------------------------------------*/

#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <sundials_arkode_vulkan.h>
#include <unistd.h>
#include <vector>

#include "test_nvector.h"

/* Compile a Slang compute shader to SPIR-V with slangc, which must be on PATH
 * for these test kernels (the built-in vector shaders are compiled at build
 * time). Returns no words on failure. */
static std::vector<uint32_t> CompileKernel(const std::string& source)
{
  namespace fs       = std::filesystem;
  const fs::path dir = fs::temp_directory_path() /
                       ("test-nvector-vulkan-" + std::to_string(getpid()));
  fs::create_directories(dir);
  std::ofstream(dir / "kernel.slang") << source;
  const std::string cmd =
    "slangc -target spirv -profile cs_6_2 -entry main -o " +
    (dir / "kernel.spv").string() + " " + (dir / "kernel.slang").string();
  std::vector<uint32_t> words;
  if (std::system(cmd.c_str()) == 0)
  {
    std::ifstream in(dir / "kernel.spv", std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)),
                            std::istreambuf_iterator<char>());
    words.resize(bytes.size() / sizeof(uint32_t));
    std::memcpy(words.data(), bytes.data(), words.size() * sizeof(uint32_t));
  }
  std::error_code ec;
  fs::remove_all(dir, ec);
  return words;
}

/* ----------------------------------------------------------------------
 * Main NVector Testing Routine
 * --------------------------------------------------------------------*/
int main(int argc, char* argv[])
{
  int fails = 0;             /* counter for test failures */
  int retval;                /* function return value     */
  sunindextype length;       /* vector length             */
  N_Vector U, V, W, X, Y, Z; /* test vectors              */
  int print_timing;          /* turn timing on/off        */

  Test_Init(SUN_COMM_NULL);

  /* check input and set vector length */
  if (argc < 3)
  {
    printf("ERROR: TWO (2) Inputs required: vector length, print timing \n");
    Test_Finalize();
    return (-1);
  }

  length = (sunindextype)atol(argv[1]);
  if (length <= 0)
  {
    printf("ERROR: length of vector must be a positive integer \n");
    Test_Finalize();
    return (-1);
  }

  print_timing = atoi(argv[2]);
  SetTiming(print_timing, 0);

  printf("Testing Vulkan N_Vector \n");
  printf("Vector length %ld \n", (long int)length);

  /* Create new vectors */
  W = N_VNewEmpty_Vulkan(sunctx);
  if (W == NULL)
  {
    printf("FAIL: Unable to create a new empty vector \n\n");
    Test_Finalize();
    return (1);
  }

  /* attach length to empty vector so set/get array pointer tests have size */
  N_VectorContent_Vulkan wcontent = (N_VectorContent_Vulkan)W->content;
  wcontent->length                = length;

  X = N_VNew_Vulkan(length, sunctx);
  if (X == NULL)
  {
    N_VDestroy(W);
    printf("FAIL: Unable to create a new vector \n\n");
    Test_Finalize();
    return (1);
  }

  /* Check vector ID */
  fails += Test_N_VGetVectorID(X, SUNDIALS_NVEC_CUSTOM, 0);

  /* Check vector length */
  fails += Test_N_VGetLength(X, 0);

  /* Check vector communicator */
  fails += Test_N_VGetCommunicator(X, SUN_COMM_NULL, 0);

  /* Test clone functions */
  fails += Test_N_VCloneEmpty(X, 0);
  fails += Test_N_VClone(X, length, 0);
  fails += Test_N_VCloneEmptyVectorArray(5, X, 0);
  fails += Test_N_VCloneVectorArray(5, X, length, 0);

  /* Test setting/getting array data */
  fails += Test_N_VSetArrayPointer(W, length, 0);
  fails += Test_N_VGetArrayPointer(X, length, 0);

  /* Clone additional vectors for testing */
  Y = N_VClone(X);
  if (Y == NULL)
  {
    N_VDestroy(W);
    N_VDestroy(X);
    printf("FAIL: Unable to create a new vector \n\n");
    Test_Finalize();
    return (1);
  }

  Z = N_VClone(X);
  if (Z == NULL)
  {
    N_VDestroy(W);
    N_VDestroy(X);
    N_VDestroy(Y);
    printf("FAIL: Unable to create a new vector \n\n");
    Test_Finalize();
    return (1);
  }

  /* Device operations must leave the host mirror untouched until explicit copy. */
  {
    auto host = N_VGetHostArrayPointer_Vulkan(Z);
    for (sunindextype i = 0; i < length; ++i) host[i] = -123.0;
    N_VMarkDeviceNeedsUpdate_Vulkan(Z);
    N_VCopyToDevice_Vulkan(Z);
    N_VConst_Vulkan(1.000000000001, Z);
    N_VScale_Vulkan(2.0, Z, Z);
    if (host[0] != -123.0)
    {
      ++fails;
      printf("FAIL: implicit host download\n");
    }
    N_VCopyFromDevice_Vulkan(Z);
    if (std::abs(host[0] - 2.000000000002) > 1e-14)
    {
      ++fails;
      printf("FAIL: double precision chain\n");
    }
  }

  /* An explicit upload also works after modifying a previously synchronized mirror. */
  {
    auto host = N_VGetHostArrayPointer_Vulkan(Z);
    for (sunindextype i = 0; i < length; ++i) host[i] = 3.0;
    N_VCopyToDevice_Vulkan(Z);
    N_VScale_Vulkan(2.0, Z, Z);
    N_VCopyFromDevice_Vulkan(Z);
    if (host[0] != 6.0)
    {
      ++fails;
      printf("FAIL: repeated explicit upload\n");
    }
  }

  /* More than eight inputs: Z aliases an input after the first pass and one
   * input repeats. The second call replays the cached passes through Z's
   * scratch vector. Destroying the inputs afterwards retires the cache
   * entries that refer to them before Z is used again. */
  {
    const int nvec = 11;
    std::vector<N_Vector> distinct;
    N_Vector inputs[nvec];
    sunrealtype coefficients[nvec];
    for (int j = 0; j < 9; ++j)
    {
      distinct.push_back(N_VClone(Z));
      N_VConst_Vulkan(j + 1.0, distinct.back());
      inputs[j] = distinct.back();
    }
    inputs[9]  = Z;
    inputs[10] = distinct[3];
    for (int j = 0; j < nvec; ++j) coefficients[j] = 0.5 + 0.25 * j;

    sunrealtype z = 100.0;
    N_VConst_Vulkan(z, Z);
    const int baseline = N_VGetNumCachedDispatches_Vulkan(Z);
    for (int call = 0; call < 2; ++call)
    {
      sunrealtype expected = coefficients[9] * z + coefficients[10] * 4.0;
      for (int j = 0; j < 9; ++j) expected += coefficients[j] * (j + 1.0);
      N_VLinearCombination_Vulkan(nvec, coefficients, inputs, Z);
      N_VCopyFromDevice_Vulkan(Z);
      auto host = N_VGetHostArrayPointer_Vulkan(Z);
      if (std::abs(host[0] - expected) > 1e-12 ||
          std::abs(host[length - 1] - expected) > 1e-12)
      {
        ++fails;
        printf("FAIL: linear combination of %d inputs, call %d\n", nvec, call);
      }
      z = expected;
    }

    /* Both calls share one cache entry, and four sums add one each. */
    for (int j = 0; j < 4; ++j)
      N_VLinearSum_Vulkan(ONE, distinct[j], ONE, Z, Z);
    z += 1.0 + 2.0 + 3.0 + 4.0;
    const int cached = N_VGetNumCachedDispatches_Vulkan(Z);

    /* Destroying the inputs retires those five entries. The in-place scale
     * reuses Z's existing element-wise entry (the operation is a push
     * constant). */
    for (auto v : distinct) N_VDestroy(v);
    N_VScale_Vulkan(2.0, Z, Z);
    N_VCopyFromDevice_Vulkan(Z);
    const int remaining = N_VGetNumCachedDispatches_Vulkan(Z);
    if (std::abs(N_VGetHostArrayPointer_Vulkan(Z)[0] - 2.0 * z) > 1e-12 ||
        cached != baseline + 5 || remaining != baseline)
    {
      ++fails;
      printf("FAIL: operation after destroying cached inputs (cache %d -> %d, "
             "baseline %d)\n",
             cached, remaining, baseline);
    }
  }

  /* Host data given to N_VMake_Vulkan is uploaded. */
  {
    std::vector<sunrealtype> host_init(length, 5.0);
    N_Vector made = N_VMake_Vulkan(length, host_init.data(), nullptr, sunctx);
    if (made == NULL)
    {
      ++fails;
      printf("FAIL: N_VMake_Vulkan with host data\n");
    }
    else
    {
      N_VScale_Vulkan(2.0, made, Z);
      N_VCopyFromDevice_Vulkan(Z);
      const sunrealtype dot = N_VDotProd_Vulkan(made, made);
      if (N_VGetHostArrayPointer_Vulkan(Z)[length - 1] != 10.0 ||
          dot != 25.0 * length)
      {
        ++fails;
        printf("FAIL: host data from N_VMake_Vulkan\n");
      }
      N_VDestroy(made);
    }
  }

  /* Infinite minima match the serial vector: N_VMin of all +inf is +inf, an
   * infinite smallest quotient is +inf, and no nonzero denominator at all
   * gives SUN_BIG_REAL. */
  {
    const sunrealtype inf = std::numeric_limits<sunrealtype>::infinity();
    N_Vector denom        = N_VClone(Z);
    N_VConst_Vulkan(inf, Z);
    N_VConst_Vulkan(ONE, denom);
    const sunrealtype minimum  = N_VMin_Vulkan(Z);
    const sunrealtype quotient = N_VMinQuotient_Vulkan(Z, denom);
    N_VConst_Vulkan(ZERO, denom);
    const sunrealtype none = N_VMinQuotient_Vulkan(Z, denom);
    if (!(std::isinf(minimum) && minimum > 0) ||
        !(std::isinf(quotient) && quotient > 0) || none != SUN_BIG_REAL)
    {
      ++fails;
      printf("FAIL: infinite minima (min %g, quotient %g, none %g)\n", minimum,
             quotient, none);
    }
    N_VDestroy(denom);
  }

  /* Device-only initial data reaches the host mirror on download. */
  {
    std::vector<sunrealtype> device_init(length, 7.0);
    N_Vector made = N_VMake_Vulkan(length, nullptr, device_init.data(), sunctx);
    if (made == NULL)
    {
      ++fails;
      printf("FAIL: N_VMake_Vulkan with device data\n");
    }
    else
    {
      N_VCopyFromDevice_Vulkan(made);
      if (N_VGetHostArrayPointer_Vulkan(made)[length - 1] != 7.0)
      {
        ++fails;
        printf("FAIL: device data from N_VMake_Vulkan\n");
      }
      N_VDestroy(made);
    }
  }

  /* Lengths the device cannot hold are rejected at creation. A failure inside
   * an operation (here an oversized length set behind the constructor's back)
   * is reported through the context's error handler as SUN_ERR_EXT_FAIL and
   * makes reductions return NaN instead of throwing through the C API. */
  {
    const sunindextype tooLong = static_cast<sunindextype>(1) << 40;
    (void)SUNContext_GetLastError(sunctx);
    N_Vector rejectedNew           = N_VNew_Vulkan(tooLong, sunctx);
    N_Vector rejectedMake          = N_VMake_Vulkan(-1, NULL, NULL, sunctx);
    const SUNErrCode creationError = SUNContext_GetLastError(sunctx);

    N_Vector oversized = N_VNewEmpty_Vulkan(sunctx);
    ((N_VectorContent_Vulkan)oversized->content)->length = tooLong;
    N_VConst_Vulkan(ONE, oversized);
    const SUNErrCode operationError = SUNContext_GetLastError(sunctx);
    const sunrealtype dot           = N_VDotProd_Vulkan(oversized, oversized);
    (void)SUNContext_GetLastError(sunctx);
    N_VDestroy(oversized);

    if (rejectedNew != NULL || rejectedMake != NULL ||
        creationError != SUN_ERR_ARG_OUTOFRANGE ||
        operationError != SUN_ERR_EXT_FAIL || !std::isnan(dot))
    {
      ++fails;
      printf("FAIL: length limits and error reporting (creation %d, "
             "operation %d, dot %g)\n",
             creationError, operationError, dot);
    }
    N_VDestroy(rejectedNew);
    N_VDestroy(rejectedMake);
  }

  /* A module without a SPIR-V header is rejected, and run arguments are
   * checked before the (header-only) module is ever compiled. */
  {
    const uint32_t notSpirv[5]   = {0x12345678u, 0, 0, 1, 0};
    const uint32_t header[5]     = {0x07230203u, 0x00010000u, 0, 1, 0};
    N_VulkanKernel rejected      = N_VKernelCreate_Vulkan(notSpirv, 5);
    N_VulkanKernel truncated     = N_VKernelCreate_Vulkan(header, 4);
    N_VulkanKernel kernel        = N_VKernelCreate_Vulkan(header, 5);
    N_Vector bindings[1]         = {Z};
    const uint32_t groups[3]     = {1, 1, 1};
    const uint32_t zeroGroups[3] = {0, 1, 1};
    const uint32_t push          = 0;
    if (rejected != NULL || truncated != NULL || kernel == NULL ||
        N_VKernelRun_Vulkan(kernel, 1, bindings, groups, &push, 3, 0) != -1 ||
        N_VKernelRun_Vulkan(kernel, 1, bindings, zeroGroups, NULL, 0, 0) != -1)
    {
      ++fails;
      printf("FAIL: kernel argument checks\n");
    }
    N_VKernelDestroy_Vulkan(kernel);
  }

  /* An application kernel runs, and kernels that are created, run and
   * destroyed repeatedly do not accumulate cache entries. */
  {
    const std::vector<uint32_t> words = CompileKernel(R"(
struct Params { uint n; uint pad; };
[[vk::push_constant]] ConstantBuffer<Params> params;
[[vk::binding(0,0)]] RWStructuredBuffer<double> X;
[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x < params.n) X[dtid.x] = X[dtid.x] + 1.0L;
}
)");
    N_Vector bindings[1]              = {Z};
    const uint32_t groups[3] = {static_cast<uint32_t>((length + 255) / 256), 1,
                                1};
    const uint32_t push[2]   = {static_cast<uint32_t>(length), 0};
    N_VConst_Vulkan(ZERO, Z);
    const int baseline = N_VGetNumCachedDispatches_Vulkan(Z);
    int failedRuns     = words.empty() ? 1 : 0;
    for (int cycle = 0; cycle < 5 && !words.empty(); ++cycle)
    {
      N_VulkanKernel kernel = N_VKernelCreate_Vulkan(words.data(), words.size());
      if (!kernel || N_VKernelRun_Vulkan(kernel, 1, bindings, groups, push,
                                         sizeof(push), 1))
      {
        ++failedRuns;
      }
      N_VKernelDestroy_Vulkan(kernel);
    }
    const int cached = N_VGetNumCachedDispatches_Vulkan(Z);
    N_VCopyFromDevice_Vulkan(Z);
    auto host = N_VGetHostArrayPointer_Vulkan(Z);
    if (failedRuns || host[0] != 5.0 || host[length - 1] != 5.0 ||
        cached != baseline)
    {
      ++fails;
      printf("FAIL: application kernels (failed runs %d, value %g, cache %d, "
             "baseline %d)\n",
             failedRuns, host[0], cached, baseline);
    }
  }

  /* One kernel run on the same vectors with an exact and a padded push block
   * (both valid: the pipeline's push range only has to cover the shader's
   * block). Each size needs its own cached pipeline; the third run replays
   * the first one. */
  {
    const std::vector<uint32_t> words = CompileKernel(R"(
struct Params { uint n; uint pad; };
[[vk::push_constant]] ConstantBuffer<Params> params;
[[vk::binding(0,0)]] RWStructuredBuffer<double> X;
[numthreads(256, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID)
{
    if (dtid.x < params.n) X[dtid.x] = X[dtid.x] + 1.0L;
}
)");
    N_VulkanKernel kernel =
      words.empty() ? NULL : N_VKernelCreate_Vulkan(words.data(), words.size());
    N_Vector bindings[1]     = {Z};
    const uint32_t groups[3] = {static_cast<uint32_t>((length + 255) / 256), 1,
                                1};
    const uint32_t push8[2]  = {static_cast<uint32_t>(length), 0};
    const uint32_t push16[4] = {static_cast<uint32_t>(length), 0, 0, 0};
    N_VConst_Vulkan(0.0, Z);
    const int runs[3] =
      {kernel ? N_VKernelRun_Vulkan(kernel, 1, bindings, groups, push8, 8, 1)
              : -1,
       kernel ? N_VKernelRun_Vulkan(kernel, 1, bindings, groups, push16, 16, 1)
              : -1,
       kernel ? N_VKernelRun_Vulkan(kernel, 1, bindings, groups, push8, 8, 1)
              : -1};
    N_VCopyFromDevice_Vulkan(Z);
    auto host = N_VGetHostArrayPointer_Vulkan(Z);
    if (runs[0] != 0 || runs[1] != 0 || runs[2] != 0 || host[0] != 3.0 ||
        host[length - 1] != 3.0)
    {
      ++fails;
      printf("FAIL: kernel push sizes (runs %d %d %d, value %g)\n", runs[0],
             runs[1], runs[2], host[0]);
    }
    N_VKernelDestroy_Vulkan(kernel);
  }

  /* Standard vector operation tests */
  printf("\nTesting standard vector operations:\n\n");

  fails += Test_N_VConst(X, length, 0);
  fails += Test_N_VLinearSum(X, Y, Z, length, 0);
  fails += Test_N_VProd(X, Y, Z, length, 0);
  fails += Test_N_VDiv(X, Y, Z, length, 0);
  fails += Test_N_VScale(X, Z, length, 0);
  fails += Test_N_VAbs(X, Z, length, 0);
  fails += Test_N_VInv(X, Z, length, 0);
  fails += Test_N_VAddConst(X, Z, length, 0);
  fails += Test_N_VDotProd(X, Y, length, 0);
  fails += Test_N_VMaxNorm(X, length, 0);
  fails += Test_N_VWrmsNorm(X, Y, length, 0);
  fails += Test_N_VWrmsNormMask(X, Y, Z, length, 0);
  fails += Test_N_VMin(X, length, 0);
  fails += Test_N_VWL2Norm(X, Y, length, 0);
  fails += Test_N_VL1Norm(X, length, 0);
  fails += Test_N_VCompare(X, Z, length, 0);
  fails += Test_N_VInvTest(X, Z, length, 0);
  fails += Test_N_VConstrMask(X, Y, Z, length, 0);
  fails += Test_N_VMinQuotient(X, Y, length, 0);

  /* Fused and vector array operations tests (disabled) */
  printf("\nTesting fused and vector array operations (disabled):\n\n");

  /* create vector and disable all fused and vector array operations */
  U      = N_VNew_Vulkan(length, sunctx);
  retval = N_VEnableFusedOps_Vulkan(U, SUNFALSE);
  if (U == NULL || retval != 0)
  {
    N_VDestroy(W);
    N_VDestroy(X);
    N_VDestroy(Y);
    N_VDestroy(Z);
    printf("FAIL: Unable to create a new vector \n\n");
    Test_Finalize();
    return (1);
  }

  /* fused operations */
  fails += Test_N_VLinearCombination(U, length, 0);
  fails += Test_N_VScaleAddMulti(U, length, 0);
  fails += Test_N_VDotProdMulti(U, length, 0);

  /* vector array operations */
  fails += Test_N_VLinearSumVectorArray(U, length, 0);
  fails += Test_N_VScaleVectorArray(U, length, 0);
  fails += Test_N_VConstVectorArray(U, length, 0);
  fails += Test_N_VWrmsNormVectorArray(U, length, 0);
  fails += Test_N_VWrmsNormMaskVectorArray(U, length, 0);
  fails += Test_N_VScaleAddMultiVectorArray(U, length, 0);
  fails += Test_N_VLinearCombinationVectorArray(U, length, 0);

  /* Fused and vector array operations tests (enabled) */
  printf("\nTesting fused and vector array operations (enabled):\n\n");

  /* create vector and enable all fused and vector array operations */
  V      = N_VNew_Vulkan(length, sunctx);
  retval = N_VEnableFusedOps_Vulkan(V, SUNTRUE);
  if (V == NULL || retval != 0)
  {
    N_VDestroy(W);
    N_VDestroy(X);
    N_VDestroy(Y);
    N_VDestroy(Z);
    N_VDestroy(U);
    printf("FAIL: Unable to create a new vector \n\n");
    Test_Finalize();
    return (1);
  }

  /* fused operations */
  fails += Test_N_VLinearCombination(V, length, 0);
  fails += Test_N_VScaleAddMulti(V, length, 0);
  fails += Test_N_VDotProdMulti(V, length, 0);

  /* vector array operations */
  fails += Test_N_VLinearSumVectorArray(V, length, 0);
  fails += Test_N_VScaleVectorArray(V, length, 0);
  fails += Test_N_VConstVectorArray(V, length, 0);
  fails += Test_N_VWrmsNormVectorArray(V, length, 0);
  fails += Test_N_VWrmsNormMaskVectorArray(V, length, 0);
  fails += Test_N_VScaleAddMultiVectorArray(V, length, 0);
  fails += Test_N_VLinearCombinationVectorArray(V, length, 0);

  /* local reduction operations (partial support) */
  printf("\nTesting local reduction operations (partial support):\n\n");

  if (X->ops->nvwsqrsumlocal)
  {
    fails += Test_N_VWSqrSumLocal(X, Y, length, 0);
  }
  else { printf("SKIP: N_VWSqrSumLocal not implemented\n"); }

  if (X->ops->nvwsqrsummasklocal)
  {
    fails += Test_N_VWSqrSumMaskLocal(X, Y, Z, length, 0);
  }
  else { printf("SKIP: N_VWSqrSumMaskLocal not implemented\n"); }

  /* XBraid interface operations */
  printf("\nTesting XBraid interface operations:\n\n");

  fails += Test_N_VBufSize(X, length, 0);
  fails += Test_N_VBufPack(X, length, 0);
  fails += Test_N_VBufUnpack(X, length, 0);

  /* Free vectors */
  N_VDestroy(W);
  N_VDestroy(X);
  N_VDestroy(Y);
  N_VDestroy(Z);
  N_VDestroy(U);
  N_VDestroy(V);

  /* Print result */
  if (fails) { printf("FAIL: NVector module failed %i tests \n\n", fails); }
  else { printf("SUCCESS: NVector module passed all tests \n\n"); }

  Test_Finalize();
  return (fails);
}

/* ----------------------------------------------------------------------
 * Implementation specific utility functions for vector tests
 * --------------------------------------------------------------------*/
int check_ans(sunrealtype ans, N_Vector X, sunindextype local_length)
{
  int failure = 0;
  sunindextype i;
  sunrealtype* Xdata;

  N_VCopyFromDevice_Vulkan(X);
  Xdata = N_VGetHostArrayPointer_Vulkan(X);
  if (Xdata == NULL) { return 1; }

  /* check vector data */
  for (i = 0; i < local_length; i++) { failure += SUNRCompare(Xdata[i], ans); }

  return (failure > ZERO) ? (1) : (0);
}

sunbooleantype has_data(N_Vector X)
{
  /* check if data array is non-null */
  return (N_VGetHostArrayPointer_Vulkan(X) == NULL) ? SUNFALSE : SUNTRUE;
}

void set_element(N_Vector X, sunindextype i, sunrealtype val)
{
  /* set i-th element of data array */
  set_element_range(X, i, i, val);
}

void set_element_range(N_Vector X, sunindextype is, sunindextype ie,
                       sunrealtype val)
{
  sunindextype i;

  /* set elements [is,ie] of the data array */
  N_VCopyFromDevice_Vulkan(X);
  sunrealtype* xd = N_VGetHostArrayPointer_Vulkan(X);
  if (xd == NULL) { return; }

  for (i = is; i <= ie; i++) { xd[i] = val; }

  /* refresh helper state so device data matches host modifications */
  N_VSetHostArrayPointer_Vulkan(xd, X);
  N_VCopyToDevice_Vulkan(X);
}

sunrealtype get_element(N_Vector X, sunindextype i)
{
  /* get i-th element of data array */
  N_VCopyFromDevice_Vulkan(X);
  sunrealtype* xd = N_VGetHostArrayPointer_Vulkan(X);
  if (xd == NULL) { return ZERO; }
  return xd[i];
}

double max_time(N_Vector X, double time)
{
  /* not running in parallel, just return input time */
  return (time);
}

void sync_device(N_Vector x)
{
  /* Vector operations complete before they return; host mirrors are refreshed
   * by explicit copies (see check_ans and get_element). */
  (void)x;
}
