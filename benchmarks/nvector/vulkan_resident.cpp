#include <chrono>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <nvector/nvector_serial.h>
#include <sundials_arkode_vulkan.h>

int main()
{
  SUNContext context = nullptr;
  if (SUNContext_Create(SUN_COMM_NULL, &context)) return 1;
  const sunindextype length = 4096000;
  for (bool gpu : {false, true})
  {
    N_Vector inputs[5];
    for (auto& v : inputs)
    {
      v = gpu ? N_VNew_Vulkan(length, context) : N_VNew_Serial(length, context);
      if (!v) return 1;
      N_VConst(1.0, v);
    }
    auto output = N_VClone(inputs[0]);
    if (!gpu) N_VEnableFusedOps_Serial(output, SUNTRUE);
    sunrealtype coefficients[5] = {0.1, 0.2, 0.3, 0.15, 0.25};
    N_VLinearCombination(5, coefficients, inputs, output); // warm pipeline
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < 100; ++i)
      N_VLinearCombination(5, coefficients, inputs, output);
    double ms = std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - start)
                  .count() /
                100;
    if (gpu) N_VCopyFromDevice_Vulkan(output);
    auto data = N_VGetArrayPointer(output);
    if (std::abs(data[length / 2] - 1.0) > 1e-14) return 1;
    printf("%s resident five-vector combination, %ld doubles: %.3f ms\n",
           gpu ? "Vulkan" : "Serial", (long)length, ms);
    N_VDestroy(output);
    for (auto v : inputs) N_VDestroy(v);
  }
  SUNContext_Free(&context);
  return 0;
}
