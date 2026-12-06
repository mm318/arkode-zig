# ARKODE
### Version 6.9.0 (Sep 2026)

**Daniel R. Reynolds,
  Department of Mathematics and Statistics, UMBC**

**David J. Gardner, Carol S. Woodward, and Cody J. Balos,
  Center for Applied Scientific Computing, LLNL**

ARKODE is a package for the solution of stiff, nonstiff, and multirate ordinary
differential equation (ODE) systems (initial value problems) given in linearly
implicit the form
```
M y' = f1(t,y) + f2(t,y), y(t0) = y0.
```
The integration methods implemented in ARKODE include explicit and implicit
Runge-Kutta methods, implicit-explicit (IMEX) additive Runge-Kutta methods, and
multirate infinitesimal (MRI) methods.

ARKODE is part of a the SUNDIALS Suite of Nonlinear and Differential/Algebraic
equation Solvers which consists of ARKODE, CVODE, CVODES, IDA, IDAS, and KINSOL.
It is written in ANSI standard C and can be used in a variety of computing
environments including serial, shared memory, distributed memory, and
accelerator-based (e.g., GPU) systems. This flexibility is obtained from a
modular design that leverages the shared vector, matrix, linear solver, and
nonlinear solver APIs used across SUNDIALS packages.

## Upstream provenance ##

The upstream baseline is the standalone [ARKODE 6.9.0 release archive](https://github.com/LLNL/sundials/releases/download/v7.9.0/arkode-6.9.0.tar.gz),
released September 3, 2026, with SHA-256
`afea8184aa93dc93e94953b31335978233dafbe54810296d5b166103a5894a2f`.
The Zig package uses ARKODE's version number, `6.9.0`; the archive's shared
SUNDIALS infrastructure reports `7.9.0`.

This repository retains the selected ARKODE and shared C/C++ modules, examples,
and tests from that archive. Downstream additions include the Zig build and
bindings, Vulkan vector and memory backends, a serial complex-vector backend,
an aggregate public header, and local benchmark fixes. The upstream release
notes are retained in [CHANGELOG.md](CHANGELOG.md).

The update from ARKODE 6.5.0 includes ExtSTS multirate methods, new Runge–Kutta
tables and defaults, initialization and stage-query APIs, and the automatic
Newton/fixed-point nonlinear solver. `ARKodeSetEpsLin` now uses the supplied
factor directly; applications relying on the previous extra factor of 0.1
should adjust their argument. New pre-step, post-step, and pre-RHS hooks also
change the behavior of `ARKodeSetPostprocessStepFn`: use `ARKodeSetPostStepFn`
for a callback that runs only after successful steps.

## Installation ##

Requires Zig 0.17.1, Slang's `slangc` shader compiler on `PATH`, and Vulkan
development headers and loader. Dependencies are fetched from the source
archives pinned by commit and package hash in `build.zig.zon`.

Build with `zig build -Doptimize=safe`. The `examples`, `test`, `benchmarks`, and
`cdb` steps run examples, tests, benchmarks, and generate `compile_commands.json`,
respectively.

Add the dependency in your `build.zig.zon`:

```
zig fetch --save=arkode_zig https://github.com/mm318/arkode-zig/archive/refs/heads/main.tar.gz
```

Then expose the public Zig module from your `build.zig`:

```
const std = @import("std");

pub fn build(b: *std.Build) !void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const arkode_zig_dep = b.dependency("arkode_zig", .{
        .target = target,
        .optimize = optimize,
    });
    const arkode_zig_mod = arkode_zig_dep.module("arkode-zig");

    const exe_mod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    exe_mod.addImport("arkode-zig", arkode_zig_mod);

    const your_exe = b.addExecutable(.{
        .name = "your-app",
        .root_module = exe_mod,
    });

    b.installArtifact(your_exe);
}
```

Then import it from Zig code:

```
const arkode_zig = @import("arkode-zig");
```

The package dependency name and exported module name intentionally use different spellings:

- dependency name in `build.zig.zon`: `arkode_zig`
- public module exported by this package: `arkode-zig`
- import name in your project: `arkode-zig`

## Contributing ##

Bug fixes or minor changes are preferred via a pull request to the
[SUNDIALS GitHub repository](https://github.com/LLNL/sundials). For more
information on contributing see the [CONTRIBUTING](./CONTRIBUTING.md) file.

## Citing ##

See the [online documentation](https://sundials.readthedocs.io/en/latest/index.html#citing)
or [CITATIONS](./CITATIONS.md) file for information on how to cite SUNDIALS in
any publications reporting work done using SUNDIALS packages.

## Authors ##

The SUNDIALS library has been developed over many years by a number of
contributors. The current SUNDIALS team consists of Cody J. Balos,
David J. Gardner, Alan C. Hindmarsh, Daniel R. Reynolds, Steven B. Roberts, and
Carol S. Woodward. We thank Radu Serban for significant and critical past
contributions.

Other contributors to SUNDIALS include: James Almgren-Bell, Lawrence E. Banks,
Peter N. Brown, George Byrne, Rujeko Chinomona, Scott D. Cohen, Aaron Collier,
Keith E. Grant, Steven L. Lee, Shelby L. Lockhart, John Loffeld, Daniel McGreer,
Yu Pan, Slaven Peles, Cosmin Petra, H. Hunter Schwartz, Jean M. Sexton,
Dan Shumaker, Steve G. Smith, Shahbaj Sohal, Allan G. Taylor,
Hilari C. Tiedeman, Chris White, Ting Yan, and Ulrike M. Yang.

## Acknowledgements ##

This material is based on work supported by the U.S. Department of Energy,
Office of Science, Office of Advanced Scientific Computing Research, Scientific
Discovery through Advanced Computing (SciDAC) program via the Frameworks,
Algorithms, and Scalable Technologies for Mathematics (FASTMath) Institute under
DOE awards DE-AC52-07NA27344 and DE-SC-0021354.

This material is also based on work supported by the U.S. Department of Energy,
Office of Science, Office of Advanced Scientific Computing Research,
Next-Generation Scientific Software Technologies program under contract
DE-AC52-07NA27344.  Additional support is also provided by SciDAC
partnerships with the U.S. Department of Energy’s FES, NP, BES, OE, and BER
offices as well as the LLNL Institutional Scientific Capability Portfolio.


## License ##

SUNDIALS is released under the BSD 3-clause license. See the [LICENSE](./LICENSE)
and [NOTICE](./NOTICE) files for details. All new contributions must be made
under the BSD 3-clause license.

**Please Note** If you are using SUNDIALS with any third party libraries linked
in (e.g., LAPACK, KLU, SuperLU_MT, PETSc, *hypre*, etc.), be sure to review the
respective license of the package as that license may have more restrictive
terms than the SUNDIALS license.

```
SPDX-License-Identifier: BSD-3-Clause

LLNL-CODE-667205  (ARKODE)
UCRL-CODE-155951  (CVODE)
UCRL-CODE-155950  (CVODES)
UCRL-CODE-155952  (IDA)
UCRL-CODE-237203  (IDAS)
LLNL-CODE-665877  (KINSOL)
```


### Device-resident Vulkan vectors

The Vulkan vector stores `sunrealtype` on the device (double in the default
configuration). Double builds require an enabled `shaderFloat64` feature.
Fill `N_VGetHostArrayPointer_Vulkan(v)` and call `N_VCopyToDevice_Vulkan(v)`
to upload. After operations, call `N_VCopyFromDevice_Vulkan(v)` before reading
the host mirror. Vector operations never update that mirror implicitly.
Transfers use bulk copies; reductions return only their scalar or small partial
results. Elementwise operations and combinations cache pipelines and sequences
by shader and bindings. `N_VLinearCombination` fuses up to eight inputs per
pass, including output aliases; larger combinations use a device temporary.

`N_VKernelCreate_Vulkan`, `N_VKernelRun_Vulkan`, and
`N_VKernelDestroy_Vulkan` expose application SPIR-V kernels to C and Zig.
Bindings are vectors in descriptor order; the written mask marks stale host
mirrors. The caller supplies group counts and push bytes matching the shader.
All operations submit synchronously on the shared compute queue. Slang must be
on `PATH` for built-in vector shaders.

`zig build test-vulkan` includes an operation-chain and explicit-copy regression
at a nonmultiple workgroup length. `zig build benchmark-vulkan -Doptimize=fast`
compares warmed resident five-vector combinations with serial at 4,096,000
entries; the same comparison is part of `zig build benchmarks`.
