const std = @import("std");
const builtin = @import("builtin");

const kompute = @import("kompute");
const zcc = @import("compile_commands.zig");

const RunArgs = []const []const u8;

const common_flags: RunArgs = &.{
    // "-g",
    "-DNDEBUG",
    "-DSUNDIALS_STATIC_DEFINE",
};

const c_flags: RunArgs = &.{
    "-std=gnu99",
};

const cpp_flags: RunArgs = &.{
    "-std=c++20",
};

fn is_c(path: []const u8) bool {
    const extension = std.fs.path.extension(path);
    return std.ascii.eqlIgnoreCase(extension, ".c");
}

var kompute_dep: *std.Build.Dependency = undefined;
var kompute_log_level: kompute.LogLevel = .off;

const SundialsFeatures = struct {
    with_klu: bool,
    with_superlumt: bool,
    with_lapack: bool,
};

fn sundials_add_compile_options(
    b: *std.Build,
    target: *std.Build.Step.Compile,
    sources: []const []const u8,
    config_header: *std.Build.Step.ConfigHeader,
) void {
    var has_c = false;
    var has_cpp = false;
    for (sources) |source| {
        if (is_c(source)) {
            target.root_module.addCSourceFile(.{ .file = b.path(source), .flags = common_flags ++ c_flags });
            has_c = true;
        } else {
            target.root_module.addCSourceFile(.{ .file = b.path(source), .flags = common_flags ++ cpp_flags });
            has_cpp = true;
        }
    }

    target.root_module.addConfigHeader(config_header);
    target.root_module.addIncludePath(b.path("core/include/"));
    target.root_module.addIncludePath(b.path("core/src/sundials/"));
    target.root_module.addIncludePath(b.path("extensions/vulkan_real/include/"));

    if (has_c) {
        target.root_module.link_libc = true;
    }
    if (has_cpp) {
        target.root_module.link_libcpp = true;
    }
}

const vulkan_vector_shaders = [_][]const u8{
    "abs_sum_reduce",   "constr_mask",      "dot_prod",        "elementwise",
    "final_max_reduce", "final_min_reduce", "final_or_reduce", "final_sum_reduce",
    "inv_test",         "linear_comb",      "max_norm",        "min_quotient",
    "min_reduce",       "wsqr_sum",
};

/// Compiles the Vulkan vector shaders to SPIR-V and links them into `module` as
/// `nvector_vulkan_<name>_spv` word arrays, so slangc is only needed at build time.
/// The workgroup size must match kLocalSizes, which nvector_vulkan.cpp asserts.
fn addVulkanVectorShaders(b: *std.Build, module: *std.Build.Module) void {
    const generated = b.addWriteFiles();
    var exports: std.ArrayList(u8) = .empty;
    exports.appendSlice(b.allocator,
        \\fn words(comptime bytes: []const u8) [bytes.len / 4]u32 {
        \\    if (bytes.len % 4 != 0) @compileError("SPIR-V is a sequence of 32-bit words");
        \\    return @bitCast(bytes[0..bytes.len].*);
        \\}
        \\
    ) catch @panic("OOM");
    for (vulkan_vector_shaders) |name| {
        const slangc = b.addSystemCommand(&.{ "slangc", "-target", "spirv", "-profile", "cs_6_2", "-entry", "main" });
        slangc.addArgs(&.{ "-DLOCAL_SIZE_X=256", "-DLOCAL_SIZE_Y=1", "-DLOCAL_SIZE_Z=1" });
        slangc.addFileArg(b.path(b.fmt("extensions/vulkan_real/src/nvector/vulkan/shaders/{s}.slang", .{name})));
        slangc.addArg("-o");
        const spv_name = b.fmt("{s}.spv", .{name});
        _ = generated.addCopyFile(slangc.addOutputFileArg(spv_name), spv_name);
        exports.print(b.allocator,
            \\export const nvector_vulkan_{0s}_spv = words(@embedFile("{0s}.spv"));
            \\export const nvector_vulkan_{0s}_spv_words: usize = nvector_vulkan_{0s}_spv.len;
            \\
        , .{name}) catch @panic("OOM");
    }
    const shaders = b.addObject(.{
        .name = "nvector_vulkan_shaders",
        .root_module = b.createModule(.{
            .root_source_file = generated.add("nvector_vulkan_shaders.zig", exports.items),
            .target = module.resolved_target,
            .optimize = module.optimize,
        }),
    });
    module.addObject(shaders);
}

fn sundials_add_library(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.Optimize,
    name: []const u8,
    sources: []const []const u8,
    config_header: *std.Build.Step.ConfigHeader,
) *std.Build.Step.Compile {
    const lib = b.addLibrary(.{
        .name = name,
        .linkage = .static,
        .root_module = b.createModule(.{
            .target = target,
            .optimize = optimize,
        }),
    });

    sundials_add_compile_options(b, lib, sources, config_header);
    if (std.mem.indexOf(u8, name, "vulkan")) |_| {
        lib.root_module.addIncludePath(b.path("extensions/vulkan_real/src/sundials/"));
        lib.root_module.addCMacro(
            "KOMPUTE_OPT_ACTIVE_LOG_LEVEL",
            kompute.LogLevel.getPreprocessorDefine(kompute_log_level),
        );
        const kompute_lib = kompute_dep.artifact("kompute");
        lib.root_module.linkLibrary(kompute_lib);
    }
    if (std.mem.eql(u8, name, "sundials_nvecvulkan")) {
        addVulkanVectorShaders(b, lib.root_module);
    }
    if (std.mem.indexOf(u8, name, "pthread")) |_| {
        lib.root_module.linkSystemLibrary("pthread", .{});
    }

    return lib;
}

fn sundials_add_executable(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.Optimize,
    name: []const u8,
    sources: []const []const u8,
    config_header: *std.Build.Step.ConfigHeader,
    library: *std.Build.Step.Compile,
) *std.Build.Step.Compile {
    const exe = b.addExecutable(.{
        .name = name,
        .root_module = b.createModule(.{
            .target = target,
            .optimize = optimize,
        }),
    });

    sundials_add_compile_options(b, exe, sources, config_header);
    exe.root_module.linkLibrary(library);
    if (std.mem.indexOf(u8, name, "vulkan")) |_| {
        exe.root_module.addIncludePath(b.path("extensions/vulkan_real/src/sundials/"));
        exe.root_module.linkSystemLibrary("vulkan", .{});
    }

    return exe;
}

fn sundials_add_zig_executable(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.Optimize,
    name: []const u8,
    root_source_file: []const u8,
    config_header: *std.Build.Step.ConfigHeader,
    library: *std.Build.Step.Compile,
) *std.Build.Step.Compile {
    const exe = b.addExecutable(.{
        .name = name,
        .root_module = b.createModule(.{
            .root_source_file = b.path(root_source_file),
            .target = target,
            .optimize = optimize,
        }),
    });

    exe.root_module.addConfigHeader(config_header);
    exe.root_module.addIncludePath(b.path("core/include/"));
    exe.root_module.addCMacro("SUNDIALS_STATIC_DEFINE", "");
    exe.root_module.linkLibrary(library);
    exe.root_module.link_libc = true;

    return exe;
}

fn create_arkode_c_module(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.Optimize,
    config_header: *std.Build.Step.ConfigHeader,
) *std.Build.Module {
    const translate_c = b.addTranslateC(.{
        .root_source_file = b.path("arkode-c.h"),
        .target = target,
        .optimize = optimize,
    });

    translate_c.addConfigHeader(config_header);
    translate_c.addIncludePath(b.path("core/include/"));
    translate_c.addIncludePath(b.path("extensions/vulkan_real/include/"));
    translate_c.defineCMacro("SUNDIALS_STATIC_DEFINE", null);

    return translate_c.createModule();
}

fn appendConfigDefine(allocator: std.mem.Allocator, builder: *std.ArrayList(u8), macro: []const u8) void {
    builder.print(allocator, "#define {s} 1\n", .{macro}) catch @panic("OOM");
}

fn configHeader(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.Optimize,
    features: SundialsFeatures,
) !*std.Build.Step.ConfigHeader {
    _ = target;

    var config_builds = std.ArrayList(u8).initCapacity(b.allocator, 1024) catch @panic("OOM");
    appendConfigDefine(b.allocator, &config_builds, "SUNDIALS_ARKODE");
    appendConfigDefine(b.allocator, &config_builds, "SUNDIALS_NVECTOR_SERIAL");
    appendConfigDefine(b.allocator, &config_builds, "SUNDIALS_NVECTOR_PTHREADS");
    appendConfigDefine(b.allocator, &config_builds, "SUNDIALS_NVECTOR_MANYVECTOR");
    appendConfigDefine(b.allocator, &config_builds, "SUNDIALS_SUNMATRIX_BAND");
    appendConfigDefine(b.allocator, &config_builds, "SUNDIALS_SUNMATRIX_DENSE");
    appendConfigDefine(b.allocator, &config_builds, "SUNDIALS_SUNMATRIX_SPARSE");
    appendConfigDefine(b.allocator, &config_builds, "SUNDIALS_SUNLINSOL_BAND");
    appendConfigDefine(b.allocator, &config_builds, "SUNDIALS_SUNLINSOL_DENSE");
    appendConfigDefine(b.allocator, &config_builds, "SUNDIALS_SUNLINSOL_PCG");
    appendConfigDefine(b.allocator, &config_builds, "SUNDIALS_SUNLINSOL_SPBCGS");
    appendConfigDefine(b.allocator, &config_builds, "SUNDIALS_SUNLINSOL_SPFGMR");
    appendConfigDefine(b.allocator, &config_builds, "SUNDIALS_SUNLINSOL_SPGMR");
    appendConfigDefine(b.allocator, &config_builds, "SUNDIALS_SUNLINSOL_SPTFQMR");
    appendConfigDefine(b.allocator, &config_builds, "SUNDIALS_SUNNONLINSOL_NEWTON");
    appendConfigDefine(b.allocator, &config_builds, "SUNDIALS_SUNNONLINSOL_FIXEDPOINT");
    appendConfigDefine(b.allocator, &config_builds, "SUNDIALS_SUNNONLINSOL_AUTO");
    if (features.with_klu) {
        appendConfigDefine(b.allocator, &config_builds, "SUNDIALS_SUNLINSOL_KLU");
    }
    if (features.with_lapack) {
        appendConfigDefine(b.allocator, &config_builds, "SUNDIALS_SUNLINSOL_LAPACKBAND");
        appendConfigDefine(b.allocator, &config_builds, "SUNDIALS_SUNLINSOL_LAPACKDENSE");
    }
    if (features.with_superlumt) {
        appendConfigDefine(b.allocator, &config_builds, "SUNDIALS_SUNLINSOL_SUPERLUMT");
    }

    return b.addConfigHeader(.{
        .style = .{ .cmake = b.path("core/include/sundials/sundials_config.in") },
        .include_path = "sundials/sundials_config.h",
    }, .{
        .SUNDIALS_DEPRECATED_MSG_MACRO = "__attribute__ ((__deprecated__(msg)))",
        // Shared library version from the standalone ARKODE 6.9.0 archive.
        .PACKAGE_VERSION_MAJOR = 7,
        .PACKAGE_VERSION_MINOR = 9,
        .PACKAGE_VERSION_PATCH = 0,
        .PACKAGE_VERSION_LABEL = "",
        .PACKAGE_VERSION = "7.9.0",
        .SUNDIALS_GIT_VERSION = "",
        .SUNDIALS_C_COMPILER_HAS_BUILTIN_EXPECT = 1,
        // .SUNDIALS_C_COMPILER_HAS_ATTRIBUTE_ASSUME = 0,
        // .SUNDIALS_C_COMPILER_HAS_BUILTIN_ASSUME = 0,
        // .SUNDIALS_C_COMPILER_HAS_ASSUME = 0,
        .SUNDIALS_C_COMPILER_HAS_ATTRIBUTE_UNUSED = 1,
        .PRECISION_LEVEL = "#define SUNDIALS_DOUBLE_PRECISION 1",
        .INDEX_TYPE = "#define SUNDIALS_INT64_T 1",
        .SUNDIALS_CINDEX_TYPE = "int64_t",
        .SUNDIALS_COUNTER_TYPE = "long int",
        .SUNDIALS_HAVE_POSIX_TIMERS = 1,
        // .SUNDIALS_ENABLE_PACKAGE_FUSED_KERNELS=0,
        // .SUNDIALS_ENABLE_MONITORING=0,
        // .SUNDIALS_ENABLE_PROFILING=0,
        // .SUNDIALS_ENABLE_ERROR_CHECKS=0,
        .SUNDIALS_LOGGING_LEVEL = 2,
        .CMAKE_C_COMPILER_ID = "zig",
        .CMAKE_C_COMPILER_VERSION = builtin.zig_version_string,
        .CMAKE_C_FLAGS = "",
        .CMAKE_CXX_COMPILER_ID = "zig",
        .CMAKE_CXX_COMPILER_VERSION = builtin.zig_version_string,
        .CMAKE_CXX_FLAGS = "",
        .CMAKE_FORTRAN_COMPILER_ID = "",
        .CMAKE_FORTRAN_COMPILER_VERSION = "",
        .CMAKE_FORTRAN_FLAGS = "",
        .CMAKE_BUILD_TYPE = @tagName(optimize),
        .JOB_ID = "",
        .JOB_START_TIME = "",
        .SUNDIALS_TPL_LIST = "",
        .SUNDIALS_TPL_LIST_SIZE = "",
        .SPACK_VERSION = "",
        // .SUNDIALS_CALIPER_ENABLED = 0,
        // .SUNDIALS_ADIAK_ENABLED = 0,
        // .SUNDIALS_GINKGO_ENABLED = 0,
        .Ginkgo_VERSION = "",
        // .SUNDIALS_HYPRE_ENABLED = 0,
        .HYPRE_VERSION = "",
        .HYPRE_VERSION_MAJOR = "",
        .HYPRE_VERSION_MINOR = "",
        .HYPRE_VERSION_PATCH = "",
        // .SUNDIALS_KLU_ENABLED = 0,
        .KLU_VERSION = "",
        // .SUNDIALS_KOKKOS_ENABLED = 0,
        .Kokkos_VERSION = "",
        // .SUNDIALS_KOKKOS_KERNELS_ENABLED = 0,
        .KokkosKernels_VERSION = "",
        // .SUNDIALS_BLAS_LAPACK_ENABLED = 0,
        .LAPACK_VERSION = "",
        // .SUNDIALS_MAGMA_ENABLED = 0,
        .MAGMA_VERSION = "",
        .MPI_C_COMPILER = "",
        .MPI_C_VERSION = "",
        .MPI_CXX_COMPILER = "",
        .MPI_CXX_VERSION = "",
        .MPI_FORTRAN_COMPILER = "",
        .MPI_FORTRAN_VERSION = "",
        // .SUNDIALS_ONEMKL_ENABLED = 0,
        .MKL_VERSION = "",
        // .SUNDIALS_OPENMP_ENABLED = 0,
        .OpenMP_VERSION = "",
        // .SUNDIALS_PETSC_ENABLED = 0,
        .PETSC_VERSION = "",
        .SUNDIALS_PTHREADS_ENABLED = 1,
        .Threads_VERSION = "0",
        // .SUNDIALS_RAJA_ENABLED = 0,
        .RAJA_VERSION = "",
        // .SUNDIALS_SUPERLUDIST_ENABLED = 0,
        .SUPERLUDIST_VERSION = "",
        // .SUNDIALS_SUPERLUMT_ENABLED = 0,
        .SUPERLUMT_VERSION = "",
        // .SUNDIALS_TRILLINOS_ENABLED = 0,
        .Trillinos_VERSION = "",
        // .SUNDIALS_XBRAID_ENABLED = 0,
        .XBRAID_VERSION = "",
        // .SUNDIALS_RAJA_BACKENDS_CUDA = 0,
        // .SUNDIALS_RAJA_BACKENDS_HIP = 0,
        // .SUNDIALS_RAJA_BACKENDS_SYCL = 0,
        // .SUNDIALS_GINKGO_BACKENDS_CUDA = 0,
        // .SUNDIALS_GINKGO_BACKENDS_HIP = 0,
        // .SUNDIALS_GINKGO_BACKENDS_OMP = 0,
        // .SUNDIALS_GINKGO_BACKENDS_REF = 0,
        // .SUNDIALS_GINKGO_BACKENDS_SYCL = 0,
        // .SUNDIALS_MAGMA_BACKENDS_CUDA = 0,
        // .SUNDIALS_MAGMA_BACKENDS_HIP = 0,
        .SUNDIALS_MPI_ENABLED = 0,
        // .SUNDIALS_ONEMKL_USE_GETRF_LOOP = 0,
        // .SUNDIALS_ONEMKL_USE_GETRS_LOOP = 0,
        .SUPERLUMT_THREAD_TYPE = "PTHREAD",
        // .SUNDIALS_TRILINOS_HAVE_MPI = 0,
        // .SUNDIALS_CUDA_ENABLED = 0,
        .CMAKE_CUDA_COMPILER_VERSION = "",
        .CMAKE_CUDA_COMPILER = "",
        .CMAKE_CUDA_ARCHITECTURES = "",
        // .SUNDIALS_HIP_ENABLED = 0,
        .HIP_VERSION = "",
        .AMDGPU_TARGETS = "",
        // .SUNDIALS_SYCL_2020_UNSUPPORTED = 0,
        .SUNDIALS_CONFIGH_BUILDS = config_builds.toOwnedSlice(b.allocator) catch @panic("OOM"),
    });
}

const SundialsComponent = struct {
    name: []const u8,
    src_files: []const []const u8,
};

// Top-level build flow:
// 1. `build` parses feature options, target/optimize settings, and generates
//    `config_header` via `configHeader`/`appendConfigDefine`.
// 2. It materializes the low-level SUNDIALS component libraries with
//    `sundials_add_library`, which delegates source setup to
//    `sundials_add_compile_options`.
// 3. It then builds the aggregate `arkode` static library, links every
//    component library into it, and installs the public headers.
// 4. `build_examples`, `build_unit_tests`, and `build_benchmarks` are called
//    next; each creates executables that link against `arkode`, so they depend
//    transitively on the component libraries and generated config header.
//    `build_unit_tests` also uses `sundials_add_zig_executable` together with
//    `create_arkode_c_module` for the Zig complex-nvector test.
// 5. Every compiled artifact is appended to `sundials_targets`, which is passed
//    to `zcc.createStep("cdb", ...)` to emit compile_commands data.
//
// Step relationships:
// - `zig build` builds/installs `arkode` and all declared artifacts.
// - `zig build examples`, `zig build test`, and `zig build benchmarks` run the
//   dedicated run steps created inside those helper functions; they do not
//   depend on each other, but `zig build` needs to be run first.
pub fn build(b: *std.Build) !void {
    const with_klu = b.option(bool, "with_klu", "Build KLU linear solver components and tests (requires SuiteSparse KLU)") orelse false;
    const with_superlumt = b.option(bool, "with_superlumt", "Build SuperLU_MT linear solver components and tests") orelse false;
    const with_lapack = b.option(bool, "with_lapack", "Build LAPACK-based linear solver components and tests") orelse false;

    const features = SundialsFeatures{
        .with_klu = with_klu,
        .with_superlumt = with_superlumt,
        .with_lapack = with_lapack,
    };

    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const log_level_str = if (optimize == .debug) "Debug" else "Error";
    kompute_dep = b.dependency("kompute", .{
        .target = target,
        .optimize = optimize,
        .log_level = log_level_str,
    });
    kompute_log_level = kompute.LogLevel.parse(log_level_str, optimize);

    const config_header = configHeader(b, target, optimize, features) catch @panic("OOM");
    const arkode_c_module = create_arkode_c_module(b, target, optimize, config_header);

    var sundials_components = std.ArrayList(SundialsComponent).initCapacity(b.allocator, 64) catch @panic("OOM");
    defer sundials_components.deinit(b.allocator);

    sundials_components.appendSlice(b.allocator, &.{
        .{
            .name = "sundials_core",
            .src_files = &.{
                "core/src/sundials/sundatanode/sundatanode_inmem.c",
                "core/src/sundials/sundials_adaptcontroller.c",
                "core/src/sundials/sundials_adjointcheckpointscheme.c",
                "core/src/sundials/sundials_adjointstepper.c",
                "core/src/sundials/sundials_band.c",
                "core/src/sundials/sundials_cli.c",
                "core/src/sundials/sundials_context.c",
                "core/src/sundials/sundials_datanode.c",
                "core/src/sundials/sundials_dense.c",
                "core/src/sundials/sundials_direct.c",
                "core/src/sundials/sundials_domeigestimator.c",
                "core/src/sundials/sundials_errors.c",
                "core/src/sundials/sundials_futils.c",
                "core/src/sundials/sundials_hashmap.c",
                "core/src/sundials/sundials_iterative.c",
                "core/src/sundials/sundials_linearsolver.c",
                "core/src/sundials/sundials_logger.c",
                "core/src/sundials/sundials_math.c",
                "core/src/sundials/sundials_matrix.c",
                "core/src/sundials/sundials_memory.c",
                "core/src/sundials/sundials_nonlinearsolver.c",
                "core/src/sundials/sundials_nvector.c",
                "core/src/sundials/sundials_nvector_senswrapper.c",
                "core/src/sundials/sundials_profiler.c",
                "core/src/sundials/sundials_stepper.c",
                "core/src/sundials/sundials_version.c",
            },
        },
        .{
            .name = "sundials_sunmemsys",
            .src_files = &.{"core/src/sunmemory/system/sundials_system_memory.c"},
        },
        .{
            .name = "sundials_sunmemvulkan",
            .src_files = &.{"extensions/vulkan_real/src/sunmemory/vulkan/sundials_vulkan_memory.cpp"},
        },
        .{
            .name = "sundials_nvecmanyvector",
            .src_files = &.{"core/src/nvector/manyvector/nvector_manyvector.c"},
        },
        .{
            .name = "sundials_nvecserial",
            .src_files = &.{"core/src/nvector/serial/nvector_serial.c"},
        },
        .{
            .name = "sundials_nvecpthreads",
            .src_files = &.{"core/src/nvector/pthreads/nvector_pthreads.c"},
        },
        .{
            .name = "sundials_nvecvulkan",
            .src_files = &.{"extensions/vulkan_real/src/nvector/vulkan/nvector_vulkan.cpp"},
        },
        .{
            .name = "sundials_sunmatrixband",
            .src_files = &.{"core/src/sunmatrix/band/sunmatrix_band.c"},
        },
        .{
            .name = "sundials_sunmatrixsparse",
            .src_files = &.{"core/src/sunmatrix/sparse/sunmatrix_sparse.c"},
        },
        .{
            .name = "sundials_sunmatrixdense",
            .src_files = &.{"core/src/sunmatrix/dense/sunmatrix_dense.c"},
        },
        .{
            .name = "sundials_sunlinsolpcg",
            .src_files = &.{"core/src/sunlinsol/pcg/sunlinsol_pcg.c"},
        },
        .{
            .name = "sundials_sunlinsolspgmr",
            .src_files = &.{"core/src/sunlinsol/spgmr/sunlinsol_spgmr.c"},
        },
        .{
            .name = "sundials_sunlinsolsptfqmr",
            .src_files = &.{"core/src/sunlinsol/sptfqmr/sunlinsol_sptfqmr.c"},
        },
        .{
            .name = "sundials_sunlinsolspfgmr",
            .src_files = &.{"core/src/sunlinsol/spfgmr/sunlinsol_spfgmr.c"},
        },
        .{
            .name = "sundials_sunlinsolband",
            .src_files = &.{"core/src/sunlinsol/band/sunlinsol_band.c"},
        },
        .{
            .name = "sundials_sunlinsolspbcgs",
            .src_files = &.{"core/src/sunlinsol/spbcgs/sunlinsol_spbcgs.c"},
        },
        .{
            .name = "sundials_sunlinsoldense",
            .src_files = &.{"core/src/sunlinsol/dense/sunlinsol_dense.c"},
        },
        .{
            .name = "sunnonlinsol_fixedpoint",
            .src_files = &.{"core/src/sunnonlinsol/fixedpoint/sunnonlinsol_fixedpoint.c"},
        },
        .{
            .name = "sunnonlinsol_newton",
            .src_files = &.{"core/src/sunnonlinsol/newton/sunnonlinsol_newton.c"},
        },
        .{
            .name = "sunnonlinsol_auto",
            .src_files = &.{"core/src/sunnonlinsol/auto/sunnonlinsol_auto.c"},
        },
        .{
            .name = "sundials_sunadaptcontrollersoderlind",
            .src_files = &.{"core/src/sunadaptcontroller/soderlind/sunadaptcontroller_soderlind.c"},
        },
        .{
            .name = "sundials_sunadaptcontrollermrihtol",
            .src_files = &.{"core/src/sunadaptcontroller/mrihtol/sunadaptcontroller_mrihtol.c"},
        },
        .{
            .name = "sundials_sunadaptcontrollerimexgus",
            .src_files = &.{"core/src/sunadaptcontroller/imexgus/sunadaptcontroller_imexgus.c"},
        },
        .{
            .name = "sundials_adjointcheckpointscheme_fixed",
            .src_files = &.{"core/src/sunadjointcheckpointscheme/fixed/sunadjointcheckpointscheme_fixed.c"},
        },
        .{
            .name = "sundials_sundomeigestpower",
            .src_files = &.{"core/src/sundomeigest/power/sundomeigest_power.c"},
        },
    }) catch @panic("OOM");

    if (features.with_klu) {
        sundials_components.append(b.allocator, .{
            .name = "sundials_sunlinsolklu",
            .src_files = &.{"core/src/sunlinsol/klu/sunlinsol_klu.c"},
        }) catch @panic("OOM");
    }
    if (features.with_lapack) {
        sundials_components.append(b.allocator, .{
            .name = "sundials_sunlinsollapackband",
            .src_files = &.{"core/src/sunlinsol/lapackband/sunlinsol_lapackband.c"},
        }) catch @panic("OOM");
        sundials_components.append(b.allocator, .{
            .name = "sundials_sunlinsollapackdense",
            .src_files = &.{"core/src/sunlinsol/lapackdense/sunlinsol_lapackdense.c"},
        }) catch @panic("OOM");
        sundials_components.append(b.allocator, .{
            .name = "sundials_sundomeigestarnoldi",
            .src_files = &.{"core/src/sundomeigest/arnoldi/sundomeigest_arnoldi.c"},
        }) catch @panic("OOM");
    }
    if (features.with_superlumt) {
        sundials_components.append(b.allocator, .{
            .name = "sundials_sunlinsolsuperlumt",
            .src_files = &.{"core/src/sunlinsol/superlumt/sunlinsol_superlumt.c"},
        }) catch @panic("OOM");
    }

    var sundials_targets = std.ArrayList(*std.Build.Step.Compile).initCapacity(
        b.allocator,
        sundials_components.items.len + 1,
    ) catch @panic("OOM");
    // defer sundials_targets.deinit(b.allocator); // this changes ownership later

    for (sundials_components.items) |sundials_lib| {
        const lib = sundials_add_library(
            b,
            target,
            optimize,
            sundials_lib.name,
            sundials_lib.src_files,
            config_header,
        );
        sundials_targets.append(b.allocator, lib) catch @panic("OOM");
    }

    const arkode_lib = SundialsComponent{
        .name = "arkode",
        .src_files = &.{
            "core/src/arkode/arkode_adapt.c",
            "core/src/arkode/arkode_arkstep_io.c",
            "core/src/arkode/arkode_arkstep_nls.c",
            "core/src/arkode/arkode_arkstep.c",
            "core/src/arkode/arkode_bandpre.c",
            "core/src/arkode/arkode_bbdpre.c",
            "core/src/arkode/arkode_butcher_dirk.c",
            "core/src/arkode/arkode_butcher_erk.c",
            "core/src/arkode/arkode_butcher.c",
            "core/src/arkode/arkode_cli.c",
            "core/src/arkode/arkode_erkstep_io.c",
            "core/src/arkode/arkode_erkstep.c",
            "core/src/arkode/arkode_forcingstep.c",
            "core/src/arkode/arkode_interp.c",
            "core/src/arkode/arkode_io.c",
            "core/src/arkode/arkode_ls.c",
            "core/src/arkode/arkode_lsrkstep_io.c",
            "core/src/arkode/arkode_lsrkstep.c",
            "core/src/arkode/arkode_mri_tables.c",
            "core/src/arkode/arkode_mristep_controller.c",
            "core/src/arkode/arkode_mristep_extsts.c",
            "core/src/arkode/arkode_mristep_io.c",
            "core/src/arkode/arkode_mristep_nls.c",
            "core/src/arkode/arkode_mristep.c",
            "core/src/arkode/arkode_relaxation.c",
            "core/src/arkode/arkode_root.c",
            "core/src/arkode/arkode_splittingstep_coefficients.c",
            "core/src/arkode/arkode_splittingstep.c",
            "core/src/arkode/arkode_sprkstep_io.c",
            "core/src/arkode/arkode_sprkstep.c",
            "core/src/arkode/arkode_sprk.c",
            "core/src/arkode/arkode_sunstepper.c",
            "core/src/arkode/arkode_user_controller.c",
            "core/src/arkode/arkode.c",
        },
    };
    const arkode = sundials_add_library(
        b,
        target,
        optimize,
        arkode_lib.name,
        arkode_lib.src_files,
        config_header,
    );
    for (sundials_targets.items) |sundials_lib| {
        arkode.root_module.linkLibrary(sundials_lib);
    }
    arkode.installHeader(config_header.getOutputFile(), "sundials/sundials_config.h");
    arkode.installHeadersDirectory(b.path("core/include"), "", .{ .include_extensions = &.{ ".h", ".hpp" } });
    arkode.installHeadersDirectory(b.path("extensions/vulkan_real/include"), "", .{ .include_extensions = &.{ ".h", ".hpp" } });
    arkode.installLibraryHeaders(kompute_dep.artifact("kompute"));
    b.installArtifact(arkode);

    const arkode_zig_module = b.addModule("arkode-zig", .{
        .root_source_file = b.path("arkode.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });
    arkode_zig_module.addImport("arkode-c", arkode_c_module);
    arkode_zig_module.linkLibrary(arkode);
    arkode_zig_module.linkSystemLibrary("vulkan", .{});
    arkode_zig_module.link_libcpp = true;

    sundials_targets.append(b.allocator, arkode) catch @panic("OOM");

    build_examples(b, target, optimize, features, config_header, arkode, &sundials_targets);
    build_unit_tests(b, target, optimize, features, config_header, arkode, &sundials_targets);
    build_benchmarks(b, target, optimize, config_header, arkode, &sundials_targets);

    const zcc_step = zcc.createStep(b, "cdb", sundials_targets.toOwnedSlice(b.allocator) catch @panic("OOM"));
    zcc_step.dependOn(&arkode.step);
}

const SundialsRunTarget = struct {
    build_info: SundialsComponent,
    run_infos: []const RunArgs,
    has_main: bool = true,
};

fn build_benchmarks(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.Optimize,
    config_header: *std.Build.Step.ConfigHeader,
    arkode: *std.Build.Step.Compile,
    sundials_exes: *std.ArrayList(*std.Build.Step.Compile),
) void {
    const benchmarks = [_]SundialsRunTarget{
        .{
            .build_info = .{
                .name = "nvector_serial_benchmark",
                .src_files = &.{
                    "benchmarks/nvector/test_nvector_performance.c",
                    "benchmarks/nvector/serial/test_nvector_performance_serial.c",
                },
            },
            .run_infos = &.{
                &.{ "1000000", "8", "4", "10", "64", "1" },
            },
        },
        .{
            .build_info = .{
                .name = "nvector_pthreads_benchmark",
                .src_files = &.{
                    "benchmarks/nvector/test_nvector_performance.c",
                    "benchmarks/nvector/pthreads/test_nvector_performance_pthreads.c",
                },
            },
            .run_infos = &.{
                &.{ "1000000", "8", "4", "10", "64", "1", "8" },
            },
        },
    };

    const run_benchmarks = b.step("benchmarks", "Run the benchmarks");
    const resident = sundials_add_executable(b, target, optimize, "nvector_vulkan_resident_benchmark", &.{"benchmarks/nvector/vulkan_resident.cpp"}, config_header, arkode);
    b.installArtifact(resident); // compiled by `zig build`, so CI builds it
    sundials_exes.append(b.allocator, resident) catch @panic("OOM");
    const run_resident = b.addRunArtifact(resident);
    // Needs a Vulkan device, so it is not part of `benchmarks`.
    b.step("benchmark-vulkan", "Compare resident Vulkan and serial combinations at 4M entries").dependOn(&run_resident.step);
    for (benchmarks) |benchmark| {
        const exe = sundials_add_executable(
            b,
            target,
            optimize,
            benchmark.build_info.name,
            benchmark.build_info.src_files,
            config_header,
            arkode,
        );
        exe.root_module.addIncludePath(b.path("benchmarks/nvector"));
        b.installArtifact(exe);
        sundials_exes.append(b.allocator, exe) catch @panic("OOM");

        for (benchmark.run_infos) |run_info| {
            const run_benchmark = b.addRunArtifact(exe);
            run_benchmark.addArgs(run_info);
            run_benchmark.setCwd(b.graph.path(.install_prefix, ""));
            run_benchmarks.dependOn(&run_benchmark.step);
        }
    }
}

fn build_examples(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.Optimize,
    features: SundialsFeatures,
    config_header: *std.Build.Step.ConfigHeader,
    arkode: *std.Build.Step.Compile,
    sundials_exes: *std.ArrayList(*std.Build.Step.Compile),
) void {
    var arkode_examples = std.ArrayList(SundialsRunTarget).initCapacity(b.allocator, 64) catch @panic("OOM");
    defer arkode_examples.deinit(b.allocator);

    arkode_examples.appendSlice(b.allocator, &.{
        .{
            .build_info = .{
                .name = "ark_brusselator_lsrk_domeigest",
                .src_files = &.{"examples/arkode/C_serial/ark_brusselator_lsrk_domeigest.c"},
            },
            .run_infos = &.{&.{}},
        },
        .{
            .build_info = .{
                .name = "ark_brusselator_lsrk_externaldomeigest",
                .src_files = &.{"examples/arkode/C_serial/ark_brusselator_lsrk_externaldomeigest.c"},
            },
            .run_infos = &.{&.{}},
        },
        .{
            .build_info = .{
                .name = "ark_brusselator1D_manyvec",
                .src_files = &.{"examples/arkode/C_manyvector/ark_brusselator1D_manyvec.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_analytic",
                .src_files = &.{"examples/arkode/C_serial/ark_analytic.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_advection_diffusion_reaction_splitting",
                .src_files = &.{"examples/arkode/C_serial/ark_advection_diffusion_reaction_splitting.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_analytic_lsrk",
                .src_files = &.{"examples/arkode/C_serial/ark_analytic_lsrk.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_analytic_lsrk_varjac",
                .src_files = &.{"examples/arkode/C_serial/ark_analytic_lsrk_varjac.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_analytic_mels",
                .src_files = &.{"examples/arkode/C_serial/ark_analytic_mels.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_analytic_nonlin",
                .src_files = &.{"examples/arkode/C_serial/ark_analytic_nonlin.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_analytic_partitioned",
                .src_files = &.{"examples/arkode/C_serial/ark_analytic_partitioned.c"},
            },
            .run_infos = &.{
                &.{"forcing"},
                &.{"splitting"},
                &.{ "splitting", "ARKODE_SPLITTING_BEST_2_2_2" },
                &.{ "splitting", "ARKODE_SPLITTING_RUTH_3_3_2" },
                &.{ "splitting", "ARKODE_SPLITTING_YOSHIDA_8_6_2" },
            },
        },
        .{
            .build_info = .{
                .name = "ark_analytic_ssprk",
                .src_files = &.{"examples/arkode/C_serial/ark_analytic_ssprk.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_brusselator_1D_mri",
                .src_files = &.{"examples/arkode/C_serial/ark_brusselator_1D_mri.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_brusselator_fp",
                .src_files = &.{"examples/arkode/C_serial/ark_brusselator_fp.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_brusselator_mri",
                .src_files = &.{"examples/arkode/C_serial/ark_brusselator_mri.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_brusselator",
                .src_files = &.{"examples/arkode/C_serial/ark_brusselator.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_brusselator1D_imexmri",
                .src_files = &.{"examples/arkode/C_serial/ark_brusselator1D_imexmri.c"},
            },
            .run_infos = &.{
                &.{ "0", "0.001" },
                &.{ "2", "0.001" },
                &.{ "3", "0.001" },
                &.{ "4", "0.001" },
                &.{ "5", "0.001" },
                &.{ "6", "0.001" },
                &.{ "7", "0.001" },
            },
        },
        .{
            .build_info = .{
                .name = "ark_brusselator1D",
                .src_files = &.{"examples/arkode/C_serial/ark_brusselator1D.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_conserved_exp_entropy_ark",
                .src_files = &.{"examples/arkode/C_serial/ark_conserved_exp_entropy_ark.c"},
            },
            .run_infos = &.{
                &.{ "1", "0" },
                &.{ "1", "1" },
            },
        },
        .{
            .build_info = .{
                .name = "ark_conserved_exp_entropy_erk",
                .src_files = &.{"examples/arkode/C_serial/ark_conserved_exp_entropy_erk.c"},
            },
            .run_infos = &.{
                &.{"1"},
            },
        },
        .{
            .build_info = .{
                .name = "ark_damped_harmonic_symplectic",
                .src_files = &.{"examples/arkode/C_serial/ark_damped_harmonic_symplectic.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_dissipated_exp_entropy",
                .src_files = &.{"examples/arkode/C_serial/ark_dissipated_exp_entropy.c"},
            },
            .run_infos = &.{
                &.{ "1", "0" },
                &.{ "1", "1" },
            },
        },
        .{
            .build_info = .{
                .name = "ark_harmonic_symplectic",
                .src_files = &.{"examples/arkode/C_serial/ark_harmonic_symplectic.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_heat1D_adapt",
                .src_files = &.{"examples/arkode/C_serial/ark_heat1D_adapt.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_heat1D",
                .src_files = &.{"examples/arkode/C_serial/ark_heat1D.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_kepler",
                .src_files = &.{"examples/arkode/C_serial/ark_kepler.c"},
            },
            .run_infos = &.{
                &.{ "--stepper", "ERK", "--step-mode", "adapt" },
                &.{ "--stepper", "ERK", "--step-mode", "fixed", "--count-orbits" },
                &.{ "--stepper", "SPRK", "--step-mode", "fixed", "--count-orbits", "--use-compensated-sums" },
                &.{ "--stepper", "SPRK", "--step-mode", "fixed", "--method", "ARKODE_SPRK_EULER_1_1", "--tf", "50", "--check-order", "--nout", "1" },
                &.{ "--stepper", "SPRK", "--step-mode", "fixed", "--method", "ARKODE_SPRK_LEAPFROG_2_2", "--tf", "50", "--check-order", "--nout", "1" },
                &.{ "--stepper", "SPRK", "--step-mode", "fixed", "--method", "ARKODE_SPRK_MCLACHLAN_2_2", "--tf", "50", "--check-order", "--nout", "1" },
                &.{ "--stepper", "SPRK", "--step-mode", "fixed", "--method", "ARKODE_SPRK_MCLACHLAN_3_3", "--tf", "50", "--check-order", "--nout", "1" },
                &.{ "--stepper", "SPRK", "--step-mode", "fixed", "--method", "ARKODE_SPRK_MCLACHLAN_4_4", "--tf", "50", "--check-order", "--nout", "1" },
                &.{ "--stepper", "SPRK", "--step-mode", "fixed", "--method", "ARKODE_SPRK_MCLACHLAN_5_6", "--tf", "50", "--check-order", "--nout", "1" },
                &.{ "--stepper", "SPRK", "--step-mode", "fixed", "--method", "ARKODE_SPRK_PSEUDO_LEAPFROG_2_2", "--tf", "50", "--check-order", "--nout", "1" },
                &.{ "--stepper", "SPRK", "--step-mode", "fixed", "--method", "ARKODE_SPRK_RUTH_3_3", "--tf", "50", "--check-order", "--nout", "1" },
                &.{ "--stepper", "SPRK", "--step-mode", "fixed", "--method", "ARKODE_SPRK_YOSHIDA_6_8", "--tf", "50", "--check-order", "--nout", "1" },
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_kpr_mri",
                .src_files = &.{"examples/arkode/C_serial/ark_kpr_mri.c"},
            },
            .run_infos = &.{
                &.{ "0", "1", "0.005" },
                &.{ "1", "0", "0.01" },
                &.{ "1", "1", "0.002" },
                &.{ "2", "4", "0.002" },
                &.{ "3", "2", "0.001" },
                &.{ "4", "3", "0.001" },
                &.{ "5", "4", "0.001" },
                &.{ "6", "5", "0.001" },
                &.{ "7", "2", "0.002" },
                &.{ "8", "3", "0.001", "-100", "100", "0.5", "1" },
                &.{ "9", "3", "0.001", "-100", "100", "0.5", "1" },
                &.{ "10", "4", "0.001", "-100", "100", "0.5", "1" },
                &.{ "11", "2", "0.001" },
                &.{ "12", "3", "0.005" },
                &.{ "13", "4", "0.01" },
            },
        },
        .{
            .build_info = .{
                .name = "ark_KrylovDemo_prec",
                .src_files = &.{"examples/arkode/C_serial/ark_KrylovDemo_prec.c"},
            },
            .run_infos = &.{
                &.{},
                &.{"1"},
                &.{"2"},
            },
        },
        .{
            .build_info = .{
                .name = "ark_onewaycouple_mri",
                .src_files = &.{"examples/arkode/C_serial/ark_onewaycouple_mri.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_reaction_diffusion_mri",
                .src_files = &.{"examples/arkode/C_serial/ark_reaction_diffusion_mri.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_robertson_constraints",
                .src_files = &.{"examples/arkode/C_serial/ark_robertson_constraints.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_robertson_root",
                .src_files = &.{"examples/arkode/C_serial/ark_robertson_root.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_robertson",
                .src_files = &.{"examples/arkode/C_serial/ark_robertson.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_twowaycouple_mri",
                .src_files = &.{"examples/arkode/C_serial/ark_twowaycouple_mri.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
    }) catch @panic("OOM");

    arkode_examples.append(b.allocator, .{
        .build_info = .{
            .name = "ark_analytic_lsrk_domeigest",
            .src_files = &.{"examples/arkode/C_serial/ark_analytic_lsrk_domeigest.c"},
        },
        .run_infos = &.{&.{}},
    }) catch @panic("OOM");

    arkode_examples.append(b.allocator, .{
        .build_info = .{
            .name = "ark_lotka_volterra_ASA",
            .src_files = &.{"examples/arkode/C_serial/ark_lotka_volterra_ASA.c"},
        },
        .run_infos = &.{&.{}},
    }) catch @panic("OOM");

    if (features.with_klu) {
        arkode_examples.append(b.allocator, .{
            .build_info = .{
                .name = "ark_brusselator1D_klu",
                .src_files = &.{"examples/arkode/C_klu/ark_brusselator1D_klu.c"},
            },
            .run_infos = &.{&.{}},
        }) catch @panic("OOM");
    }

    if (features.with_superlumt) {
        arkode_examples.append(b.allocator, .{
            .build_info = .{
                .name = "ark_brusselator1D_FEM_slu",
                .src_files = &.{"examples/arkode/C_superlu-mt/ark_brusselator1D_FEM_slu.c"},
            },
            .run_infos = &.{&.{}},
        }) catch @panic("OOM");
    }

    // C++ serial examples
    arkode_examples.appendSlice(b.allocator, &.{
        .{
            .build_info = .{
                .name = "ark_adr1d_extsts",
                .src_files = &.{"examples/arkode/CXX_serial/ark_adr1d_extsts.cpp"},
            },
            .run_infos = &.{&.{}},
        },
        .{
            .build_info = .{
                .name = "ark_analytic_sys",
                .src_files = &.{"examples/arkode/CXX_serial/ark_analytic_sys.cpp"},
            },
            .run_infos = &.{&.{}},
        },
        .{
            .build_info = .{
                .name = "ark_heat2D",
                .src_files = &.{"examples/arkode/CXX_serial/ark_heat2D.cpp"},
            },
            .run_infos = &.{&.{}},
        },
        .{
            .build_info = .{
                .name = "ark_heat2D_lsrk",
                .src_files = &.{"examples/arkode/CXX_serial/ark_heat2D_lsrk.cpp"},
            },
            .run_infos = &.{&.{}},
        },
        .{
            .build_info = .{
                .name = "ark_kpr_Mt",
                .src_files = &.{"examples/arkode/CXX_serial/ark_kpr_Mt.cpp"},
            },
            .run_infos = &.{
                &.{ "0", "5" },
                &.{ "1", "4" },
                &.{ "2", "8", "0", "-10" },
                &.{ "0", "4", "1" },
                &.{ "0", "-4" },
                &.{ "1", "-5" },
                &.{ "2", "-5", "0", "-10" },
                &.{ "1", "-3", "0", "-10", "0" },
                &.{ "0", "3", "0", "-10", "0" },
                &.{ "2", "4", "0", "-10", "0" },
                &.{ "0", "4", "0", "-10", "1", "10", "1" },
                &.{ "0", "4", "0", "-10", "0", "10", "1" },
            },
        },
        .{
            .build_info = .{
                .name = "ark_kpr_nestedmri",
                .src_files = &.{"examples/arkode/CXX_serial/ark_kpr_nestedmri.cpp"},
            },
            .run_infos = &.{&.{}},
        },
        .{
            .build_info = .{
                .name = "ark_pendulum",
                .src_files = &.{"examples/arkode/CXX_serial/ark_pendulum.cpp"},
            },
            .run_infos = &.{&.{}},
        },
    }) catch @panic("OOM");

    if (features.with_lapack) {
        arkode_examples.append(b.allocator, .{
            .build_info = .{
                .name = "ark_heat2D_lsrk_domeigest",
                .src_files = &.{"examples/arkode/CXX_lapack/ark_heat2D_lsrk_domeigest.cpp"},
            },
            .run_infos = &.{&.{}},
        }) catch @panic("OOM");
    }

    arkode_examples.append(b.allocator, .{
        .build_info = .{
            .name = "ark_sod_lsrk",
            .src_files = &.{"examples/arkode/CXX_manyvector/ark_sod_lsrk.cpp"},
        },
        .run_infos = &.{&.{}},
    }) catch @panic("OOM");

    const run_examples = b.step("examples", "Run the examples");
    for (arkode_examples.items) |arkode_example| {
        const exe = sundials_add_executable(
            b,
            target,
            optimize,
            arkode_example.build_info.name,
            arkode_example.build_info.src_files,
            config_header,
            arkode,
        );
        exe.root_module.addIncludePath(b.path("examples/utilities"));
        b.installArtifact(exe);
        sundials_exes.append(b.allocator, exe) catch @panic("OOM");

        for (arkode_example.run_infos) |run_info| {
            const run_example = b.addRunArtifact(exe);
            run_example.addArgs(run_info);
            run_example.setCwd(b.graph.path(.install_prefix, ""));
            run_examples.dependOn(&run_example.step);
        }
    }
}

fn build_unit_tests(
    b: *std.Build,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.Optimize,
    features: SundialsFeatures,
    config_header: *std.Build.Step.ConfigHeader,
    arkode: *std.Build.Step.Compile,
    sundials_exes: *std.ArrayList(*std.Build.Step.Compile),
) void {
    var unit_tests = std.ArrayList(SundialsRunTarget).initCapacity(b.allocator, 64) catch @panic("OOM");
    defer unit_tests.deinit(b.allocator);

    unit_tests.appendSlice(b.allocator, &.{
        .{
            .build_info = .{
                .name = "test_nvector_manyvector",
                .src_files = &.{
                    "test/unit_tests/nvector/manyvector/test_nvector_manyvector.c",
                    "test/unit_tests/nvector/test_nvector.c",
                },
            },
            .run_infos = &.{
                &.{ "1000", "100", "0" },
                &.{ "100", "1000", "0" },
            },
        },
        .{
            .build_info = .{
                .name = "test_nvector_serial",
                .src_files = &.{
                    "test/unit_tests/nvector/serial/test_nvector_serial.c",
                    "test/unit_tests/nvector/test_nvector.c",
                },
            },
            .run_infos = &.{
                &.{ "1000", "0" },
                &.{ "10000", "0" },
            },
        },
        .{
            .build_info = .{
                .name = "test_nvector_pthreads",
                .src_files = &.{
                    "test/unit_tests/nvector/pthreads/test_nvector_pthreads.c",
                    "test/unit_tests/nvector/test_nvector.c",
                },
            },
            .run_infos = &.{
                &.{ "1000", "1", "0" },
                &.{ "1000", "2", "0" },
                &.{ "1000", "4", "0" },
                &.{ "10000", "1", "0" },
                &.{ "10000", "2", "0" },
                &.{ "10000", "4", "0" },
            },
        },
        .{
            .build_info = .{
                .name = "test_nvector_vulkan",
                .src_files = &.{
                    "test/unit_tests/nvector/vulkan/test_nvector_vulkan.cpp",
                    "test/unit_tests/nvector/test_nvector.c",
                },
            },
            // Needs a Vulkan device with shaderFloat64; runs in `zig build test-vulkan`.
            .run_infos = &.{},
        },
        .{
            .build_info = .{
                .name = "test_sunnonlinsol_newton",
                .src_files = &.{"test/unit_tests/sunnonlinsol/newton/test_sunnonlinsol_newton.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "test_sunnonlinsol_auto",
                .src_files = &.{"test/unit_tests/sunnonlinsol/auto/test_sunnonlinsol_auto.c"},
            },
            .run_infos = &.{&.{}},
        },
        .{
            .build_info = .{
                .name = "test_sunnonlinsol_fixedpoint",
                .src_files = &.{"test/unit_tests/sunnonlinsol/fixedpoint/test_sunnonlinsol_fixedpoint.c"},
            },
            .run_infos = &.{
                &.{},
                &.{"2"},
                &.{ "2", "0.5" },
            },
        },
        // .{
        //     // needs to be built with SUNDIALS_BUILD_WITH_PROFILING
        //     .build_info = .{
        //         .name = "test_profiling",
        //         .src_files = &.{"test/unit_tests/profiling/test_profiling.cpp"},
        //     },
        //     .run_infos = &.{
        //         &.{},
        //     },
        // },
        .{
            .build_info = .{
                .name = "test_sunmemory_sys",
                .src_files = &.{"test/unit_tests/sunmemory/sys/test_sunmemory_sys.cpp"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "test_sunmatrix_dense",
                .src_files = &.{
                    "test/unit_tests/sunmatrix/dense/test_sunmatrix_dense.c",
                    "test/unit_tests/sunmatrix/test_sunmatrix.c",
                },
            },
            .run_infos = &.{
                &.{ "100", "100", "0" },
                &.{ "200", "1000", "0" },
                &.{ "2000", "100", "0" },
            },
        },
        .{
            .build_info = .{
                .name = "test_sunmatrix_band",
                .src_files = &.{
                    "test/unit_tests/sunmatrix/band/test_sunmatrix_band.c",
                    "test/unit_tests/sunmatrix/test_sunmatrix.c",
                },
            },
            .run_infos = &.{
                &.{ "10", "2", "3", "0" },
                &.{ "300", "7", "4", "0" },
                &.{ "1000", "8", "8", "0" },
                &.{ "5000", "3", "20", "0" },
            },
        },
        .{
            .build_info = .{
                .name = "test_sunmatrix_sparse",
                .src_files = &.{
                    "test/unit_tests/sunmatrix/sparse/test_sunmatrix_sparse.c",
                    "test/unit_tests/sunmatrix/test_sunmatrix.c",
                    "test/unit_tests/sunmatrix/dreadrb.c",
                },
            },
            .run_infos = &.{
                &.{ "400", "400", "0", "0" },
                &.{ "450", "450", "1", "0" },
                &.{ "200", "1000", "0", "0" },
                &.{ "6000", "350", "0", "0" },
                &.{ "500", "5000", "1", "0" },
                &.{ "4000", "800", "1", "0" },
            },
        },
        .{
            .build_info = .{
                .name = "test_sunlinsol_dense",
                .src_files = &.{
                    "test/unit_tests/sunlinsol/dense/test_sunlinsol_dense.c",
                    "test/unit_tests/sunlinsol/test_sunlinsol.c",
                },
            },
            .run_infos = &.{
                &.{ "10", "0" },
                &.{ "100", "0" },
                &.{ "500", "0" },
                &.{ "1000", "0" },
            },
        },
        .{
            .build_info = .{
                .name = "test_sunlinsol_band",
                .src_files = &.{
                    "test/unit_tests/sunlinsol/band/test_sunlinsol_band.c",
                    "test/unit_tests/sunlinsol/test_sunlinsol.c",
                },
            },
            .run_infos = &.{
                &.{ "10", "2", "3", "0" },
                &.{ "300", "7", "4", "0" },
                &.{ "1000", "8", "8", "0" },
                &.{ "5000", "3", "100", "0" },
            },
        },
        .{
            .build_info = .{
                .name = "test_sunlinsol_spfgmr_serial",
                .src_files = &.{
                    "test/unit_tests/sunlinsol/spfgmr/serial/test_sunlinsol_spfgmr_serial.c",
                    "test/unit_tests/sunlinsol/test_sunlinsol.c",
                },
            },
            .run_infos = &.{
                &.{ "100", "1", "100", "1e-14", "0" },
                &.{ "100", "2", "100", "1e-14", "0" },
            },
        },
        .{
            .build_info = .{
                .name = "test_sunlinsol_spbcgs_serial",
                .src_files = &.{
                    "test/unit_tests/sunlinsol/spbcgs/serial/test_sunlinsol_spbcgs_serial.c",
                    "test/unit_tests/sunlinsol/test_sunlinsol.c",
                },
            },
            .run_infos = &.{
                &.{ "100", "1", "100", "1e-16", "0" },
                &.{ "100", "2", "100", "1e-16", "0" },
            },
        },
        .{
            .build_info = .{
                .name = "test_sunlinsol_pcg_serial",
                .src_files = &.{
                    "test/unit_tests/sunlinsol/pcg/serial/test_sunlinsol_pcg_serial.c",
                    "test/unit_tests/sunlinsol/test_sunlinsol.c",
                },
            },
            .run_infos = &.{
                &.{ "100", "500", "1e-16", "0" },
            },
        },
        .{
            .build_info = .{
                .name = "test_sunlinsol_sptfqmr_serial",
                .src_files = &.{
                    "test/unit_tests/sunlinsol/sptfqmr/serial/test_sunlinsol_sptfqmr_serial.c",
                    "test/unit_tests/sunlinsol/test_sunlinsol.c",
                },
            },
            .run_infos = &.{
                &.{ "100", "1", "100", "1e-16", "0" },
                &.{ "100", "2", "100", "1e-16", "0" },
            },
        },
        .{
            .build_info = .{
                .name = "test_sunlinsol_spgmr_serial",
                .src_files = &.{
                    "test/unit_tests/sunlinsol/spgmr/serial/test_sunlinsol_spgmr_serial.c",
                    "test/unit_tests/sunlinsol/test_sunlinsol.c",
                },
            },
            .run_infos = &.{
                &.{ "100", "1", "1", "100", "1e-14", "0" },
                &.{ "100", "2", "1", "100", "1e-14", "0" },
                &.{ "100", "1", "2", "100", "1e-14", "0" },
                &.{ "100", "2", "2", "100", "1e-14", "0" },
            },
        },
        .{
            .build_info = .{
                .name = "ark_test_arkstepsetforcing",
                .src_files = &.{"test/unit_tests/arkode/C_serial/ark_test_arkstepsetforcing.c"},
            },
            .run_infos = &.{
                &.{ "1", "0" },
                &.{ "1", "1" },
                &.{ "1", "2" },
                &.{ "1", "3" },
                &.{ "1", "4" },
                &.{ "1", "5" },
                &.{ "1", "3", "2.0", "10.0" },
                &.{ "1", "3", "2.0", "10.0", "2.0", "8.0" },
                &.{ "1", "3", "2.0", "10.0", "1.0", "5.0" },
            },
        },
        .{
            .build_info = .{
                .name = "ark_test_getuserdata",
                .src_files = &.{"test/unit_tests/arkode/C_serial/ark_test_getuserdata.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_test_tstop",
                .src_files = &.{"test/unit_tests/arkode/C_serial/ark_test_tstop.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_test_reset",
                .src_files = &.{"test/unit_tests/arkode/C_serial/ark_test_reset.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_test_splittingstep_coefficients",
                .src_files = &.{"test/unit_tests/arkode/C_serial/ark_test_splittingstep_coefficients.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_test_interp",
                .src_files = &.{"test/unit_tests/arkode/C_serial/ark_test_interp.c"},
            },
            .run_infos = &.{
                &.{"-100"},
                &.{"-10000"},
                &.{"-1000000"},
            },
        },
        .{
            .build_info = .{
                .name = "ark_test_forcingstep",
                .src_files = &.{"test/unit_tests/arkode/C_serial/ark_test_forcingstep.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_test_mass",
                .src_files = &.{"test/unit_tests/arkode/C_serial/ark_test_mass.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "ark_test_innerstepper",
                .src_files = &.{"test/unit_tests/arkode/C_serial/ark_test_innerstepper.c"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "test_arkode_error_handling",
                .src_files = &.{"test/unit_tests/arkode/gtest/test_arkode_error_handling.cpp"},
            },
            .run_infos = &.{
                &.{},
            },
            .has_main = false,
        },
        .{
            .build_info = .{
                .name = "test_logging_arkode_forcingstep",
                .src_files = &.{"test/unit_tests/logging/test_logging_arkode_forcingstep.cpp"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "test_logging_arkode_splittingstep",
                .src_files = &.{"test/unit_tests/logging/test_logging_arkode_splittingstep.cpp"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "test_logging_arkode_arkstep",
                .src_files = &.{"test/unit_tests/logging/test_logging_arkode_arkstep.cpp"},
            },
            .run_infos = &.{
                &.{"0"},
                &.{ "1", "1", "1" },
                &.{ "1", "1", "0" },
                &.{ "1", "0" },
                &.{ "2", "1", "1" },
                &.{ "2", "1", "0" },
                &.{ "2", "0" },
            },
        },
        .{
            .build_info = .{
                .name = "test_logging_arkode_lsrkstep",
                .src_files = &.{"test/unit_tests/logging/test_logging_arkode_lsrkstep.cpp"},
            },
            .run_infos = &.{
                &.{"0"},
                &.{"1"},
                &.{"2"},
                &.{"3"},
                &.{"4"},
                &.{"5"},
            },
        },
        .{
            .build_info = .{
                .name = "test_logging_arkode_mristep",
                .src_files = &.{"test/unit_tests/logging/test_logging_arkode_mristep.cpp"},
            },
            .run_infos = &.{
                &.{"0"},
                &.{ "1", "1", "1" },
                &.{ "1", "1", "0" },
                &.{ "1", "0" },
                &.{ "2", "1", "1" },
                &.{ "2", "1", "0" },
                &.{ "2", "0" },
            },
        },
        .{
            .build_info = .{
                .name = "test_logging_arkode_erkstep",
                .src_files = &.{"test/unit_tests/logging/test_logging_arkode_erkstep.cpp"},
            },
            .run_infos = &.{
                &.{},
            },
        },
        .{
            .build_info = .{
                .name = "test_logging_arkode_sprkstep",
                .src_files = &.{"test/unit_tests/logging/test_logging_arkode_sprkstep.cpp"},
            },
            .run_infos = &.{
                &.{"0"},
                &.{"1"},
            },
        },
        // .{
        //     // needs to be built with SUNDIALS_ENABLE_ERROR_CHECKS
        //     .build_info = .{
        //         .name = "test_sundials_errors",
        //         .src_files = &.{"test/unit_tests/sundials/test_sundials_errors.cpp"},
        //     },
        //     .run_infos = &.{
        //         &.{},
        //     },
        // },
        .{
            .build_info = .{
                .name = "test_reduction_operators",
                .src_files = &.{"test/unit_tests/sundials/reductions/test_reduction_operators.cpp"},
            },
            .run_infos = &.{
                &.{},
            },
        },
    }) catch @panic("OOM");

    unit_tests.append(b.allocator, .{
        .build_info = .{
            .name = "ark_test_adapt",
            .src_files = &.{"test/unit_tests/arkode/C_serial/ark_test_adapt.c"},
        },
        .run_infos = &.{&.{}},
    }) catch @panic("OOM");

    // ARKODE C++ serial unit tests (non-adjoint)
    unit_tests.appendSlice(b.allocator, &[_]SundialsRunTarget{
        .{
            .build_info = .{
                .name = "ark_test_accumerror_brusselator",
                .src_files = &.{"test/unit_tests/arkode/CXX_serial/ark_test_accumerror_brusselator.cpp"},
            },
            .run_infos = &.{
                &.{ "20", "3", "1" },
                &.{ "20", "-4", "0" },
                &.{ "20", "5", "0" },
            },
        },
        .{
            .build_info = .{
                .name = "ark_test_accumerror_kpr",
                .src_files = &.{"test/unit_tests/arkode/CXX_serial/ark_test_accumerror_kpr.cpp"},
            },
            .run_infos = &.{
                &.{ "20", "2", "0" },
                &.{ "20", "3", "1" },
                &.{ "20", "-4", "1" },
            },
        },
        .{
            .build_info = .{
                .name = "ark_test_analytic_sys_mri",
                .src_files = &.{"test/unit_tests/arkode/CXX_serial/ark_test_analytic_sys_mri.cpp"},
            },
            .run_infos = &.{
                &.{"0"},
                &.{"1"},
            },
        },
        .{
            .build_info = .{
                .name = "ark_test_brusselator_mriadapt",
                .src_files = &.{"test/unit_tests/arkode/CXX_serial/ark_test_brusselator_mriadapt.cpp"},
            },
            .run_infos = &.{
                &.{ "--rtol", "0.000004", "--scontrol", "0" },
            },
        },
        .{
            .build_info = .{
                .name = "ark_test_butcher",
                .src_files = &.{"test/unit_tests/arkode/CXX_serial/ark_test_butcher.cpp"},
            },
            .run_infos = &.{&.{}},
        },
        .{
            .build_info = .{
                .name = "ark_test_dahlquist_ark",
                .src_files = &.{"test/unit_tests/arkode/CXX_serial/ark_test_dahlquist_ark.cpp"},
            },
            .run_infos = &.{
                &.{ "0", "-1", "0" },
                &.{ "0", "0", "0" },
                &.{ "0", "0", "1" },
                &.{ "0", "1", "0" },
                &.{ "0", "1", "1" },
                &.{ "1", "-1", "0" },
                &.{ "1", "0", "0" },
                &.{ "1", "0", "1" },
                &.{ "1", "1", "0" },
                &.{ "1", "1", "1" },
                &.{ "2", "-1", "0" },
                &.{ "2", "0", "0" },
                &.{ "2", "0", "1" },
                &.{ "2", "1", "0" },
                &.{ "2", "1", "1" },
            },
        },
        .{
            .build_info = .{
                .name = "ark_test_dahlquist_erk",
                .src_files = &.{"test/unit_tests/arkode/CXX_serial/ark_test_dahlquist_erk.cpp"},
            },
            .run_infos = &.{
                &.{"-1"},
                &.{"0"},
                &.{"1"},
            },
        },
        .{
            .build_info = .{
                .name = "ark_test_dahlquist_mri",
                .src_files = &.{"test/unit_tests/arkode/CXX_serial/ark_test_dahlquist_mri.cpp"},
            },
            .run_infos = &.{
                &.{"-1"},
                &.{"0"},
                &.{"1"},
            },
        },
        .{
            .build_info = .{
                .name = "ark_test_getjac",
                .src_files = &.{"test/unit_tests/arkode/CXX_serial/ark_test_getjac.cpp"},
            },
            .run_infos = &.{&.{}},
        },
        .{
            .build_info = .{
                .name = "ark_test_getjac_mri",
                .src_files = &.{"test/unit_tests/arkode/CXX_serial/ark_test_getjac_mri.cpp"},
            },
            .run_infos = &.{&.{}},
        },
        .{
            .build_info = .{
                .name = "ark_test_kpr_mriadapt",
                .src_files = &.{"test/unit_tests/arkode/CXX_serial/ark_test_kpr_mriadapt.cpp"},
            },
            .run_infos = &.{
                &.{ "--hs", "0.002", "--rtol", "0.000004", "--scontrol", "0" },
            },
        },
        .{
            .build_info = .{
                .name = "ark_test_slowerror_brusselator",
                .src_files = &.{"test/unit_tests/arkode/CXX_serial/ark_test_slowerror_brusselator.cpp"},
            },
            .run_infos = &.{&.{}},
        },
        .{
            .build_info = .{
                .name = "ark_test_slowerror_kpr",
                .src_files = &.{"test/unit_tests/arkode/CXX_serial/ark_test_slowerror_kpr.cpp"},
            },
            .run_infos = &.{&.{}},
        },
        .{
            .build_info = .{
                .name = "ark_test_slowerror_polynomial",
                .src_files = &.{"test/unit_tests/arkode/CXX_serial/ark_test_slowerror_polynomial.cpp"},
            },
            .run_infos = &.{&.{}},
        },
        .{
            .build_info = .{
                .name = "ark_test_splittingstep",
                .src_files = &.{"test/unit_tests/arkode/CXX_serial/ark_test_splittingstep.cpp"},
            },
            .run_infos = &.{&.{}},
        },
        .{
            .build_info = .{
                .name = "ark_test_adjoint_ark",
                .src_files = &.{"test/unit_tests/arkode/CXX_serial/ark_test_adjoint_ark.cpp"},
            },
            .run_infos = &.{
                &.{ "--check-freq", "1" },
                &.{ "--check-freq", "2" },
                &.{ "--check-freq", "5" },
                &.{ "--check-freq", "1", "--dont-keep" },
                &.{ "--check-freq", "2", "--dont-keep" },
                &.{ "--check-freq", "5", "--dont-keep" },
            },
        },
        .{
            .build_info = .{
                .name = "ark_test_adjoint_erk",
                .src_files = &.{"test/unit_tests/arkode/CXX_serial/ark_test_adjoint_erk.cpp"},
            },
            .run_infos = &.{
                &.{ "--check-freq", "1" },
                &.{ "--check-freq", "2" },
                &.{ "--check-freq", "5" },
                &.{ "--check-freq", "1", "--dont-keep" },
                &.{ "--check-freq", "2", "--dont-keep" },
                &.{ "--check-freq", "5", "--dont-keep" },
            },
        },
    }) catch @panic("OOM");

    if (features.with_klu) {
        unit_tests.append(b.allocator, .{
            .build_info = .{
                .name = "test_sunlinsol_klu",
                .src_files = &.{
                    "test/unit_tests/sunlinsol/klu/test_sunlinsol_klu.c",
                    "test/unit_tests/sunlinsol/test_sunlinsol.c",
                },
            },
            .run_infos = &.{
                &.{ "300", "0", "0" },
                &.{ "300", "1", "0" },
                &.{ "1000", "0", "0" },
                &.{ "1000", "1", "0" },
            },
        }) catch @panic("OOM");
    }

    if (features.with_lapack) {
        unit_tests.append(b.allocator, .{
            .build_info = .{
                .name = "test_sunlinsol_lapackband",
                .src_files = &.{
                    "test/unit_tests/sunlinsol/lapackband/test_sunlinsol_lapackband.c",
                    "test/unit_tests/sunlinsol/test_sunlinsol.c",
                },
            },
            .run_infos = &.{
                &.{ "10", "2", "3", "0", "0" },
                &.{ "300", "7", "4", "0", "0" },
                &.{ "1000", "8", "8", "0", "0" },
                &.{ "5000", "3", "100", "0", "0" },
            },
        }) catch @panic("OOM");
        unit_tests.append(b.allocator, .{
            .build_info = .{
                .name = "test_sunlinsol_lapackdense",
                .src_files = &.{
                    "test/unit_tests/sunlinsol/lapackdense/test_sunlinsol_lapackdense.c",
                    "test/unit_tests/sunlinsol/test_sunlinsol.c",
                },
            },
            .run_infos = &.{
                &.{ "10", "0", "0" },
                &.{ "100", "0", "0" },
                &.{ "500", "0", "0" },
                &.{ "1000", "0", "0" },
            },
        }) catch @panic("OOM");
    }

    if (features.with_superlumt) {
        unit_tests.append(b.allocator, .{
            .build_info = .{
                .name = "test_sunlinsol_superlumt",
                .src_files = &.{
                    "test/unit_tests/sunlinsol/superlumt/test_sunlinsol_superlumt.c",
                    "test/unit_tests/sunlinsol/test_sunlinsol.c",
                },
            },
            .run_infos = &.{
                &.{ "300", "0", "1", "0" },
                &.{ "300", "1", "1", "0" },
                &.{ "1000", "0", "3", "0" },
                &.{ "1000", "1", "3", "0" },
            },
        }) catch @panic("OOM");
    }

    // Upstream preallocation and stage-query coverage added since ARKODE 6.5.
    inline for (.{ "arkstep", "erkstep", "forcingstep", "lsrkstep", "mristep", "splittingstep", "sprkstep" }) |stepper| {
        unit_tests.append(b.allocator, .{
            .build_info = .{
                .name = "ark_test_prealloc_" ++ stepper,
                .src_files = &.{"test/unit_tests/arkode/CXX_serial/ark_test_prealloc_" ++ stepper ++ ".cpp"},
            },
            .run_infos = &.{&.{"1"}},
        }) catch @panic("OOM");
        unit_tests.append(b.allocator, .{
            .build_info = .{
                .name = "ark_test_stageinfo_" ++ stepper,
                .src_files = &.{"test/unit_tests/arkode/CXX_serial/ark_test_stageinfo_" ++ stepper ++ ".cpp"},
            },
            .run_infos = if (std.mem.eql(u8, stepper, "arkstep"))
                &.{ &.{"0"}, &.{"1"}, &.{"2"} }
            else if (std.mem.eql(u8, stepper, "lsrkstep"))
                &.{ &.{"0"}, &.{"1"}, &.{"2"}, &.{"3"}, &.{"4"}, &.{"5"} }
            else if (std.mem.eql(u8, stepper, "mristep"))
                &.{ &.{"0"}, &.{"1"}, &.{"2"}, &.{"3"}, &.{"4"}, &.{"5"}, &.{"6"} }
            else
                &.{&.{}},
        }) catch @panic("OOM");
    }
    unit_tests.append(b.allocator, .{
        .build_info = .{
            .name = "test_sundials_logger",
            .src_files = &.{"test/unit_tests/sundials/test_sundials_logger.cpp"},
        },
        .run_infos = &.{&.{}},
        .has_main = false,
    }) catch @panic("OOM");

    const googletest_dep = b.dependency("googletest", .{
        .target = target,
        .optimize = optimize,
    });

    const run_unit_tests = b.step("test", "Run the unit tests");
    for (unit_tests.items) |unit_test| {
        const exe = sundials_add_executable(
            b,
            target,
            optimize,
            unit_test.build_info.name,
            unit_test.build_info.src_files,
            config_header,
            arkode,
        );

        // adding include paths for utils needed by sundials unit test
        const main_src_file = unit_test.build_info.src_files[0];
        exe.root_module.addIncludePath(b.path("core/src/"));
        var iter = std.fs.path.componentIterator(main_src_file);
        _ = iter.next();
        var path_component = iter.next() orelse std.debug.panic("{s} is not a unit test?", .{main_src_file});
        exe.root_module.addIncludePath(b.path(path_component.path)); // adding "./test/unit_tests/" directory
        path_component = iter.next() orelse std.debug.panic("{s} is not a unit test?", .{main_src_file});
        exe.root_module.addIncludePath(b.path(path_component.path)); // adding "./test/unit_tests/<test_group>/" directory

        // adding include paths for gmock needed by sundials unit test
        if (unit_test.has_main) {
            exe.root_module.addIncludePath(googletest_dep.artifact("gmock").getEmittedIncludeTree());
            exe.root_module.linkLibrary(googletest_dep.artifact("gmock"));
        } else {
            exe.root_module.addIncludePath(googletest_dep.artifact("gmock_main").getEmittedIncludeTree());
            exe.root_module.linkLibrary(googletest_dep.artifact("gmock_main"));
        }

        b.installArtifact(exe);
        sundials_exes.append(b.allocator, exe) catch @panic("OOM");

        if (std.mem.eql(u8, unit_test.build_info.name, "test_nvector_vulkan")) {
            const test_vulkan = b.step("test-vulkan", "Run the Vulkan vector tests (needs a Vulkan device with shaderFloat64)");
            for ([_][]const u8{ "257", "10000", "131073" }) |length| {
                const gpu_test = b.addRunArtifact(exe);
                gpu_test.addArgs(&.{ length, "0" });
                test_vulkan.dependOn(&gpu_test.step);
            }
            // Device-local buffers with staging copies, which GPUs with host-visible
            // device memory (and lavapipe) would otherwise never use.
            for ([_][]const u8{ "257", "131073" }) |length| {
                const staged_test = b.addRunArtifact(exe);
                staged_test.addArgs(&.{ length, "0" });
                staged_test.setEnvironmentVariable("NVECTOR_VULKAN_MEMORY", "device");
                test_vulkan.dependOn(&staged_test.step);
            }
        }
        for (unit_test.run_infos) |run_info| {
            const run_unit_test = b.addRunArtifact(exe);
            run_unit_test.addArgs(run_info);
            run_unit_test.setCwd(b.graph.path(.install_prefix, ""));
            run_unit_tests.dependOn(&run_unit_test.step);
        }
    }

    const test_nvector_complex = sundials_add_zig_executable(
        b,
        target,
        optimize,
        "test_nvector_complex",
        "extensions/serial_complex/test_nvector_complex.zig",
        config_header,
        arkode,
    );
    test_nvector_complex.root_module.addImport(
        "arkode-c",
        create_arkode_c_module(b, target, optimize, config_header),
    );
    b.installArtifact(test_nvector_complex);
    const run_test_nvector_complex = b.addRunArtifact(test_nvector_complex);
    run_test_nvector_complex.setCwd(b.graph.path(.install_prefix, ""));
    run_unit_tests.dependOn(&run_test_nvector_complex.step);
}
