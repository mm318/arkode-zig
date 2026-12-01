const std = @import("std");

/// Generate the database at make time so generated include paths are resolved
/// by the build runner. Zig 0.17 serializes the build graph and has no custom
/// Step.makeFn callbacks. This file also serves as the host executable's entry
/// point through main below.
pub fn createStep(b: *std.Build, name: []const u8, targets: []const *std.Build.Step.Compile) *std.Build.Step {
    const writer = b.addExecutable(.{
        .name = "compile_commands_writer",
        .root_module = b.createModule(.{
            .root_source_file = b.path("compile_commands.zig"),
            .target = b.graph.host,
            .optimize = .safe,
        }),
    });
    const run = b.addRunArtifact(writer);
    const output = run.addOutputFileArg("compile_commands.json");
    run.addDirectoryArg2(b.path("."), .{ .make_absolute = true });

    var visited: std.AutoHashMapUnmanaged(*std.Build.Module, void) = .empty;
    for (targets) |target| addModule(b, run, target.root_module, &visited);

    const update = b.addUpdateSourceFiles();
    update.addCopyFileToSource(output, "compile_commands.json");
    b.step(name, "Create compile_commands.json").dependOn(&update.step);
    return &update.step;
}

fn addModule(
    b: *std.Build,
    run: *std.Build.Step.Run,
    module: *std.Build.Module,
    visited: *std.AutoHashMapUnmanaged(*std.Build.Module, void),
) void {
    const entry = visited.getOrPut(b.allocator, module) catch @panic("OOM");
    if (entry.found_existing) return;

    for (module.link_objects.items) |object| switch (object) {
        .other_step => |other| addModule(b, run, other.root_module, visited),
        .c_source_file => |source| addSource(b, run, module, source.file, source.flags, source.language),
        .c_source_files => |sources| for (sources.files) |file| {
            addSource(b, run, module, sources.root.path(b, file), sources.flags, sources.language);
        },
        else => {},
    };
}

fn addSource(
    b: *std.Build,
    run: *std.Build.Step.Run,
    module: *std.Build.Module,
    file: std.Build.LazyPath,
    flags: []const []const u8,
    language: ?std.Build.Module.CSourceLanguage,
) void {
    run.addArg("--entry");
    run.addFileArg2(file, .{ .make_absolute = true });
    run.addArgs(flags);
    if (language) |lang| run.addArgs(&.{ "-x", lang.clangIdentifier() });
    run.addArgs(module.c_macros.items);

    var visited: std.AutoHashMapUnmanaged(*std.Build.Module, void) = .empty;
    addIncludes(b, run, module, &visited);
}

fn addIncludes(
    b: *std.Build,
    run: *std.Build.Step.Run,
    module: *std.Build.Module,
    visited: *std.AutoHashMapUnmanaged(*std.Build.Module, void),
) void {
    const entry = visited.getOrPut(b.allocator, module) catch @panic("OOM");
    if (entry.found_existing) return;
    for (module.include_dirs.items) |include| switch (include) {
        .path, .path_system, .path_after, .framework_path, .framework_path_system => |path| {
            run.addArg(switch (include) {
                .path_system => "-isystem",
                .path_after => "-idirafter",
                .framework_path, .framework_path_system => "-F",
                else => "-I",
            });
            run.addDirectoryArg2(path, .{ .make_absolute = true });
        },
        .config_header_step => |header| {
            run.addArg("-I");
            run.addDirectoryArg2(header.getOutputDir(), .{ .make_absolute = true });
        },
        .other_step => |other| {
            run.addArg("-I");
            run.addDirectoryArg2(other.getEmittedIncludeTree(), .{ .make_absolute = true });
            addIncludes(b, run, other.root_module, visited);
        },
        .embed_path => {},
    };
}

const Entry = struct {
    arguments: []const []const u8,
    directory: []const u8,
    file: []const u8,
};

/// Write the compilation database when this file is built as a host executable.
pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    if (args.len < 3) return error.MissingArguments;
    const directory = try std.Io.Dir.cwd().realPathFileAlloc(init.io, args[2], arena);

    var entries: std.ArrayList(Entry) = .empty;
    var index: usize = 3;
    while (index < args.len) {
        if (!std.mem.eql(u8, args[index], "--entry") or index + 1 == args.len)
            return error.InvalidEntry;
        const file = args[index + 1];
        index += 2;
        var arguments: std.ArrayList([]const u8) = .empty;
        try arguments.appendSlice(arena, &.{ "clang", "-c", file });
        while (index < args.len and !std.mem.eql(u8, args[index], "--entry")) : (index += 1) {
            try arguments.append(arena, args[index]);
        }
        try entries.append(arena, .{
            .arguments = try arguments.toOwnedSlice(arena),
            .directory = directory,
            .file = file,
        });
    }

    const output = try std.Io.Dir.cwd().createFile(init.io, args[1], .{});
    defer output.close(init.io);
    var buffer: [4096]u8 = undefined;
    var writer = output.writerStreaming(init.io, &buffer);
    try std.json.Stringify.value(entries.items, .{ .whitespace = .indent_2 }, &writer.interface);
    try writer.interface.flush();
}
