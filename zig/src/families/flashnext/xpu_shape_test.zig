//! geometry.parse on the published Qwen4-35B-A3B FP8 config.json, and one refusal per check, each varying one field.
const std = @import("std");
const geometry = @import("xpu_shape.zig");
const fixture = struct { // zig/tests/fixtures/qwen4_fp8: the published config.json and the facts extract
    const config = @embedFile("qwen4_fp8_config");
    const facts = @embedFile("qwen4_fp8_facts");
};
const t = std.testing;

/// The published config with `edit` applied to its text_config, serialized again.
fn varied(a: std.mem.Allocator, edit: *const fn (std.mem.Allocator, *std.json.ObjectMap) anyerror!void) ![]const u8 {
    var root = try std.json.parseFromSliceLeaky(std.json.Value, a, fixture.config, .{});
    try edit(a, &root.object.getPtr("text_config").?.object);
    return std.json.Stringify.valueAlloc(a, root, .{});
}

fn refused(edit: *const fn (std.mem.Allocator, *std.json.ObjectMap) anyerror!void) !void {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    try t.expectError(error.UnsupportedXpuFlashNextShape, geometry.parse(t.allocator, try varied(arena.allocator(), edit)));
}

test "Qwen4 FP8 geometry: the published config.json (its digest in facts.json) parses to the FP8 shape" {
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(fixture.config, &digest, .{});
    const doc = try std.json.parseFromSlice(std.json.Value, t.allocator, fixture.facts, .{});
    defer doc.deinit();
    const want = doc.value.object.get("sha256").?.object.get("config.json").?.string;
    try t.expectEqualStrings(want, &std.fmt.bytesToHex(digest, .lower));
    try t.expectEqual(geometry.qwen4_fp8, try geometry.parse(t.allocator, fixture.config));
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const same = try varied(arena.allocator(), struct {
        fn f(_: std.mem.Allocator, _: *std.json.ObjectMap) !void {}
    }.f);
    // re-serialized unedited: the base every refusal below varies in one field
    try t.expectEqual(geometry.qwen4_fp8, try geometry.parse(t.allocator, same));
}

test "Qwen4 FP8 geometry: a missing head_dim is refused" {
    try refused(struct {
        fn f(_: std.mem.Allocator, o: *std.json.ObjectMap) !void {
            _ = o.orderedRemove("head_dim");
        }
    }.f);
}

test "Qwen4 FP8 geometry: a vocab_size one past the published is refused" {
    try refused(struct {
        fn f(a: std.mem.Allocator, o: *std.json.ObjectMap) !void {
            try o.put(a, "vocab_size", .{ .integer = 248321 });
        }
    }.f);
}

test "Qwen4 FP8 geometry: layer_types missing, or one short, is refused" {
    try refused(struct {
        fn f(_: std.mem.Allocator, o: *std.json.ObjectMap) !void {
            _ = o.orderedRemove("layer_types");
        }
    }.f);
    try refused(struct {
        fn f(_: std.mem.Allocator, o: *std.json.ObjectMap) !void {
            _ = o.getPtr("layer_types").?.array.pop();
        }
    }.f);
}

test "Qwen4 FP8 geometry: a field that is not an integer is refused" {
    try refused(struct {
        fn f(a: std.mem.Allocator, o: *std.json.ObjectMap) !void {
            try o.put(a, "num_experts", .{ .string = "256" });
        }
    }.f);
}

test "Qwen4 FP8 geometry: a PLE layer list other than [2] is refused" {
    try refused(struct {
        fn f(a: std.mem.Allocator, o: *std.json.ObjectMap) !void {
            var ids = std.json.Array.init(a);
            try ids.append(.{ .integer = 3 });
            try o.put(a, "ple_layer_ids", .{ .array = ids });
        }
    }.f);
}
