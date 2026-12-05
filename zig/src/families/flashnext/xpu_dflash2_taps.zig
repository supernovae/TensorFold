//! Optional Qwen4 DFlash2 features from the next layer's mixed attention input.
const std = @import("std");
const st = @import("xpu_store.zig");

pub const completed_layers = [_]u32{ 19, 23, 27, 31, 35 };

pub const Capture = struct {
    device: *anyopaque,
    rows: usize,
    skip: usize = 0,

    pub fn copy(c: Capture, d: anytype, mixed: *const anyopaque, layer: usize, rows: usize) !void {
        if (rows > c.rows or rows < c.skip) return error.DraftTapWindowTooWide;
        const i = slot(layer) orelse return;
        const bytes_per_row: usize = d.model.hidden * @sizeOf(u16);
        const dst = st.off(c.device, i * (c.rows - c.skip) * bytes_per_row);
        const src: [*]const u8 = @ptrCast(mixed);
        try d.copy(dst, src + c.skip * bytes_per_row, (rows - c.skip) * bytes_per_row);
    }
};

fn slot(layer: usize) ?usize {
    for (completed_layers, 0..) |completed, i| if (completed + 1 == layer) return i;
    return null;
}

test "Qwen4 DFlash2 tap slots use the following layer's attention input" {
    for ([_]usize{ 20, 24, 28, 32, 36 }, 0..) |layer, i| try std.testing.expectEqual(i, slot(layer).?);
    for ([_]usize{ 0, 19, 23, 27, 31, 35, 39 }) |layer| try std.testing.expect(slot(layer) == null);
}

test "a wide prefill copies only its trailing draft rows into each tap" {
    const Host = struct {
        model: struct { hidden: usize = 1 } = .{},

        pub fn copy(_: *@This(), dst: *anyopaque, src: *const anyopaque, bytes: usize) !void {
            @memcpy(@as([*]u8, @ptrCast(dst))[0..bytes], @as([*]const u8, @ptrCast(src))[0..bytes]);
        }
    };
    var host = Host{};
    const source = [_]u16{ 1, 2, 3, 4, 5, 6, 7 };
    var taps: [4 * completed_layers.len + 2]u16 = @splat(0);
    const capture: Capture = .{ .device = &taps[1], .rows = 7, .skip = 3 };
    for (completed_layers) |layer| try capture.copy(&host, &source, layer + 1, source.len);
    try std.testing.expectEqual(@as(u16, 0), taps[0]);
    try std.testing.expectEqual(@as(u16, 0), taps[taps.len - 1]);
    for (0..completed_layers.len) |i| try std.testing.expectEqualSlices(u16, source[3..], taps[1 + 4 * i ..][0..4]);
}
