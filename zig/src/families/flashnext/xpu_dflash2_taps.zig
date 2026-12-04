//! Optional Qwen4 DFlash2 features from the next layer's mixed attention input.
const std = @import("std");
const st = @import("xpu_store.zig");

pub const completed_layers = [_]u32{ 19, 23, 27, 31, 35 };

pub const Capture = struct {
    device: *anyopaque,
    rows: usize,

    pub fn copy(c: Capture, d: *st.Dev, mixed: *const anyopaque, layer: usize, rows: usize) !void {
        if (rows > c.rows) return error.DraftTapWindowTooWide;
        const i = slot(layer) orelse return;
        const bytes_per_row: usize = d.model.hidden * @sizeOf(u16);
        const dst = st.off(c.device, i * c.rows * bytes_per_row);
        try d.copy(dst, mixed, rows * bytes_per_row);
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
