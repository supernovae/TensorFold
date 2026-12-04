//! Emit raw BF16 target features from an explicit diagnostic run.
const std = @import("std");
const eng = @import("xpu_engine.zig");
const taps = @import("xpu_dflash2_taps.zig");

pub fn run(e: *eng.Engine, io: std.Io, ids: []const u32, shared: bool) !void {
    const r = e.r;
    if (!r.shp.model.fp8) return error.DraftForAnotherTarget;
    if (ids.len == 0 or ids.len > r.chunk_cap or ids.len > r.cur.cap) return error.InvalidDraftTapRows;
    const d = &r.devs[0];
    const words = ids.len * r.shp.model.hidden * taps.completed_layers.len;
    const bytes = words * @sizeOf(u16);
    const capture = try d.allocBuf(bytes);
    defer d.freeBuf(capture, bytes);
    const output: [*]u16 = @ptrCast(@alignCast(try d.g.hostAlloc(bytes)));
    defer d.g.free(output);
    {
        r.tap_capture = .{ .device = capture, .rows = ids.len };
        defer {
            // The buffer remains live even if encoding fails with pending commands.
            r.syncAll() catch {};
            r.tap_capture = null;
        }
        if (shared) try sharedCheck(e, ids, capture) else try r.forwardPass(ids, true, .none, null);
        try d.copy(output, capture, bytes);
        try d.sync();
    }
    try std.Io.File.stdout().writeStreamingAll(io, std.mem.sliceAsBytes(output[0..words]));
}

fn sharedCheck(e: *eng.Engine, ids: []const u32, capture: *anyopaque) !void {
    const streams = 4;
    if (ids.len % streams != 0 or ids.len > eng.ld.max_verify_rows) return error.InvalidDraftTapRows;
    const r = e.r;
    const d = &r.devs[0];
    const width = r.shp.model.hidden;
    const rows = ids.len / streams;
    const shared_words = ids.len * width;
    const solo_words = rows * width;
    const words = taps.completed_layers.len * shared_words;
    const bytes = words * @sizeOf(u16);
    const solo: [*]u16 = @ptrCast(@alignCast(try d.g.hostAlloc(bytes)));
    defer d.g.free(solo);
    const joined: [*]u16 = @ptrCast(@alignCast(try d.g.hostAlloc(bytes)));
    defer d.g.free(joined);
    var seqs: [streams]*eng.Engine.Sequence = undefined;
    var windows: [streams][]const u32 = undefined;
    var count: usize = 0;
    defer {
        r.syncAll() catch {};
        for (seqs[0..count]) |seq| e.freeSeq(seq);
    }

    r.tap_capture = .{ .device = capture, .rows = rows };
    for (&seqs, &windows, 0..) |*seq, *window, i| {
        window.* = ids[i * rows ..][0..rows];
        seq.* = try e.newSeq();
        count += 1;
        try e.reset();
        try r.forwardPass(window.*, true, .none, null);
        const dest = solo[i * taps.completed_layers.len * solo_words ..][0 .. taps.completed_layers.len * solo_words];
        try d.copy(dest.ptr, capture, dest.len * @sizeOf(u16));
        try d.sync();
    }
    r.tap_capture = .{ .device = capture, .rows = ids.len };
    try r.verifyMulti(&seqs, &windows);
    try d.copy(joined, capture, bytes);
    try d.sync();
    for (0..taps.completed_layers.len) |tap| for (0..streams) |i| {
        const expected = solo[(i * taps.completed_layers.len + tap) * solo_words ..][0..solo_words];
        const actual = joined[tap * shared_words + i * solo_words ..][0..solo_words];
        if (!std.mem.eql(u16, expected, actual)) return error.SharedDraftTapsDiffer;
    };
}
