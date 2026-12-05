// Reproduction driver for the unmodified native XPU model and kernel entry points.
const std = @import("std");
const Engine = @import("xpu_engine.zig").Engine;
const a = std.heap.c_allocator;

fn hashRow(values: []const f32, trial: usize, streams: usize, lane: usize, step: usize) !void {
    for (values) |v| if (!std.math.isFinite(v)) return error.NonfiniteLogits;
    var sum: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(values), &sum, .{});
    std.debug.print("ROW trial={d} streams={d} lane={d} step={d} n={d} sha256={s}\n", .{ trial, streams, lane, step, values.len, std.fmt.bytesToHex(sum, .lower) });
}

pub fn run(io: std.Io, model: []const u8, tp: usize) !void {
    const e = try Engine.init(a, io, model, .{ .context = 4096, .tp = tp, .mtp = false, .solo_rows = 64, .busy_rows = 64 });
    defer e.deinit();
    const seqs = [_]*Engine.Sequence{ &e.own, try e.newSeq() };
    defer e.freeSeq(seqs[1]);
    const out = try a.alloc(f32, 2 * e.vocab());
    defer a.free(out);
    for (0..2) |trial| {
        for ([_]usize{ 1, 2 }) |streams| {
            for (seqs[0..streams], 0..) |seq, lane| {
                e.bind(seq);
                try e.reset();
                var prompt: [50]u32 = undefined;
                for (&prompt, 0..) |*id, i| id.* = @intCast((7919 * i + 13 + 104729 * lane) % 200000);
                prompt[31] = @intCast(e.r.eos);
                // Ordinary seam at 16, EOS inside the next chunk, ordinary seam at 33.
                try e.prefillSpan(&prompt, 0, 16, 16);
                try e.prefillSpan(&prompt, 16, 33, 17);
                try e.prefillSpan(&prompt, 33, prompt.len, 17);
                try e.fetchLogits(out[0..e.vocab()]);
                try hashRow(out[0..e.vocab()], trial, streams, lane, 0);
            }
            for (1..5) |step| {
                const tokens = [_]u32{ @intCast(2000 + step * 11), @intCast(3000 + step * 17) };
                if (streams == 1) {
                    try e.stepRow(tokens[0]);
                    try e.fetchLogits(out[0..e.vocab()]);
                } else {
                    try e.verifyMulti(&.{ seqs[0].slot, seqs[1].slot }, &.{ tokens[0..1], tokens[1..2] });
                    try e.rowLogits(out);
                    for (seqs) |seq| {
                        e.bind(seq);
                        try e.keepRows(1);
                    }
                }
                for (0..streams) |lane| try hashRow(out[lane * e.vocab() ..][0..e.vocab()], trial, streams, lane, step);
            }
        }
    }
}
