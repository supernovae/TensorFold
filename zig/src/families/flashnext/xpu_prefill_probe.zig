//! Local Level Zero timestamp and exactness probe for TP prefill.
const std = @import("std");
const ze = @import("ze");
const eng = @import("xpu_engine.zig");
const Timing = @import("xpu_store.zig").PrefillTiming;

const normal_threshold = 512 * 1024;

pub fn run(e: *eng.Engine) !void {
    const ids = try e.gpa.alloc(u32, 36864);
    defer e.gpa.free(ids);
    for (ids, 0..) |*id, i| id.* = @intCast((i * 7919 + 13) % 200000);
    const kernels = try loadTiles(e);
    const tiles = [_]u32{ 8, 4, 2 };
    const variants = [_]struct { chunk: u32, rs: usize, k: usize = 0 }{
        .{ .chunk = 2048, .rs = normal_threshold },
        .{ .chunk = 1024, .rs = normal_threshold },
        .{ .chunk = 4096, .rs = normal_threshold },
        .{ .chunk = 2048, .rs = std.math.maxInt(usize) },
        .{ .chunk = 1024, .rs = std.math.maxInt(usize) },
        .{ .chunk = 4096, .rs = normal_threshold },
        .{ .chunk = 2048, .rs = normal_threshold, .k = 1 },
        .{ .chunk = 2048, .rs = normal_threshold, .k = 2 },
        .{ .chunk = 2048, .rs = normal_threshold, .k = 2 },
        .{ .chunk = 2048, .rs = normal_threshold, .k = 1 },
        .{ .chunk = 1024, .rs = normal_threshold },
        .{ .chunk = 2048, .rs = normal_threshold },
    };
    var reference: ?u64 = null;
    for (variants) |v| {
        if (v.rs != normal_threshold and e.r.tp < 4) continue;
        e.r.comm.rs_threshold_f32 = v.rs;
        for (e.r.devs[0..e.r.tp], kernels[0..e.r.tp]) |*d, ks| {
            d.k.gdn_rows = ks[v.k];
            d.gdn_value_tile = tiles[v.k];
        }
        try e.reset();
        const start = eng.nowNs();
        try e.prefillSpan(ids[0..8192], 0, 8192, v.chunk);
        const end = eng.nowNs();
        var tokens: [64]u32 = undefined;
        tokens[0] = try e.argmax();
        for (tokens[1..], 0..) |*tok, i| {
            try e.stepRow(tokens[i]);
            tok.* = try e.argmax();
        }
        const hash = std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(&tokens));
        std.debug.print("prefill tp={d} chunk={d} gdn_tile={d} reduce_scatter={} ms={d:.3} tok/s={d:.2} token_hash={x}\n", .{
            e.r.tp,                                     v.chunk,                                       tiles[v.k], v.rs == normal_threshold and e.r.tp == 4,
            @as(f64, @floatFromInt(end - start)) / 1e6, 8192e9 / @as(f64, @floatFromInt(end - start)), hash,
        });
        if (reference) |r| {
            if (r != hash) return error.PrefillProbeTokenMismatch;
        } else reference = hash;
    }
    e.r.comm.rs_threshold_f32 = normal_threshold;
    const t = try e.gpa.alloc(Timing, e.r.tp);
    defer e.gpa.free(t);
    for (e.r.devs[0..e.r.tp], t) |*d, *p| p.* = .{ .events = try d.g.events(Timing.capacity) };
    for ([_]usize{ 0, 32768 }) |start| {
        try e.reset();
        if (start != 0) try e.prefillSpan(ids, 0, start, 2048);
        for (e.r.devs[0..e.r.tp], t) |*d, *p| d.prefill_timing = p;
        const stamp = eng.nowNs();
        try e.r.forwardPass(ids[start..][0..2048], true, .none, null);
        const wall_ms = @as(f64, @floatFromInt(eng.nowNs() - stamp)) / 1e6;
        for (e.r.devs[0..e.r.tp], t, 0..) |*d, *p, rank| {
            d.prefill_timing = null;
            var sums: [std.enums.values(Timing.Kind).len]f64 = @splat(0);
            for (p.events[0..p.used], p.kinds[0..p.used]) |event, kind| {
                sums[@backingInt(kind)] += try d.g.seconds(event) * 1000;
                try ze.check(d.g.api.zeEventHostReset(event));
            }
            std.debug.print("prefill profile tp={d} context={d} rows=2048 rank={d} wall_ms={d:.3} events={d}", .{ e.r.tp, start, rank, wall_ms, p.used });
            for (sums, 0..) |ms, kind| std.debug.print(" {s}_ms={d:.3}", .{ @tagName(@as(Timing.Kind, @fromBackingInt(@intCast(kind)))), ms });
            std.debug.print("\n", .{});
            p.used = 0;
        }
    }
}

fn loadTiles(e: *eng.Engine) ![4][3]ze.H {
    var kernels: [4][3]ze.H = undefined;
    for (e.r.devs[0..e.r.tp], kernels[0..e.r.tp]) |*d, *ks| {
        const module = try d.g.module(&@import("xpu_flashnext_kernels").flashnext_fp8);
        ks.* = .{ d.k.gdn_rows, try d.g.kernel(module, "fn_gdn_rows4"), try d.g.kernel(module, "fn_gdn_rows2") };
        for (ks[1..]) |k| {
            try ze.check(d.g.api.zeKernelSetGroupSize(k, 16, 1, 1));
            try d.g.indirect(k);
        }
    }
    return kernels;
}

pub fn runLong(e: *eng.Engine) !void {
    const lengths = [_]usize{ 8192, 32768, 65152 };
    const ids = try e.gpa.alloc(u32, lengths[lengths.len - 1]);
    defer e.gpa.free(ids);
    for (ids, 0..) |*id, i| id.* = @intCast((i * 7919 + 13) % 200000);
    const kernels = try loadTiles(e);
    const variants = [_]struct { chunk: u32, tile: u32, kernel: usize }{
        .{ .chunk = 2048, .tile = 8, .kernel = 0 },
        .{ .chunk = 2048, .tile = 2, .kernel = 2 },
        .{ .chunk = 4096, .tile = 2, .kernel = 2 },
        .{ .chunk = 2048, .tile = 8, .kernel = 0 },
    };
    var first_tokens: [lengths.len]u32 = undefined;
    var reference: [64]u32 = undefined;
    for (variants, 0..) |v, trial| {
        for (e.r.devs[0..e.r.tp], kernels[0..e.r.tp]) |*d, ks| {
            d.k.gdn_rows = ks[v.kernel];
            d.gdn_value_tile = v.tile;
        }
        try e.reset();
        var from: usize = 0;
        const begin = eng.nowNs();
        for (lengths, 0..) |len, i| {
            try e.prefillSpan(ids[0..len], from, len, v.chunk);
            const end = eng.nowNs();
            const first = try e.argmax();
            if (trial == 0) first_tokens[i] = first else if (first_tokens[i] != first) return error.PrefillProbeTokenMismatch;
            std.debug.print("long prefill trial={d} tp={d} ctx={d} chunk={d} tile={d} elapsed_ms={d:.3} tok/s={d:.2} first_id={d}\n", .{
                trial,                                                                     e.r.tp, len, v.chunk, v.tile, @as(f64, @floatFromInt(end - begin)) / 1e6,
                @as(f64, @floatFromInt(len)) * 1e9 / @as(f64, @floatFromInt(end - begin)), first,
            });
            from = len;
        }
        var tokens: [64]u32 = undefined;
        tokens[0] = try e.argmax();
        for (tokens[1..], 0..) |*tok, i| {
            try e.stepRow(tokens[i]);
            tok.* = try e.argmax();
        }
        if (trial == 0) reference = tokens else if (!std.mem.eql(u32, &reference, &tokens)) return error.PrefillProbeTokenMismatch;
        std.debug.print("long prefill trial={d} hash={x} exact=true\n", .{
            trial, std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(&tokens)),
        });
    }
}
