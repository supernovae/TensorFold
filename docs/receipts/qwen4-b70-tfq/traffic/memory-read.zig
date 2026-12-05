const std = @import("std");
const ze = @import("ze");

const bytes: usize = 512 << 20;

fn sync(g: *ze.Gpu, q: ze.H) !void {
    try ze.check(g.api.zeCommandListHostSynchronize(q, std.math.maxInt(u64)));
}

pub fn main() !void {
    var gpus: [4]ze.Gpu = undefined;
    try ze.Gpu.openPeers(0xe223, &gpus);
    defer ze.Gpu.closePeers(&gpus);
    for (&gpus, 0..) |*g, rk| {
        const q = try g.immediate(0, 0);
        const m = try g.module(@embedFile("memory-read.bin"));
        const k = try g.kernel(m, "stream_read");
        try ze.check(g.api.zeKernelSetGroupSize(k, 256, 1, 1));
        try g.indirect(k);
        const input = try g.deviceAlloc(bytes);
        const out = try g.deviceAlloc(512 * 256 * 4);
        const src: [*]u8 = @ptrCast(try g.hostAlloc(bytes));
        var generator = std.Random.DefaultPrng.init(236911);
        generator.random().bytes(src[0..bytes]);
        const result: *u32 = @ptrCast(@alignCast(try g.hostAlloc(4)));
        try ze.check(g.api.zeCommandListAppendMemoryCopy(q, input, src, bytes, null, 0, null));
        try g.arg(k, 0, input);
        try g.arg(k, 1, out);
        try g.arg(k, 2, @as(u32, bytes / 64));
        const events = try g.events(11);
        for ([_]u32{ 64, 128, 256, 512 }) |groups| {
            const grid: ze.GroupCount = .{ .x = groups };
            try ze.check(g.api.zeCommandListAppendLaunchKernel(q, k, &grid, null, 0, null));
            for (events) |ev| try ze.check(g.api.zeCommandListAppendLaunchKernel(q, k, &grid, ev, 0, null));
            try sync(g, q);
            var gbps: [11]f64 = undefined;
            for (events, &gbps) |ev, *rate| {
                rate.* = @as(f64, bytes) / (try g.seconds(ev)) / 1e9;
                try ze.check(g.api.zeEventHostReset(ev));
            }
            const words: [*]u32 = @ptrCast(@alignCast(src));
            var expected: u32 = 0;
            var i: usize = 0;
            while (i < bytes / 4) : (i += groups * 256 * 16) {
                for (words[i..][0..16]) |value| expected +%= value;
            }
            try ze.check(g.api.zeCommandListAppendMemoryCopy(q, result, out, 4, null, 0, null));
            try sync(g, q);
            if (result.* != expected) return error.ReadChecksum;
            std.mem.sort(f64, &gbps, {}, std.sort.asc(f64));
            std.debug.print("rank={d} groups={d} median_GBps={d:.2} min={d:.2} max={d:.2}\n",
                .{ rk, groups, gbps[5], gbps[0], gbps[10] });
        }
        g.free(result);
        g.free(src);
        g.free(out);
        g.free(input);
    }
}
