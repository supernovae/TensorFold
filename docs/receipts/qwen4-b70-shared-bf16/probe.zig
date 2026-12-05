const std = @import("std");
const ze = @import("ze");
fn sync(g: *ze.Gpu, q: ze.H) !void {
    try ze.check(g.api.zeCommandListHostSynchronize(q, std.math.maxInt(u64)));
}
fn upload(g: *ze.Gpu, q: ze.H, bytes: []const u8) !*anyopaque {
    const x = try g.deviceAlloc(bytes.len);
    try ze.check(g.api.zeCommandListAppendMemoryCopy(q, x, bytes.ptr, bytes.len, null, 0, null));
    try sync(g, q);
    return x;
}
pub fn main() !void {
    var g = try ze.Gpu.open(0xe223);
    defer g.close();
    const q = try g.immediate(0, 0);
    const m = try g.module(@embedFile("flashnext_fp8.bin"));
    const k = try g.kernel(m, "fn_moe_sh_up_1");
    try ze.check(g.api.zeKernelSetGroupSize(k, 64, 1, 1));
    try g.indirect(k);
    var x: [16 * 2048]u16 = undefined;
    var rand = std.Random.DefaultPrng.init(6317);
    for (&x) |*v| v.* = 0x3c00 + rand.random().uintLessThan(u16, 0x400) + (if (rand.random().boolean()) @as(u16, 0x8000) else 0);
    const input = try upload(&g, q, std.mem.sliceAsBytes(&x));
    defer g.free(input);
    const gate = try upload(&g, q, @embedFile("gate_proj.bin"));
    defer g.free(gate);
    const up = try upload(&g, q, @embedFile("up_proj.bin"));
    defer g.free(up);
    const output = try g.deviceAlloc(16 * 512 * 2);
    defer g.free(output);
    inline for (.{ input, gate, @as(ze.H, null), @as(ze.H, null), up, @as(ze.H, null), @as(ze.H, null), output }, 0..) |a, i| try g.arg(k, i, a);
    const events = try g.events(100);
    try g.arg(k, 8, @as(u32, 256));
    const warm: ze.GroupCount = .{ .x = 16, .y = 16 };
    for (0..40000) |_| try ze.check(g.api.zeCommandListAppendLaunchKernel(q, k, &warm, null, 0, null));
    try sync(&g, q);
    var out: [16 * 512]u16 = undefined;
    for ([_]u32{ 256, 128 }) |width| {
        try g.arg(k, 8, width);
        for ([_]u32{ 1, 2, 4, 7, 16 }) |rows| {
            const grid: ze.GroupCount = .{ .x = width / 16, .y = rows };
            for (0..16) |_| try ze.check(g.api.zeCommandListAppendLaunchKernel(q, k, &grid, null, 0, null));
            var medians: [10]f64 = undefined;
            for (&medians) |*sample| {
                for (events) |ev| try ze.check(g.api.zeCommandListAppendLaunchKernel(q, k, &grid, ev, 0, null));
                try sync(&g, q);
                var us: [events.len]f64 = undefined;
                for (events, &us) |e, *t| {
                    t.* = 1e6 * try g.seconds(e);
                    try ze.check(g.api.zeEventHostReset(e));
                }
                std.mem.sort(f64, &us, {}, std.sort.asc(f64));
                sample.* = (us[49] + us[50]) / 2;
            }
            const n = rows * width;
            try ze.check(g.api.zeCommandListAppendMemoryCopy(q, &out, output, n * 2, null, 0, null));
            try sync(&g, q);
            var nonzero: usize = 0;
            for (out[0..n]) |bits| {
                if (bits & 0x7f80 == 0x7f80) return error.Nonfinite;
                if (bits & 0x7fff != 0) nonzero += 1;
            }
            if (nonzero == 0) return error.AllZero;
            std.mem.sort(f64, &medians, {}, std.sort.asc(f64));
            std.debug.print("width={d} R={d} median_us={d:.2} low={d:.2} high={d:.2} crc={x:0>8}\n", .{ width, rows, (medians[4] + medians[5]) / 2, medians[0], medians[9], std.hash.Crc32.hash(std.mem.sliceAsBytes(out[0..n])) });
        }
    }
}
