//! Host sampling for native XPU lanes.
const std = @import("std");
const lanes = @import("lanes");

/// The top_k largest logits (all if 0, ties to the lower id) are the candidates; the keyed sampler picks one.
pub fn draw(gpa: std.mem.Allocator, logits: []const f32, s: lanes.Sampling, position: u64) !u32 {
    const k: usize = if (s.top_k == 0) logits.len else @min(logits.len, s.top_k);
    const values = try gpa.alloc(f64, k);
    defer gpa.free(values);
    const ids = try gpa.alloc(u64, k);
    defer gpa.free(ids);
    var filled: usize = 0;
    for (logits, 0..) |word, id| {
        const x: f64 = word;
        if (!std.math.isFinite(x)) return error.NonfiniteLogits;
        if (k == logits.len) {
            values[id] = x;
            ids[id] = id;
            continue;
        }
        if (filled == k and x <= values[k - 1]) continue;
        var at = @min(filled, k - 1);
        while (at > 0 and x > values[at - 1]) : (at -= 1) {
            values[at] = values[at - 1];
            ids[at] = ids[at - 1];
        }
        values[at] = x;
        ids[at] = id;
        filled = @min(filled + 1, k);
    }
    return @intCast(try lanes.sampling.choose(gpa, values, ids, position, s));
}

test "a sampled draw is keyed: same seed and position repeat, top_k 1 is the argmax, ties go to the lower id" {
    const gpa = std.testing.allocator;
    var logits: [64]f32 = undefined;
    for (&logits, 0..) |*x, i| x.* = @as(f32, @floatFromInt((i * 37) % 17)) / 4.0;
    logits[9] = 9.0;
    logits[40] = 9.0; // tie for the maximum: the lower id wins the top_k 1 draw
    const s: lanes.Sampling = .{ .seed = 77, .temperature = 0.8, .top_k = 20, .top_p = 0.95 };
    for ([_]u64{ 0, 5, 1000 }) |pos| try std.testing.expectEqual(try draw(gpa, &logits, s, pos), try draw(gpa, &logits, s, pos));
    try std.testing.expectEqual(@as(u32, 9), try draw(gpa, &logits, .{ .seed = 1, .temperature = 1.0, .top_k = 1 }, 3));
}

test "draws over many positions follow the softmax of the temperature-scaled logits" {
    const gpa = std.testing.allocator;
    const logits = [_]f32{ 2.0, 1.0, 0.0, -1.0 };
    const t = 1.0;
    var p: [4]f64 = undefined;
    var z: f64 = 0;
    for (logits, 0..) |x, i| {
        p[i] = @exp(@as(f64, x) / t);
        z += p[i];
    }
    var count: [4]u32 = @splat(0);
    const n: u32 = 40000;
    for (0..n) |pos| count[try draw(gpa, &logits, .{ .seed = 5, .temperature = t, .top_k = 0, .top_p = 1.0 }, pos)] += 1;
    for (count, p) |c, w| try std.testing.expectApproxEqAbs(w / z, @as(f64, @floatFromInt(c)) / n, 0.01);
}
