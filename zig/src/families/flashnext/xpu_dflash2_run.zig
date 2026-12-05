//! Exact greedy DFlash2 device smoke in the standalone Flash Next runner.
const std = @import("std");
const eng = @import("xpu_engine.zig");
const draft = @import("xpu_dflash2.zig");

pub fn run(e: *eng.Engine, io: std.Io, target: []const u8, dir: []const u8, ids: []const u32, steps: usize) !void {
    if (ids.len == 0 or steps == 0 or ids.len + steps > e.max_len) return error.InvalidDraftFixture;
    const r = e.r;
    const sharded = try @import("sys").environment.read(bool, "XPU_DFLASH2_HEAD_TP", false);
    const drafter = try draft.Draft.init(e.gpa, io, r, target, dir, sharded);
    defer drafter.deinit();
    try drafter.checkAttention();
    const output = try e.gpa.alloc(u32, steps);
    defer e.gpa.free(output);
    const plain = try e.gpa.alloc(u32, steps);
    defer e.gpa.free(plain);
    try e.reset();
    try e.prefillSpan(ids, 0, ids.len, e.solo_rows);
    plain[0] = try e.argmax();
    for (1..steps) |i| {
        try e.stepRow(plain[i - 1]);
        plain[i] = try e.argmax();
    }
    try e.reset();
    const kept_from = ids.len -| draft.context_rows;
    var pos: usize = 0;
    while (pos < ids.len) {
        const rows = @min(@as(usize, e.solo_rows), ids.len - pos);
        const stop = pos + rows;
        if (stop > kept_from) r.tap_capture = drafter.capture(rows);
        r.forwardPass(ids[pos..stop], true, if (stop == ids.len) .last else .none, null) catch |err| {
            r.tap_capture = null;
            return err;
        };
        r.tap_capture = null;
        const take = @max(pos, kept_from);
        if (take < stop) try drafter.absorbCapture(0, rows, take - pos, take, stop - take);
        pos = stop;
    }
    e.m.pos = r.cur.pos;
    output[0] = try e.argmax();
    var written: usize = 1;
    var proposals: usize = 0;
    var accepted: usize = 0;
    var rounds: usize = 0;
    var proposal_hash = std.hash.XxHash64.init(0);
    const decode_start = eng.nowNs();
    while (written < steps) {
        const count: usize = @min(@as(usize, draft.block - 1), steps - written - 1);
        var window: [draft.block]u32 = undefined;
        window[0] = output[written - 1];
        if (count > 0) try drafter.propose(&.{.{ .slot = 0, .pending = window[0], .start = e.m.pos, .out = window[1 .. count + 1] }});
        proposal_hash.update(std.mem.sliceAsBytes(window[1 .. count + 1]));
        r.tap_capture = drafter.capture(count + 1);
        e.verifyRows(window[0 .. count + 1]) catch |err| {
            r.tap_capture = null;
            return err;
        };
        r.tap_capture = null;
        var picks: [draft.block]i32 = undefined;
        try e.rowTokens(picks[0 .. count + 1]);
        var agree: usize = 0;
        while (agree < count and picks[agree] == window[agree + 1]) : (agree += 1) {}
        for (picks[0 .. agree + 1]) |pick| {
            output[written] = @intCast(pick);
            written += 1;
        }
        try drafter.absorbCapture(0, count + 1, 0, e.m.pos, agree + 1);
        try e.keepRows(@intCast(agree + 1));
        rounds += 1;
        accepted += agree;
        proposals += count;
    }
    const decode_s = @as(f64, @floatFromInt(eng.nowNs() - decode_start)) / 1e9;
    const verdict = try std.json.Stringify.valueAlloc(e.gpa, .{
        .causal_attention_control = true,
        .prompt_tokens = ids.len,
        .output_tokens = steps,
        .proposals = proposals,
        .accepted = accepted,
        .rounds = rounds,
        .decode_seconds = decode_s,
        .equal_to_plain = std.mem.eql(u32, output, plain),
        .proposal_hash = proposal_hash.final(),
        .token_hash = std.hash.XxHash64.hash(0, std.mem.sliceAsBytes(output)),
    }, .{});
    defer e.gpa.free(verdict);
    try std.Io.File.stdout().writeStreamingAll(io, verdict);
    try std.Io.File.stdout().writeStreamingAll(io, "\n");
    if (!std.mem.eql(u32, output, plain)) return error.DraftedOutputMismatch;
}
