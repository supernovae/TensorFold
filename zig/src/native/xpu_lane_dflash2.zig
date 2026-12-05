//! Batched external DFlash2 proposals for the Flash Next XPU lane adapter.
const lanes = @import("lanes");

pub fn hold(self: anytype, requests: []const lanes.backend.DraftRequest) !void {
    const Draft = @TypeOf(self.e.*).DFlash;
    const d = self.e.dflash orelse return error.NoDraftHead;
    var batch: [Draft.max_streams]Draft.Request = undefined;
    if (requests.len > batch.len) return error.TooManyDraftStreams;
    var n: usize = 0;
    for (requests) |r| {
        const l = try self.bound(r.stream);
        try self.settle(l, if (r.rows) |rows| rows.len else null);
        if (r.position != self.e.m.pos + 1) return error.PositionMismatch;
        l.held_n = 0;
        const depth = @min(r.depth, Draft.block - 1, l.seq.cap -| (self.e.m.pos + 1));
        if (depth == 0) continue;
        const pending = if (r.rows) |path| pendingFromPath(path, r.follow) orelse return error.InvalidDraftPath else b: {
            const first = r.first orelse return error.NoFirstToken;
            break :b switch (first) {
                .handle => |h| try self.backend().read(h),
                .value => |v| v,
            };
        };
        batch[n] = .{
            .slot = self.e.slotOf(l.seq),
            .start = self.e.m.pos,
            .pending = pending,
            .out = l.held[0..depth],
        };
        l.held_n = depth;
        n += 1;
    }
    try d.propose(batch[0..n]);
}

fn pendingFromPath(path: []const u32, follow: []const u32) ?u32 {
    if (path.len == 0 or follow.len < path.len) return null;
    for (path, 0..) |row, i| if (row != i) return null;
    return follow[path.len - 1];
}
