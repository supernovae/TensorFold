//! Capability and round settings for the Intel GPU lane backend.
const lanes = @import("lanes");

pub fn facts(comptime Engine: type, self: anytype, comptime max_rows: u32, plain: bool, drafting: bool) lanes.Model {
    const has_probs = @hasDecl(Engine, "draftFirstProbs");
    const external = if (@hasDecl(Engine, "DFlash")) self.e.dflash != null else false;
    if (comptime @hasDecl(Engine, "copy_only")) return .{ .exact_width = max_rows, .gpu_tokens = false, .mtp = false, .speculate = false, .speculate_early = false, .plain_guard = true, .window_costs = self.costs[0..max_rows], .hidden_rows = self.streams > 1, .batch_rows = max_rows, .draft_step_ms = self.mtp_ms, .max_streams = self.streams, .copy_match = self.copy_match };
    if (plain and !external) return .{
        .exact_width = 1,
        .gpu_tokens = false,
        .plain_share = self.streams > 1,
        .hidden_rows = self.streams > 1,
        .batch_rows = max_rows,
        .max_streams = self.streams,
    };
    if (!drafting) return .{ .exact_width = 1, .gpu_tokens = false, .mtp = false, .speculate = false, .speculate_early = false, .max_streams = 1 };
    return .{
        .exact_width = max_rows,
        .gpu_tokens = false,
        .mtp = true,
        .speculate = true,
        .speculate_early = false,
        .plain_guard = !external,
        .copy_drafts = !external,
        .drafts = if (@hasDecl(Engine, "maxDrafts")) Engine.maxDrafts(self.e) else max_rows - 1,
        .draft_probabilities = has_probs and !external,
        .fixed_draft_block = external,
        .draft_streams = external,
        .allocate_shared_drafts = external,
        .plain_streams = if (has_probs) 16 else 0,
        .window_costs = self.costs[0..max_rows],
        .mtp_step_ms = self.mtp_ms,
        .hidden_rows = self.streams > 1, // a round's windows of several streams, one after another
        .batch_rows = if (@hasDecl(Engine, "verifyMulti")) max_rows else max_rows * self.streams,
        .max_streams = self.streams,
    };
}
