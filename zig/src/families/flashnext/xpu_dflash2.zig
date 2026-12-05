//! Local native BF16 Qwen4 DFlash2 forward on the Flash Next Xe2 device.
const std = @import("std");
const core = @import("core");
const ze = @import("ze");
const st = @import("xpu_store.zig");
const weights = @import("xpu_weights.zig");
const ops = @import("xpu_ops.zig");
const captures = @import("xpu_dflash2_taps.zig");

const dense = ops.linearBf16;
const off = st.off;
const width = 2048;
const kv = 256;
const ff = 6144;
const vocab = st.vocab;
const layers_n = 5;
const ring_rows = 2056;
pub const context_rows = 2048;
pub const block = 8;
pub const max_streams = 4;
const max_rows = block * max_streams;
const window_rows = st.max_verify_rows;
const slots_n = 64;
const rank = 256;
const top = 16;
const tiles = (vocab + 2047) / 2048;
const top_len = max_rows * tiles * top;
const ring_bytes = layers_n * 2 * ring_rows * kv * 2;
const tap_bytes = layers_n * window_rows * width * 2;
const Projection = @import("xpu_load.zig").Projection;

const Layer = struct {
    in_norm: *anyopaque,
    post_norm: *anyopaque,
    q: Projection,
    k: Projection,
    v: Projection,
    o: Projection,
    q_norm: *anyopaque,
    k_norm: *anyopaque,
    attn_dyn: Projection,
    attn_base: *anyopaque,
    mlp_dyn: Projection,
    mlp_base: *anyopaque,
    gate: Projection,
    up: Projection,
    down: Projection,
};

const DeviceBuffer = struct { ptr: *anyopaque, bytes: usize };
const Slot = struct {
    ring: *anyopaque,
    taps: *anyopaque,
    end: usize = 0,
    generation: u64 = 0,
    mirrored: ?u64 = null,
};
pub const Request = struct { slot: u32, pending: u32, start: usize, out: []u32 };
pub const Cache = struct { ring: *anyopaque };
pub const cache_bytes = ring_bytes;
const Host = struct {
    positions: [context_rows][2]i32,
    ids: [max_rows]u32,
    rings: [slots_n]u64,
    values: [top_len]f32,
    indices: [top_len]u32,
    selector: [max_rows][rank]u16,
};

pub const Draft = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    d: *st.Dev,
    file: core.safetensors.File,
    device: std.ArrayList(DeviceBuffer) = .empty,
    host: *Host,
    embed: *anyopaque,
    slots: [slots_n]?Slot = @splat(null),
    layers: [layers_n]Layer = undefined,
    pred: []const u8 = undefined,
    succ: []const u8 = undefined,
    fc: Projection = undefined,
    head: Projection = undefined,
    selector: Projection = undefined,
    norm_in: *anyopaque = undefined,
    norm_out: *anyopaque = undefined,
    inv: *anyopaque = undefined,
    k: struct { taps: ze.H, conv: ze.H, swiglu: ze.H, rope: ze.H, cache_v: ze.H, attn: ze.H, top: ze.H } = undefined,
    b: struct {
        taps: *anyopaque,
        fused: *anyopaque,
        context: *anyopaque,
        context_norm: *anyopaque,
        positions: *anyopaque,
        ids: *anyopaque,
        rings: *anyopaque,
        x: *anyopaque,
        norm: *anyopaque,
        conv: *anyopaque,
        q: *anyopaque,
        qr: *anyopaque,
        kv: *anyopaque,
        attn: *anyopaque,
        dyn: *anyopaque,
        gate: *anyopaque,
        up: *anyopaque,
        hidden: *anyopaque,
        logits: *anyopaque,
        values: *anyopaque,
        indices: *anyopaque,
        selector: *anyopaque,
    } = undefined,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, d: *st.Dev, embed: *anyopaque, target: []const u8, dir: []const u8) !*Draft {
        if (!d.model.fp8) return error.DraftForAnotherTarget;
        const config_path = try std.fs.path.join(gpa, &.{ dir, "config.json" });
        defer gpa.free(config_path);
        const config_text = try std.Io.Dir.cwd().readFileAlloc(io, config_path, gpa, .limited(1 << 20));
        defer gpa.free(config_text);
        const config = try @import("qwen4_dflash2_config").parse(gpa, config_text, .{ .layers = @intCast(d.model.layers) });
        try config.bind(d.model.hidden, vocab, d.model.layers);
        const file_path = try std.fs.path.join(gpa, &.{ dir, "model.safetensors" });
        defer gpa.free(file_path);
        const self = try gpa.create(Draft);
        errdefer gpa.destroy(self);
        const host: *Host = @ptrCast(@alignCast(try d.g.hostAlloc(@sizeOf(Host))));
        errdefer d.g.free(host);
        self.* = .{ .gpa = gpa, .io = io, .d = d, .file = try core.safetensors.File.open(gpa, io, file_path), .host = host, .embed = embed };
        errdefer {
            self.freeDevice();
            self.file.close(io);
        }
        if (self.file.names.count() != config.tensorCount()) return error.DraftTensorCoverage;
        self.pred = try self.tensor("candidate_selector.predecessor_codebook", &.{ vocab, rank });
        self.succ = try self.tensor("candidate_selector.successor_codebook", &.{ vocab, rank });
        self.fc = try self.project("fc.weight", width, layers_n * width);
        self.selector = try self.project("candidate_selector.hidden_projection.weight", rank, width);
        self.norm_in = try self.norm("hidden_norm.weight", width);
        self.norm_out = try self.norm("norm.weight", width);
        for (&self.layers, 0..) |*l, i| l.* = try self.loadLayer(i);
        var store = try st.Store.open(gpa, io, target);
        defer store.deinit();
        const output = try store.hold("language_model.lm_head.weight");
        if (!output.is(.bf16, &.{ vocab, width })) return error.TargetBinding;
        self.head = try self.denseWeight(output.bytes, vocab, width);
        var inv: [64]f32 = undefined;
        for (&inv, 0..) |*v, i| v.* = @floatCast(std.math.pow(f64, config.theta, -@as(f64, @floatFromInt(i)) / 64));
        self.inv = try self.upload(std.mem.sliceAsBytes(&inv));
        const module = try d.g.module(&@import("xpu_flashnext_kernels").flashnext_fp8);
        self.k = .{
            .taps = try self.kernel(module, "fn_df_taps", 256),
            .conv = try self.kernel(module, "fn_df_conv", 256),
            .swiglu = try self.kernel(module, "fn_df_swiglu", 256),
            .rope = try self.kernel(module, "fn_df_rope", 16),
            .cache_v = try self.kernel(module, "fn_df_cache_v", 256),
            .attn = try self.kernel(module, "fn_df_attn", 16),
            .top = try self.kernel(module, "fn_df_top16", 16),
        };
        self.b = .{
            .taps = try self.alloc(context_rows * layers_n * width * 2),
            .fused = try self.alloc(context_rows * layers_n * width * 2),
            .context = try self.alloc(context_rows * width * 2),
            .context_norm = try self.alloc(context_rows * width * 2),
            .positions = try self.alloc(@sizeOf(@FieldType(Host, "positions"))),
            .ids = try self.alloc(@sizeOf(@FieldType(Host, "ids"))),
            .rings = try self.alloc(@sizeOf(@FieldType(Host, "rings"))),
            .x = try self.alloc(max_rows * width * 2),
            .norm = try self.alloc(max_rows * width * 2),
            .conv = try self.alloc(max_rows * width * 2),
            .q = try self.alloc(max_rows * width * 2),
            .qr = try self.alloc(max_rows * width * 2),
            .kv = try self.alloc(context_rows * kv * 2),
            .attn = try self.alloc(max_rows * width * 2),
            .dyn = try self.alloc(max_rows * 512 * 2),
            .gate = try self.alloc(max_rows * ff * 2),
            .up = try self.alloc(max_rows * ff * 2),
            .hidden = try self.alloc(max_rows * width * 2),
            .logits = try self.alloc(max_rows * vocab * 2),
            .values = try self.alloc(@sizeOf(@FieldType(Host, "values"))),
            .indices = try self.alloc(@sizeOf(@FieldType(Host, "indices"))),
            .selector = try self.alloc(@sizeOf(@FieldType(Host, "selector"))),
        };
        try d.sync();
        d.dropStaging();
        return self;
    }

    fn freeDevice(self: *Draft) void {
        self.d.sync() catch {};
        for (self.device.items) |buf| self.d.freeBuf(buf.ptr, buf.bytes);
        self.device.deinit(self.gpa);
    }

    pub fn deinit(self: *Draft) void {
        self.freeDevice();
        self.d.g.free(self.host);
        self.file.close(self.io);
        self.gpa.destroy(self);
    }

    fn alloc(self: *Draft, bytes: usize) !*anyopaque {
        try self.device.ensureUnusedCapacity(self.gpa, 1);
        const ptr = try self.d.allocBuf(bytes);
        self.device.appendAssumeCapacity(.{ .ptr = ptr, .bytes = bytes });
        return ptr;
    }

    fn upload(self: *Draft, bytes: []const u8) !*anyopaque {
        const ptr = try self.alloc(bytes.len);
        try self.d.copyIn(ptr, bytes);
        return ptr;
    }

    fn kernel(self: *Draft, module: ze.H, name: [:0]const u8, size: u32) !ze.H {
        const k = try self.d.g.kernel(module, name);
        try ze.check(self.d.g.api.zeKernelSetGroupSize(k, size, 1, 1));
        try self.d.g.indirect(k);
        return k;
    }

    fn tensor(self: *Draft, name: []const u8, dims: []const usize) ![]const u8 {
        const t = self.file.get(name) orelse return error.MissingDraftWeight;
        if (!t.is(.bf16, dims)) return error.UnexpectedDraftTensor;
        return t.bytes;
    }

    fn denseWeight(self: *Draft, data: []const u8, n: usize, k: usize) !Projection {
        try self.device.ensureUnusedCapacity(self.gpa, 1);
        const p = try weights.dense(self.gpa, self.d, data, n, k);
        self.device.appendAssumeCapacity(.{ .ptr = p.w.?, .bytes = ((n + 15) / 16) * 16 * k * 2 });
        return p;
    }

    fn project(self: *Draft, name: []const u8, n: usize, k: usize) !Projection {
        return self.denseWeight(try self.tensor(name, &.{ n, k }), n, k);
    }

    fn norm(self: *Draft, name: []const u8, n: usize) !*anyopaque {
        const values = try self.tensor(name, &.{n});
        var out: [width]f32 = undefined;
        for (out[0..n], 0..) |*v, i| v.* = bf(std.mem.readInt(u16, values[i * 2 ..][0..2], .little));
        return self.upload(std.mem.sliceAsBytes(out[0..n]));
    }

    fn loadLayer(self: *Draft, i: usize) !Layer {
        var buf: [120]u8 = undefined;
        const P = struct {
            fn name(s: []u8, index: usize, tail: []const u8) []const u8 {
                return std.fmt.bufPrint(s, "layers.{d}.{s}", .{ index, tail }) catch unreachable;
            }
        };
        return .{
            .in_norm = try self.norm(P.name(&buf, i, "input_layernorm.weight"), width),
            .post_norm = try self.norm(P.name(&buf, i, "post_attention_layernorm.weight"), width),
            .q = try self.project(P.name(&buf, i, "self_attn.q_proj.weight"), width, width),
            .k = try self.project(P.name(&buf, i, "self_attn.k_proj.weight"), kv, width),
            .v = try self.project(P.name(&buf, i, "self_attn.v_proj.weight"), kv, width),
            .o = try self.project(P.name(&buf, i, "self_attn.o_proj.weight"), width, width),
            .q_norm = try self.norm(P.name(&buf, i, "self_attn.q_norm.weight"), 128),
            .k_norm = try self.norm(P.name(&buf, i, "self_attn.k_norm.weight"), 128),
            .attn_dyn = try self.project(P.name(&buf, i, "attention_conv.kernel_projection.weight"), 512, width),
            .attn_base = try self.upload(try self.tensor(P.name(&buf, i, "attention_conv.base_kernel"), &.{ 2, 2, width })),
            .mlp_dyn = try self.project(P.name(&buf, i, "mlp_conv.kernel_projection.weight"), 512, width),
            .mlp_base = try self.upload(try self.tensor(P.name(&buf, i, "mlp_conv.base_kernel"), &.{ 2, 2, width })),
            .gate = try self.project(P.name(&buf, i, "mlp.gate_proj.weight"), ff, width),
            .up = try self.project(P.name(&buf, i, "mlp.up_proj.weight"), ff, width),
            .down = try self.project(P.name(&buf, i, "mlp.down_proj.weight"), width, ff),
        };
    }

    pub fn capture(self: *const Draft, rows: usize) captures.Capture {
        return .{ .device = self.b.taps, .rows = rows };
    }

    fn openSlot(self: *Draft, id: u32) !*Slot {
        if (id >= self.slots.len) return error.DraftSlotOutOfRange;
        if (self.slots[id] == null) {
            self.slots[id] = .{ .ring = try self.alloc(ring_bytes), .taps = try self.alloc(tap_bytes) };
            self.host.rings[id] = @intFromPtr(self.slots[id].?.ring);
            try self.d.copy(off(self.b.rings, id * 8), &self.host.rings[id], 8);
        }
        return &self.slots[id].?;
    }

    pub fn reset(self: *Draft, id: u32) void {
        if (self.slots[id]) |*s| {
            s.end = 0;
            s.generation +%= 1;
        }
    }

    pub fn save(self: *Draft, id: u32, at: usize) !Cache {
        const s = try self.openSlot(id);
        if (s.end != at) return error.DraftContextGap;
        const ptr = try self.d.allocBuf(cache_bytes);
        errdefer self.d.freeBuf(ptr, cache_bytes);
        try self.d.copy(ptr, s.ring, cache_bytes);
        try self.d.sync();
        return .{ .ring = ptr };
    }

    pub fn restore(self: *Draft, id: u32, at: usize, kept: Cache) !void {
        const s = try self.openSlot(id);
        try self.d.copy(s.ring, kept.ring, cache_bytes);
        try self.d.sync();
        s.end = at;
        s.generation +%= 1;
    }

    pub fn drop(self: *Draft, kept: Cache) void {
        self.d.freeBuf(kept.ring, cache_bytes);
    }

    pub fn saveWindow(self: *Draft, id: u32, stride: usize, first: usize, rows: usize) !void {
        const s = try self.openSlot(id);
        if (first + rows > stride or rows > window_rows) return error.DraftWindowTooWide;
        for (0..layers_n) |tap| {
            try self.d.copy(off(s.taps, tap * window_rows * width * 2), off(self.b.taps, (tap * stride + first) * width * 2), rows * width * 2);
        }
    }

    pub fn absorbWindow(self: *Draft, id: u32, first: usize, rows: usize) !void {
        const s = try self.openSlot(id);
        try self.absorb(s.taps, id, window_rows, 0, first, rows);
    }

    pub fn absorbCapture(self: *Draft, id: u32, stride: usize, skip: usize, first: usize, rows: usize) !void {
        try self.absorb(self.b.taps, id, stride, skip, first, rows);
    }

    fn absorb(self: *Draft, source: *anyopaque, id: u32, stride: usize, skip: usize, first: usize, rows: usize) !void {
        const s = try self.openSlot(id);
        if (rows == 0 or rows > context_rows or skip + rows > stride) return error.DraftWindowTooWide;
        if (s.end != first and s.end != 0) return error.DraftContextGap;
        for (self.host.positions[0..rows], 0..) |*pos, i| pos.* = .{ @intCast(first + i), @intCast(id) };
        const d = self.d;
        try d.copy(self.b.positions, &self.host.positions, rows * 8);
        try d.launch(self.k.taps, .{ .x = @intCast(rows), .y = layers_n, .z = width / 256 }, .{
            source, self.b.fused, @as(i32, @intCast(stride)), @as(i32, @intCast(skip)),
        });
        try dense(d, self.fc, self.b.fused, self.b.context, rows);
        try self.rms(self.b.context, self.norm_in, self.b.context_norm, rows);
        for (&self.layers, 0..) |*l, i| {
            try dense(d, l.k, self.b.context_norm, self.b.kv, rows);
            try self.rotate(self.b.kv, l.k_norm, self.b.qr, rows, 2, true, i);
            try dense(d, l.v, self.b.context_norm, self.b.kv, rows);
            try self.cacheValue(rows, i);
        }
        try d.sync();
        s.end = first + rows;
    }

    fn rms(self: *Draft, x: *anyopaque, weight: *anyopaque, y: *anyopaque, rows: usize) !void {
        try self.d.launch(self.d.k.rmsnorm_rows, .{ .x = @intCast(rows) }, .{ x, @as(i32, width), weight, y, @as(f32, 1e-6), @as(i32, width) });
    }

    fn rotate(self: *Draft, x: *anyopaque, norm_w: *anyopaque, out: *anyopaque, rows: usize, heads: u32, key: bool, layer: usize) !void {
        try self.d.launch(self.k.rope, .{ .x = @intCast(rows), .y = heads }, .{
            x, norm_w, self.inv, self.b.rings, self.b.positions, out, @as(i32, @intCast(heads)), @as(i32, 0), @as(i32, @intFromBool(key)), @as(i32, @intCast(layer)),
        });
    }

    fn cacheValue(self: *Draft, rows: usize, layer: usize) !void {
        try self.d.launch(self.k.cache_v, .{ .x = @intCast(rows) }, .{
            self.b.kv, self.b.rings, self.b.positions, @as(i32, 0), @as(i32, @intCast(layer)),
        });
    }

    fn conv(self: *Draft, x: *anyopaque, base: *anyopaque, out: *anyopaque, rows: usize, branch: i32) !void {
        try self.d.launch(self.k.conv, .{ .x = @intCast(rows), .y = width / 256 }, .{ x, self.b.dyn, base, out, @as(i32, block), branch });
    }

    fn forwardLayer(self: *Draft, l: *const Layer, index: usize, rows: usize) !void {
        const d = self.d;
        const b = self.b;
        try self.rms(b.x, l.in_norm, b.norm, rows);
        try dense(d, l.attn_dyn, b.norm, b.dyn, rows);
        try self.conv(b.norm, l.attn_base, b.conv, rows, 0);
        try dense(d, l.q, b.conv, b.q, rows);
        try self.rotate(b.q, l.q_norm, b.qr, rows, 16, false, index);
        try dense(d, l.k, b.conv, b.kv, rows);
        try self.rotate(b.kv, l.k_norm, b.qr, rows, 2, true, index);
        try dense(d, l.v, b.conv, b.kv, rows);
        try self.cacheValue(rows, index);
        try d.launch(self.k.attn, .{ .x = @intCast(rows), .y = 16 }, .{ b.qr, b.rings, b.positions, b.attn, @as(i32, @intCast(index)) });
        try dense(d, l.o, b.attn, b.hidden, rows);
        try self.conv(b.hidden, l.attn_base, b.x, rows, 1);
        try self.rms(b.x, l.post_norm, b.norm, rows);
        try dense(d, l.mlp_dyn, b.norm, b.dyn, rows);
        try self.conv(b.norm, l.mlp_base, b.conv, rows, 0);
        try dense(d, l.gate, b.conv, b.gate, rows);
        try dense(d, l.up, b.conv, b.up, rows);
        try d.launch(self.k.swiglu, .{ .x = @intCast(rows * ff / 256) }, .{ b.gate, b.up, b.gate });
        try dense(d, l.down, b.gate, b.hidden, rows);
        try self.conv(b.hidden, l.mlp_base, b.x, rows, 1);
    }

    pub fn propose(self: *Draft, requests: []const Request) !void {
        if (requests.len == 0) return;
        try self.queueProposals(requests);
        try self.readProposals(requests);
    }

    pub fn proposeOnPeers(root: *Draft, peers: []const ?*Draft, requests: []const Request, delta: bool) !usize {
        if (requests.len <= 1 or peers.len <= 1 or peers[1] == null) {
            try root.propose(requests);
            return 0;
        }
        if (requests.len > max_streams) return error.TooManyDraftStreams;
        var batches: [st.max_tp][max_streams]Request = undefined;
        var counts: [st.max_tp]usize = @splat(0);
        for (requests, 0..) |request, i| {
            const rk = i % peers.len;
            batches[rk][counts[rk]] = request;
            counts[rk] += 1;
        }
        errdefer for (peers, 0..) |peer, rk| {
            if (counts[rk] > 0) (peer orelse root).d.sync() catch {};
        };
        var transferred: usize = 0;
        for (peers, 0..) |peer, rk| {
            if (counts[rk] == 0) continue;
            const draft = peer orelse root;
            const batch = batches[rk][0..counts[rk]];
            if (peer != null) for (batch) |request| {
                const from = root.slots[request.slot] orelse return error.InvalidDraftBlock;
                const to = try draft.openSlot(request.slot);
                transferred += try draft.mirrorRing(to, from, delta);
            };
            try draft.queueProposals(batch);
        }
        for (peers, 0..) |peer, rk| {
            if (counts[rk] > 0) try (peer orelse root).readProposals(batches[rk][0..counts[rk]]);
        }
        return transferred;
    }

    fn mirrorRing(self: *Draft, to: *Slot, from: Slot, delta: bool) !usize {
        const committed = from.end -| to.end;
        const use_delta = delta and to.mirrored == from.generation and to.end <= from.end and committed < ring_rows;
        if (use_delta) {
            const row = to.end % ring_rows;
            const until_wrap = @min(committed, ring_rows - row);
            if (committed != 0) for (0..layers_n * 2) |plane| {
                const base = plane * ring_rows * kv * 2;
                const offset = base + row * kv * 2;
                try self.d.copy(off(to.ring, offset), off(from.ring, offset), until_wrap * kv * 2);
                try self.d.copy(off(to.ring, base), off(from.ring, base), (committed - until_wrap) * kv * 2);
            };
        } else try self.d.copy(to.ring, from.ring, ring_bytes);
        to.end = from.end;
        to.mirrored = from.generation;
        return if (use_delta) committed * layers_n * 2 * kv * 2 else ring_bytes;
    }

    fn queueProposals(self: *Draft, requests: []const Request) !void {
        if (requests.len > max_streams) return error.TooManyDraftStreams;
        const rows = requests.len * block;
        for (requests, 0..) |r, i| {
            const s = try self.openSlot(r.slot);
            if (r.out.len >= block or r.pending >= vocab or r.start != s.end) {
                std.log.err("DFlash2 slot {d}: pending {d}, width {d}, start {d}, ring end {d}", .{ r.slot, r.pending, r.out.len + 1, r.start, s.end });
                return error.InvalidDraftBlock;
            }
            const first = i * block;
            @memset(self.host.ids[first..][0..block], 248077);
            self.host.ids[first] = r.pending;
            for (self.host.positions[first..][0..block], 0..) |*p, j| p.* = .{ @intCast(r.start + j), @intCast(r.slot) };
        }
        const d = self.d;
        const b = self.b;
        try d.copy(b.ids, &self.host.ids, rows * 4);
        try d.copy(b.positions, &self.host.positions, rows * 8);
        try d.launch(d.k.embed_bf16, .{ .x = @intCast(rows) }, .{ b.ids, self.embed, b.x, @as(i32, width), @as(i32, 1) });
        for (&self.layers, 0..) |*l, i| try self.forwardLayer(l, i, rows);
        try self.rms(b.x, self.norm_out, b.norm, rows);
        try dense(d, self.selector, b.norm, b.selector, rows);
        try dense(d, self.head, b.norm, b.logits, rows);
        try d.launch(self.k.top, .{ .x = @intCast(rows), .y = tiles }, .{ b.logits, @as(i32, vocab), b.values, b.indices });
        try d.copy(&self.host.values, b.values, rows * tiles * top * 4);
        try d.copy(&self.host.indices, b.indices, rows * tiles * top * 4);
        try d.copy(&self.host.selector, b.selector, rows * rank * 2);
    }

    fn readProposals(self: *Draft, requests: []const Request) !void {
        try self.d.sync();
        for (requests, 0..) |r, i| {
            var parent = r.pending;
            for (r.out, 1..) |*p, depth| {
                parent = try self.select(i * block + depth, parent);
                p.* = parent;
            }
        }
    }

    /// A live causal mask, ring seam and GQA control with analytic f64 expectations.
    pub fn checkAttention(self: *Draft) !void {
        const values = try self.gpa.alloc(u16, ring_rows * kv);
        defer self.gpa.free(values);
        const d = self.d;
        const keys_bytes = values.len * 2;
        for (0..2) |slot| {
            const context = try self.openSlot(@intCast(slot));
            try d.zeroBuf(context.ring, keys_bytes);
            for (0..ring_rows) |row| {
                const base: f32 = if (slot == 0) switch (row) {
                    0 => 2,
                    1 => 6,
                    else => 200,
                } else if (row == 9 or row == 2) 200 else 4;
                @memset(values[row * kv ..][0..128], bfBits(base));
                @memset(values[row * kv + 128 ..][0..128], bfBits(base + 20));
            }
            try d.copyIn(off(context.ring, keys_bytes), std.mem.sliceAsBytes(values));
        }
        const shape = [_][2]i32{ .{ 0, 0 }, .{ 1, 0 }, .{ ring_rows + 1, 1 } };
        @memcpy(self.host.positions[0..shape.len], &shape);
        try d.copy(self.b.positions, &self.host.positions, shape.len * 8);
        try d.zeroBuf(self.b.qr, shape.len * width * 2);
        try d.launch(self.k.attn, .{ .x = shape.len, .y = 16 }, .{
            self.b.qr, self.b.rings, self.b.positions, self.b.attn, @as(i32, 0),
        });
        const out: [*]u16 = @ptrCast(@alignCast(try d.g.hostAlloc(shape.len * width * 2)));
        defer d.g.free(out);
        try d.copy(out, self.b.attn, shape.len * width * 2);
        try d.sync();
        const expectation = [_]f64{ 2, 4, 4 };
        for (expectation, 0..) |base, row| {
            for (out[row * width ..][0..width], 0..) |bits, col| {
                const want = base + (if (col >= width / 2) @as(f64, 20) else 0);
                if (@as(f64, bf(bits)) != want) return error.DraftAttentionControlFailed;
            }
        }
    }

    fn select(self: *const Draft, row: usize, parent: u32) !u32 {
        const values = self.host.values[row * tiles * top ..][0 .. tiles * top];
        const ids = self.host.indices[row * tiles * top ..][0 .. tiles * top];
        var cursors: [tiles]usize = @splat(0);
        var prev: [rank]f64 = undefined;
        for (&prev, self.host.selector[row], 0..) |*v, s, i| v.* = @as(f64, bf(s)) * code(self.pred, parent, i);
        var best: u32 = std.math.maxInt(u32);
        var score: f64 = -std.math.inf(f64);
        for (0..top) |_| {
            var tile: usize = 0;
            for (1..tiles) |i| {
                const a = i * top + cursors[i];
                const b = tile * top + cursors[tile];
                if (values[a] > values[b] or (values[a] == values[b] and ids[a] < ids[b])) tile = i;
            }
            const at = tile * top + cursors[tile];
            cursors[tile] += 1;
            const id = ids[at];
            if (id >= vocab) return error.InvalidDraftCandidate;
            var edge: f64 = 0;
            for (prev, 0..) |v, i| edge += v * code(self.succ, id, i);
            const weighted = values[at] + 0.6 * edge;
            if (weighted > score or (weighted == score and id < best)) {
                score = weighted;
                best = id;
            }
        }
        if (best >= vocab) return error.InvalidDraftCandidate;
        return best;
    }
};

fn bf(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn code(bytes: []const u8, token: u32, dim: usize) f64 {
    return bf(std.mem.readInt(u16, bytes[(@as(usize, token) * rank + dim) * 2 ..][0..2], .little));
}

fn bfBits(value: f32) u16 {
    return @truncate(@as(u32, @bitCast(value)) >> 16);
}
