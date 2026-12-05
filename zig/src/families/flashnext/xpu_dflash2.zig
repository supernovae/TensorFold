//! Local native BF16 Qwen4 DFlash2 forward on the Flash Next Xe2 device.
const std = @import("std");
const core = @import("core");
const ze = @import("ze");
const st = @import("xpu_store.zig");
const weights = @import("xpu_weights.zig");
const ops = @import("xpu_ops.zig");
const captures = @import("xpu_dflash2_taps.zig");
const Runner = @import("xpu_forward.zig").Runner;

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
const top_len = max_rows * (tiles + st.max_tp - 1) * top;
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

const DeviceBuffer = struct { d: *st.Dev, ptr: *anyopaque, bytes: usize };
const Head = struct {
    d: *st.Dev,
    weight: Projection,
    input: *anyopaque,
    logits: *anyopaque,
    values: *anyopaque,
    indices: *anyopaque,
    top_kernel: ze.H,
    tiles: usize,
    token_offset: u32,
};
const Slot = struct { ring: *anyopaque, taps: *anyopaque, end: usize = 0 };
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
    heads: [st.max_tp]Head = undefined,
    head_count: usize = 0,
    profile: bool,
    selector: Projection = undefined,
    norm_in: *anyopaque = undefined,
    norm_out: *anyopaque = undefined,
    inv: *anyopaque = undefined,
    k: struct { taps: ze.H, conv: ze.H, swiglu: ze.H, rope: ze.H, cache_v: ze.H, attn: ze.H } = undefined,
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
        selector: *anyopaque,
    } = undefined,

    pub fn init(gpa: std.mem.Allocator, io: std.Io, r: *Runner, target: []const u8, dir: []const u8, shard_head: bool) !*Draft {
        const d = &r.devs[0];
        const profile = try @import("sys").environment.read(bool, "XPU_DFLASH2_PROFILE", false);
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
        self.* = .{ .gpa = gpa, .io = io, .d = d, .file = try core.safetensors.File.open(gpa, io, file_path), .host = host, .embed = r.weights[0].embed.w, .profile = profile };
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
            .selector = try self.alloc(@sizeOf(@FieldType(Host, "selector"))),
        };
        self.head_count = 0;
        if (shard_head) {
            // The target already holds the same BF16 head in contiguous vocabulary shards.
            for (0..r.tp) |rk| {
                const peer = &r.devs[rk];
                const image = if (rk == 0) module else try peer.g.module(&@import("xpu_flashnext_kernels").flashnext_fp8);
                const proj = r.weights[rk].head;
                self.heads[rk] = try self.makeHead(peer, image, proj, @intCast(rk * proj.n));
                self.head_count += 1;
            }
        } else {
            var store = try st.Store.open(gpa, io, target);
            defer store.deinit();
            const output = try store.hold("language_model.lm_head.weight");
            if (!output.is(.bf16, &.{ vocab, width })) return error.TargetBinding;
            self.heads[0] = try self.makeHead(d, module, try self.denseWeight(output.bytes, vocab, width), 0);
            self.head_count = 1;
        }
        try d.sync();
        d.dropStaging();
        return self;
    }

    fn freeDevice(self: *Draft) void {
        self.d.sync() catch {};
        for (self.heads[0..self.head_count]) |head| if (head.d != self.d) head.d.sync() catch {};
        for (self.device.items) |buf| buf.d.freeBuf(buf.ptr, buf.bytes);
        self.device.deinit(self.gpa);
    }

    pub fn deinit(self: *Draft) void {
        self.freeDevice();
        self.d.g.free(self.host);
        self.file.close(self.io);
        self.gpa.destroy(self);
    }

    fn alloc(self: *Draft, bytes: usize) !*anyopaque {
        return self.allocOn(self.d, bytes);
    }

    fn allocOn(self: *Draft, d: *st.Dev, bytes: usize) !*anyopaque {
        try self.device.ensureUnusedCapacity(self.gpa, 1);
        const ptr = try d.allocBuf(bytes);
        self.device.appendAssumeCapacity(.{ .d = d, .ptr = ptr, .bytes = bytes });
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

    fn makeHead(self: *Draft, d: *st.Dev, module: ze.H, weight: Projection, offset: u32) !Head {
        if (weight.k != width or weight.n == 0 or weight.s != null) return error.TargetBinding;
        const tile_count = (weight.n + 2047) / 2048;
        const result_bytes = max_rows * tile_count * top * 4;
        const k = try d.g.kernel(module, "fn_df_top16");
        try ze.check(d.g.api.zeKernelSetGroupSize(k, 16, 1, 1));
        try d.g.indirect(k);
        return .{
            .d = d,
            .weight = weight,
            .input = if (d == self.d) self.b.norm else try self.allocOn(d, max_rows * width * 2),
            .logits = try self.allocOn(d, max_rows * weight.n * 2),
            .values = try self.allocOn(d, result_bytes),
            .indices = try self.allocOn(d, result_bytes),
            .top_kernel = k,
            .tiles = tile_count,
            .token_offset = offset,
        };
    }

    fn projectHead(self: *Draft, rows: usize) !void {
        const group = self.heads[0..self.head_count];
        if (group.len > 1) try self.d.sync();
        var first: usize = 0;
        for (group) |h| {
            if (h.d != self.d) try h.d.copy(h.input, self.b.norm, rows * width * 2);
            try dense(h.d, h.weight, h.input, h.logits, rows);
            try h.d.launch(h.top_kernel, .{ .x = @intCast(rows), .y = @intCast(h.tiles) }, .{
                h.logits, @as(i32, @intCast(h.weight.n)), h.values, h.indices,
            });
            const n = rows * h.tiles * top;
            try h.d.copy(self.host.values[first..][0..n].ptr, h.values, n * 4);
            try h.d.copy(self.host.indices[first..][0..n].ptr, h.indices, n * 4);
            first += n;
        }
        try self.d.copy(&self.host.selector, self.b.selector, rows * rank * 2);
        for (group) |h| try h.d.sync();
    }

    fn tensor(self: *Draft, name: []const u8, dims: []const usize) ![]const u8 {
        const t = self.file.get(name) orelse return error.MissingDraftWeight;
        if (!t.is(.bf16, dims)) return error.UnexpectedDraftTensor;
        return t.bytes;
    }

    fn denseWeight(self: *Draft, data: []const u8, n: usize, k: usize) !Projection {
        try self.device.ensureUnusedCapacity(self.gpa, 1);
        const p = try weights.dense(self.gpa, self.d, data, n, k);
        self.device.appendAssumeCapacity(.{ .d = self.d, .ptr = p.w.?, .bytes = ((n + 15) / 16) * 16 * k * 2 });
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
        if (self.slots[id]) |*s| s.end = 0;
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
        if (requests.len > max_streams) return error.TooManyDraftStreams;
        const now = @import("xpu_engine.zig").nowNs;
        const t0 = if (self.profile) now() else 0;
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
        if (self.profile) try d.sync();
        const t1 = if (self.profile) now() else 0;
        try self.projectHead(rows);
        const t2 = if (self.profile) now() else 0;
        for (requests, 0..) |r, i| {
            var parent = r.pending;
            for (r.out, 1..) |*p, depth| {
                parent = try self.select(rows, i * block + depth, parent);
                p.* = parent;
            }
        }
        if (self.profile) std.debug.print("dflash2 stages ns: {d} {d} {d} {d} {d}\n", .{ t0, requests.len, t1 - t0, t2 - t1, now() - t2 });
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

    fn select(self: *const Draft, rows: usize, row: usize, parent: u32) !u32 {
        const group = self.heads[0..self.head_count];
        var starts: [st.max_tp]usize = undefined;
        var cursors: [st.max_tp][tiles]u8 = @splat(@splat(0));
        var first: usize = 0;
        for (group, 0..) |head, i| {
            starts[i] = first + row * head.tiles * top;
            first += rows * head.tiles * top;
        }
        var prev: [rank]f64 = undefined;
        for (&prev, self.host.selector[row], 0..) |*v, s, i| v.* = @as(f64, bf(s)) * code(self.pred, parent, i);
        var best: u32 = std.math.maxInt(u32);
        var score: f64 = -std.math.inf(f64);
        // A shard may cut through a tile. Merge by global token ID so top-16 ties stay exact.
        for (0..top) |_| {
            var best_rank: usize = 0;
            var best_tile: usize = 0;
            var best_value: f32 = -std.math.inf(f32);
            var id: u32 = std.math.maxInt(u32);
            for (group, 0..) |h, rk| for (0..h.tiles) |tile| {
                const at = starts[rk] + tile * top + cursors[rk][tile];
                const value = self.host.values[at];
                const local = self.host.indices[at];
                if (local < h.weight.n) {
                    const token = h.token_offset + local;
                    if (value > best_value or (value == best_value and token < id)) {
                        best_rank = rk;
                        best_tile = tile;
                        best_value = value;
                        id = token;
                    }
                }
            };
            if (id >= vocab) return error.InvalidDraftCandidate;
            cursors[best_rank][best_tile] += 1;
            var edge: f64 = 0;
            for (prev, 0..) |v, i| edge += v * code(self.succ, id, i);
            const weighted = best_value + 0.6 * edge;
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
