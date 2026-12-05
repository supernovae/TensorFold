//! Split decode must preserve every bit of the serial payload projection and the owning rank's stores.
const std = @import("std");
const core = @import("core");
const xpu = @import("xpu");
const hw = @import("contract_rig.zig");
const spec = core.spec;
const gates = core.gates;
const format = @import("tfq6_format");

pub const Role = enum(u32) { gate, up, down };
pub const Fault = enum { none, zero_codes, zero_scales };

fn shapes(comptime role: Role) [4]spec.Shape {
    var cases: [4]spec.Shape = undefined;
    for (&cases, 1..) |*s, rows| s.* = .{ .rows = rows, .n = if (role == .down) 2048 else 512, .k = if (role == .down) 512 else 2048 };
    return cases;
}
fn depth(_: spec.Shape) usize {
    return 0;
}

const Outputs = struct {
    gate: ?*anyopaque,
    up: ?*anyopaque,
    down: ?*anyopaque,
    fn target(o: Outputs, role: Role) ?*anyopaque {
        return switch (role) {
            .gate => o.gate,
            .up => o.up,
            .down => o.down,
        };
    }
};

pub const Projection = struct {
    const vt = gates.hooks(Projection);
    const gate_shapes = shapes(.gate);
    const down_shapes = shapes(.down);
    rig: hw.Rig,
    serial: xpu.Kernel,
    dot: xpu.Kernel,
    finish: xpu.Kernel,
    role: Role,
    fault: Fault,
    shared: bool,
    slots: u32 = 0,
    n: u32 = 0,
    payload: ?*anyopaque = null,
    table: ?*anyopaque = null,
    picks: ?*anyopaque = null,
    codes: ?*anyopaque = null,
    scales: ?*anyopaque = null,
    zeros: ?*anyopaque = null,
    partials: ?*anyopaque = null,
    out: Outputs = undefined,
    baseline: Outputs = undefined,

    pub fn init(a: std.mem.Allocator, dev: *hw.Dev, role: Role, fault: Fault, shared: bool) !Projection {
        var serial = try dev.kernelFor(.tfq6, "tfq6_slot_project", a);
        errdefer serial.deinit();
        var dot = try dev.kernelFor(.tfq6, if (shared) "tfq6_slot_dot_shared" else "tfq6_slot_dot", a);
        errdefer dot.deinit();
        return .{ .rig = .{ .a = a, .dev = dev }, .serial = serial, .dot = dot, .finish = try dev.kernelFor(.tfq6, "tfq6_slot_finish", a), .role = role, .fault = fault, .shared = shared };
    }
    pub fn deinit(self: *Projection) void {
        self.finish.deinit();
        self.dot.deinit();
        self.serial.deinit();
        self.rig.deinit();
    }
    pub fn kernel(self: *Projection) gates.Kernel {
        const name = if (self.shared) switch (self.fault) {
            .none => switch (self.role) {
                .gate => "Ultra shared XMX gate",
                .up => "Ultra shared XMX up",
                .down => "Ultra shared XMX down",
            },
            .zero_codes => "Ultra shared XMX dot with zero codes",
            .zero_scales => "Ultra shared XMX finish with zero scales",
        } else switch (self.fault) {
            .none => switch (self.role) {
                .gate => "Ultra split gate",
                .up => "Ultra split up",
                .down => "Ultra split down",
            },
            .zero_codes => "Ultra split dot with zero codes",
            .zero_scales => "Ultra split finish with zero scales",
        };
        return .{ .spec = .{ .name = name, .accum = .none, .depth = depth, .out = if (self.role == .gate) .f32 else .bf16, .served = if (self.shared) (if (self.role == .down) down_shapes[3..4] else gate_shapes[3..4]) else if (self.role == .down) &down_shapes else &gate_shapes, .tiles = .{ .{ .size = 1 }, .{}, .{} }, .replaces = "tfq6_slot_project", .nan = .{ .stated = "active slots propagate nonfinite scales and untouched remote slots retain their sentinels" } }, .ctx = self, .vt = &vt, .control = if (self.fault == .none) null else .shapes };
    }
    fn outputs(self: *Projection, baseline: bool) !Outputs {
        const widths = [_]usize{ 512 * 4, 512 * 2, 2048 * 2 };
        var ptrs: [3]?*anyopaque = undefined;
        for (&ptrs, widths, 0..) |*p, width, i| {
            const size = self.slots * width;
            p.* = if (!baseline and i == @backingInt(self.role)) try self.rig.output(size) else try self.rig.scratch(size);
            // The up projection reads the gate. Distinct finite gate entries also expose slot indexing mistakes.
            if (i == 0 and self.role == .up) {
                const values = try self.rig.a.alloc(f32, size / 4);
                defer self.rig.a.free(values);
                for (values, 0..) |*v, col| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(col % 19)) - 9)) * 0.25;
                try self.rig.put(p.*, std.mem.sliceAsBytes(values));
            } else if (baseline and i == @backingInt(self.role)) {
                const poison = try self.rig.a.alloc(u8, size);
                defer self.rig.a.free(poison);
                @memset(poison, 0xff);
                try self.rig.put(p.*, poison);
            }
        }
        return .{ .gate = ptrs[0], .up = ptrs[1], .down = ptrs[2] };
    }
    pub fn prepare(self: *Projection, shape: spec.Shape, fill: gates.Fill, seed: u64) !bool {
        // The shared launch has four rows. Plant nonfinite scales within those rows.
        var s = shape;
        if (self.shared and fill == .nonfinite) s.rows = 4;
        if (self.shared and s.rows != 4) return false;
        if (s.rows == 0 or s.rows > 8 or s.n != (if (self.role == .down) @as(usize, 2048) else 512) or s.k * s.n != 2048 * 512) return false;
        self.rig.reset();
        self.slots = @intCast(s.rows * 9);
        self.n = @intCast(s.n);
        const a = self.rig.a;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rate = try format.rateSpec(@intCast(7 + seed % 6));
        const words = try a.alloc(u32, 64 * 64 * rate.w_tot);
        defer a.free(words);
        rng.bytes(std.mem.sliceAsBytes(words));
        var payload: std.ArrayList(u8) = .empty;
        defer payload.deinit(a);
        try payload.appendSlice(a, std.mem.sliceAsBytes(words));
        const scale_offset: u32 = @intCast(payload.items.len);
        var weights: [64]f16 = undefined;
        for (&weights, 0..) |*v, i| v.* = @as(f16, @floatFromInt(1 + i % 7)) * 0.015625;
        try payload.appendSlice(a, std.mem.asBytes(&weights));
        const sv_offset: u32 = @intCast(payload.items.len);
        var sv: [2048]f16 = undefined;
        for (&sv, 0..) |*v, i| v.* = if (i % 3 == 0) -1.25 else 0.75;
        try payload.appendSlice(a, std.mem.asBytes(&sv));
        const descriptor = [_]u32{ 0, scale_offset, 0, sv_offset, rate.w_tot, rate.k_sc, rate.f_bits, rate.a_mul, rate.b_mul, rate.bias_byte, rate.unit_u32 };
        const table: [6]@TypeOf(descriptor) = @splat(descriptor);
        self.payload = try self.rig.input(payload.items);
        self.table = try self.rig.input(std.mem.asBytes(&table));
        const picks = try a.alloc(i32, self.slots);
        defer a.free(picks);
        for (picks, 0..) |*v, slot| {
            const row = slot / 9;
            const column = slot % 9;
            v.* = if (column == 8) 256 else if (self.shared) blk: {
                break :blk if (row != 2 and column == row) 7 else @as(i32, @intCast(20 + column));
            } else if (slot % 3 == 1) 12 else 7;
        }
        self.picks = try self.rig.input(std.mem.sliceAsBytes(picks));
        const codes = try a.alloc(i8, self.slots * s.k);
        defer a.free(codes);
        rng.bytes(std.mem.sliceAsBytes(codes));
        self.codes = try self.rig.input(std.mem.sliceAsBytes(codes));
        const scales = try a.alloc(f32, self.slots * (s.k / 128));
        defer a.free(scales);
        for (scales, 0..) |*v, i| v.* = @as(f32, @floatFromInt(1 + i % 13)) * 0.0078125;
        if (fill == .nonfinite) {
            scales[0] = std.math.nan(f32);
            scales[2 * (s.k / 128)] = std.math.inf(f32);
            scales[3 * (s.k / 128)] = -std.math.inf(f32);
        }
        self.scales = try self.rig.input(std.mem.sliceAsBytes(scales));
        self.zeros = try self.rig.scratch(codes.len);
        self.partials = try self.rig.scratch(self.slots * 8192 * 4);
        self.baseline = try self.outputs(true);
        self.out = try self.outputs(false);
        return true;
    }
    pub fn run(self: *Projection) !void {
        const role = @backingInt(self.role);
        try self.rig.launch(self.dot, .{ 64, self.slots, 1 }, .{ self.payload, self.table, self.picks, if (self.fault == .zero_codes) self.zeros else self.codes, self.partials, @as(i32, 7), @as(i32, 1), role });
        try self.rig.launch(self.finish, .{ self.n / 128, self.slots, 1 }, .{ self.payload, self.table, self.picks, self.partials, if (self.fault == .zero_scales) self.zeros else self.scales, self.out.gate, self.out.up, self.out.down, @as(i32, 7), @as(i32, 1), role });
    }
    pub fn count(self: *Projection) usize {
        return self.slots * self.n;
    }
    pub fn replaced(self: *Projection) ![]const u8 {
        const o = self.baseline;
        try self.rig.launch(self.serial, .{ self.n / 128, self.slots, 1 }, .{ self.payload, self.table, self.picks, self.codes, self.scales, o.gate, o.up, o.down, @as(i32, 7), @as(i32, 1), @backingInt(self.role) });
        return self.rig.bytes(o.target(self.role), self.count() * @as(usize, if (self.role == .gate) 4 else 2));
    }
    pub fn reference(self: *Projection, want: []f64, mag: []f64) !void {
        const bytes = try self.replaced();
        for (want, mag, 0..) |*v, *b, i| {
            v.* = spec.read(if (self.role == .gate) .f32 else .bf16, bytes, i);
            b.* = 0;
        }
    }
    pub fn check(self: *Projection, gate: gates.Gate) !?[]const u8 {
        if (gate != .nonfinite) return null;
        const got = try self.rig.outputBytes();
        const first = spec.read(if (self.role == .gate) .f32 else .bf16, got, 0);
        if (!std.math.isNan(first)) return "nonfinite scale in an owned slot did not propagate";
        return if (std.mem.eql(u8, got, try self.replaced())) null else "nonfinite output differs from the serial projection";
    }
};
