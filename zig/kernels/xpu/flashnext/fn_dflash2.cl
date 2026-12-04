// Qwen4 DFlash2 uses BF16 projections, a 2,048-row causal ring and 8 query heads per KV head.
#define DF_D 2048
#define DF_H 128
#define DF_KV 256
#define DF_RING 2056

// Pack layer-major target taps into the fusion projection's row-major input.
KERNEL(256) void fn_df_taps(global const ushort *X, global ushort *Y, int stride, int start) {
  const int r = get_group_id(0), tap = get_group_id(1);
  const int d = get_group_id(2) * 256 + get_local_id(0);
  Y[((long)r * 5 + tap) * DF_D + d] = X[((long)tap * stride + start + r) * DF_D + d];
}

// Two dynamic taps, using zero at the start of each draft block. Residual writes are elementwise.
KERNEL(256) void fn_df_conv(global const ushort *X, global const ushort *DYN, global const ushort *W,
                           global ushort *Y, int block, int branch) {
  const int r = get_group_id(0), d = get_group_id(1) * 256 + get_local_id(0);
  const int group = d / 16, c = branch * 2;
  const long at = (long)r * DF_D + d;
  const float k0 = bf(to_bf(bf(W[c * DF_D + d]) + bf(DYN[r * 512 + c * 128 + group])));
  const float k1 = bf(to_bf(bf(W[(c + 1) * DF_D + d]) + bf(DYN[r * 512 + (c + 1) * 128 + group])));
  const float prev = r % block == 0 ? 0.0f : bf(X[at - DF_D]);
  const ushort val = to_bf(bf(X[at]) * k0 + prev * k1);
  Y[at] = branch == 0 ? val : to_bf(bf(Y[at]) + bf(val));
}

KERNEL(256) void fn_df_swiglu(global const ushort *G, global const ushort *U, global ushort *O) {
  const int i = get_global_id(0);
  const float g = bf(G[i]);
  O[i] = to_bf(bf(to_bf(g / (1.0f + exp(-g)))) * bf(U[i]));
}

// Meta rows hold absolute positions and the KV ring address for this batch row.
KERNEL(16) void fn_df_rope(global const ushort *X, global const float *N, global const float *INV,
                           global const ulong *RINGS, global const int2 *POS, global ushort *OUT,
                           int heads, int base, int project_k, int layer) {
  const int r = get_group_id(0), h = get_group_id(1), lane = get_sub_group_local_id();
  const int2 pos = POS[base + r];
  const int at = pos.x;
  float x[8], ss = 0.0f;
  for (int i = 0; i < 8; i++) {
    x[i] = bf(X[((long)r * heads + h) * DF_H + i * 16 + lane]);
    ss += x[i] * x[i];
  }
  const float scale = rsqrt(sub_group_reduce_add(ss) / DF_H + 1e-6f);
  for (int i = 0; i < 8; i++) x[i] = bf(to_bf(x[i] * scale * N[i * 16 + lane]));
  for (int i = 0; i < 4; i++) {
    const float theta = at * INV[i * 16 + lane], cs = cos(theta), sn = sin(theta);
    const float a = x[i], b = x[i + 4];
    x[i] = a * cs - b * sn;
    x[i + 4] = b * cs + a * sn;
  }
  global ushort *dst = project_k ? (global ushort *)RINGS[pos.y] + ((long)layer * 2 * DF_RING + at % DF_RING) * DF_KV
                                 : OUT + (long)r * heads * DF_H;
  for (int i = 0; i < 8; i++) dst[h * DF_H + i * 16 + lane] = to_bf(x[i]);
}

KERNEL(256) void fn_df_cache_v(global const ushort *V, global const ulong *RINGS, global const int2 *POS,
                              int base, int layer) {
  const int r = get_group_id(0), d = get_local_id(0);
  const int2 pos = POS[base + r];
  global ushort *cache = (global ushort *)RINGS[pos.y];
  cache[((long)(layer * 2 + 1) * DF_RING + pos.x % DF_RING) * DF_KV + d] = V[(long)r * DF_KV + d];
}

// One SIMD16 group per query head. FP32 online softmax over [max(0,pos-2047),pos].
KERNEL(16) void fn_df_attn(global const ushort *Q, global const ulong *RINGS, global const int2 *POS,
                           global ushort *O, int layer) {
  const int r = get_group_id(0), h = get_group_id(1), lane = get_sub_group_local_id();
  const int2 pos = POS[r];
  global const ushort *keys = (global const ushort *)RINGS[pos.y] + (long)layer * 2 * DF_RING * DF_KV;
  global const ushort *vals = keys + (long)DF_RING * DF_KV;
  const int column = (h / 8) * DF_H + lane;
  float q[8], acc[8], mx = -INFINITY, sum = 0.0f;
  for (int i = 0; i < 8; i++) {
    q[i] = bf(Q[(long)r * DF_D + h * DF_H + i * 16 + lane]);
    acc[i] = 0.0f;
  }
  for (int j = max(0, pos.x - 2047); j <= pos.x; j++) {
    const long row = (long)(j % DF_RING) * DF_KV + column;
    float score = 0.0f;
    for (int i = 0; i < 8; i++) score += q[i] * bf(keys[row + i * 16]);
    score = sub_group_reduce_add(score) * 0.08838834764831845f;
    const float next = fmax(mx, score);
    const float old = exp(mx - next), fresh = exp(score - next);
    sum = sum * old + fresh;
    for (int i = 0; i < 8; i++) acc[i] = acc[i] * old + fresh * bf(vals[row + i * 16]);
    mx = next;
  }
  for (int i = 0; i < 8; i++) O[(long)r * DF_D + h * DF_H + i * 16 + lane] = to_bf(acc[i] / sum);
}

// One sorted top-16 list per 2,048-column span. Equal logits preserve the first (lowest) index.
KERNEL(16) void fn_df_top16(global const ushort *L, int vocab, global float *V, global uint *I) {
  if (get_local_id(0) != 0) return;
  const int r = get_group_id(0), tile = get_group_id(1);
  const int begin = tile * 2048, end = min(vocab, begin + 2048);
  float values[16];
  uint ids[16];
  for (int i = 0; i < 16; i++) { values[i] = -INFINITY; ids[i] = 0xffffffffu; }
  for (int id = begin; id < end; id++) {
    const float v = bf(L[(long)r * vocab + id]);
    if (!(v > values[15])) continue;
    int i = 15;
    for (; i > 0 && v > values[i - 1]; i--) {
      values[i] = values[i - 1];
      ids[i] = ids[i - 1];
    }
    values[i] = v;
    ids[i] = id;
  }
  const long base = ((long)r * get_num_groups(1) + tile) * 16;
  for (int i = 0; i < 16; i++) { V[base + i] = values[i]; I[base + i] = ids[i]; }
}
