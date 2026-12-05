__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void stream_read(__global const uint16 *src, __global uint *dst, uint vectors) {
    const uint id = get_global_id(0);
    const uint stride = get_global_size(0);
    uint16 sum0 = (uint16)(0), sum1 = (uint16)(0), sum2 = (uint16)(0), sum3 = (uint16)(0);
    for (uint i = id; i < vectors; i += 4 * stride) {
        sum0 += src[i];
        sum1 += src[i + stride];
        sum2 += src[i + 2 * stride];
        sum3 += src[i + 3 * stride];
    }
    uint16 sum = sum0 + sum1 + sum2 + sum3;
    uint8 halves = sum.lo + sum.hi;
    uint4 fourths = halves.lo + halves.hi;
    uint2 pairs = fourths.lo + fourths.hi;
    dst[id] = pairs.s0 + pairs.s1;
}
