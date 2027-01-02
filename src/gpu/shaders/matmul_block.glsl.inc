// The kernel of matmul.comp and gemm.comp, which declare aBuf, bBuf and `params` (m, k, n).
//
// Each invocation computes a block of 4 x 4 outputs: for each k it reads 4 values of a and 4
// consecutive ones of b, for 16 multiply-adds. One output at a time needs 2 reads for each.
// A workgroup has 8 x 8 blocks; gpu_backend.cpp has the same numbers.
layout(local_size_x = 8, local_size_y = 8) in;

// Rows `row` to `row + 3` of a * b, from column `col` on. Those past the end repeat the last
// one, and aren't to be written.
void multiplyBlock(uint aOffset, uint bOffset, uint row, uint col, out vec4 result[4])
{
    const uint k = params.k, n = params.n;
    const uvec4 a = aOffset + min(row + uvec4(0u, 1u, 2u, 3u), uvec4(params.m - 1u)) * k;
    vec4 r0 = vec4(0.0), r1 = vec4(0.0), r2 = vec4(0.0), r3 = vec4(0.0);
    if (col + 3u < n)
    {
        uint b = bOffset + col;
        for (uint i = 0u; i < k; ++i, b += n)
        {
            const vec4 bv = vec4(TO_FLOAT(bBuf.data[b]), TO_FLOAT(bBuf.data[b + 1u]),
                                 TO_FLOAT(bBuf.data[b + 2u]), TO_FLOAT(bBuf.data[b + 3u]));
            r0 += TO_FLOAT(aBuf.data[a.x + i]) * bv;
            r1 += TO_FLOAT(aBuf.data[a.y + i]) * bv;
            r2 += TO_FLOAT(aBuf.data[a.z + i]) * bv;
            r3 += TO_FLOAT(aBuf.data[a.w + i]) * bv;
        }
    }
    else
    {
        uvec4 b = bOffset + min(col + uvec4(0u, 1u, 2u, 3u), uvec4(n - 1u));
        for (uint i = 0u; i < k; ++i, b += n)
        {
            const vec4 bv = vec4(TO_FLOAT(bBuf.data[b.x]), TO_FLOAT(bBuf.data[b.y]),
                                 TO_FLOAT(bBuf.data[b.z]), TO_FLOAT(bBuf.data[b.w]));
            r0 += TO_FLOAT(aBuf.data[a.x + i]) * bv;
            r1 += TO_FLOAT(aBuf.data[a.y + i]) * bv;
            r2 += TO_FLOAT(aBuf.data[a.z + i]) * bv;
            r3 += TO_FLOAT(aBuf.data[a.w + i]) * bv;
        }
    }
    result[0] = r0;
    result[1] = r1;
    result[2] = r2;
    result[3] = r3;
}
