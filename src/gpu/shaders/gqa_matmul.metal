// Metal. Grouped-query batched matmul.
//
// `a` is [batchA, m, k]. `b` is [batchB, n, k] if transposeB (out = a @ b^T,
// each b row read contiguously over k) or [batchB, k, n] otherwise (out = a @ b).
// batchA must be an exact multiple of batchB; groupSize = batchA / batchB, and
// attention head `h` reads shared KV head `h / groupSize` — the whole point of
// this op is that `b` is never physically replicated up to batchA rows.
//
// One threadgroup computes one output element (one (batch, m, n) triple),
// cooperatively reducing over k instead of one thread owning the whole
// k-length dot product alone. `reductionWidth` threads (must equal the
// pipeline's threadExecutionWidth, the same value the old per-thread-column
// version used as tileWidth) each stride over k by reductionWidth, so lane L
// reads k-index L, L+reductionWidth, L+2*reductionWidth, ... -- adjacent
// lanes read adjacent elements every step, unlike the old version where
// adjacent lanes (different output columns) read entirely unrelated regions
// of `b`. This also multiplies real parallelism by reductionWidth for a
// fixed output size, which matters most exactly when n is small (e.g. the
// context @ v pass, where n is just headDim).
//
// Reduction uses an explicit threadgroup-memory tree, not simd_sum(): on this
// project's Intel UHD 630 dev hardware, simd_sum() was measured to silently
// under-reduce (only ~half the true dot product came back) for
// ggml_quantized_matmul.metal's heavier, more-branching sibling kernel even
// though threadExecutionWidth()-sized dispatch is supposed to guarantee one
// full simdgroup per threadgroup — likely a driver/compiler quirk where a
// complex kernel's actual execution width doesn't match what
// threadExecutionWidth() reports. This kernel is simpler and its own tests
// happened to pass with simd_sum(), but given the sibling kernel's kernel
// silently produced wrong-but-plausible-looking numbers (only caught by an
// exact numeric cross-check against the CPU backend, not by a shape/crash
// check), the explicit barrier-synchronized reduction below is used
// everywhere for safety instead of relying on a collective op that's already
// shown it can misbehave on this class of hardware.

struct Params
{
    uint m;
    uint k;
    uint n;
    uint batchA;
    uint groupSize;
    uint transposeB;
    uint reductionWidth;
    uint pad0;
};

kernel void computeMain(const device T *aBuf [[buffer(0)]],
                         const device T *bBuf [[buffer(1)]],
                         device T *outputBuf [[buffer(2)]],
                         constant Params &params [[buffer(3)]],
                         uint3 groupId [[threadgroup_position_in_grid]],
                         uint3 localId [[thread_position_in_threadgroup]])
{
    uint n = groupId.x;
    uint m = groupId.y;
    uint batch = groupId.z;
    if (m >= params.m || n >= params.n || batch >= params.batchA)
        return;

    uint lane = localId.x;
    uint width = params.reductionWidth;
    uint kDim = params.k;
    uint nDim = params.n;
    uint kv = batch / params.groupSize;

    uint aRow = batch * params.m * kDim + m * kDim;
    uint bBase = kv * kDim * nDim;

    float partial = 0.0f;
    if (params.transposeB != 0u)
    {
        // b row [n, :] is contiguous over k -- lane L, L+width, ... are
        // adjacent-per-step reads within that same contiguous row.
        uint bRow = bBase + n * kDim;
        for (uint i = lane; i < kDim; i += width)
            partial += TO_FLOAT(aBuf[aRow + i]) * TO_FLOAT(bBuf[bRow + i]);
    }
    else
    {
        for (uint i = lane; i < kDim; i += width)
            partial += TO_FLOAT(aBuf[aRow + i]) * TO_FLOAT(bBuf[bBase + i * nDim + n]);
    }

    threadgroup float shared[128];
    shared[lane] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = width / 2u; stride > 0u; stride /= 2u)
    {
        if (lane < stride)
            shared[lane] += shared[lane + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane == 0u)
        outputBuf[batch * params.m * nDim + m * nDim + n] = TO_T(shared[0]);
}
