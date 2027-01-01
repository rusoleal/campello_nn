#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <campello_nn/graph_info.hpp>
#include "ops.hpp"
#include "strides.hpp"
#include "thread_pool.hpp"
#include "simd_kernels.hpp"
#include "ggml_dequant.hpp"
#include "ggml_fused_matmul.hpp"

namespace
{
    // kElementwiseGrain/kRowGrain/kNCUnitGrain/kMatmulRowGrain moved to
    // simd_kernels.hpp (shared with the Arch-templated kernel bodies there).
    // kConvUnitGrain stays here — conv2d/pool2d aren't vectorized/dispatched.
    constexpr int64_t kConvUnitGrain = 4;

    // Temporary per-op-kind profiling (investigation into whether campello's
    // ~50x tok/s gap vs Ollama is dominated by the two Stage-2-converted hot
    // ops' own kernel efficiency, or by the aggregate cost of the ~2900
    // other, individually-cheap nodes/token -- see
    // campello_cpu_threading_investigation memory). Only active under
    // CAMPELLO_NN_PROFILE_NODEKIND=1; adds one steady_clock read per node on
    // thread 0 only, negligible next to the multi-millisecond kernels being
    // measured.
    namespace nodeProfile
    {
        bool enabled = std::getenv("CAMPELLO_NN_PROFILE_NODEKIND") != nullptr;
        std::array<double, 32> timeMs{};
        std::array<int64_t, 32> count{};
    }

    struct NodeKindTimer
    {
        systems::leal::campello_nn::OpKind kind;
        bool active;
        std::chrono::steady_clock::time_point start;
        NodeKindTimer(systems::leal::campello_nn::OpKind k, bool a) : kind(k), active(a)
        {
            if (active)
                start = std::chrono::steady_clock::now();
        }
        ~NodeKindTimer()
        {
            if (!active)
                return;
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            size_t idx = static_cast<size_t>(kind);
            if (idx < nodeProfile::timeMs.size())
            {
                nodeProfile::timeMs[idx] += ms;
                nodeProfile::count[idx]++;
            }
        }
    };
}

using namespace systems::leal::campello_nn;

namespace
{
    // Every CpuValue is genuinely Float32 in memory by the time a kernel runs —
    // cpu_backend.cpp decodes Float16 Input/Constant bytes to Float32 up front and
    // only re-encodes at the very end, so kernels never see Float16 bytes. This just
    // rejects the dtypes that make no sense for elementwise/compute ops (Int32/
    // Uint32/Int8), while accepting both of the dtypes that actually reach here.
    void requireFloat32(const Node &node, const char *opName)
    {
        if (node.dataType != DataType::Float32 && node.dataType != DataType::Float16)
            throw std::runtime_error(std::string("campello_nn: CPU backend only supports Float32/Float16 for ") + opName);
    }

    // Each wrapper below dispatches to the Arch-templated kernel in
    // simd_kernels.hpp: AVX2+FMA3 if available at runtime (cached check, see
    // cpuSupportsAvx2Fma()), else the safe SSE2/NEON default_arch baseline —
    // mechanically the same code as before this round, just reached through a
    // template parameter instead of the fixed FloatBatch/kSimdWidth aliases.
    void evalAdd(const Node &node, std::vector<CpuValue> &values, CpuValue &out)
    {
        requireFloat32(node, "add");
#ifdef CAMPELLO_NN_CPU_AVX2_DISPATCH_ENABLED
        if (cpuSupportsAvx2Fma())
            evalBroadcastBinaryOpImpl<xsimd::fma3<xsimd::avx2>>(node, values, out, AddOp{});
        else
#endif
            evalBroadcastBinaryOpImpl<xsimd::default_arch>(node, values, out, AddOp{});
    }

    void evalMul(const Node &node, std::vector<CpuValue> &values, CpuValue &out)
    {
        requireFloat32(node, "mul");
#ifdef CAMPELLO_NN_CPU_AVX2_DISPATCH_ENABLED
        if (cpuSupportsAvx2Fma())
            evalBroadcastBinaryOpImpl<xsimd::fma3<xsimd::avx2>>(node, values, out, MulOp{});
        else
#endif
            evalBroadcastBinaryOpImpl<xsimd::default_arch>(node, values, out, MulOp{});
    }

    void evalGelu(const Node &node, std::vector<CpuValue> &values, CpuValue &out)
    {
        requireFloat32(node, "gelu");
#ifdef CAMPELLO_NN_CPU_AVX2_DISPATCH_ENABLED
        if (cpuSupportsAvx2Fma())
            evalGeluImpl<xsimd::fma3<xsimd::avx2>>(node, values, out);
        else
#endif
            evalGeluImpl<xsimd::default_arch>(node, values, out);
    }

    void evalRelu(const Node &node, std::vector<CpuValue> &values, CpuValue &out)
    {
        requireFloat32(node, "relu");
#ifdef CAMPELLO_NN_CPU_AVX2_DISPATCH_ENABLED
        if (cpuSupportsAvx2Fma())
            evalReluImpl<xsimd::fma3<xsimd::avx2>>(node, values, out);
        else
#endif
            evalReluImpl<xsimd::default_arch>(node, values, out);
    }

    void evalSigmoid(const Node &node, std::vector<CpuValue> &values, CpuValue &out)
    {
        requireFloat32(node, "sigmoid");
#ifdef CAMPELLO_NN_CPU_AVX2_DISPATCH_ENABLED
        if (cpuSupportsAvx2Fma())
            evalSigmoidImpl<xsimd::fma3<xsimd::avx2>>(node, values, out);
        else
#endif
            evalSigmoidImpl<xsimd::default_arch>(node, values, out);
    }

    void evalSoftmax(const Node &node, std::vector<CpuValue> &values, CpuValue &out)
    {
        requireFloat32(node, "softmax");
        const CpuValue &x = values[node.inputs[0]];
        auto strides = rowMajorStrides(node.shape);
        int64_t rank = (int64_t)node.shape.size();
        int64_t axisSize = node.shape[node.axis];
        int64_t axisStride = strides[node.axis];
        int64_t outerTotal = numElements(node.shape) / axisSize;

        // Called only from evalNode's ith==0-only Stage-1 gate -- calling
        // parallelFor() here would deadlock under the graph-team dispatch
        // (every other thread is parked in the team's node loop, not
        // servicing parallelFor()'s handoff), so this runs the full range
        // inline directly instead of chunking across the pool.
        [&](int64_t obegin, int64_t oend)
        {
            for (int64_t o = obegin; o < oend; o++)
            {
                int64_t base = 0, remaining = o;
                for (int64_t d = rank - 1; d >= 0; d--)
                {
                    if (d == node.axis)
                        continue;
                    int64_t dimSize = node.shape[d];
                    int64_t coord = remaining % dimSize;
                    remaining /= dimSize;
                    base += coord * strides[d];
                }

                float maxV = x.f()[base];
                for (int64_t k = 1; k < axisSize; k++)
                    maxV = std::max(maxV, x.f()[base + k * axisStride]);
                float sum = 0.f;
                for (int64_t k = 0; k < axisSize; k++)
                {
                    float e = std::exp(x.f()[base + k * axisStride] - maxV);
                    out.f()[base + k * axisStride] = e;
                    sum += e;
                }
                for (int64_t k = 0; k < axisSize; k++)
                    out.f()[base + k * axisStride] /= sum;
            }
        }(0, outerTotal);
    }

    void evalLayerNorm(const Node &node, std::vector<CpuValue> &values, CpuValue &out)
    {
        requireFloat32(node, "layerNorm");
#ifdef CAMPELLO_NN_CPU_AVX2_DISPATCH_ENABLED
        if (cpuSupportsAvx2Fma())
            evalLayerNormImpl<xsimd::fma3<xsimd::avx2>>(node, values, out);
        else
#endif
            evalLayerNormImpl<xsimd::default_arch>(node, values, out);
    }

    void evalRmsNorm(const Node &node, std::vector<CpuValue> &values, CpuValue &out)
    {
        requireFloat32(node, "rmsNorm");
#ifdef CAMPELLO_NN_CPU_AVX2_DISPATCH_ENABLED
        if (cpuSupportsAvx2Fma())
            evalRmsNormImpl<xsimd::fma3<xsimd::avx2>>(node, values, out);
        else
#endif
            evalRmsNormImpl<xsimd::default_arch>(node, values, out);
    }

    void evalBatchNorm(const Node &node, std::vector<CpuValue> &values, CpuValue &out)
    {
        requireFloat32(node, "batchNorm");
#ifdef CAMPELLO_NN_CPU_AVX2_DISPATCH_ENABLED
        if (cpuSupportsAvx2Fma())
            evalBatchNormImpl<xsimd::fma3<xsimd::avx2>>(node, values, out);
        else
#endif
            evalBatchNormImpl<xsimd::default_arch>(node, values, out);
    }

    void evalInstanceNorm(const Node &node, std::vector<CpuValue> &values, CpuValue &out)
    {
        requireFloat32(node, "instanceNorm");
#ifdef CAMPELLO_NN_CPU_AVX2_DISPATCH_ENABLED
        if (cpuSupportsAvx2Fma())
            evalInstanceNormImpl<xsimd::fma3<xsimd::avx2>>(node, values, out);
        else
#endif
            evalInstanceNormImpl<xsimd::default_arch>(node, values, out);
    }

    void evalMatMul(const Node &node, std::vector<CpuValue> &values, CpuValue &out)
    {
        requireFloat32(node, "matmul");
#ifdef CAMPELLO_NN_CPU_AVX2_DISPATCH_ENABLED
        if (cpuSupportsAvx2Fma())
            evalMatMulImpl<xsimd::fma3<xsimd::avx2>>(node, values, out);
        else
#endif
            evalMatMulImpl<xsimd::default_arch>(node, values, out);
    }

    // GQA batched matmul: `a` is [batchA, M, K]; `b` is [batchB, N, K] if
    // transposeB (computes a[h] @ b[h/groupSize]^T) or [batchB, K, N] otherwise
    // (computes a[h] @ b[h/groupSize]), groupSize = batchA/batchB. See
    // GraphBuilder::gqaMatMul()'s doc comment for why this exists (avoids
    // physically replicating K/V up to the full query head count for GQA models).
    void evalGqaMatMul(const Node &node, std::vector<CpuValue> &values, CpuValue &out, ComputeParams cp)
    {
        requireFloat32(node, "gqaMatMul");
        const CpuValue &a = values[node.inputs[0]];
        const CpuValue &b = values[node.inputs[1]];
        bool transposeB = node.axis != 0;

        int64_t batchA = a.shape[0];
        int64_t M = a.shape[1];
        int64_t K = a.shape[2];
        int64_t batchB = b.shape[0];
        int64_t N = node.shape[2];
        int64_t groupSize = batchA / batchB;

        // Stage 2: real ith/nth split, contiguous over the (h,m) job space --
        // every graph-team participant computes its own disjoint slice
        // directly, no parallelFor() call (would deadlock under the
        // graph-team dispatch, see thread_pool.hpp).
        int64_t jobBegin, jobEnd;
        computeChunkRange(batchA * M, cp.ith, cp.nth, jobBegin, jobEnd);
        [&](int64_t begin, int64_t end)
        {
            for (int64_t job = begin; job < end; ++job)
            {
                int64_t h = job / M;
                int64_t m = job % M;
                int64_t kv = h / groupSize;
                const float *aRow = a.f() + h * M * K + m * K;
                float *outRow = out.f() + h * M * N + m * N;
                const float *bBase = b.f() + kv * K * N; // [K, N] layout when !transposeB
                const float *bBaseT = b.f() + kv * N * K; // [N, K] layout when transposeB

                for (int64_t n = 0; n < N; ++n)
                {
                    float sum = 0.f;
                    if (transposeB)
                    {
                        const float *bRow = bBaseT + n * K;
                        for (int64_t k = 0; k < K; ++k)
                            sum += aRow[k] * bRow[k];
                    }
                    else
                    {
                        for (int64_t k = 0; k < K; ++k)
                            sum += aRow[k] * bBase[k * N + n];
                    }
                    outRow[n] = sum;
                }
            }
        }(jobBegin, jobEnd);
    }

    void evalGemm(const Node &node, std::vector<CpuValue> &values, CpuValue &out)
    {
        requireFloat32(node, "gemm");
#ifdef CAMPELLO_NN_CPU_AVX2_DISPATCH_ENABLED
        if (cpuSupportsAvx2Fma())
            evalGemmImpl<xsimd::fma3<xsimd::avx2>>(node, values, out);
        else
#endif
            evalGemmImpl<xsimd::default_arch>(node, values, out);
    }

    // Legacy path: fully dequantizes the weight tensor into a transposed F32
    // buffer, then a scalar strided matmul. Kept for GGML types not yet
    // migrated to the fused on-the-fly kernel (ggml_fused_matmul.hpp) — see
    // ggmlFusedMatmulSupports()/evalGgmlQuantizedMatmul() below.
    void evalGgmlQuantizedMatmulLegacy(const Node &node, std::vector<CpuValue> &values, CpuValue &out)
    {
        const CpuValue &activation = values[node.inputs[0]];
        const CpuValue &weightRaw = values[node.inputs[1]];

        if (weightRaw.dataType != DataType::Int8)
            throw std::runtime_error("campello_nn: ggmlQuantizedMatmul() weightRaw must be Int8 raw bytes");
        if (node.intAttr0.size() != 2)
            throw std::runtime_error("campello_nn: ggmlQuantizedMatmul() weightShape must be [inFeatures, outFeatures]");

        int64_t inFeatures = node.intAttr0[0];
        int64_t outFeatures = node.intAttr0[1];
        int32_t ggmlType = node.axis;

        // activation shape: [..., M, inFeatures]
        if (activation.shape.size() < 2)
            throw std::runtime_error("campello_nn: ggmlQuantizedMatmul() activation must have rank >= 2");
        if (activation.shape.back() != inFeatures)
            throw std::runtime_error("campello_nn: ggmlQuantizedMatmul() activation last dim must match inFeatures");

        int64_t M = activation.shape[activation.shape.size() - 2];
        int64_t batchCount = 1;
        for (size_t d = 0; d + 2 < activation.shape.size(); ++d)
            batchCount *= activation.shape[d];

        // Dequantize the GGUF tensor of original shape [outFeatures, inFeatures]
        // into a Float32 buffer of shape [inFeatures, outFeatures] (transposed).
        std::vector<float> weightDequant = dequantizeGgmlWeightTransposed(
            weightRaw.bytes.data(), weightRaw.bytes.size(), ggmlType, outFeatures, inFeatures);
        if (static_cast<int64_t>(weightDequant.size()) != inFeatures * outFeatures)
            throw std::runtime_error("campello_nn: ggmlQuantizedMatmul() dequantized weight size mismatch");

        int64_t activationOuterStride = M * inFeatures;
        int64_t outputOuterStride = M * outFeatures;

        // Stage 1: called only from evalNode's ith==0-only gate (this legacy
        // path is only reached for GGML types not yet migrated to the fused
        // kernel -- not the real model's hot path), so run inline instead of
        // calling parallelFor() (would deadlock under the graph-team dispatch).
        [&](int64_t begin, int64_t end)
        {
            for (int64_t job = begin; job < end; ++job)
            {
                int64_t b = job / M;
                int64_t m = job % M;
                const float *aRow = activation.f() + b * activationOuterStride + m * inFeatures;
                float *outRow = out.f() + b * outputOuterStride + m * outFeatures;
                for (int64_t n = 0; n < outFeatures; ++n)
                {
                    float sum = 0.f;
                    const float *wCol = weightDequant.data() + n;
                    for (int64_t k = 0; k < inFeatures; ++k)
                    {
                        sum += aRow[k] * wCol[k * outFeatures];
                    }
                    outRow[n] = sum;
                }
            }
        }(0, batchCount * M);
    }

    void evalGgmlQuantizedMatmul(const Node &node, std::vector<CpuValue> &values, CpuValue &out, ComputeParams cp)
    {
        requireFloat32(node, "ggmlQuantizedMatmul");
        if (ggmlFusedMatmulSupports(node.axis))
        {
#ifdef CAMPELLO_NN_CPU_AVX2_DISPATCH_ENABLED
            // ggml-parity int8 path (Q8_K-quantized activation + integer
            // AVX2 dot product) when available -- measured ~3.7-6.9x faster
            // than even the vectorized float-decode path below, since it
            // matches ggml's own production kernel algorithm exactly (see
            // ggml_fused_matmul.hpp's doc comment). Falls back to the
            // portable float-decode kernel on non-AVX2 hardware.
            if (cpuSupportsAvx2Fma())
                evalGgmlQuantizedMatmulFusedImplAVX2Int8(node, values, out, cp);
            else
#endif
                evalGgmlQuantizedMatmulFusedImpl<xsimd::default_arch>(node, values, out, cp);
        }
        // Legacy path not yet converted to real ith/nth splitting (not the real
        // model's hot path -- see its own doc comment) -- stays ith==0-only,
        // called unconditionally from evalNode() like the fused path above, so
        // gate it here instead.
        else if (cp.ith == 0)
            evalGgmlQuantizedMatmulLegacy(node, values, out);
    }

    void evalReshape(const Node &node, std::vector<CpuValue> &values, CpuValue &out)
    {
        const CpuValue &src = values[node.inputs[0]];
        if (out.bytes.size() != src.bytes.size())
            out.bytes.resize(src.bytes.size());
        std::memcpy(out.bytes.data(), src.bytes.data(), src.bytes.size());
        out.dataType = src.dataType;
        out.shape = node.shape;
    }

    void evalTranspose(const Node &node, std::vector<CpuValue> &values, CpuValue &out)
    {
        requireFloat32(node, "transpose");
        const CpuValue &x = values[node.inputs[0]];
        auto inStrides = rowMajorStrides(x.shape);
        const auto &perm = node.intAttr0;
        size_t rank = perm.size();

        // For output axis i, the input stride it reads from -- avoids the
        // old per-ELEMENT unravelIndex()/ravelIndex() calls (each allocating
        // its own std::vector; with a second std::vector<int64_t> allocated
        // directly in this function's old loop body too, every element paid
        // for two heap allocations). Computed once per call instead.
        std::vector<int64_t> axisStride(rank);
        for (size_t i = 0; i < rank; i++)
            axisStride[i] = inStrides[static_cast<size_t>(perm[i])];

        // If a suffix of axes is left in place by the permutation (e.g.
        // perm={1,0,2}, common in attention head reshaping --
        // transpose(reshape(x, {1,heads,headDim}), {1,0,2}) in
        // campello_llm's llama_architecture.cpp), that suffix is contiguous
        // in both the input and the output for any fixed combination of the
        // remaining (permuted) axes, so it can be copied with one memcpy per
        // outer index instead of per-element scalar indexing -- same
        // reasoning as evalConcat's block-copy optimization.
        size_t trailingUnchanged = 0;
        while (trailingUnchanged < rank &&
               perm[rank - 1 - trailingUnchanged] == static_cast<int64_t>(rank - 1 - trailingUnchanged))
            trailingUnchanged++;

        size_t outerRank = rank - trailingUnchanged;
        int64_t blockSize = 1;
        for (size_t d = outerRank; d < rank; d++)
            blockSize *= node.shape[d];
        int64_t outerTotal = numElements(node.shape) / (blockSize == 0 ? 1 : blockSize);

        for (int64_t outerFlat = 0; outerFlat < outerTotal; outerFlat++)
        {
            int64_t rem = outerFlat;
            int64_t inFlat = 0;
            for (int64_t d = static_cast<int64_t>(outerRank) - 1; d >= 0; d--)
            {
                int64_t coord = rem % node.shape[static_cast<size_t>(d)];
                rem /= node.shape[static_cast<size_t>(d)];
                inFlat += coord * axisStride[static_cast<size_t>(d)];
            }
            if (blockSize == 1)
                out.f()[outerFlat] = x.f()[inFlat];
            else
                std::memcpy(out.f() + outerFlat * blockSize, x.f() + inFlat,
                            static_cast<size_t>(blockSize) * sizeof(float));
        }
    }

    void evalConcat(const Node &node, std::vector<CpuValue> &values, CpuValue &out)
    {
        requireFloat32(node, "concat");
        // Row-major layout guarantees that for any fixed index in the dims
        // before `axis` ("outer"), the sub-tensor spanning `axis` and every
        // dim after it is contiguous in memory -- true for both the output
        // and every input (concat requires identical shapes except at
        // `axis`), regardless of where `axis` falls. So each input can be
        // copied with one memcpy per outer index instead of walking every
        // element through unravelIndex()/ravelIndex(): for the KV-cache
        // append pattern this replaces (e.g. concat({kCacheIn, kNew}, 1) in
        // campello_llm), this cut per-call cost by roughly two orders of
        // magnitude (measured: from multi-millisecond, dominating real-model
        // decode time, to negligible).
        int64_t axis = node.axis;
        int64_t outerSize = 1;
        for (int64_t d = 0; d < axis; d++)
            outerSize *= node.shape[d];
        int64_t innerSize = 1;
        for (size_t d = static_cast<size_t>(axis) + 1; d < node.shape.size(); d++)
            innerSize *= node.shape[d];
        int64_t outAxisSize = node.shape[axis];

        int64_t axisOffset = 0;
        for (size_t inputIdx : node.inputs)
        {
            const CpuValue &in = values[inputIdx];
            int64_t inAxisSize = in.shape[axis];
            int64_t blockSize = inAxisSize * innerSize;
            for (int64_t o = 0; o < outerSize; o++)
            {
                const float *src = in.f() + o * blockSize;
                float *dst = out.f() + o * outAxisSize * innerSize + axisOffset * innerSize;
                std::memcpy(dst, src, static_cast<size_t>(blockSize) * sizeof(float));
            }
            axisOffset += inAxisSize;
        }
    }

    void evalSlice(const Node &node, std::vector<CpuValue> &values, CpuValue &out)
    {
        requireFloat32(node, "slice");
        const CpuValue &x = values[node.inputs[0]];
        auto inStrides = rowMajorStrides(x.shape);
        const auto &starts = node.intAttr0;
        int64_t total = numElements(node.shape);

        for (int64_t flat = 0; flat < total; flat++)
        {
            auto idx = unravelIndex(flat, node.shape);
            for (size_t d = 0; d < idx.size(); d++)
                idx[d] += starts[d];
            out.f()[flat] = x.f()[ravelIndex(idx, inStrides)];
        }
    }

    void evalGather(const Node &node, std::vector<CpuValue> &values, CpuValue &out)
    {
        const CpuValue &data = values[node.inputs[0]];
        const CpuValue &indices = values[node.inputs[1]];
        if (data.dataType != DataType::Float32)
            throw std::runtime_error("campello_nn: CPU backend only supports Float32 data for gather()");
        if (indices.dataType != DataType::Int32 && indices.dataType != DataType::Uint32)
            throw std::runtime_error("campello_nn: CPU backend requires Int32 or Uint32 indices for gather()");

        int64_t axis = node.axis;
        int64_t outerSize = 1;
        for (int64_t d = 0; d < axis; d++)
            outerSize *= data.shape[d];
        int64_t axisSize = data.shape[axis];
        int64_t innerSize = 1;
        for (size_t d = axis + 1; d < data.shape.size(); d++)
            innerSize *= data.shape[d];
        int64_t numIndices = numElements(indices.shape);

        for (int64_t o = 0; o < outerSize; o++)
        {
            for (int64_t ii = 0; ii < numIndices; ii++)
            {
                int64_t idx = indices.dataType == DataType::Int32 ? (int64_t)indices.i32()[ii] : (int64_t)indices.u32()[ii];
                const float *src = data.f() + (o * axisSize + idx) * innerSize;
                float *dst = out.f() + (o * numIndices + ii) * innerSize;
                for (int64_t k = 0; k < innerSize; k++)
                    dst[k] = src[k];
            }
        }
        (void)axisSize;
    }

    void evalQuantizeLinear(const Node &node, std::vector<CpuValue> &values, CpuValue &out)
    {
        const CpuValue &x = values[node.inputs[0]];
        // By kernel time, any float-family input (originally Float32 or Float16) is
        // genuinely Float32 in memory — see requireFloat32's comment. Anything else
        // (Int32/Uint32/Int8) means the graph fed a non-float tensor into quantizeLinear.
        if (x.dataType != DataType::Float32)
            throw std::runtime_error("campello_nn: quantizeLinear() requires a float input");

        float scale = node.floatAttr0;
        float zeroPoint = node.floatAttr1;
        size_t n = x.floatCount();
        int8_t *o = (int8_t *)out.bytes.data();
        for (size_t i = 0; i < n; i++)
        {
            float q = std::round(x.f()[i] / scale) + zeroPoint;
            q = std::clamp(q, -128.f, 127.f);
            o[i] = (int8_t)q;
        }
    }

    void evalDequantizeLinear(const Node &node, std::vector<CpuValue> &values, CpuValue &out)
    {
        const CpuValue &x = values[node.inputs[0]];
        if (x.dataType != DataType::Int8)
            throw std::runtime_error("campello_nn: dequantizeLinear() requires an Int8 input");

        float scale = node.floatAttr0;
        float zeroPoint = node.floatAttr1;
        size_t n = numElements(node.shape);
        const int8_t *xi = (const int8_t *)x.bytes.data();
        for (size_t i = 0; i < n; i++)
            out.f()[i] = scale * ((float)xi[i] - zeroPoint);
    }

    void evalConv2d(const Node &node, std::vector<CpuValue> &values, CpuValue &out)
    {
        requireFloat32(node, "conv2d");
        const CpuValue &x = values[node.inputs[0]];
        const CpuValue &w = values[node.inputs[1]];
        const Conv2dDescriptor &p = node.convParams;

        int64_t N = x.shape[0], C = x.shape[1], H = x.shape[2], W = x.shape[3];
        int64_t O = w.shape[0], Cg = w.shape[1], KH = w.shape[2], KW = w.shape[3];
        int64_t outH = node.shape[2], outW = node.shape[3];
        int64_t inPerGroup = C / p.groups;
        int64_t outPerGroup = O / p.groups;

        // Stage 1: ith==0-only gate, run inline (see evalSoftmax's comment).
        [&](int64_t begin, int64_t end)
        {
            for (int64_t no = begin; no < end; no++)
            {
                int64_t n = no / O;
                int64_t o = no % O;
                int64_t group = o / outPerGroup;
                int64_t inChannelBase = group * inPerGroup;
                for (int64_t oh = 0; oh < outH; oh++)
                {
                    for (int64_t ow = 0; ow < outW; ow++)
                    {
                        float sum = 0.f;
                        for (int64_t ci = 0; ci < Cg; ci++)
                        {
                            int64_t c = inChannelBase + ci;
                            for (int64_t kh = 0; kh < KH; kh++)
                            {
                                int64_t ih = oh * p.strideY - p.paddingTop + kh * p.dilationY;
                                if (ih < 0 || ih >= H)
                                    continue;
                                for (int64_t kw = 0; kw < KW; kw++)
                                {
                                    int64_t iw = ow * p.strideX - p.paddingLeft + kw * p.dilationX;
                                    if (iw < 0 || iw >= W)
                                        continue;
                                    float xv = x.f()[((n * C + c) * H + ih) * W + iw];
                                    float wv = w.f()[((o * Cg + ci) * KH + kh) * KW + kw];
                                    sum += xv * wv;
                                }
                            }
                        }
                        out.f()[no * outH * outW + oh * outW + ow] = sum;
                    }
                }
            }
        }(0, N * O);
    }

    void evalPool2d(const Node &node, std::vector<CpuValue> &values, CpuValue &out, bool isMax)
    {
        requireFloat32(node, isMax ? "maxPool2d" : "avgPool2d");
        const CpuValue &x = values[node.inputs[0]];
        const Pool2dDescriptor &p = node.poolParams;

        int64_t N = x.shape[0], C = x.shape[1], H = x.shape[2], W = x.shape[3];
        int64_t outH = node.shape[2], outW = node.shape[3];

        // Stage 1: ith==0-only gate, run inline (see evalSoftmax's comment).
        [&](int64_t begin, int64_t end)
        {
            for (int64_t nc = begin; nc < end; nc++)
            {
                for (int64_t oh = 0; oh < outH; oh++)
                {
                    for (int64_t ow = 0; ow < outW; ow++)
                    {
                        float acc = isMax ? -std::numeric_limits<float>::infinity() : 0.f;
                        int64_t count = 0;
                        for (int64_t kh = 0; kh < p.kernelHeight; kh++)
                        {
                            int64_t ih = oh * p.strideY - p.paddingTop + kh;
                            if (ih < 0 || ih >= H)
                                continue;
                            for (int64_t kw = 0; kw < p.kernelWidth; kw++)
                            {
                                int64_t iw = ow * p.strideX - p.paddingLeft + kw;
                                if (iw < 0 || iw >= W)
                                    continue;
                                float v = x.f()[nc * H * W + ih * W + iw];
                                acc = isMax ? std::max(acc, v) : acc + v;
                                count++;
                            }
                        }
                        out.f()[nc * outH * outW + oh * outW + ow] = isMax ? acc : (count > 0 ? acc / count : 0.f);
                    }
                }
            }
        }(0, N * C);
    }

    // Maps a destination coordinate back to a source coordinate, per MPSGraphResizeOps'
    // documented centerResult/alignCorners semantics.
    float resizeSrcCoord(int64_t dst, int64_t inSize, int64_t outSize, bool centerResult, bool alignCorners)
    {
        if (alignCorners)
        {
            float scale = outSize > 1 ? (float)(inSize - 1) / (float)(outSize - 1) : 0.f;
            return dst * scale;
        }
        float scale = (float)inSize / (float)outSize;
        float src = centerResult ? (dst + 0.5f) * scale - 0.5f : dst * scale;
        return std::clamp(src, 0.f, (float)(inSize - 1));
    }

    void evalResize(const Node &node, std::vector<CpuValue> &values, CpuValue &out)
    {
        requireFloat32(node, "resize");
        const CpuValue &x = values[node.inputs[0]];
        const ResizeDescriptor &p = node.resizeParams;

        int64_t N = x.shape[0], C = x.shape[1], H = x.shape[2], W = x.shape[3];
        int64_t outH = node.shape[2], outW = node.shape[3];

        // Stage 1: ith==0-only gate, run inline (see evalSoftmax's comment).
        [&](int64_t begin, int64_t end)
        {
            for (int64_t nc = begin; nc < end; nc++)
            {
                const float *plane = x.f() + nc * H * W;
                float *outPlane = out.f() + nc * outH * outW;
                for (int64_t oh = 0; oh < outH; oh++)
                {
                    float srcH = resizeSrcCoord(oh, H, outH, p.centerResult, p.alignCorners);
                    for (int64_t ow = 0; ow < outW; ow++)
                    {
                        float srcW = resizeSrcCoord(ow, W, outW, p.centerResult, p.alignCorners);
                        float value;
                        if (p.mode == ResizeMode::Nearest)
                        {
                            int64_t ih, iw;
                            if (p.nearestRoundsDown)
                            {
                                ih = std::clamp((int64_t)std::floor(srcH), (int64_t)0, H - 1);
                                iw = std::clamp((int64_t)std::floor(srcW), (int64_t)0, W - 1);
                            }
                            else
                            {
                                ih = std::clamp((int64_t)std::round(srcH), (int64_t)0, H - 1);
                                iw = std::clamp((int64_t)std::round(srcW), (int64_t)0, W - 1);
                            }
                            value = plane[ih * W + iw];
                        }
                        else
                        {
                            int64_t h0 = std::clamp((int64_t)std::floor(srcH), (int64_t)0, H - 1);
                            int64_t h1 = std::min(h0 + 1, H - 1);
                            int64_t w0 = std::clamp((int64_t)std::floor(srcW), (int64_t)0, W - 1);
                            int64_t w1 = std::min(w0 + 1, W - 1);
                            float fh = srcH - h0;
                            float fw = srcW - w0;
                            float top = plane[h0 * W + w0] * (1 - fw) + plane[h0 * W + w1] * fw;
                            float bottom = plane[h1 * W + w0] * (1 - fw) + plane[h1 * W + w1] * fw;
                            value = top * (1 - fh) + bottom * fh;
                        }
                        outPlane[oh * outW + ow] = value;
                    }
                }
            }
        }(0, N * C);
    }
}

void systems::leal::campello_nn::evalNode(const Node &node, size_t selfIndex, std::vector<CpuValue> &values, ComputeParams cp)
{
    // `values[selfIndex]` is this node's persistent slot (see CpuGraph::nodeValues,
    // cpu_backend.cpp), already sized/tagged for this node's shape/dtype at
    // compileGraph() time (ensureFloatValue()/ensureInt8Value(), called once
    // there, never here) -- every evalXxx() below writes directly into it
    // instead of building a fresh local CpuValue and move-assigning it back,
    // so a compiled graph's per-node output buffers are allocated once and
    // reused across every dispatch() call.
    CpuValue &out = values[selfIndex];
    NodeKindTimer profTimer(node.kind, nodeProfile::enabled && cp.ith == 0);

    // Stage 2: these two ops (the real model's hot path -- GQA attention
    // matmul and the fused Q4_K/Q6_K weight matmul) split their own work
    // across every graph-team participant, so they're called from every
    // thread, unconditionally, before the ith==0 gate below applies to
    // everything else.
    if (node.kind == OpKind::GqaMatMul)
    {
        evalGqaMatMul(node, values, out, cp);
        return;
    }
    if (node.kind == OpKind::GgmlQuantizedMatmul)
    {
        evalGgmlQuantizedMatmul(node, values, out, cp);
        return;
    }

    // Every op below is not yet converted to real ith/nth multi-threading, so
    // it runs entirely on thread 0 (functionally identical output to before
    // this change) -- Stage 3 will move more cases above this gate.
    if (cp.ith != 0)
        return;

    switch (node.kind)
    {
    case OpKind::Add: evalAdd(node, values, out); break;
    case OpKind::Mul: evalMul(node, values, out); break;
    case OpKind::Gelu: evalGelu(node, values, out); break;
    case OpKind::Relu: evalRelu(node, values, out); break;
    case OpKind::Sigmoid: evalSigmoid(node, values, out); break;
    case OpKind::Softmax: evalSoftmax(node, values, out); break;
    case OpKind::LayerNorm: evalLayerNorm(node, values, out); break;
    case OpKind::RmsNorm: evalRmsNorm(node, values, out); break;
    case OpKind::BatchNorm: evalBatchNorm(node, values, out); break;
    case OpKind::InstanceNorm: evalInstanceNorm(node, values, out); break;
    case OpKind::MatMul: evalMatMul(node, values, out); break;
    case OpKind::Gemm: evalGemm(node, values, out); break;
    case OpKind::Reshape: evalReshape(node, values, out); break;
    case OpKind::Transpose: evalTranspose(node, values, out); break;
    case OpKind::Concat: evalConcat(node, values, out); break;
    case OpKind::Slice: evalSlice(node, values, out); break;
    case OpKind::Gather: evalGather(node, values, out); break;
    case OpKind::QuantizeLinear: evalQuantizeLinear(node, values, out); break;
    case OpKind::DequantizeLinear: evalDequantizeLinear(node, values, out); break;
    case OpKind::Conv2d: evalConv2d(node, values, out); break;
    case OpKind::MaxPool2d: evalPool2d(node, values, out, true); break;
    case OpKind::AvgPool2d: evalPool2d(node, values, out, false); break;
    case OpKind::Resize: evalResize(node, values, out); break;
    case OpKind::Input:
    case OpKind::Constant:
        throw std::runtime_error("campello_nn: Input/Constant nodes must be pre-populated before evalNode()");
    }
}

void systems::leal::campello_nn::dumpAndResetNodeKindProfile()
{
    if (!nodeProfile::enabled)
        return;
    double total = 0.0;
    for (size_t i = 0; i < nodeProfile::timeMs.size(); i++)
        total += nodeProfile::timeMs[i];
    fprintf(stderr, "[NODE-PROFILE] ---- dispatch total (thread-0 view) ~%.3fms ----\n", total);
    for (size_t i = 0; i < nodeProfile::timeMs.size(); i++)
    {
        if (nodeProfile::count[i] == 0)
            continue;
        double ms = nodeProfile::timeMs[i];
        fprintf(stderr, "[NODE-PROFILE] kind=%-20s count=%-6lld totalMs=%-10.3f avgUs=%-10.3f pct=%.1f%%\n",
                toString(static_cast<OpKind>(i)),
                static_cast<long long>(nodeProfile::count[i]),
                ms,
                nodeProfile::count[i] > 0 ? ms * 1000.0 / static_cast<double>(nodeProfile::count[i]) : 0.0,
                total > 0 ? ms * 100.0 / total : 0.0);
        nodeProfile::timeMs[i] = 0;
        nodeProfile::count[i] = 0;
    }
}
