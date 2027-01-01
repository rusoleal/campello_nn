#pragma once

#include <algorithm>
#include <cmath>
#include "float_matmul.hpp"
#include "ops.hpp"
#include "simd.hpp"
#include "strided_loop.hpp"
#include "strides.hpp"

namespace systems::leal::campello_nn
{

    // How much work is worth a thread (see forMyShare()): a few microseconds, several
    // times what the threads take to meet at the barrier after each node.
    constexpr int64_t kCheapGrain = 16384;     // elements that are added, multiplied or copied
    constexpr int64_t kCostlyGrain = 2048;     // elements that need an exp() or an erf()
    constexpr int64_t kMultiplyAddGrain = 65536; // multiply-adds of a matmul or a convolution

    // Elementwise shares start at a multiple of this, whole batches of any Arch. What is
    // left over after the last batch is computed with the scalar functions, which may
    // round differently: this way, it's the same elements with any number of threads.
    constexpr int64_t kElementwiseUnit = 16;

    // Named functor types (not lambdas): evalAdd/evalMul pass these into
    // evalBroadcastBinaryOpImpl. Lambda closure types are anonymous and can't
    // appear in the extern-template / explicit-instantiation declarations below,
    // which need a nameable type to instantiate evalBroadcastBinaryOpImpl for
    // xsimd::fma3<xsimd::avx2> in a different translation unit.
    struct AddOp
    {
        template <class T>
        T operator()(T x, T y) const { return x + y; }
    };

    struct MulOp
    {
        template <class T>
        T operator()(T x, T y) const { return x * y; }
    };


    // --- Arch-templated kernel bodies -------------------------------------
    // Each is the exact same logic as the corresponding eval* function added
    // in the SIMD round (see TODO.md) — this round is pure dispatch
    // infrastructure, not new vectorization. `Batch`/`width` replace the fixed
    // `FloatBatch`/`kSimdWidth` from simd.hpp so the same body compiles against
    // any xsimd arch tag, not just the default one.

    template <class Arch, class BinOp>
    void evalBroadcastBinaryOpImpl(const Node &node, std::vector<CpuValue> &values, CpuValue &out, ComputeParams cp, BinOp op)
    {
        using Batch = xsimd::batch<float, Arch>;
        constexpr int64_t width = Batch::size;

        const CpuValue &a = values[node.inputs[0]];
        const CpuValue &b = values[node.inputs[1]];

        // How far each operand advances along each output axis: 0 where it's broadcast, be it
        // because its size is 1 there, or because it has fewer axes.
        const size_t rank = node.shape.size();
        std::vector<std::array<int64_t, 2>> strides(rank, {0, 0});
        for (size_t input = 0; input < 2; input++)
        {
            const std::vector<int64_t> &shape = input == 0 ? a.shape : b.shape;
            const std::vector<int64_t> own = rowMajorStrides(shape);
            const size_t missing = rank - shape.size();
            for (size_t d = 0; d < shape.size(); d++)
                strides[missing + d][input] = shape[d] == 1 ? 0 : own[d];
        }

        const StridedLoop<2, Arch> loop(node.shape, strides);
        const bool aMoves = loop.step()[0] != 0, bMoves = loop.step()[1] != 0;
        forMyShare(numElements(node.shape), kCheapGrain, kElementwiseUnit, cp, [&](int64_t begin, int64_t end)
        {
            loop.forRange(begin, end, [&](int64_t at, const std::array<int64_t, 2> &from, int64_t length)
            {
                const float *pa = a.f() + from[0], *pb = b.f() + from[1];
                float *po = out.f() + at;
                const Batch aFirst(*pa), bFirst(*pb);
                int64_t i = 0;
                for (; i + width <= length; i += width)
                    op(aMoves ? Batch::load_unaligned(pa + i) : aFirst, bMoves ? Batch::load_unaligned(pb + i) : bFirst)
                        .store_unaligned(po + i);
                for (; i < length; i++)
                    po[i] = op(pa[aMoves ? i : 0], pb[bMoves ? i : 0]);
            });
        });
    }

    template <class Arch>
    void evalGeluImpl(const Node &node, std::vector<CpuValue> &values, CpuValue &out, ComputeParams cp)
    {
        using Batch = xsimd::batch<float, Arch>;
        constexpr int64_t width = Batch::size;

        const CpuValue &x = values[node.inputs[0]];
        int64_t n = (int64_t)out.floatCount();
        forMyShare(n, kCostlyGrain, kElementwiseUnit, cp, [&](int64_t begin, int64_t end)
        {
            int64_t i = begin;
            for (; i + width <= end; i += width)
            {
                auto v = Batch::load_unaligned(x.f() + i);
                (0.5f * v * (1.0f + xsimd::erf(v * 0.70710678118654752f))).store_unaligned(out.f() + i);
            }
            for (; i < end; i++)
            {
                float v = x.f()[i];
                out.f()[i] = 0.5f * v * (1.0f + std::erf(v * 0.70710678118654752f));
            }
        });
    }

    template <class Arch>
    void evalReluImpl(const Node &node, std::vector<CpuValue> &values, CpuValue &out, ComputeParams cp)
    {
        using Batch = xsimd::batch<float, Arch>;
        constexpr int64_t width = Batch::size;

        const CpuValue &x = values[node.inputs[0]];
        int64_t n = (int64_t)out.floatCount();
        forMyShare(n, kCheapGrain, kElementwiseUnit, cp, [&](int64_t begin, int64_t end)
        {
            int64_t i = begin;
            for (; i + width <= end; i += width)
            {
                auto v = Batch::load_unaligned(x.f() + i);
                xsimd::max(v, Batch(0.0f)).store_unaligned(out.f() + i);
            }
            for (; i < end; i++)
                out.f()[i] = std::max(x.f()[i], 0.0f);
        });
    }

    template <class Arch>
    void evalSigmoidImpl(const Node &node, std::vector<CpuValue> &values, CpuValue &out, ComputeParams cp)
    {
        using Batch = xsimd::batch<float, Arch>;
        constexpr int64_t width = Batch::size;

        const CpuValue &x = values[node.inputs[0]];
        int64_t n = (int64_t)out.floatCount();
        forMyShare(n, kCostlyGrain, kElementwiseUnit, cp, [&](int64_t begin, int64_t end)
        {
            int64_t i = begin;
            for (; i + width <= end; i += width)
            {
                auto v = Batch::load_unaligned(x.f() + i);
                (1.0f / (1.0f + xsimd::exp(-v))).store_unaligned(out.f() + i);
            }
            for (; i < end; i++)
                out.f()[i] = 1.0f / (1.0f + std::exp(-x.f()[i]));
        });
    }

    template <class Arch>
    void evalLayerNormImpl(const Node &node, std::vector<CpuValue> &values, CpuValue &out, ComputeParams cp)
    {
        using Batch = xsimd::batch<float, Arch>;
        constexpr int64_t width = Batch::size;

        const CpuValue &x = values[node.inputs[0]];
        const CpuValue &scale = values[node.inputs[1]];
        const CpuValue &bias = values[node.inputs[2]];
        int64_t lastDim = node.shape.back();
        int64_t outerTotal = numElements(node.shape) / lastDim;
        float eps = node.floatAttr0;

        forMyShare(outerTotal, kCheapGrain / lastDim, 1, cp, [&](int64_t obegin, int64_t oend)
        {
            for (int64_t o = obegin; o < oend; o++)
            {
                const float *row = x.f() + o * lastDim;
                int64_t k = 0;
                Batch sumv(0.0f);
                for (; k + width <= lastDim; k += width)
                    sumv = sumv + Batch::load_unaligned(row + k);
                float mean = xsimd::reduce_add(sumv);
                for (; k < lastDim; k++)
                    mean += row[k];
                mean /= (float)lastDim;

                Batch meanv(mean);
                Batch varv(0.0f);
                for (k = 0; k + width <= lastDim; k += width)
                {
                    auto d = Batch::load_unaligned(row + k) - meanv;
                    varv = varv + d * d;
                }
                float var = xsimd::reduce_add(varv);
                for (; k < lastDim; k++)
                {
                    float d = row[k] - mean;
                    var += d * d;
                }
                var /= (float)lastDim;
                float invStd = 1.0f / std::sqrt(var + eps);

                float *outRow = out.f() + o * lastDim;
                Batch invStdv(invStd);
                for (k = 0; k + width <= lastDim; k += width)
                {
                    auto rv = Batch::load_unaligned(row + k);
                    auto sv = Batch::load_unaligned(scale.f() + k);
                    auto bv = Batch::load_unaligned(bias.f() + k);
                    ((rv - meanv) * invStdv * sv + bv).store_unaligned(outRow + k);
                }
                for (; k < lastDim; k++)
                    outRow[k] = (row[k] - mean) * invStd * scale.f()[k] + bias.f()[k];
            }
        });
    }

    template <class Arch>
    void evalRmsNormImpl(const Node &node, std::vector<CpuValue> &values, CpuValue &out, ComputeParams cp)
    {
        using Batch = xsimd::batch<float, Arch>;
        constexpr int64_t width = Batch::size;

        const CpuValue &x = values[node.inputs[0]];
        const CpuValue &scale = values[node.inputs[1]];
        int64_t lastDim = node.shape.back();
        int64_t outerTotal = numElements(node.shape) / lastDim;
        float eps = node.floatAttr0;

        forMyShare(outerTotal, kCheapGrain / lastDim, 1, cp, [&](int64_t obegin, int64_t oend)
        {
            for (int64_t o = obegin; o < oend; o++)
            {
                const float *row = x.f() + o * lastDim;
                int64_t k = 0;
                Batch sqv(0.0f);
                for (; k + width <= lastDim; k += width)
                {
                    auto rv = Batch::load_unaligned(row + k);
                    sqv = sqv + rv * rv;
                }
                float meanSquare = xsimd::reduce_add(sqv);
                for (; k < lastDim; k++)
                    meanSquare += row[k] * row[k];
                meanSquare /= (float)lastDim;
                float invRms = 1.0f / std::sqrt(meanSquare + eps);

                float *outRow = out.f() + o * lastDim;
                Batch invRmsv(invRms);
                for (k = 0; k + width <= lastDim; k += width)
                {
                    auto rv = Batch::load_unaligned(row + k);
                    auto sv = Batch::load_unaligned(scale.f() + k);
                    (rv * invRmsv * sv).store_unaligned(outRow + k);
                }
                for (; k < lastDim; k++)
                    outRow[k] = row[k] * invRms * scale.f()[k];
            }
        });
    }

    template <class Arch>
    void evalBatchNormImpl(const Node &node, std::vector<CpuValue> &values, CpuValue &out, ComputeParams cp)
    {
        using Batch = xsimd::batch<float, Arch>;
        constexpr int64_t width = Batch::size;

        const CpuValue &x = values[node.inputs[0]];
        const CpuValue &mean = values[node.inputs[1]];
        const CpuValue &variance = values[node.inputs[2]];
        const CpuValue &scale = values[node.inputs[3]];
        const CpuValue &bias = values[node.inputs[4]];
        float eps = node.floatAttr0;

        int64_t N = node.shape[0], C = node.shape[1], H = node.shape[2], W = node.shape[3];
        std::vector<float> invStd(C);
        for (int64_t c = 0; c < C; c++)
            invStd[c] = 1.0f / std::sqrt(variance.f()[c] + eps);

        forMyShare(N * C, kCheapGrain / (H * W), 1, cp, [&](int64_t begin, int64_t end)
        {
            for (int64_t nc = begin; nc < end; nc++)
            {
                int64_t c = nc % C;
                const float *plane = x.f() + nc * H * W;
                float *outPlane = out.f() + nc * H * W;
                float m = mean.f()[c], s = scale.f()[c], b = bias.f()[c], inv = invStd[c];
                int64_t spatial = H * W;
                Batch mv(m), sv(s), bv(b), invv(inv);
                int64_t k = 0;
                for (; k + width <= spatial; k += width)
                {
                    auto pv = Batch::load_unaligned(plane + k);
                    ((pv - mv) * invv * sv + bv).store_unaligned(outPlane + k);
                }
                for (; k < spatial; k++)
                    outPlane[k] = (plane[k] - m) * inv * s + b;
            }
        });
    }

    template <class Arch>
    void evalInstanceNormImpl(const Node &node, std::vector<CpuValue> &values, CpuValue &out, ComputeParams cp)
    {
        using Batch = xsimd::batch<float, Arch>;
        constexpr int64_t width = Batch::size;

        const CpuValue &x = values[node.inputs[0]];
        const CpuValue &scale = values[node.inputs[1]];
        const CpuValue &bias = values[node.inputs[2]];
        float eps = node.floatAttr0;

        int64_t N = node.shape[0], C = node.shape[1], H = node.shape[2], W = node.shape[3];
        int64_t spatial = H * W;

        forMyShare(N * C, kCheapGrain / (H * W), 1, cp, [&](int64_t begin, int64_t end)
        {
            for (int64_t nc = begin; nc < end; nc++)
            {
                int64_t c = nc % C;
                const float *plane = x.f() + nc * spatial;
                int64_t k = 0;
                Batch sumv(0.0f);
                for (; k + width <= spatial; k += width)
                    sumv = sumv + Batch::load_unaligned(plane + k);
                float mean = xsimd::reduce_add(sumv);
                for (; k < spatial; k++)
                    mean += plane[k];
                mean /= (float)spatial;

                Batch meanv(mean);
                Batch varv(0.0f);
                for (k = 0; k + width <= spatial; k += width)
                {
                    auto d = Batch::load_unaligned(plane + k) - meanv;
                    varv = varv + d * d;
                }
                float var = xsimd::reduce_add(varv);
                for (; k < spatial; k++)
                {
                    float d = plane[k] - mean;
                    var += d * d;
                }
                var /= (float)spatial;
                float invStd = 1.0f / std::sqrt(var + eps);
                float s = scale.f()[c], b = bias.f()[c];
                float *outPlane = out.f() + nc * spatial;
                Batch invStdv(invStd), sv(s), bv(b);
                for (k = 0; k + width <= spatial; k += width)
                {
                    auto pv = Batch::load_unaligned(plane + k);
                    ((pv - meanv) * invStdv * sv + bv).store_unaligned(outPlane + k);
                }
                for (; k < spatial; k++)
                    outPlane[k] = (plane[k] - mean) * invStd * s + b;
            }
        });
    }

    // Computes this thread's share of `batches` products a[M, K] * b[K, N], and then calls
    // `finish(row, begin, end)` for the columns of each row that it computed.
    template <class Arch, class Finish>
    void matmulShare(const float *a, const float *b, float *out, int64_t batches, int64_t M, int64_t K, int64_t N,
                     ComputeParams cp, Finish &&finish)
    {
        using Matmul = FloatMatmul<Arch>;
        const int64_t rows = batches * M;
        const int64_t total = rows * K * N;

        // By rows, unless there are too few of them for that.
        if (rows >= 4 * cp.nth || N < 2 * Matmul::kColumns)
        {
            // Whole batches if there are many, as each thread packs the b of its own.
            const int64_t unit = batches >= 4 * cp.nth ? M : batches == 1 ? Matmul::kRows : 1;
            const int64_t grain = total == 0 ? 1 : std::max<int64_t>(1, kMultiplyAddGrain / std::max<int64_t>(1, K * N));
            forMyShare(rows, grain, unit, cp, [&](int64_t begin, int64_t end)
            {
                for (int64_t row = begin; row < end;)
                {
                    const int64_t batch = row / M;
                    const int64_t count = std::min(end, (batch + 1) * M) - row;
                    Matmul::multiply(a + row * K, K, b + batch * K * N, N, out + row * N, N, count, K, N);
                    for (int64_t m = row; m < row + count; m++)
                        finish(m, int64_t{0}, N);
                    row += count;
                }
            });
            return;
        }

        const int64_t grain = std::max<int64_t>(1, kMultiplyAddGrain / std::max<int64_t>(1, rows * K));
        forMyShare(N, grain, Matmul::kColumns, cp, [&](int64_t begin, int64_t end)
        {
            for (int64_t batch = 0; batch < batches; batch++)
                Matmul::multiply(a + batch * M * K, K, b + batch * K * N + begin, N, out + batch * M * N + begin, N, M, K,
                                 end - begin);
            for (int64_t m = 0; m < rows; m++)
                finish(m, begin, end);
        });
    }

    template <class Arch>
    void evalMatMulImpl(const Node &node, std::vector<CpuValue> &values, CpuValue &out, ComputeParams cp)
    {
        const CpuValue &a = values[node.inputs[0]];
        const CpuValue &b = values[node.inputs[1]];

        size_t rank = a.shape.size();
        int64_t M = a.shape[rank - 2];
        int64_t K = a.shape[rank - 1];
        int64_t N = b.shape[rank - 1];
        matmulShare<Arch>(a.f(), b.f(), out.f(), numElements(node.shape) / (M * N), M, K, N, cp,
                          [](int64_t, int64_t, int64_t) {});
    }

    template <class Arch>
    void evalGemmImpl(const Node &node, std::vector<CpuValue> &values, CpuValue &out, ComputeParams cp)
    {
        using Batch = xsimd::batch<float, Arch>;
        constexpr int64_t width = Batch::size;

        const CpuValue &a = values[node.inputs[0]];
        const CpuValue &b = values[node.inputs[1]];
        const CpuValue &c = values[node.inputs[2]];

        int64_t M = a.shape[0], K = a.shape[1], N = b.shape[1];
        float alpha = node.floatAttr0, beta = node.floatAttr1;
        size_t cElems = c.floatCount();

        matmulShare<Arch>(a.f(), b.f(), out.f(), 1, M, K, N, cp, [&](int64_t m, int64_t begin, int64_t end)
        {
            float *outRow = out.f() + m * N;
            const bool oneValue = cElems == 1;
            const float *cRow = oneValue || cElems == (size_t)N ? c.f() : c.f() + m * N;
            const Batch alphaBatch(alpha), betaBatch(beta), cFirst(*c.f());
            int64_t n = begin;
            for (; n + width <= end; n += width)
            {
                auto sumv = Batch::load_unaligned(outRow + n);
                Batch cv = oneValue ? cFirst : Batch::load_unaligned(cRow + n);
                (alphaBatch * sumv + betaBatch * cv).store_unaligned(outRow + n);
            }
            for (; n < end; n++)
                outRow[n] = alpha * outRow[n] + beta * cRow[oneValue ? 0 : n];
        });
    }

#if !(defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)) && \
    (defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86))
#define CAMPELLO_NN_CPU_AVX2_DISPATCH_ENABLED 1
#endif

#ifdef CAMPELLO_NN_CPU_AVX2_DISPATCH_ENABLED

    /// Cached (checked once, not per-call) runtime cpuid check for AVX2+FMA3.
    inline bool cpuSupportsAvx2Fma()
    {
        static const bool supported = xsimd::available_architectures().has(xsimd::fma3<xsimd::avx2> {});
        return supported;
    }

    // Definitions live in simd_kernels_avx2.cpp, compiled with -mavx2/-mfma
    // (or /arch:AVX2 on MSVC) — referencing xsimd::fma3<xsimd::avx2> codegen
    // from a TU not built with those flags would be invalid, hence `extern`.
    extern template void evalBroadcastBinaryOpImpl<xsimd::fma3<xsimd::avx2>, AddOp>(
        const Node &, std::vector<CpuValue> &, CpuValue &, ComputeParams, AddOp);
    extern template void evalBroadcastBinaryOpImpl<xsimd::fma3<xsimd::avx2>, MulOp>(
        const Node &, std::vector<CpuValue> &, CpuValue &, ComputeParams, MulOp);
    extern template void evalGeluImpl<xsimd::fma3<xsimd::avx2>>(
        const Node &, std::vector<CpuValue> &, CpuValue &, ComputeParams);
    extern template void evalReluImpl<xsimd::fma3<xsimd::avx2>>(
        const Node &, std::vector<CpuValue> &, CpuValue &, ComputeParams);
    extern template void evalSigmoidImpl<xsimd::fma3<xsimd::avx2>>(
        const Node &, std::vector<CpuValue> &, CpuValue &, ComputeParams);
    extern template void evalLayerNormImpl<xsimd::fma3<xsimd::avx2>>(
        const Node &, std::vector<CpuValue> &, CpuValue &, ComputeParams);
    extern template void evalRmsNormImpl<xsimd::fma3<xsimd::avx2>>(
        const Node &, std::vector<CpuValue> &, CpuValue &, ComputeParams);
    extern template void evalBatchNormImpl<xsimd::fma3<xsimd::avx2>>(
        const Node &, std::vector<CpuValue> &, CpuValue &, ComputeParams);
    extern template void evalInstanceNormImpl<xsimd::fma3<xsimd::avx2>>(
        const Node &, std::vector<CpuValue> &, CpuValue &, ComputeParams);
    extern template void evalMatMulImpl<xsimd::fma3<xsimd::avx2>>(
        const Node &, std::vector<CpuValue> &, CpuValue &, ComputeParams);
    extern template void evalGemmImpl<xsimd::fma3<xsimd::avx2>>(
        const Node &, std::vector<CpuValue> &, CpuValue &, ComputeParams);

#else

    constexpr bool cpuSupportsAvx2Fma() { return false; }

#endif

} // namespace systems::leal::campello_nn
