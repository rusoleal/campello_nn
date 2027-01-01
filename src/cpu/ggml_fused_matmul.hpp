#pragma once

// Fused on-the-fly GGML quantized matmul: decodes each quant block directly
// into a small stack buffer and immediately SIMD-dot-products it against the
// matching F32 activation slice, never materializing a full dequantized copy
// of the weight tensor (contrast with ggml_dequant.cpp's
// dequantizeGgmlWeightTransposed(), which allocates+writes the entire
// tensor's worth of floats on every call — the dominant cost for
// single-token decode, where the transient-buffer write is comparable to the
// actual dot-product work). See CHANGELOG for the staged rollout: currently
// only Q4_K/Q6_K (ggml type ordinals 12/14) are implemented here — the two
// types real Q4_K_M GGUF exports (e.g. llama3.1_8b.gguf) actually use.
// Unsupported types fall back to ggml_dequant.cpp's eager path in ops.cpp.
//
// Requires inFeatures % blockElements == 0 (a block never straddles two
// output rows) — always true for real GGUF tensors, since ggml itself
// enforces ne[0] % blck_size == 0, but stricter than
// dequantizeGgmlWeightTransposed()'s tensor-wide multiple check.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <campello_nn/float16.hpp>
#include "simd_kernels.hpp"

namespace systems::leal::campello_nn
{
    // Distinct from kMatmulRowGrain (simd_kernels.hpp): this kernel parallelizes
    // over (batch, row, outFeature) triples rather than just (batch, row), so
    // there's always ample parallelism even when M==1 (single-token decode) —
    // see evalGgmlQuantizedMatmulFusedImpl. Not empirically tuned.
    constexpr int64_t kGgmlMatmulOutputGrain = 8;

    struct GgmlBlockLayout
    {
        int64_t blockElements;
        int64_t blockBytes;
    };

    // GGML type ordinals match ggml_dequant.cpp's dispatch switch (real ggml_type
    // enum values: 2=Q4_0, 3=Q4_1, 6=Q5_0, 7=Q5_1, 8=Q8_0, 9=Q8_1, 10=Q2_K,
    // 11=Q3_K, 12=Q4_K, 13=Q5_K, 14=Q6_K, 15=Q8_K).
    inline GgmlBlockLayout ggmlBlockLayout(int32_t ggmlType)
    {
        switch (ggmlType)
        {
        case 2:
            return {32, 18};
        case 3:
            return {32, 20};
        case 6:
            return {32, 22};
        case 7:
            return {32, 24};
        case 8:
            return {32, 34};
        case 9:
            return {32, 36};
        case 10:
            return {256, 84};
        case 11:
            return {256, 110};
        case 12:
            return {256, 144};
        case 13:
            return {256, 176};
        case 14:
            return {256, 210};
        case 15:
            return {256, 292};
        default:
            throw std::runtime_error("campello_nn: ggmlFusedMatmul: unsupported GGML quantization type " + std::to_string(ggmlType));
        }
    }

    // Returns true if ggmlType has a fused on-the-fly kernel implemented below.
    // Types not yet migrated fall back to ops.cpp's legacy (eager-dequant) path.
    inline bool ggmlFusedMatmulSupports(int32_t ggmlType)
    {
        return ggmlType == 12 || ggmlType == 14;
    }

    namespace detail_ggml_fused
    {
        // 6-bit scale/min unpack shared by Q4_K/Q5_K's 12-byte packed scales
        // block. Duplicated from ggml_dequant.cpp's private helper of the same
        // name/shape (that one lives in an anonymous namespace there, not
        // reusable from here) — must stay bit-for-bit identical.
        inline void getScaleMinK4(int j, const std::uint8_t *q, std::uint8_t *d, std::uint8_t *m)
        {
            if (j < 4)
            {
                *d = q[j] & 63;
                *m = q[j + 4] & 63;
            }
            else
            {
                *d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
                *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
            }
        }
    } // namespace detail_ggml_fused

    template <class Arch>
    inline float ggmlSimdDot(const float *a, const float *b, int64_t n)
    {
        using Batch = xsimd::batch<float, Arch>;
        constexpr int64_t width = Batch::size;

        Batch acc(0.0f);
        int64_t k = 0;
        for (; k + width <= n; k += width)
            acc = xsimd::fma(Batch::load_unaligned(a + k), Batch::load_unaligned(b + k), acc);
        float sum = xsimd::reduce_add(acc);
        for (; k < n; k++)
            sum += a[k] * b[k];
        return sum;
    }

    // Q4_K: 256 elements/superblock. Bytes: d(f16,2)+dmin(f16,2)+scales[12]+qs[128].
    // Math ported verbatim from ggml_dequant.cpp's dequantizeQ4_K, just writing
    // into a block-local buf[] instead of the transposed global output array.
    //
    // Decode is vectorized (not just the final dot product): profiling against
    // the real llama3.1_8b model found this kernel at ~85% of per-token decode
    // time, and a standalone microbenchmark isolating decode from the dot
    // product found decode alone responsible for ~85% of that (the SIMD dot
    // itself is cheap, ~1.4% of total). The original scalar version did 256
    // individual `buf[i] = d1 * (nibble) - m1`-style float multiply-subtract-
    // stores per block; nibble extraction stays scalar (cheap integer AND/
    // shift, not the bottleneck) into a small int32 scratch array, but the
    // float multiply-subtract-store itself runs as one batched FMA per
    // `Batch::size` elements instead of one scalar op per element — measured
    // ~2.6-2.7x faster end to end (decode+dot combined), bit-for-bit identical
    // output (every element is the same `float * float - float` expression,
    // just batched instead of scalar; not a numerically-different algorithm).
    template <class Arch>
    float ggmlDotBlockQ4_K(const std::uint8_t *blockRaw, const float *act)
    {
        using FBatch = xsimd::batch<float, Arch>;
        using IBatch = xsimd::batch<std::int32_t, Arch>;
        constexpr int64_t width = FBatch::size;

        std::uint16_t dBits, minBits;
        std::memcpy(&dBits, blockRaw, 2);
        std::memcpy(&minBits, blockRaw + 2, 2);
        float d = decodeFloat16(dBits);
        float dmin = decodeFloat16(minBits);
        const std::uint8_t *scales = blockRaw + 4;
        const std::uint8_t *q = blockRaw + 4 + 12;

        alignas(64) float buf[256];
        alignas(64) std::int32_t nibbleBuf[32];
        int is = 0;
        int outIdx = 0;
        for (int j = 0; j < 256; j += 64)
        {
            std::uint8_t sc, m;
            detail_ggml_fused::getScaleMinK4(is + 0, scales, &sc, &m);
            FBatch d1b(d * static_cast<float>(sc));
            FBatch negM1b(-(dmin * static_cast<float>(m)));
            detail_ggml_fused::getScaleMinK4(is + 1, scales, &sc, &m);
            FBatch d2b(d * static_cast<float>(sc));
            FBatch negM2b(-(dmin * static_cast<float>(m)));

            for (int l = 0; l < 32; ++l)
                nibbleBuf[l] = q[l] & 0x0F;
            for (int w = 0; w < 32; w += static_cast<int>(width))
            {
                IBatch ib = IBatch::load_unaligned(nibbleBuf + w);
                xsimd::fma(xsimd::batch_cast<float>(ib), d1b, negM1b).store_unaligned(buf + outIdx + w);
            }
            outIdx += 32;

            for (int l = 0; l < 32; ++l)
                nibbleBuf[l] = q[l] >> 4;
            for (int w = 0; w < 32; w += static_cast<int>(width))
            {
                IBatch ib = IBatch::load_unaligned(nibbleBuf + w);
                xsimd::fma(xsimd::batch_cast<float>(ib), d2b, negM2b).store_unaligned(buf + outIdx + w);
            }
            outIdx += 32;

            q += 32;
            is += 2;
        }
        return ggmlSimdDot<Arch>(buf, act, 256);
    }

    // Unpacks 4 x 16 of Q6_K's 6-bit values: the low 4 bits are in `ql`, and the high
    // 2 bits of all four in the same byte of `qh`.
    //
    // On its own, and with these masks, because MSVC 19.52 for ARM64 crashes (C1001)
    // in Release builds on the same arithmetic written inside ggmlDotBlockQ6_K().
    inline void unpackQ6_KHalf(const std::uint8_t *ql, const std::uint8_t *qh, std::int32_t *q1, std::int32_t *q2,
                               std::int32_t *q3, std::int32_t *q4)
    {
        for (int i = 0; i < 16; ++i)
        {
            const std::int32_t low = ql[i], low2 = ql[i + 32], high = qh[i];
            q1[i] = ((low & 0x0F) | ((high << 4) & 0x30)) - 32;
            q2[i] = ((low2 & 0x0F) | ((high << 2) & 0x30)) - 32;
            q3[i] = ((low >> 4) | (high & 0x30)) - 32;
            q4[i] = ((low2 >> 4) | ((high >> 2) & 0x30)) - 32;
        }
    }

    // Q6_K: 256 elements/superblock. Bytes: ql[128]+qh[64]+scales[16] (int8)+d(f16,2).
    // Output layout matches ggml's actual reference dequantize_row_q6_K
    // (upstream ggml/src/ggml-quants.c): for a fixed `l`, the four decoded
    // values land at output positions l+0, l+32, l+64, l+96 -- NOT
    // interleaved as l*4+0..3. This was gotten wrong in an earlier version
    // of this function (and in ggml_dequant.cpp's dequantizeQ6_K, fixed
    // alongside this) — confirmed by directly transcribing ggml's reference
    // function and comparing outputs byte-for-byte on identical input: the
    // old interleaved order produced a pure permutation of the correct
    // values (252/256 positions differed), silently pairing each dequantized
    // weight against the wrong activation element in every dot product. Only
    // Q6_K had this bug -- Q4_K's dequantize_row_q4_K reference uses plain
    // sequential output order, which already matched.
    //
    // Vectorized the same way as ggmlDotBlockQ4_K above (see its doc comment)
    // — each of the 4 slots' scale is constant across a fixed 16-element
    // half (is = l/16 only takes 2 values), so each slot vectorizes as its
    // own batched multiply over that half; the correct (non-interleaved)
    // output order is restored with a cheap scalar copy (data movement only,
    // not arithmetic) using strided base offsets instead of a sequential
    // outIdx++.
    template <class Arch>
    float ggmlDotBlockQ6_K(const std::uint8_t *blockRaw, const float *act)
    {
        using FBatch = xsimd::batch<float, Arch>;
        using IBatch = xsimd::batch<std::int32_t, Arch>;
        constexpr int64_t width = FBatch::size;

        const std::uint8_t *ql = blockRaw;
        const std::uint8_t *qh = blockRaw + 128;
        const auto *scales = reinterpret_cast<const std::int8_t *>(blockRaw + 128 + 64);
        std::uint16_t dBits;
        std::memcpy(&dBits, blockRaw + 128 + 64 + 16, 2);
        float d = decodeFloat16(dBits);

        alignas(64) float buf[256];
        alignas(64) std::int32_t q1arr[16], q2arr[16], q3arr[16], q4arr[16];
        alignas(64) float f1[16], f2[16], f3[16], f4[16];
        for (int n = 0; n < 256; n += 128)
        {
            for (int half = 0; half < 2; ++half)
            {
                int lBase = half * 16;
                int is = half;
                unpackQ6_KHalf(ql + lBase, qh + lBase, q1arr, q2arr, q3arr, q4arr);
                FBatch s1(d * static_cast<float>(scales[is + 0]));
                FBatch s2(d * static_cast<float>(scales[is + 2]));
                FBatch s3(d * static_cast<float>(scales[is + 4]));
                FBatch s4(d * static_cast<float>(scales[is + 6]));
                for (int w = 0; w < 16; w += static_cast<int>(width))
                {
                    (xsimd::batch_cast<float>(IBatch::load_unaligned(q1arr + w)) * s1).store_unaligned(f1 + w);
                    (xsimd::batch_cast<float>(IBatch::load_unaligned(q2arr + w)) * s2).store_unaligned(f2 + w);
                    (xsimd::batch_cast<float>(IBatch::load_unaligned(q3arr + w)) * s3).store_unaligned(f3 + w);
                    (xsimd::batch_cast<float>(IBatch::load_unaligned(q4arr + w)) * s4).store_unaligned(f4 + w);
                }
                int base = n + lBase;
                for (int i = 0; i < 16; ++i)
                {
                    buf[base + i] = f1[i];
                    buf[base + 32 + i] = f2[i];
                    buf[base + 64 + i] = f3[i];
                    buf[base + 96 + i] = f4[i];
                }
            }
            ql += 64;
            qh += 32;
            scales += 8;
        }
        return ggmlSimdDot<Arch>(buf, act, 256);
    }

    // ---- ggml-parity int8 path (AVX2-only, see below) --------------------
    //
    // Fetched ggml's actual x86 kernels (ggml_vec_dot_q4_K_q8_K /
    // ggml_vec_dot_q6_K_q8_K, ggml/src/ggml-cpu/arch/x86/quants.c upstream)
    // for comparison against the float-decode-then-SIMD-dot approach above.
    // ggml requantizes the *activation* to Q8_K on the fly and does the
    // whole dot product in integer SIMD (_mm256_maddubs_epi16/
    // _mm256_madd_epi16), converting to float only once per block at the
    // end -- a fundamentally different (and faster) algorithm, not just a
    // faster version of the same one. A portable (xsimd-only) attempt at
    // vectorizing the integer multiply-accumulate was measured to net only
    // ~1.1x overall (int8 multiply-add is already cheap scalar; batching it
    // over just 16-32 elements adds more horizontal-reduce overhead than it
    // saves) -- xsimd has no portable equivalent of maddubs' fused
    // multiply-plus-horizontal-pair-sum. Real ggml-parity speed needs the
    // actual AVX2 intrinsics; see ggml_fused_matmul_avx2.cpp (compiled with
    // -mavx2/-mfma) for the real kernels, used only when
    // cpuSupportsAvx2Fma() -- everywhere else keeps using the portable
    // float-decode kernels above.
    //
    // Q8_K quantizes each 256-element activation block independently:
    // iscale = -127/max(|x|), qs[j] = round(iscale*x[j]) clamped to
    // [-127,127], plus bsums[16] = per-16-element sums of qs (used by the
    // Q4_K/Q5_K "min" correction term, which needs sum(activation) per
    // sub-block without redoing it from the weight side). Matches ggml's
    // quantize_row_q8_K_ref exactly (ggml/src/ggml-quants.c upstream).
    inline void quantizeActivationRowToQ8K(const float *x, int64_t inFeatures,
                                            std::int8_t *qsOut, std::int16_t *bsumsOut, float *scaleOut)
    {
        int64_t blocksPerRow = inFeatures / 256;
        for (int64_t blk = 0; blk < blocksPerRow; ++blk)
        {
            const float *blockX = x + blk * 256;
            std::int8_t *blockQs = qsOut + blk * 256;
            std::int16_t *blockBsums = bsumsOut + blk * 16;

            float amax = 0.0f, maxVal = 0.0f;
            for (int j = 0; j < 256; ++j)
            {
                float ax = std::fabs(blockX[j]);
                if (ax > amax)
                {
                    amax = ax;
                    maxVal = blockX[j];
                }
            }
            if (amax == 0.0f)
            {
                scaleOut[blk] = 0.0f;
                std::memset(blockQs, 0, 256);
                std::memset(blockBsums, 0, 16 * sizeof(std::int16_t));
                continue;
            }
            float iscale = -127.0f / maxVal;
            for (int j = 0; j < 256; ++j)
            {
                int v = static_cast<int>(std::lround(iscale * blockX[j]));
                blockQs[j] = static_cast<std::int8_t>(std::min(127, std::max(-127, v)));
            }
            for (int sb = 0; sb < 16; ++sb)
            {
                int sum = 0;
                for (int ii = 0; ii < 16; ++ii)
                    sum += blockQs[sb * 16 + ii];
                blockBsums[sb] = static_cast<std::int16_t>(sum);
            }
            scaleOut[blk] = 1.0f / iscale;
        }
    }

#ifdef CAMPELLO_NN_CPU_AVX2_DISPATCH_ENABLED
    // Definitions in ggml_fused_matmul_avx2.cpp (compiled with -mavx2/-mfma)
    // -- ported directly from ggml's actual production AVX2 kernels, not a
    // from-scratch reimplementation. `q8Qs`/`q8Bsums`/`q8Scale` are one
    // 256-element block's worth of the Q8_K-quantized activation (see
    // quantizeActivationRowToQ8K above), matching `blockRaw`'s own block.
    float ggmlDotBlockQ4_K_AVX2Int8(const std::uint8_t *blockRaw, const std::int8_t *q8Qs,
                                     const std::int16_t *q8Bsums, float q8Scale);
    float ggmlDotBlockQ6_K_AVX2Int8(const std::uint8_t *blockRaw, const std::int8_t *q8Qs,
                                     const std::int16_t *q8Bsums, float q8Scale);

    // Driver for the AVX2 int8 path: quantizes every distinct (batch,row)
    // activation row to Q8_K once, independently on *every* graph-team
    // participant that reaches this function (redundant across threads, but
    // cheap -- O(inFeatures) per row -- next to the O(inFeatures*outFeatures)
    // dot-product work this feeds, which is what actually gets split across
    // threads below; avoids introducing new cross-thread synchronization for
    // a single shared quantization buffer). Otherwise mirrors
    // evalGgmlQuantizedMatmulFusedImpl's structure exactly.
    inline void evalGgmlQuantizedMatmulFusedImplAVX2Int8(const Node &node, std::vector<CpuValue> &values, CpuValue &out, ComputeParams cp)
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

        if (activation.shape.size() < 2)
            throw std::runtime_error("campello_nn: ggmlQuantizedMatmul() activation must have rank >= 2");
        if (activation.shape.back() != inFeatures)
            throw std::runtime_error("campello_nn: ggmlQuantizedMatmul() activation last dim must match inFeatures");

        GgmlBlockLayout layout = ggmlBlockLayout(ggmlType);
        if (inFeatures % layout.blockElements != 0)
            throw std::runtime_error("campello_nn: ggmlQuantizedMatmul() inFeatures must be a multiple of the quant block size");
        int64_t blocksPerRow = inFeatures / layout.blockElements;
        int64_t rowBytes = blocksPerRow * layout.blockBytes;
        if (static_cast<int64_t>(weightRaw.bytes.size()) != outFeatures * rowBytes)
            throw std::runtime_error("campello_nn: ggmlQuantizedMatmul() weight byte size does not match shape");

        int64_t M = activation.shape[activation.shape.size() - 2];
        int64_t batchCount = 1;
        for (size_t d = 0; d + 2 < activation.shape.size(); ++d)
            batchCount *= activation.shape[d];

        int64_t activationOuterStride = M * inFeatures;
        int64_t outputOuterStride = M * outFeatures;
        int64_t totalRows = batchCount * M;

        std::vector<std::int8_t> q8Qs(static_cast<size_t>(totalRows * inFeatures));
        std::vector<std::int16_t> q8Bsums(static_cast<size_t>(totalRows * blocksPerRow * 16));
        std::vector<float> q8Scale(static_cast<size_t>(totalRows * blocksPerRow));
        for (int64_t row = 0; row < totalRows; ++row)
        {
            quantizeActivationRowToQ8K(activation.f() + row * inFeatures, inFeatures,
                                       q8Qs.data() + row * inFeatures,
                                       q8Bsums.data() + row * blocksPerRow * 16,
                                       q8Scale.data() + row * blocksPerRow);
        }

        const std::uint8_t *weightBase = weightRaw.bytes.data();

        int64_t jobBegin, jobEnd;
        computeChunkRange(batchCount * M * outFeatures, cp.ith, cp.nth, jobBegin, jobEnd);
        [&](int64_t begin, int64_t end)
        {
            for (int64_t job = begin; job < end; ++job)
            {
                int64_t n = job % outFeatures;
                int64_t bm = job / outFeatures;
                int64_t b = bm / M;
                int64_t m = bm % M;
                int64_t row = b * M + m;
                const std::uint8_t *wRow = weightBase + n * rowBytes;
                const std::int8_t *rowQs = q8Qs.data() + row * inFeatures;
                const std::int16_t *rowBsums = q8Bsums.data() + row * blocksPerRow * 16;
                const float *rowScale = q8Scale.data() + row * blocksPerRow;

                float sum = 0.f;
                for (int64_t blk = 0; blk < blocksPerRow; ++blk)
                {
                    const std::uint8_t *blockRaw = wRow + blk * layout.blockBytes;
                    const std::int8_t *blockQs = rowQs + blk * layout.blockElements;
                    const std::int16_t *blockBsums = rowBsums + blk * 16;
                    float blockScale = rowScale[blk];
                    sum += ggmlType == 12
                               ? ggmlDotBlockQ4_K_AVX2Int8(blockRaw, blockQs, blockBsums, blockScale)
                               : ggmlDotBlockQ6_K_AVX2Int8(blockRaw, blockQs, blockBsums, blockScale);
                }

                out.f()[b * outputOuterStride + m * outFeatures + n] = sum;
            }
        }(jobBegin, jobEnd);
    }
#endif // CAMPELLO_NN_CPU_AVX2_DISPATCH_ENABLED

    template <class Arch>
    using GgmlDotBlockFn = float (*)(const std::uint8_t *, const float *);

    template <class Arch>
    GgmlDotBlockFn<Arch> selectGgmlDotBlockFn(int32_t ggmlType)
    {
        switch (ggmlType)
        {
        case 12:
            return &ggmlDotBlockQ4_K<Arch>;
        case 14:
            return &ggmlDotBlockQ6_K<Arch>;
        default:
            throw std::runtime_error("campello_nn: ggmlFusedMatmul: type " + std::to_string(ggmlType) + " has no fused kernel yet");
        }
    }

    // Driver: for each (batch, row, outFeature) job, walks that output
    // feature's own contiguous run of quant blocks (rowBytes apart per
    // feature — no transposition needed, since inFeatures % blockElements==0
    // guarantees a block never straddles two output rows), decoding each
    // block into registers/stack and immediately dot-producting it against
    // the matching activation slice.
    template <class Arch>
    void evalGgmlQuantizedMatmulFusedImpl(const Node &node, std::vector<CpuValue> &values, CpuValue &out, ComputeParams cp)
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

        if (activation.shape.size() < 2)
            throw std::runtime_error("campello_nn: ggmlQuantizedMatmul() activation must have rank >= 2");
        if (activation.shape.back() != inFeatures)
            throw std::runtime_error("campello_nn: ggmlQuantizedMatmul() activation last dim must match inFeatures");

        GgmlBlockLayout layout = ggmlBlockLayout(ggmlType);
        if (inFeatures % layout.blockElements != 0)
            throw std::runtime_error("campello_nn: ggmlQuantizedMatmul() inFeatures must be a multiple of the quant block size");
        int64_t blocksPerRow = inFeatures / layout.blockElements;
        int64_t rowBytes = blocksPerRow * layout.blockBytes;
        if (static_cast<int64_t>(weightRaw.bytes.size()) != outFeatures * rowBytes)
            throw std::runtime_error("campello_nn: ggmlQuantizedMatmul() weight byte size does not match shape");

        int64_t M = activation.shape[activation.shape.size() - 2];
        int64_t batchCount = 1;
        for (size_t d = 0; d + 2 < activation.shape.size(); ++d)
            batchCount *= activation.shape[d];

        int64_t activationOuterStride = M * inFeatures;
        int64_t outputOuterStride = M * outFeatures;

        GgmlDotBlockFn<Arch> dotBlock = selectGgmlDotBlockFn<Arch>(ggmlType);
        const std::uint8_t *weightBase = weightRaw.bytes.data();

        // Stage 2: real ith/nth split, contiguous over the (batch, row,
        // outFeature) job space -- outFeature is the fastest-varying axis
        // (see `job % outFeatures` below), which is what gives single-token
        // decode (batchCount*M possibly 1) real parallelism at all; splitting
        // only on (batch,row) would give zero parallelism in exactly the real
        // steady-state decode case. No parallelFor() call here (would
        // deadlock under the graph-team dispatch, see thread_pool.hpp).
        int64_t jobBegin, jobEnd;
        computeChunkRange(batchCount * M * outFeatures, cp.ith, cp.nth, jobBegin, jobEnd);
        [&](int64_t begin, int64_t end)
        {
            for (int64_t job = begin; job < end; ++job)
            {
                int64_t n = job % outFeatures;
                int64_t bm = job / outFeatures;
                int64_t b = bm / M;
                int64_t m = bm % M;
                const float *aRow = activation.f() + b * activationOuterStride + m * inFeatures;
                const std::uint8_t *wRow = weightBase + n * rowBytes;

                float sum = 0.f;
                for (int64_t blk = 0; blk < blocksPerRow; ++blk)
                    sum += dotBlock(wRow + blk * layout.blockBytes, aRow + blk * layout.blockElements);

                out.f()[b * outputOuterStride + m * outFeatures + n] = sum;
            }
        }(jobBegin, jobEnd);
    }

} // namespace systems::leal::campello_nn
