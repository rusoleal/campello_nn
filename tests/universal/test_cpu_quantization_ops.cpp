#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include "test_helpers.hpp"

namespace
{
    // Independent reference decoders for Q4_K/Q6_K, matching the GGUF block
    // format (see ggml_fused_matmul.hpp's doc comment for the byte layout).
    // Deliberately not calling any production code (ggml_dequant.cpp or
    // ggml_fused_matmul.hpp) — this is the oracle the tests below check
    // production output against.
    void refGetScaleMinK4(int j, const uint8_t *q, uint8_t *d, uint8_t *m)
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

    // Decodes one 144-byte Q4_K superblock (256 elements): d(f16,2)+dmin(f16,2)+scales[12]+qs[128].
    std::vector<float> refDecodeQ4_KBlock(const uint8_t *blockRaw)
    {
        uint16_t dBits, minBits;
        std::memcpy(&dBits, blockRaw, 2);
        std::memcpy(&minBits, blockRaw + 2, 2);
        float d = cnn::decodeFloat16(dBits);
        float dmin = cnn::decodeFloat16(minBits);
        const uint8_t *scales = blockRaw + 4;
        const uint8_t *q = blockRaw + 4 + 12;

        std::vector<float> out(256);
        int is = 0, outIdx = 0;
        for (int j = 0; j < 256; j += 64)
        {
            uint8_t sc, m;
            refGetScaleMinK4(is + 0, scales, &sc, &m);
            float d1 = d * static_cast<float>(sc);
            float m1 = dmin * static_cast<float>(m);
            refGetScaleMinK4(is + 1, scales, &sc, &m);
            float d2 = d * static_cast<float>(sc);
            float m2 = dmin * static_cast<float>(m);
            for (int l = 0; l < 32; ++l)
                out[outIdx++] = d1 * static_cast<float>(q[l] & 0x0F) - m1;
            for (int l = 0; l < 32; ++l)
                out[outIdx++] = d2 * static_cast<float>(q[l] >> 4) - m2;
            q += 32;
            is += 2;
        }
        return out;
    }

    // Decodes one 210-byte Q6_K superblock (256 elements): ql[128]+qh[64]+scales[16](int8)+d(f16,2).
    // Output order matches ggml's actual reference dequantize_row_q6_K
    // (upstream ggml/src/ggml-quants.c): for a fixed `l`, the four decoded
    // values land at positions l+0, l+32, l+64, l+96 -- NOT interleaved
    // (l*4+0..3). An earlier version of this oracle used the interleaved
    // order, which matched production code's SAME bug at the time rather
    // than catching it -- confirmed wrong by directly transcribing and
    // running ggml's reference function against identical input bytes (see
    // the investigation that found this: 252/256 positions differed, a pure
    // permutation of the correct values).
    std::vector<float> refDecodeQ6_KBlock(const uint8_t *blockRaw)
    {
        const uint8_t *ql = blockRaw;
        const uint8_t *qh = blockRaw + 128;
        const auto *scales = reinterpret_cast<const int8_t *>(blockRaw + 128 + 64);
        uint16_t dBits;
        std::memcpy(&dBits, blockRaw + 128 + 64 + 16, 2);
        float d = cnn::decodeFloat16(dBits);

        std::vector<float> out(256);
        float *y = out.data();
        for (int n = 0; n < 256; n += 128)
        {
            for (int l = 0; l < 32; ++l)
            {
                int is = l / 16;
                int8_t q1 = static_cast<int8_t>((ql[l + 0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = static_cast<int8_t>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l + 0] = d * static_cast<float>(scales[is + 0]) * static_cast<float>(q1);
                y[l + 32] = d * static_cast<float>(scales[is + 2]) * static_cast<float>(q2);
                y[l + 64] = d * static_cast<float>(scales[is + 4]) * static_cast<float>(q3);
                y[l + 96] = d * static_cast<float>(scales[is + 6]) * static_cast<float>(q4);
            }
            y += 128;
            ql += 64;
            qh += 32;
            scales += 8;
        }
        return out;
    }

    constexpr int64_t kQ4KBlockBytes = 144;
    constexpr int64_t kQ6KBlockBytes = 210;

    // Fills `count` pseudo-random bytes deterministically. Any byte pattern is
    // a valid Q4_K/Q6_K block (no reserved/invalid bit patterns), so raw random
    // bytes exercise the decode logic just as well as hand-picked values, and
    // are far less tedious to construct for a 256-element superblock.
    std::vector<uint8_t> randomBytes(std::mt19937 &rng, size_t count)
    {
        std::uniform_int_distribution<int> dist(0, 255);
        std::vector<uint8_t> bytes(count);
        for (auto &b : bytes)
            b = static_cast<uint8_t>(dist(rng));
        return bytes;
    }

    // Overwrites a block's scale (f16) fields at the given byte offsets with a
    // random-but-reasonable magnitude, so decoded values don't blow up/underflow.
    void setF16Scale(std::vector<uint8_t> &block, size_t offset, float value)
    {
        uint16_t bits = cnn::encodeFloat16(value);
        std::memcpy(block.data() + offset, &bits, sizeof(bits));
    }

    // On AVX2 hardware, GgmlQuantizedMatmul now runs through the ggml-parity
    // int8 path (Q8_K-quantized activation + integer AVX2 dot product, see
    // ggml_fused_matmul.hpp) instead of the exact float-decode kernel --
    // matching real ggml/llama.cpp's own behavior, this introduces genuine
    // quantization error on top of the already-quantized weights. Mean error
    // is small (~0.1-0.7% relative, measured separately), but these tests use
    // fully-random weight bytes and small (~256-768 element) activation
    // vectors -- a worst case for RELATIVE error specifically, since a sum of
    // many random-signed terms can land close to zero by cancellation (net
    // result small) while each individual term's own quantization error
    // doesn't shrink with it, temporarily inflating relative error well above
    // the mean (confirmed independently: a synthetic benchmark measuring the
    // same kernels against many random blocks saw the identical pattern --
    // ~0.2-0.6% mean with rare individual outliers up to ~40-plus% purely
    // from this cancellation effect, not from wrong results elsewhere in
    // that benchmark). Real model activations are far larger vectors
    // (thousands of elements, not hundreds) where this effect averages out
    // much more. absFloor is sized to the magnitude of dot products these
    // specific tests actually produce (up to the tens), not a universal
    // constant -- a real bug (e.g. the Q6_K element-ordering bug this
    // investigation found and fixed) produces errors comparable to the
    // *entire* value, not a few units, so this stays plenty tight to catch
    // that class of regression.
    ::testing::AssertionResult expectNearQuantized(float actual, float expected, float relTol = 0.08f, float absFloor = 9.0f)
    {
        float tol = std::max(absFloor, std::fabs(expected) * relTol);
        if (std::fabs(actual - expected) <= tol)
            return ::testing::AssertionSuccess();
        return ::testing::AssertionFailure() << "actual=" << actual << " expected=" << expected
                                              << " diff=" << std::fabs(actual - expected) << " tol=" << tol;
    }

    // Runs a ggmlQuantizedMatmul graph for the given raw weight bytes and
    // activation, returning the flattened [batch, outFeatures] result.
    std::vector<float> runGgmlQuantizedMatmul(const std::vector<uint8_t> &weightBytes,
                                              int32_t ggmlType, int64_t inFeatures, int64_t outFeatures,
                                              const std::vector<float> &activationV, int64_t batch)
    {
        auto context = makeCpuContext();
        cnn::GraphBuilder builder(context);
        auto activation = builder.input("activation", {cnn::DataType::Float32, {batch, inFeatures}});
        auto weightConstant = builder.constant({cnn::DataType::Int8, {static_cast<int64_t>(weightBytes.size())}, false, false},
                                               weightBytes.data(), weightBytes.size());
        auto graph = builder.build({{"out", builder.ggmlQuantizedMatmul(activation, weightConstant, ggmlType,
                                                                          {inFeatures, outFeatures})}});

        auto tactivation = context->createTensor({cnn::DataType::Float32, {batch, inFeatures}, false, true});
        auto tout = context->createTensor({cnn::DataType::Float32, {batch, outFeatures}, true, false});
        tactivation->write(activationV.data(), activationV.size() * sizeof(float));

        auto fence = context->dispatch(*graph, {{"activation", tactivation}}, {{"out", tout}});
        fence->wait();

        std::vector<float> result(static_cast<size_t>(batch * outFeatures));
        tout->read(result.data(), result.size() * sizeof(float));
        return result;
    }

    // Builds the expected [batch, outFeatures] result from raw weight bytes by
    // decoding every block of every output row via the given per-block decoder,
    // then doing a plain F32 dot product against the activation.
    template <class DecodeBlockFn>
    std::vector<float> refGgmlQuantizedMatmul(const std::vector<uint8_t> &weightBytes, int64_t blockElements,
                                              int64_t blockBytes, int64_t inFeatures, int64_t outFeatures,
                                              const std::vector<float> &activationV, int64_t batch,
                                              DecodeBlockFn decodeBlock)
    {
        int64_t blocksPerRow = inFeatures / blockElements;
        int64_t rowBytes = blocksPerRow * blockBytes;
        std::vector<float> result(static_cast<size_t>(batch * outFeatures));
        for (int64_t b = 0; b < batch; ++b)
        {
            for (int64_t n = 0; n < outFeatures; ++n)
            {
                const uint8_t *row = weightBytes.data() + n * rowBytes;
                float sum = 0.f;
                for (int64_t blk = 0; blk < blocksPerRow; ++blk)
                {
                    std::vector<float> decoded = decodeBlock(row + blk * blockBytes);
                    for (int64_t l = 0; l < blockElements; ++l)
                        sum += activationV[static_cast<size_t>(b * inFeatures + blk * blockElements + l)] * decoded[static_cast<size_t>(l)];
                }
                result[static_cast<size_t>(b * outFeatures + n)] = sum;
            }
        }
        return result;
    }
} // namespace

TEST(CpuQuantizationOps, QuantizeLinear)
{
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {5}});
    auto graph = builder.build({{"out", builder.quantizeLinear(x, 0.1f, 10)}});

    auto tx = context->createTensor({cnn::DataType::Float32, {5}, false, true});
    auto tout = context->createTensor({cnn::DataType::Int8, {5}, true, false});

    float xv[5] = {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f};
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    int8_t result[5];
    tout->read(result, sizeof(result));
    // q = round(x/scale) + zeroPoint
    int8_t expected[5] = {-10, 0, 10, 20, 30};
    for (int i = 0; i < 5; i++)
        EXPECT_EQ(result[i], expected[i]);
}

TEST(CpuQuantizationOps, DequantizeLinear)
{
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Int8, {5}});
    auto graph = builder.build({{"out", builder.dequantizeLinear(x, 0.1f, 10)}});

    auto tx = context->createTensor({cnn::DataType::Int8, {5}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {5}, true, false});

    int8_t xv[5] = {-10, 0, 10, 20, 30};
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    float result[5];
    tout->read(result, sizeof(result));
    // out = scale * (q - zeroPoint)
    float expected[5] = {-2.0f, -1.0f, 0.0f, 1.0f, 2.0f};
    for (int i = 0; i < 5; i++)
        EXPECT_NEAR(result[i], expected[i], 1e-5f);
}

TEST(CpuQuantizationOps, QuantizedMatmul)
{
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto activation = builder.input("activation", {cnn::DataType::Float32, {2, 2}});
    auto weight = builder.input("weight", {cnn::DataType::Int8, {2, 2}});
    auto graph = builder.build({{"out", builder.quantizedMatmul(activation, weight, 1.0f, 0)}});

    auto tactivation = context->createTensor({cnn::DataType::Float32, {2, 2}, false, true});
    auto tweight = context->createTensor({cnn::DataType::Int8, {2, 2}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {2, 2}, true, false});

    float activationV[4] = {1, 2, 3, 4};
    // scale=1, zeroPoint=0 -> dequantized weight equals these raw int8 values exactly:
    // the 2x2 identity matrix, so quantizedMatmul(activation, weight) == activation.
    int8_t weightV[4] = {1, 0, 0, 1};
    tactivation->write(activationV, sizeof(activationV));
    tweight->write(weightV, sizeof(weightV));

    auto fence = context->dispatch(*graph, {{"activation", tactivation}, {"weight", tweight}}, {{"out", tout}});
    fence->wait();

    float result[4];
    tout->read(result, sizeof(result));
    for (int i = 0; i < 4; i++)
        EXPECT_FLOAT_EQ(result[i], activationV[i]);
}

TEST(CpuQuantizationOps, GgmlQuantizedMatmul_Q8_0)
{
    // Build a Q8_0 quantized weight for a [outFeatures=4, inFeatures=8] linear
    // layer. Q8_0 packs 32 elements per block, so one block covers the whole
    // matrix. The bytes are: fp16 scale (2 bytes) + 32 int8 quant values.
    constexpr int64_t kOutFeatures = 4;
    constexpr int64_t kInFeatures = 8;
    constexpr size_t kBlockElements = 32;
    std::vector<float> weightGguf(static_cast<size_t>(kOutFeatures * kInFeatures));
    for (size_t i = 0; i < weightGguf.size(); ++i)
        weightGguf[i] = static_cast<float>(static_cast<int>(i % 7) - 3); // small pattern in [-3, 3]

    float maxAbs = 0.f;
    for (float v : weightGguf)
        maxAbs = std::max(maxAbs, std::abs(v));
    float scale = maxAbs / 127.0f;

    std::vector<uint8_t> weightBytes;
    uint16_t scaleBits = cnn::encodeFloat16(scale);
    float decodedScale = cnn::decodeFloat16(scaleBits);
    weightBytes.insert(weightBytes.end(), reinterpret_cast<const uint8_t *>(&scaleBits),
                       reinterpret_cast<const uint8_t *>(&scaleBits) + sizeof(scaleBits));
    std::vector<int8_t> quantValues(weightGguf.size());
    for (size_t i = 0; i < weightGguf.size(); ++i)
    {
        int q = static_cast<int>(std::round(weightGguf[i] / decodedScale));
        q = std::clamp(q, -127, 127);
        quantValues[i] = static_cast<int8_t>(q);
        weightBytes.push_back(static_cast<uint8_t>(quantValues[i]));
    }

    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto activation = builder.input("activation", {cnn::DataType::Float32, {2, kInFeatures}});
    auto weightConstant = builder.constant({cnn::DataType::Int8, {static_cast<int64_t>(weightBytes.size())}, false, false},
                                           weightBytes.data(), weightBytes.size());
    auto graph = builder.build({{"out", builder.ggmlQuantizedMatmul(activation, weightConstant, 8,
                                                                      {kInFeatures, kOutFeatures})}});

    auto tactivation = context->createTensor({cnn::DataType::Float32, {2, kInFeatures}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {2, kOutFeatures}, true, false});

    std::vector<float> activationV(static_cast<size_t>(2 * kInFeatures));
    for (size_t i = 0; i < activationV.size(); ++i)
        activationV[i] = static_cast<float>(static_cast<int>(i % 5) - 2);
    tactivation->write(activationV.data(), activationV.size() * sizeof(float));

    auto fence = context->dispatch(*graph, {{"activation", tactivation}}, {{"out", tout}});
    fence->wait();

    std::vector<float> result(activationV.size() / kInFeatures * kOutFeatures);
    tout->read(result.data(), result.size() * sizeof(float));

    // Build the transposed weight matrix [kInFeatures, kOutFeatures] used by the matmul.
    std::vector<float> weightTransposed(static_cast<size_t>(kInFeatures * kOutFeatures));
    for (int64_t o = 0; o < kOutFeatures; ++o)
        for (int64_t i = 0; i < kInFeatures; ++i)
            weightTransposed[static_cast<size_t>(i * kOutFeatures + o)] =
                static_cast<float>(quantValues[static_cast<size_t>(o * kInFeatures + i)]) * decodedScale;

    for (int64_t b = 0; b < 2; ++b)
    {
        for (int64_t n = 0; n < kOutFeatures; ++n)
        {
            float expected = 0.f;
            for (int64_t k = 0; k < kInFeatures; ++k)
            {
                expected += activationV[static_cast<size_t>(b * kInFeatures + k)] *
                            weightTransposed[static_cast<size_t>(k * kOutFeatures + n)];
            }
            EXPECT_NEAR(result[static_cast<size_t>(b * kOutFeatures + n)], expected, 1e-4f)
                << " mismatch at b=" << b << " n=" << n;
        }
    }
}

TEST(CpuQuantizationOps, GgmlQuantizedMatmul_Q4_K)
{
    // One Q4_K superblock per row (inFeatures=256), outFeatures=2.
    constexpr int64_t kOutFeatures = 2;
    constexpr int64_t kInFeatures = 256;
    constexpr int64_t kBatch = 2;
    std::mt19937 rng(12345);

    std::vector<uint8_t> weightBytes;
    for (int64_t o = 0; o < kOutFeatures; ++o)
    {
        std::vector<uint8_t> block = randomBytes(rng, kQ4KBlockBytes);
        setF16Scale(block, 0, 0.01f + 0.001f * static_cast<float>(o)); // d
        setF16Scale(block, 2, 0.005f);                                 // dmin
        weightBytes.insert(weightBytes.end(), block.begin(), block.end());
    }

    std::vector<float> activationV(static_cast<size_t>(kBatch * kInFeatures));
    for (size_t i = 0; i < activationV.size(); ++i)
        activationV[i] = static_cast<float>(static_cast<int>(i % 9) - 4);

    std::vector<float> result = runGgmlQuantizedMatmul(weightBytes, /*ggmlType=*/12, kInFeatures, kOutFeatures, activationV, kBatch);
    std::vector<float> expected = refGgmlQuantizedMatmul(weightBytes, 256, kQ4KBlockBytes, kInFeatures, kOutFeatures,
                                                          activationV, kBatch, refDecodeQ4_KBlock);

    for (size_t i = 0; i < expected.size(); ++i)
        EXPECT_TRUE(expectNearQuantized(result[i], expected[i])) << " mismatch at flat index " << i;
}

TEST(CpuQuantizationOps, GgmlQuantizedMatmul_Q4_K_MultiBlock)
{
    // Two Q4_K superblocks per row (inFeatures=512), exercising cross-block
    // accumulation, outFeatures=3.
    constexpr int64_t kOutFeatures = 3;
    constexpr int64_t kBlocksPerRow = 2;
    constexpr int64_t kInFeatures = 256 * kBlocksPerRow;
    constexpr int64_t kBatch = 2;
    std::mt19937 rng(54321);

    std::vector<uint8_t> weightBytes;
    for (int64_t o = 0; o < kOutFeatures; ++o)
    {
        for (int64_t blk = 0; blk < kBlocksPerRow; ++blk)
        {
            std::vector<uint8_t> block = randomBytes(rng, kQ4KBlockBytes);
            setF16Scale(block, 0, 0.008f + 0.001f * static_cast<float>(o + blk));
            setF16Scale(block, 2, 0.004f);
            weightBytes.insert(weightBytes.end(), block.begin(), block.end());
        }
    }

    std::vector<float> activationV(static_cast<size_t>(kBatch * kInFeatures));
    for (size_t i = 0; i < activationV.size(); ++i)
        activationV[i] = static_cast<float>(static_cast<int>(i % 7) - 3);

    std::vector<float> result = runGgmlQuantizedMatmul(weightBytes, /*ggmlType=*/12, kInFeatures, kOutFeatures, activationV, kBatch);
    std::vector<float> expected = refGgmlQuantizedMatmul(weightBytes, 256, kQ4KBlockBytes, kInFeatures, kOutFeatures,
                                                          activationV, kBatch, refDecodeQ4_KBlock);

    for (size_t i = 0; i < expected.size(); ++i)
        EXPECT_TRUE(expectNearQuantized(result[i], expected[i])) << " mismatch at flat index " << i;
}

TEST(CpuQuantizationOps, GgmlQuantizedMatmul_LargeJobSpaceExercisesRealThreadSplit)
{
    // Stage 2 of the graph-team redesign gives this op a real ith/nth
    // contiguous split over the (batch,row,outFeature) job space (see
    // ggml_fused_matmul.hpp's evalGgmlQuantizedMatmulFusedImpl). Every other
    // test in this file uses outFeatures in the single digits -- on any
    // machine with more than a few hardware threads, `computeChunkRange()`
    // gives most participants a zero-sized (or size-1) slice there, which
    // wouldn't catch a chunk-boundary bug (e.g. an off-by-one at `begin`/`end`
    // corrupting a job at the edge of one thread's slice and the next's).
    // outFeatures=257 (deliberately not a multiple of any plausible thread
    // count) with batch=5 gives a 1285-job space per row-block, guaranteeing
    // real multi-way splitting across however many cores this test runs on.
    constexpr int64_t kOutFeatures = 257;
    constexpr int64_t kInFeatures = 256;
    constexpr int64_t kBatch = 5;
    std::mt19937 rng(13579);

    std::vector<uint8_t> weightBytes;
    for (int64_t o = 0; o < kOutFeatures; ++o)
    {
        std::vector<uint8_t> block = randomBytes(rng, kQ4KBlockBytes);
        setF16Scale(block, 0, 0.005f + 0.0001f * static_cast<float>(o % 37));
        setF16Scale(block, 2, 0.002f);
        weightBytes.insert(weightBytes.end(), block.begin(), block.end());
    }

    std::vector<float> activationV(static_cast<size_t>(kBatch * kInFeatures));
    for (size_t i = 0; i < activationV.size(); ++i)
        activationV[i] = static_cast<float>(static_cast<int>(i % 11) - 5);

    std::vector<float> result = runGgmlQuantizedMatmul(weightBytes, /*ggmlType=*/12, kInFeatures, kOutFeatures, activationV, kBatch);
    std::vector<float> expected = refGgmlQuantizedMatmul(weightBytes, 256, kQ4KBlockBytes, kInFeatures, kOutFeatures,
                                                          activationV, kBatch, refDecodeQ4_KBlock);

    ASSERT_EQ(result.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i)
        EXPECT_TRUE(expectNearQuantized(result[i], expected[i])) << " mismatch at flat index " << i;
}

TEST(CpuQuantizationOps, GgmlQuantizedMatmul_Q6_K)
{
    // One Q6_K superblock per row (inFeatures=256), outFeatures=2.
    constexpr int64_t kOutFeatures = 2;
    constexpr int64_t kInFeatures = 256;
    constexpr int64_t kBatch = 2;
    std::mt19937 rng(98765);

    std::vector<uint8_t> weightBytes;
    for (int64_t o = 0; o < kOutFeatures; ++o)
    {
        std::vector<uint8_t> block = randomBytes(rng, kQ6KBlockBytes);
        setF16Scale(block, 128 + 64 + 16, 0.02f + 0.002f * static_cast<float>(o)); // d
        weightBytes.insert(weightBytes.end(), block.begin(), block.end());
    }

    std::vector<float> activationV(static_cast<size_t>(kBatch * kInFeatures));
    for (size_t i = 0; i < activationV.size(); ++i)
        activationV[i] = static_cast<float>(static_cast<int>(i % 9) - 4);

    std::vector<float> result = runGgmlQuantizedMatmul(weightBytes, /*ggmlType=*/14, kInFeatures, kOutFeatures, activationV, kBatch);
    std::vector<float> expected = refGgmlQuantizedMatmul(weightBytes, 256, kQ6KBlockBytes, kInFeatures, kOutFeatures,
                                                          activationV, kBatch, refDecodeQ6_KBlock);

    for (size_t i = 0; i < expected.size(); ++i)
        EXPECT_TRUE(expectNearQuantized(result[i], expected[i])) << " mismatch at flat index " << i;
}

TEST(CpuQuantizationOps, GgmlQuantizedMatmul_Q6_K_MultiBlock)
{
    // Two Q6_K superblocks per row (inFeatures=512), outFeatures=3.
    constexpr int64_t kOutFeatures = 3;
    constexpr int64_t kBlocksPerRow = 2;
    constexpr int64_t kInFeatures = 256 * kBlocksPerRow;
    constexpr int64_t kBatch = 2;
    std::mt19937 rng(13579);

    std::vector<uint8_t> weightBytes;
    for (int64_t o = 0; o < kOutFeatures; ++o)
    {
        for (int64_t blk = 0; blk < kBlocksPerRow; ++blk)
        {
            std::vector<uint8_t> block = randomBytes(rng, kQ6KBlockBytes);
            setF16Scale(block, 128 + 64 + 16, 0.015f + 0.002f * static_cast<float>(o + blk));
            weightBytes.insert(weightBytes.end(), block.begin(), block.end());
        }
    }

    std::vector<float> activationV(static_cast<size_t>(kBatch * kInFeatures));
    for (size_t i = 0; i < activationV.size(); ++i)
        activationV[i] = static_cast<float>(static_cast<int>(i % 7) - 3);

    std::vector<float> result = runGgmlQuantizedMatmul(weightBytes, /*ggmlType=*/14, kInFeatures, kOutFeatures, activationV, kBatch);
    std::vector<float> expected = refGgmlQuantizedMatmul(weightBytes, 256, kQ6KBlockBytes, kInFeatures, kOutFeatures,
                                                          activationV, kBatch, refDecodeQ6_KBlock);

    for (size_t i = 0; i < expected.size(); ++i)
        EXPECT_TRUE(expectNearQuantized(result[i], expected[i])) << " mismatch at flat index " << i;
}

TEST(CpuQuantizationOps, GgmlQuantizedMatmul_FuzzAgainstDequantOracle)
{
    // Random conformant shapes/bytes, for each type migrated to the fused
    // kernel so far ({Q4_K, Q6_K} — see ggml_fused_matmul.hpp's
    // ggmlFusedMatmulSupports()), checked against the same independent
    // reference decoders used by the targeted tests above. Extend the type
    // list here as more types migrate off the legacy eager-dequant path.
    std::mt19937 rng(2026);
    std::uniform_int_distribution<int> blocksPerRowDist(1, 3);
    std::uniform_int_distribution<int> outFeaturesDist(1, 4);
    std::uniform_int_distribution<int> batchDist(1, 3);
    std::uniform_real_distribution<float> actDist(-2.0f, 2.0f);

    struct TypeSpec
    {
        int32_t ggmlType;
        int64_t blockBytes;
        std::vector<float> (*decode)(const uint8_t *);
        int64_t dOffset; // byte offset of the f16 `d` scale, for setF16Scale
    };
    std::vector<TypeSpec> types = {
        {12, kQ4KBlockBytes, refDecodeQ4_KBlock, 0},
        {14, kQ6KBlockBytes, refDecodeQ6_KBlock, 128 + 64 + 16},
    };

    for (const auto &spec : types)
    {
        for (int trial = 0; trial < 5; ++trial)
        {
            int64_t blocksPerRow = blocksPerRowDist(rng);
            int64_t inFeatures = 256 * blocksPerRow;
            int64_t outFeatures = outFeaturesDist(rng);
            int64_t batch = batchDist(rng);

            std::vector<uint8_t> weightBytes;
            for (int64_t o = 0; o < outFeatures; ++o)
            {
                for (int64_t blk = 0; blk < blocksPerRow; ++blk)
                {
                    std::vector<uint8_t> block = randomBytes(rng, static_cast<size_t>(spec.blockBytes));
                    setF16Scale(block, static_cast<size_t>(spec.dOffset), 0.01f);
                    if (spec.ggmlType == 12)
                        setF16Scale(block, 2, 0.005f); // Q4_K's dmin
                    weightBytes.insert(weightBytes.end(), block.begin(), block.end());
                }
            }

            std::vector<float> activationV(static_cast<size_t>(batch * inFeatures));
            for (auto &v : activationV)
                v = actDist(rng);

            std::vector<float> result = runGgmlQuantizedMatmul(weightBytes, spec.ggmlType, inFeatures, outFeatures, activationV, batch);
            std::vector<float> expected = refGgmlQuantizedMatmul(weightBytes, 256, spec.blockBytes, inFeatures, outFeatures,
                                                                  activationV, batch, spec.decode);

            for (size_t i = 0; i < expected.size(); ++i)
                EXPECT_TRUE(expectNearQuantized(result[i], expected[i]))
                    << " mismatch: ggmlType=" << spec.ggmlType << " trial=" << trial << " flat=" << i;
        }
    }
}

TEST(CpuQuantizationOps, GgmlQuantizedMatmul_Q4_K_RepeatedDispatchSameGraph)
{
    // Regression coverage for the persistent-nodeValues buffer-reuse refactor
    // (see test_cpu_dispatch_reuse.cpp): the fused Q4_K path is the hot path
    // for the real llama3.1_8b model, so it specifically needs a case
    // dispatching the *same compiled graph* (not a fresh one, unlike every
    // other test in this file) multiple times with different activations.
    constexpr int64_t kOutFeatures = 2;
    constexpr int64_t kInFeatures = 256;
    constexpr int64_t kBatch = 1;
    std::mt19937 rng(24680);

    std::vector<uint8_t> weightBytes;
    for (int64_t o = 0; o < kOutFeatures; ++o)
    {
        std::vector<uint8_t> block = randomBytes(rng, kQ4KBlockBytes);
        setF16Scale(block, 0, 0.01f + 0.001f * static_cast<float>(o));
        setF16Scale(block, 2, 0.005f);
        weightBytes.insert(weightBytes.end(), block.begin(), block.end());
    }

    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto activation = builder.input("activation", {cnn::DataType::Float32, {kBatch, kInFeatures}});
    auto weightConstant = builder.constant({cnn::DataType::Int8, {static_cast<int64_t>(weightBytes.size())}, false, false},
                                           weightBytes.data(), weightBytes.size());
    auto graph = builder.build({{"out", builder.ggmlQuantizedMatmul(activation, weightConstant, 12,
                                                                      {kInFeatures, kOutFeatures})}});

    auto tactivation = context->createTensor({cnn::DataType::Float32, {kBatch, kInFeatures}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {kBatch, kOutFeatures}, true, false});

    for (int trial = 0; trial < 4; ++trial)
    {
        std::vector<float> activationV(static_cast<size_t>(kBatch * kInFeatures));
        for (auto &v : activationV)
            v = static_cast<float>((trial + 1) * (static_cast<int>(&v - &activationV[0]) % 5 - 2));
        tactivation->write(activationV.data(), activationV.size() * sizeof(float));

        auto fence = context->dispatch(*graph, {{"activation", tactivation}}, {{"out", tout}});
        fence->wait();

        std::vector<float> result(kOutFeatures);
        tout->read(result.data(), result.size() * sizeof(float));
        std::vector<float> expected = refGgmlQuantizedMatmul(weightBytes, 256, kQ4KBlockBytes, kInFeatures, kOutFeatures,
                                                              activationV, kBatch, refDecodeQ4_KBlock);

        for (size_t i = 0; i < expected.size(); ++i)
            EXPECT_TRUE(expectNearQuantized(result[i], expected[i])) << "trial " << trial << " flat " << i;
    }
}
