#include <gtest/gtest.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include "../universal/ggml_reference.hpp"
#include "../universal/test_helpers.hpp"

// Exercises OpKind::GgmlQuantizedMatmul on DeviceType::GpuGeneric
// (src/gpu/gpu_backend.cpp + src/gpu/shaders/ggml_quantized_matmul.metal).
// Mirrors platform/test_mps_quantization_ops.cpp's GgmlQuantizedMatmul_*
// tests exactly, swapping makeGpuContext() (MpsBackend) for
// makeGpuGenericContext() (GpuBackend) — same CPU-reference parity
// methodology, different target backend. QuantizeLinear/DequantizeLinear/
// plain int8 QuantizedMatmul for GpuGeneric are already covered in
// test_gpu_generic_ops.cpp, so this file only covers GGML block formats.

namespace
{
    // Fills `bytes` with a deterministic pseudo-random byte stream (a tiny LCG,
    // not meant to be a good RNG - just reproducible across runs/platforms).
    void appendRandomBytes(std::vector<uint8_t> &bytes, size_t count, uint32_t &state)
    {
        for (size_t i = 0; i < count; ++i)
        {
            state = state * 1664525u + 1013904223u;
            bytes.push_back(static_cast<uint8_t>(state >> 24));
        }
    }

    void appendHalf(std::vector<uint8_t> &bytes, float v)
    {
        uint16_t bits = cnn::encodeFloat16(v);
        bytes.insert(bytes.end(), reinterpret_cast<const uint8_t *>(&bits),
                     reinterpret_cast<const uint8_t *>(&bits) + sizeof(bits));
    }

    void appendFloat32(std::vector<uint8_t> &bytes, float v)
    {
        bytes.insert(bytes.end(), reinterpret_cast<const uint8_t *>(&v),
                     reinterpret_cast<const uint8_t *>(&v) + sizeof(v));
    }

    std::vector<uint8_t> makeQ4KWeight(int64_t outFeatures, int64_t inFeatures,
                                        const std::vector<float> &values)
    {
        constexpr int kSuperBlockSize = 256;
        constexpr int kSuperBlockBytes = 144;
        int64_t total = outFeatures * inFeatures;
        if (total % kSuperBlockSize != 0)
            throw std::runtime_error("makeQ4KWeight: element count must be a multiple of 256");
        if (static_cast<int64_t>(values.size()) != total)
            throw std::runtime_error("makeQ4KWeight: values size mismatch");

        std::vector<uint8_t> bytes;
        bytes.reserve(static_cast<size_t>((total / kSuperBlockSize) * kSuperBlockBytes));

        float d = 0.5f;
        float min = 0.1f;
        uint16_t dBits = cnn::encodeFloat16(d);
        uint16_t minBits = cnn::encodeFloat16(min);

        // scales[12] chosen so every getScaleMinK4() returns sc=1, m=0.
        uint8_t scales[12] = {1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1};

        for (int64_t sb = 0; sb < total / kSuperBlockSize; ++sb)
        {
            bytes.insert(bytes.end(), reinterpret_cast<const uint8_t *>(&dBits),
                         reinterpret_cast<const uint8_t *>(&dBits) + sizeof(dBits));
            bytes.insert(bytes.end(), reinterpret_cast<const uint8_t *>(&minBits),
                         reinterpret_cast<const uint8_t *>(&minBits) + sizeof(minBits));
            bytes.insert(bytes.end(), scales, scales + 12);

            uint8_t qs[128] = {};
            int64_t base = sb * kSuperBlockSize;
            for (int offset = 0; offset < kSuperBlockSize; ++offset)
            {
                int flatIdx = static_cast<int>(base + offset);
                int nibble = static_cast<int>(std::clamp(values[flatIdx] / d, 0.0f, 15.0f));
                int group = offset / 64;
                int subGroup = (offset % 64) / 32;
                int l = offset % 32;
                int idx = group * 32 + l;
                if (subGroup == 0)
                    qs[idx] = (qs[idx] & 0xF0u) | static_cast<uint8_t>(nibble);
                else
                    qs[idx] = (qs[idx] & 0x0Fu) | static_cast<uint8_t>(nibble << 4);
            }
            bytes.insert(bytes.end(), qs, qs + 128);
        }
        return bytes;
    }

    // Runs the same raw GGML-quantized bytes through the CPU backend (ground
    // truth, already covered by CpuQuantizationOps tests) and the GpuGeneric
    // backend, and checks they agree. This is a bit-unpacking parity check,
    // not a quantization-accuracy check, so the byte contents don't need to
    // represent a "real" quantized tensor.
    void expectGpuGenericMatchesCpuForGgmlType(int32_t ggmlType, int64_t outFeatures, int64_t inFeatures,
                                                const std::vector<uint8_t> &weightBytes)
    {
        std::vector<float> activationV(static_cast<size_t>(inFeatures));
        for (size_t i = 0; i < activationV.size(); ++i)
            activationV[i] = (static_cast<float>(static_cast<int>(i % 9) - 4)) * 0.37f;

        auto cpuContext = makeCpuContext();
        cnn::GraphBuilder cpuBuilder(cpuContext);
        auto cpuActivation = cpuBuilder.input("activation", {cnn::DataType::Float32, {1, inFeatures}});
        auto cpuWeight = cpuBuilder.constant({cnn::DataType::Int8, {static_cast<int64_t>(weightBytes.size())}, false, false},
                                             weightBytes.data(), weightBytes.size());
        auto cpuGraph = cpuBuilder.build({{"out", cpuBuilder.ggmlQuantizedMatmul(cpuActivation, cpuWeight, ggmlType,
                                                                                    {inFeatures, outFeatures})}});
        auto cpuIn = cpuContext->createTensor({cnn::DataType::Float32, {1, inFeatures}, false, true});
        auto cpuOut = cpuContext->createTensor({cnn::DataType::Float32, {1, outFeatures}, true, false});
        cpuIn->write(activationV.data(), activationV.size() * sizeof(float));
        auto cpuFence = cpuContext->dispatch(*cpuGraph, {{"activation", cpuIn}}, {{"out", cpuOut}});
        cpuFence->wait();
        std::vector<float> expected(static_cast<size_t>(outFeatures));
        cpuOut->read(expected.data(), expected.size() * sizeof(float));
        if (auto exact = refExactGgmlMatmul(ggmlType, weightBytes, inFeatures, outFeatures, activationV, 1); !exact.empty())
            expected = exact;

        auto gpuContext = makeGpuGenericContext();
        cnn::GraphBuilder gpuBuilder(gpuContext);
        auto gpuActivation = gpuBuilder.input("activation", {cnn::DataType::Float32, {1, inFeatures}});
        auto gpuWeight = gpuBuilder.constant({cnn::DataType::Int8, {static_cast<int64_t>(weightBytes.size())}, false, false},
                                             weightBytes.data(), weightBytes.size());
        auto gpuGraph = gpuBuilder.build({{"out", gpuBuilder.ggmlQuantizedMatmul(gpuActivation, gpuWeight, ggmlType,
                                                                                    {inFeatures, outFeatures})}});
        auto gpuIn = gpuContext->createTensor({cnn::DataType::Float32, {1, inFeatures}, false, true});
        auto gpuOut = gpuContext->createTensor({cnn::DataType::Float32, {1, outFeatures}, true, false});
        gpuIn->write(activationV.data(), activationV.size() * sizeof(float));
        auto gpuFence = gpuContext->dispatch(*gpuGraph, {{"activation", gpuIn}}, {{"out", gpuOut}});
        gpuFence->wait();
        std::vector<float> result(static_cast<size_t>(outFeatures));
        gpuOut->read(result.data(), result.size() * sizeof(float));

        for (int64_t n = 0; n < outFeatures; ++n)
        {
            float tol = std::abs(expected[static_cast<size_t>(n)]) * 1e-3f + 1e-3f;
            EXPECT_NEAR(result[static_cast<size_t>(n)], expected[static_cast<size_t>(n)], tol)
                << "ggmlType=" << ggmlType << " mismatch at n=" << n;
        }
    }
}

TEST(GpuGenericQuantizationOps, GgmlQuantizedMatmul_Q4_0)
{
    constexpr int64_t kOutFeatures = 2;
    constexpr int64_t kInFeatures = 32; // 1 block of 32
    uint32_t state = 11111u;
    std::vector<uint8_t> weightBytes;
    for (int b = 0; b < 2; ++b)
    {
        appendHalf(weightBytes, 0.10f + 0.01f * b);
        appendRandomBytes(weightBytes, 16, state);
    }
    expectGpuGenericMatchesCpuForGgmlType(2, kOutFeatures, kInFeatures, weightBytes);
}

TEST(GpuGenericQuantizationOps, GgmlQuantizedMatmul_Q4_1)
{
    constexpr int64_t kOutFeatures = 2;
    constexpr int64_t kInFeatures = 32; // 2 blocks of 32
    uint32_t state = 12345u;
    std::vector<uint8_t> weightBytes;
    for (int b = 0; b < 2; ++b)
    {
        appendHalf(weightBytes, 0.10f + 0.01f * b);
        appendHalf(weightBytes, -0.20f + 0.01f * b);
        appendRandomBytes(weightBytes, 16, state);
    }
    expectGpuGenericMatchesCpuForGgmlType(3, kOutFeatures, kInFeatures, weightBytes);
}

TEST(GpuGenericQuantizationOps, GgmlQuantizedMatmul_Q5_0)
{
    constexpr int64_t kOutFeatures = 2;
    constexpr int64_t kInFeatures = 32;
    uint32_t state = 23456u;
    std::vector<uint8_t> weightBytes;
    for (int b = 0; b < 2; ++b)
    {
        appendHalf(weightBytes, 0.15f + 0.02f * b);
        appendRandomBytes(weightBytes, 4, state);
        appendRandomBytes(weightBytes, 16, state);
    }
    expectGpuGenericMatchesCpuForGgmlType(6, kOutFeatures, kInFeatures, weightBytes);
}

TEST(GpuGenericQuantizationOps, GgmlQuantizedMatmul_Q5_1)
{
    constexpr int64_t kOutFeatures = 2;
    constexpr int64_t kInFeatures = 32;
    uint32_t state = 34567u;
    std::vector<uint8_t> weightBytes;
    for (int b = 0; b < 2; ++b)
    {
        appendHalf(weightBytes, 0.12f + 0.01f * b);
        appendHalf(weightBytes, -0.10f + 0.01f * b);
        appendRandomBytes(weightBytes, 4, state);
        appendRandomBytes(weightBytes, 16, state);
    }
    expectGpuGenericMatchesCpuForGgmlType(7, kOutFeatures, kInFeatures, weightBytes);
}

TEST(GpuGenericQuantizationOps, GgmlQuantizedMatmul_Q8_0)
{
    constexpr int64_t kOutFeatures = 2;
    constexpr int64_t kInFeatures = 32;
    uint32_t state = 44444u;
    std::vector<uint8_t> weightBytes;
    for (int b = 0; b < 2; ++b)
    {
        appendHalf(weightBytes, 0.08f + 0.01f * b);
        appendRandomBytes(weightBytes, 32, state);
    }
    expectGpuGenericMatchesCpuForGgmlType(8, kOutFeatures, kInFeatures, weightBytes);
}

TEST(GpuGenericQuantizationOps, GgmlQuantizedMatmul_Q8_1)
{
    constexpr int64_t kOutFeatures = 2;
    constexpr int64_t kInFeatures = 32;
    uint32_t state = 45678u;
    std::vector<uint8_t> weightBytes;
    for (int b = 0; b < 2; ++b)
    {
        appendHalf(weightBytes, 0.05f + 0.01f * b);
        appendRandomBytes(weightBytes, 2, state); // 's' field - unused by the dequant kernel
        appendRandomBytes(weightBytes, 32, state);
    }
    expectGpuGenericMatchesCpuForGgmlType(9, kOutFeatures, kInFeatures, weightBytes);
}

TEST(GpuGenericQuantizationOps, GgmlQuantizedMatmul_Q2_K)
{
    constexpr int64_t kOutFeatures = 2;
    constexpr int64_t kInFeatures = 256; // 2 super-blocks of 256
    uint32_t state = 56789u;
    std::vector<uint8_t> weightBytes;
    for (int sb = 0; sb < 2; ++sb)
    {
        appendRandomBytes(weightBytes, 16, state); // scales
        appendRandomBytes(weightBytes, 64, state); // qs
        appendHalf(weightBytes, 0.20f + 0.01f * sb);
        appendHalf(weightBytes, 0.05f + 0.01f * sb);
    }
    expectGpuGenericMatchesCpuForGgmlType(10, kOutFeatures, kInFeatures, weightBytes);
}

TEST(GpuGenericQuantizationOps, GgmlQuantizedMatmul_Q3_K)
{
    constexpr int64_t kOutFeatures = 2;
    constexpr int64_t kInFeatures = 256;
    uint32_t state = 67890u;
    std::vector<uint8_t> weightBytes;
    for (int sb = 0; sb < 2; ++sb)
    {
        appendRandomBytes(weightBytes, 32, state); // hmask
        appendRandomBytes(weightBytes, 64, state); // qs
        appendRandomBytes(weightBytes, 12, state); // scales
        appendHalf(weightBytes, 0.30f + 0.01f * sb);
    }
    expectGpuGenericMatchesCpuForGgmlType(11, kOutFeatures, kInFeatures, weightBytes);
}

TEST(GpuGenericQuantizationOps, GgmlQuantizedMatmul_Q4_K)
{
    constexpr int64_t kOutFeatures = 2;
    constexpr int64_t kInFeatures = 256;
    std::vector<float> weightGguf(static_cast<size_t>(kOutFeatures * kInFeatures));
    for (size_t i = 0; i < weightGguf.size(); ++i)
        weightGguf[i] = static_cast<float>((i % 15) + 1) * 0.5f;
    std::vector<uint8_t> weightBytes = makeQ4KWeight(kOutFeatures, kInFeatures, weightGguf);
    expectGpuGenericMatchesCpuForGgmlType(12, kOutFeatures, kInFeatures, weightBytes);
}

TEST(GpuGenericQuantizationOps, GgmlQuantizedMatmul_Q5_K)
{
    constexpr int64_t kOutFeatures = 2;
    constexpr int64_t kInFeatures = 256;
    uint32_t state = 78901u;
    std::vector<uint8_t> weightBytes;
    for (int sb = 0; sb < 2; ++sb)
    {
        appendHalf(weightBytes, 0.25f + 0.01f * sb);
        appendHalf(weightBytes, 0.02f + 0.01f * sb);
        appendRandomBytes(weightBytes, 12, state);  // scales
        appendRandomBytes(weightBytes, 32, state);  // qh
        appendRandomBytes(weightBytes, 128, state); // ql
    }
    expectGpuGenericMatchesCpuForGgmlType(13, kOutFeatures, kInFeatures, weightBytes);
}

TEST(GpuGenericQuantizationOps, GgmlQuantizedMatmul_Q6_K)
{
    constexpr int64_t kOutFeatures = 2;
    constexpr int64_t kInFeatures = 256;
    uint32_t state = 89012u;
    std::vector<uint8_t> weightBytes;
    for (int sb = 0; sb < 2; ++sb)
    {
        appendRandomBytes(weightBytes, 128, state); // ql
        appendRandomBytes(weightBytes, 64, state);  // qh
        appendRandomBytes(weightBytes, 16, state);  // scales
        appendHalf(weightBytes, 0.18f + 0.01f * sb);
    }
    expectGpuGenericMatchesCpuForGgmlType(14, kOutFeatures, kInFeatures, weightBytes);
}

TEST(GpuGenericQuantizationOps, GgmlQuantizedMatmul_Q8_K)
{
    constexpr int64_t kOutFeatures = 2;
    constexpr int64_t kInFeatures = 256;
    uint32_t state = 90123u;
    std::vector<uint8_t> weightBytes;
    for (int sb = 0; sb < 2; ++sb)
    {
        appendFloat32(weightBytes, 0.03f + 0.005f * sb);
        appendRandomBytes(weightBytes, 256, state); // qs
        appendRandomBytes(weightBytes, 32, state);  // bsums - unused by the dequant kernel
    }
    expectGpuGenericMatchesCpuForGgmlType(15, kOutFeatures, kInFeatures, weightBytes);
}

// gpu_backend.cpp's dispatch() rebuilds a fresh BindGroup per real op every
// call (see numInputsFor()'s comment), unlike MpsBackend which merges
// consecutive GgmlQuantizedMatmul nodes into one shared command
// encoder/segment. There's no analogous merged-segment code path to
// specifically stress here, but this test (three independent
// ggmlQuantizedMatmul calls sharing one activation input, mirroring q/k/v)
// still verifies that three GgmlQuantizedMatmul nodes back-to-back in one
// graph each produce independently-correct output — i.e. no output-buffer or
// bind-group aliasing between them.
TEST(GpuGenericQuantizationOps, GgmlQuantizedMatmul_ThreeAdjacentNodesIndependentOutputs)
{
    constexpr int64_t kInFeatures = 256;
    constexpr int64_t kOutFeaturesQ = 2;
    constexpr int64_t kOutFeaturesK = 3;
    constexpr int64_t kOutFeaturesV = 4;

    auto makeWeights = [](int64_t outFeatures, float scaleBase) {
        std::vector<float> weightGguf(static_cast<size_t>(outFeatures * kInFeatures));
        for (size_t i = 0; i < weightGguf.size(); ++i)
            weightGguf[i] = static_cast<float>((i % 15) + 1) * scaleBase;
        return makeQ4KWeight(outFeatures, kInFeatures, weightGguf);
    };
    std::vector<uint8_t> weightQ = makeWeights(kOutFeaturesQ, 0.5f);
    std::vector<uint8_t> weightK = makeWeights(kOutFeaturesK, 0.3f);
    std::vector<uint8_t> weightV = makeWeights(kOutFeaturesV, 0.7f);

    std::vector<float> activationV(static_cast<size_t>(kInFeatures));
    for (size_t i = 0; i < activationV.size(); ++i)
        activationV[i] = static_cast<float>(static_cast<int>(i % 5) - 2);

    auto runThree = [&](std::shared_ptr<cnn::Context> context, std::vector<float> &outQ, std::vector<float> &outK,
                        std::vector<float> &outV) {
        cnn::GraphBuilder builder(context);
        auto activation = builder.input("activation", {cnn::DataType::Float32, {1, kInFeatures}});
        auto wQ = builder.constant({cnn::DataType::Int8, {static_cast<int64_t>(weightQ.size())}, false, false},
                                   weightQ.data(), weightQ.size());
        auto wK = builder.constant({cnn::DataType::Int8, {static_cast<int64_t>(weightK.size())}, false, false},
                                   weightK.data(), weightK.size());
        auto wV = builder.constant({cnn::DataType::Int8, {static_cast<int64_t>(weightV.size())}, false, false},
                                   weightV.data(), weightV.size());
        auto q = builder.ggmlQuantizedMatmul(activation, wQ, 12, {kInFeatures, kOutFeaturesQ});
        auto k = builder.ggmlQuantizedMatmul(activation, wK, 12, {kInFeatures, kOutFeaturesK});
        auto v = builder.ggmlQuantizedMatmul(activation, wV, 12, {kInFeatures, kOutFeaturesV});
        auto graph = builder.build({{"q", q}, {"k", k}, {"v", v}});

        auto tIn = context->createTensor({cnn::DataType::Float32, {1, kInFeatures}, false, true});
        auto tQ = context->createTensor({cnn::DataType::Float32, {1, kOutFeaturesQ}, true, false});
        auto tK = context->createTensor({cnn::DataType::Float32, {1, kOutFeaturesK}, true, false});
        auto tV = context->createTensor({cnn::DataType::Float32, {1, kOutFeaturesV}, true, false});
        tIn->write(activationV.data(), activationV.size() * sizeof(float));

        auto fence = context->dispatch(*graph, {{"activation", tIn}}, {{"q", tQ}, {"k", tK}, {"v", tV}});
        fence->wait();

        outQ.resize(kOutFeaturesQ);
        outK.resize(kOutFeaturesK);
        outV.resize(kOutFeaturesV);
        tQ->read(outQ.data(), outQ.size() * sizeof(float));
        tK->read(outK.data(), outK.size() * sizeof(float));
        tV->read(outV.data(), outV.size() * sizeof(float));
    };

    std::vector<float> expectedQ, expectedK, expectedV;
    expectedQ = refExactGgmlMatmul(12, weightQ, kInFeatures, kOutFeaturesQ, activationV, 1);
    expectedK = refExactGgmlMatmul(12, weightK, kInFeatures, kOutFeaturesK, activationV, 1);
    expectedV = refExactGgmlMatmul(12, weightV, kInFeatures, kOutFeaturesV, activationV, 1);

    std::vector<float> resultQ, resultK, resultV;
    runThree(makeGpuGenericContext(), resultQ, resultK, resultV);

    for (int64_t n = 0; n < kOutFeaturesQ; ++n)
        EXPECT_NEAR(resultQ[n], expectedQ[n], 1e-3f) << "q mismatch at n=" << n;
    for (int64_t n = 0; n < kOutFeaturesK; ++n)
        EXPECT_NEAR(resultK[n], expectedK[n], 1e-3f) << "k mismatch at n=" << n;
    for (int64_t n = 0; n < kOutFeaturesV; ++n)
        EXPECT_NEAR(resultV[n], expectedV[n], 1e-3f) << "v mismatch at n=" << n;
}

// gpu_backend.cpp's dispatch() splits a single GgmlQuantizedMatmul node's rows
// into multiple sub-dispatches (each its own command buffer) once
// rows*inFeatures*outFeatures exceeds kMaxGgmlQuantizedMatmulMacsPerDispatch
// (3e9) -- found necessary because a single large batched-prefill matmul
// dispatch was measured to trip macOS's GPU command-buffer watchdog on real
// hardware. This shape (rows=3200, inFeatures=outFeatures=1024) is chosen so
// rows*inFeatures*outFeatures ~= 3.36e9, just over the threshold, forcing
// exactly two sub-dispatch chunks (2861 + 339 rows) -- verifies the chunked
// output is numerically identical to the CPU backend's single-dispatch
// reference across the chunk boundary (row 2861), not just within one chunk.
TEST(GpuGenericQuantizationOps, GgmlQuantizedMatmul_LargeBatchCrossesMacDispatchBudget)
{
    constexpr int64_t kRows = 3200;
    constexpr int64_t kInFeatures = 1024;
    constexpr int64_t kOutFeatures = 1024;
    constexpr int64_t kBlockSize = 32;

    uint32_t state = 778899u;
    std::vector<uint8_t> weightBytes;
    for (int64_t b = 0; b < (kOutFeatures * kInFeatures) / kBlockSize; ++b)
    {
        appendHalf(weightBytes, 0.02f + 0.001f * static_cast<float>(b % 7));
        appendRandomBytes(weightBytes, kBlockSize, state);
    }

    std::vector<float> activationV(static_cast<size_t>(kRows * kInFeatures));
    for (size_t i = 0; i < activationV.size(); ++i)
        activationV[i] = (static_cast<float>(static_cast<int>(i % 11) - 5)) * 0.13f;

    auto run = [&](std::shared_ptr<cnn::Context> context, std::vector<float> &out) {
        cnn::GraphBuilder builder(context);
        auto activation = builder.input("activation", {cnn::DataType::Float32, {kRows, kInFeatures}});
        auto weight = builder.constant({cnn::DataType::Int8, {static_cast<int64_t>(weightBytes.size())}, false, false},
                                        weightBytes.data(), weightBytes.size());
        auto out_op = builder.ggmlQuantizedMatmul(activation, weight, 8, {kInFeatures, kOutFeatures});
        auto graph = builder.build({{"out", out_op}});

        auto tIn = context->createTensor({cnn::DataType::Float32, {kRows, kInFeatures}, false, true});
        auto tOut = context->createTensor({cnn::DataType::Float32, {kRows, kOutFeatures}, true, false});
        tIn->write(activationV.data(), activationV.size() * sizeof(float));

        auto fence = context->dispatch(*graph, {{"activation", tIn}}, {{"out", tOut}});
        fence->wait();

        out.resize(static_cast<size_t>(kRows * kOutFeatures));
        tOut->read(out.data(), out.size() * sizeof(float));
    };

    std::vector<float> expected;
    run(makeCpuContext(), expected);

    std::vector<float> result;
    run(makeGpuGenericContext(), result);

    ASSERT_EQ(result.size(), expected.size());
    // Check every row at the chunk boundary (2861) plus a spread of other rows,
    // rather than every one of the ~3.3M elements (would make the test slow for
    // no extra signal -- a chunking bug would corrupt whole rows near the
    // boundary, not isolated scattered elements).
    std::vector<int64_t> rowsToCheck = {0, 1, 1000, 2859, 2860, 2861, 2862, 2863, 3000, kRows - 1};
    for (int64_t row : rowsToCheck)
    {
        for (int64_t n = 0; n < kOutFeatures; ++n)
        {
            size_t idx = static_cast<size_t>(row * kOutFeatures + n);
            float tol = std::abs(expected[idx]) * 1e-3f + 1e-3f;
            EXPECT_NEAR(result[idx], expected[idx], tol) << "mismatch at row=" << row << " n=" << n;
        }
    }
}
