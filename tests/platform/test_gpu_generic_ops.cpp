

#include <cmath>
#include <fstream>
#include <vector>
#include <gtest/gtest.h>
#include <campello_nn/onnx_importer.hpp>
#include "../universal/test_helpers.hpp"

// Exercises DeviceType::GpuGeneric (src/gpu/gpu_backend.cpp) — the
// campello_gpu-based backend, available on every platform unlike the
// platform-native MpsOps/DirectMlOps tests this mirrors.

TEST(GpuGenericOps, Relu)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {4}});
    auto graph = builder.build({{"out", builder.relu(x)}});

    auto tx = context->createTensor({cnn::DataType::Float32, {4}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {4}, true, false});

    float xv[4] = {-2.f, -0.5f, 0.5f, 2.f};
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    float result[4];
    tout->read(result, sizeof(result));
    float expected[4] = {0, 0, 0.5f, 2.f};
    for (int i = 0; i < 4; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]);
}

TEST(GpuGenericOps, AddExactShape)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto a = builder.input("a", {cnn::DataType::Float32, {2, 2}});
    auto b = builder.input("b", {cnn::DataType::Float32, {2, 2}});
    auto graph = builder.build({{"out", builder.add(a, b)}});

    auto ta = context->createTensor({cnn::DataType::Float32, {2, 2}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {2, 2}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {2, 2}, true, false});

    float av[4] = {1, 2, 3, 4};
    float bv[4] = {10, 20, 30, 40};
    ta->write(av, sizeof(av));
    tb->write(bv, sizeof(bv));

    auto fence = context->dispatch(*graph, {{"a", ta}, {"b", tb}}, {{"out", tout}});
    fence->wait();

    float result[4];
    tout->read(result, sizeof(result));
    for (int i = 0; i < 4; i++)
        EXPECT_FLOAT_EQ(result[i], av[i] + bv[i]);
}

TEST(GpuGenericOps, MatMul)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto a = builder.input("a", {cnn::DataType::Float32, {2, 3}});
    auto b = builder.input("b", {cnn::DataType::Float32, {3, 2}});
    auto graph = builder.build({{"out", builder.matmul(a, b)}});

    auto ta = context->createTensor({cnn::DataType::Float32, {2, 3}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {3, 2}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {2, 2}, true, false});

    float av[6] = {1, 2, 3, 4, 5, 6};
    float bv[6] = {7, 8, 9, 10, 11, 12};
    ta->write(av, sizeof(av));
    tb->write(bv, sizeof(bv));

    auto fence = context->dispatch(*graph, {{"a", ta}, {"b", tb}}, {{"out", tout}});
    fence->wait();

    float result[4];
    tout->read(result, sizeof(result));
    // [1,2,3; 4,5,6] @ [7,8; 9,10; 11,12] = [58,64; 139,154]
    EXPECT_FLOAT_EQ(result[0], 58);
    EXPECT_FLOAT_EQ(result[1], 64);
    EXPECT_FLOAT_EQ(result[2], 139);
    EXPECT_FLOAT_EQ(result[3], 154);
}

TEST(GpuGenericOps, MatMulBatched)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    // batch=2, M=2, K=3, N=4
    auto a = builder.input("a", {cnn::DataType::Float32, {2, 2, 3}});
    auto b = builder.input("b", {cnn::DataType::Float32, {2, 3, 4}});
    auto graph = builder.build({{"out", builder.matmul(a, b)}});

    auto ta = context->createTensor({cnn::DataType::Float32, {2, 2, 3}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {2, 3, 4}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {2, 2, 4}, true, false});

    float av[12] = {
        1, 2, 3,
        4, 5, 6,
        // second batch: identity-ish scaled
        1, 0, 0,
        0, 1, 0};
    float bv[24] = {
        1, 0, 0, 1,
        0, 1, 0, 0,
        0, 0, 1, 0,
        // second batch
        7, 8, 9, 10,
        11, 12, 13, 14,
        15, 16, 17, 18};
    ta->write(av, sizeof(av));
    tb->write(bv, sizeof(bv));

    auto fence = context->dispatch(*graph, {{"a", ta}, {"b", tb}}, {{"out", tout}});
    fence->wait();

    float result[16];
    tout->read(result, sizeof(result));
    // batch 0: a[0] @ b[0]
    EXPECT_FLOAT_EQ(result[0], 1);
    EXPECT_FLOAT_EQ(result[1], 2);
    EXPECT_FLOAT_EQ(result[2], 3);
    EXPECT_FLOAT_EQ(result[3], 1);
    EXPECT_FLOAT_EQ(result[4], 4);
    EXPECT_FLOAT_EQ(result[5], 5);
    EXPECT_FLOAT_EQ(result[6], 6);
    EXPECT_FLOAT_EQ(result[7], 4);
    // batch 1: a[1] @ b[1]
    EXPECT_FLOAT_EQ(result[8], 7);
    EXPECT_FLOAT_EQ(result[9], 8);
    EXPECT_FLOAT_EQ(result[10], 9);
    EXPECT_FLOAT_EQ(result[11], 10);
    EXPECT_FLOAT_EQ(result[12], 11);
    EXPECT_FLOAT_EQ(result[13], 12);
    EXPECT_FLOAT_EQ(result[14], 13);
    EXPECT_FLOAT_EQ(result[15], 14);
}

TEST(GpuGenericOps, GqaMatMulNonTransposed)
{
    // Same case as CpuOps.GqaMatMulNonTransposed: batchA=4, batchB=2,
    // groupSize=2. Heads 0,1 share kv head 0 (identity); heads 2,3 share kv
    // head 1 (2x scale) -- verifies `b` is read via groupSize indexing, not
    // physically replicated.
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto a = builder.input("a", {cnn::DataType::Float32, {4, 1, 2}});
    auto b = builder.input("b", {cnn::DataType::Float32, {2, 2, 2}});
    auto graph = builder.build({{"out", builder.gqaMatMul(a, b, false)}});

    auto ta = context->createTensor({cnn::DataType::Float32, {4, 1, 2}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {2, 2, 2}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {4, 1, 2}, true, false});

    float av[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    float bv[8] = {1, 0, 0, 1, 2, 0, 0, 2};
    ta->write(av, sizeof(av));
    tb->write(bv, sizeof(bv));

    auto fence = context->dispatch(*graph, {{"a", ta}, {"b", tb}}, {{"out", tout}});
    fence->wait();

    float result[8];
    tout->read(result, sizeof(result));
    float expected[8] = {1, 2, 3, 4, 10, 12, 14, 16};
    for (int i = 0; i < 8; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]);
}

TEST(GpuGenericOps, GqaMatMulTransposed)
{
    // Same case as CpuOps.GqaMatMulTransposed -- the shape GQA attention
    // scores (q @ kCompact^T) actually needs.
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto a = builder.input("a", {cnn::DataType::Float32, {4, 1, 2}});
    auto b = builder.input("b", {cnn::DataType::Float32, {2, 2, 2}});
    auto graph = builder.build({{"out", builder.gqaMatMul(a, b, true)}});

    auto ta = context->createTensor({cnn::DataType::Float32, {4, 1, 2}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {2, 2, 2}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {4, 1, 2}, true, false});

    float av[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    float bv[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    ta->write(av, sizeof(av));
    tb->write(bv, sizeof(bv));

    auto fence = context->dispatch(*graph, {{"a", ta}, {"b", tb}}, {{"out", tout}});
    fence->wait();

    float result[8];
    tout->read(result, sizeof(result));
    float expected[8] = {5, 11, 11, 25, 61, 83, 83, 113};
    for (int i = 0; i < 8; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]);
}

// gqa_matmul.metal's cooperative reduction stride-loops each simdgroup lane
// over k (see its doc comment) -- the two tests above only use k=2, so every
// lane's loop runs at most once and can't catch a bug in the multi-iteration
// case. k=100 here is deliberately not a multiple of any real hardware
// threadExecutionWidth (8/16/32/64), so some lanes get one fewer loop
// iteration than others -- exactly the uneven-remainder case a reduction bug
// would hide in. n=37 (also not a round number) exercises one threadgroup per
// output column at a size close to real attention shapes without the cost of
// a full headDim=128/context-length dispatch.
TEST(GpuGenericOps, GqaMatMulLargeIrregularKMatchesCpu)
{
    constexpr int64_t batchA = 6, batchB = 2, m = 1, k = 100, n = 37;
    std::vector<float> av(static_cast<size_t>(batchA * m * k));
    for (size_t i = 0; i < av.size(); ++i)
        av[i] = std::sin(static_cast<float>(i) * 0.37f) * 3.0f;
    std::vector<float> bv(static_cast<size_t>(batchB * n * k));
    for (size_t i = 0; i < bv.size(); ++i)
        bv[i] = std::cos(static_cast<float>(i) * 0.19f) * 2.0f;

    auto run = [&](std::shared_ptr<cnn::Context> context) {
        cnn::GraphBuilder builder(context);
        auto a = builder.input("a", {cnn::DataType::Float32, {batchA, m, k}});
        auto b = builder.input("b", {cnn::DataType::Float32, {batchB, n, k}});
        auto graph = builder.build({{"out", builder.gqaMatMul(a, b, true)}});

        auto ta = context->createTensor({cnn::DataType::Float32, {batchA, m, k}, false, true});
        auto tb = context->createTensor({cnn::DataType::Float32, {batchB, n, k}, false, true});
        auto tout = context->createTensor({cnn::DataType::Float32, {batchA, m, n}, true, false});
        ta->write(av.data(), av.size() * sizeof(float));
        tb->write(bv.data(), bv.size() * sizeof(float));

        auto fence = context->dispatch(*graph, {{"a", ta}, {"b", tb}}, {{"out", tout}});
        fence->wait();

        std::vector<float> result(static_cast<size_t>(batchA * m * n));
        tout->read(result.data(), result.size() * sizeof(float));
        return result;
    };

    std::vector<float> expected = run(makeCpuContext());
    std::vector<float> actual = run(makeGpuGenericContext());
    ASSERT_EQ(expected.size(), actual.size());
    for (size_t i = 0; i < expected.size(); ++i)
        EXPECT_NEAR(actual[i], expected[i], std::abs(expected[i]) * 1e-4f + 1e-4f) << "mismatch at i=" << i;
}

TEST(GpuGenericOps, MulExactShape)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto a = builder.input("a", {cnn::DataType::Float32, {3}});
    auto b = builder.input("b", {cnn::DataType::Float32, {3}});
    auto graph = builder.build({{"out", builder.mul(a, b)}});

    auto ta = context->createTensor({cnn::DataType::Float32, {3}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {3}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {3}, true, false});

    float av[3] = {2, 3, 4};
    float bv[3] = {5, 6, 7};
    ta->write(av, sizeof(av));
    tb->write(bv, sizeof(bv));

    auto fence = context->dispatch(*graph, {{"a", ta}, {"b", tb}}, {{"out", tout}});
    fence->wait();

    float result[3];
    tout->read(result, sizeof(result));
    for (int i = 0; i < 3; i++)
        EXPECT_FLOAT_EQ(result[i], av[i] * bv[i]);
}

TEST(GpuGenericOps, Sigmoid)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {4}});
    auto graph = builder.build({{"out", builder.sigmoid(x)}});

    auto tx = context->createTensor({cnn::DataType::Float32, {4}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {4}, true, false});

    float xv[4] = {-2.f, -0.5f, 0.5f, 2.f};
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    float result[4];
    tout->read(result, sizeof(result));
    for (int i = 0; i < 4; i++)
    {
        float expected = 1.0f / (1.0f + std::exp(-xv[i]));
        EXPECT_NEAR(result[i], expected, 1e-3f);
    }
}

TEST(GpuGenericOps, Gelu)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {4}});
    auto graph = builder.build({{"out", builder.gelu(x)}});

    auto tx = context->createTensor({cnn::DataType::Float32, {4}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {4}, true, false});

    float xv[4] = {-2.f, -0.5f, 0.5f, 2.f};
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    float result[4];
    tout->read(result, sizeof(result));
    for (int i = 0; i < 4; i++)
    {
        // Reference uses libm's std::erf; the shader uses a polynomial
        // approximation (max error ~1.5e-7 — see gelu.comp's comment), hence
        // the tolerance rather than EXPECT_FLOAT_EQ.
        float expected = 0.5f * xv[i] * (1.0f + std::erf(xv[i] * 0.70710678118654752f));
        EXPECT_NEAR(result[i], expected, 1e-3f);
    }
}

TEST(GpuGenericOps, LayerNorm)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {1, 4}});
    auto scale = builder.input("scale", {cnn::DataType::Float32, {4}});
    auto bias = builder.input("bias", {cnn::DataType::Float32, {4}});
    auto graph = builder.build({{"out", builder.layerNorm(x, scale, bias, 1e-5f)}});

    auto tx = context->createTensor({cnn::DataType::Float32, {1, 4}, false, true});
    auto tscale = context->createTensor({cnn::DataType::Float32, {4}, false, true});
    auto tbias = context->createTensor({cnn::DataType::Float32, {4}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {1, 4}, true, false});

    float xv[4] = {1, 2, 3, 4};
    float scaleV[4] = {1, 1, 1, 1};
    float biasV[4] = {0, 0, 0, 0};
    tx->write(xv, sizeof(xv));
    tscale->write(scaleV, sizeof(scaleV));
    tbias->write(biasV, sizeof(biasV));

    auto fence = context->dispatch(*graph, {{"x", tx}, {"scale", tscale}, {"bias", tbias}}, {{"out", tout}});
    fence->wait();

    float result[4];
    tout->read(result, sizeof(result));

    float mean = 2.5f;
    float var = 1.25f; // mean of (x-mean)^2 for {1,2,3,4}
    float invStd = 1.0f / std::sqrt(var + 1e-5f);
    for (int i = 0; i < 4; i++)
        EXPECT_NEAR(result[i], (xv[i] - mean) * invStd, 1e-4f);
}

TEST(GpuGenericOps, RmsNorm)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {1, 4}});
    auto scale = builder.input("scale", {cnn::DataType::Float32, {4}});
    auto graph = builder.build({{"out", builder.rmsNorm(x, scale, 1e-5f)}});

    auto tx = context->createTensor({cnn::DataType::Float32, {1, 4}, false, true});
    auto tscale = context->createTensor({cnn::DataType::Float32, {4}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {1, 4}, true, false});

    float xv[4] = {1, 2, 3, 4};
    float scaleV[4] = {2, 1, 0.5f, 1};
    tx->write(xv, sizeof(xv));
    tscale->write(scaleV, sizeof(scaleV));

    auto fence = context->dispatch(*graph, {{"x", tx}, {"scale", tscale}}, {{"out", tout}});
    fence->wait();

    float result[4];
    tout->read(result, sizeof(result));

    float meanSquare = (1.f * 1.f + 2.f * 2.f + 3.f * 3.f + 4.f * 4.f) / 4.f;
    float invRms = 1.0f / std::sqrt(meanSquare + 1e-5f);
    for (int i = 0; i < 4; i++)
        EXPECT_NEAR(result[i], xv[i] * invRms * scaleV[i], 1e-4f);
}

// Same hazard-tracking rationale as ChainedReluThenAdd below, but exercising
// a different op pair (a row-reduction op feeding into an elementwise one).
TEST(GpuGenericOps, ChainedGeluThenAdd)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {4}});
    auto b = builder.input("b", {cnn::DataType::Float32, {4}});
    auto gelu = builder.gelu(x);
    auto graph = builder.build({{"out", builder.add(gelu, b)}});

    auto tx = context->createTensor({cnn::DataType::Float32, {4}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {4}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {4}, true, false});

    float xv[4] = {-2.f, -0.5f, 0.5f, 2.f};
    float bv[4] = {100.f, 100.f, 100.f, 100.f};
    tx->write(xv, sizeof(xv));
    tb->write(bv, sizeof(bv));

    auto fence = context->dispatch(*graph, {{"x", tx}, {"b", tb}}, {{"out", tout}});
    fence->wait();

    float result[4];
    tout->read(result, sizeof(result));
    for (int i = 0; i < 4; i++)
    {
        float gelu_i = 0.5f * xv[i] * (1.0f + std::erf(xv[i] * 0.70710678118654752f));
        EXPECT_NEAR(result[i], gelu_i + bv[i], 1e-3f);
    }
}

// Specifically exercises the open question recorded in TODO.md: does
// campello_gpu auto-track resource hazards between two dispatches in the same
// compute pass (WebGPU-style APIs are supposed to, but ComputePassEncoder
// exposes no explicit barrier call to confirm it)? A single-op test wouldn't
// catch a missing barrier between relu's write and add's read of the same
// buffer — this graph specifically chains them.
TEST(GpuGenericOps, ChainedReluThenAdd)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {4}});
    auto b = builder.input("b", {cnn::DataType::Float32, {4}});
    auto relu = builder.relu(x);
    auto graph = builder.build({{"out", builder.add(relu, b)}});

    auto tx = context->createTensor({cnn::DataType::Float32, {4}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {4}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {4}, true, false});

    float xv[4] = {-2.f, -0.5f, 0.5f, 2.f};
    float bv[4] = {100.f, 100.f, 100.f, 100.f};
    tx->write(xv, sizeof(xv));
    tb->write(bv, sizeof(bv));

    auto fence = context->dispatch(*graph, {{"x", tx}, {"b", tb}}, {{"out", tout}});
    fence->wait();

    float result[4];
    tout->read(result, sizeof(result));
    // relu(x) = {0, 0, 0.5, 2}; + b = {100, 100, 100.5, 102}
    float expected[4] = {100.f, 100.f, 100.5f, 102.f};
    for (int i = 0; i < 4; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]);
}

// Reshape is a zero-cost alias (see gpu_backend.cpp) — chains it into add()
// to confirm dispatch() resolves the aliased buffer correctly rather than
// just checking Reshape in isolation (which wouldn't catch a bad alias).
TEST(GpuGenericOps, ReshapeThenAdd)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {4}});
    auto b = builder.input("b", {cnn::DataType::Float32, {2, 2}});
    auto reshaped = builder.reshape(x, {2, 2});
    auto graph = builder.build({{"out", builder.add(reshaped, b)}});

    auto tx = context->createTensor({cnn::DataType::Float32, {4}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {2, 2}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {2, 2}, true, false});

    float xv[4] = {1, 2, 3, 4};
    float bv[4] = {10, 20, 30, 40};
    tx->write(xv, sizeof(xv));
    tb->write(bv, sizeof(bv));

    auto fence = context->dispatch(*graph, {{"x", tx}, {"b", tb}}, {{"out", tout}});
    fence->wait();

    float result[4];
    tout->read(result, sizeof(result));
    float expected[4] = {11, 22, 33, 44};
    for (int i = 0; i < 4; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]);
}

// Rank-3 permute (not just the rank-2 swap a naive implementation might get
// away with) — exercises the generic divisor/gatherStride decode in
// transpose.comp for every dim, not just one.
TEST(GpuGenericOps, TransposeRank3)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {2, 3, 4}});
    auto graph = builder.build({{"out", builder.transpose(x, {2, 0, 1})}});

    auto tx = context->createTensor({cnn::DataType::Float32, {2, 3, 4}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {4, 2, 3}, true, false});

    float xv[24];
    for (int i = 0; i < 24; i++)
        xv[i] = (float)i;
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    float result[24];
    tout->read(result, sizeof(result));
    // out[k, i, j] = x[i, j, k] for i in 0..2, j in 0..3, k in 0..4
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 3; j++)
            for (int k = 0; k < 4; k++)
                EXPECT_FLOAT_EQ(result[(k * 2 + i) * 3 + j], xv[(i * 3 + j) * 4 + k]);
}

// Slices both dimensions of a rank-2 tensor (not just a single-axis slice on
// a rank-1 tensor) to exercise the per-dim baseOffset/divisor/multiplier
// math in slice.comp for more than one dim at once.
TEST(GpuGenericOps, Slice2D)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {3, 4}});
    auto graph = builder.build({{"out", builder.slice(x, {1, 1}, {2, 2})}});

    auto tx = context->createTensor({cnn::DataType::Float32, {3, 4}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {2, 2}, true, false});

    float xv[12];
    for (int i = 0; i < 12; i++)
        xv[i] = (float)i;
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    float result[4];
    tout->read(result, sizeof(result));
    // x rows 1..2, cols 1..2: [[5,6],[9,10]]
    float expected[4] = {5, 6, 9, 10};
    for (int i = 0; i < 4; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]);
}

// Three inputs (not two) along axis 0, specifically to exercise
// CompiledNode::concatPieces' multi-dispatch loop beyond the trivial
// two-piece case.
TEST(GpuGenericOps, ConcatThreeInputs)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto a = builder.input("a", {cnn::DataType::Float32, {1, 2}});
    auto b = builder.input("b", {cnn::DataType::Float32, {2, 2}});
    auto c = builder.input("c", {cnn::DataType::Float32, {1, 2}});
    auto graph = builder.build({{"out", builder.concat({a, b, c}, 0)}});

    auto ta = context->createTensor({cnn::DataType::Float32, {1, 2}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {2, 2}, false, true});
    auto tc = context->createTensor({cnn::DataType::Float32, {1, 2}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {4, 2}, true, false});

    float av[2] = {1, 2};
    float bv[4] = {3, 4, 5, 6};
    float cv[2] = {7, 8};
    ta->write(av, sizeof(av));
    tb->write(bv, sizeof(bv));
    tc->write(cv, sizeof(cv));

    auto fence = context->dispatch(*graph, {{"a", ta}, {"b", tb}, {"c", tc}}, {{"out", tout}});
    fence->wait();

    float result[8];
    tout->read(result, sizeof(result));
    float expected[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    for (int i = 0; i < 8; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]);
}

TEST(GpuGenericOps, Gather)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto data = builder.input("data", {cnn::DataType::Float32, {4, 2}});
    auto indices = builder.input("indices", {cnn::DataType::Int32, {3}});
    auto graph = builder.build({{"out", builder.gather(data, indices, 0)}});

    auto tdata = context->createTensor({cnn::DataType::Float32, {4, 2}, false, true});
    auto tindices = context->createTensor({cnn::DataType::Int32, {3}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {3, 2}, true, false});

    float dataV[8] = {0, 0, 1, 1, 2, 2, 3, 3};
    int32_t idxV[3] = {2, 0, 3};
    tdata->write(dataV, sizeof(dataV));
    tindices->write(idxV, sizeof(idxV));

    auto fence = context->dispatch(*graph, {{"data", tdata}, {"indices", tindices}}, {{"out", tout}});
    fence->wait();

    float result[6];
    tout->read(result, sizeof(result));
    float expected[6] = {2, 2, 0, 0, 3, 3};
    for (int i = 0; i < 6; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]);
}

TEST(GpuGenericOps, GatherUint32Indices)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto data = builder.input("data", {cnn::DataType::Float32, {4, 2}});
    auto indices = builder.input("indices", {cnn::DataType::Uint32, {3}});
    auto graph = builder.build({{"out", builder.gather(data, indices, 0)}});

    auto tdata = context->createTensor({cnn::DataType::Float32, {4, 2}, false, true});
    auto tindices = context->createTensor({cnn::DataType::Uint32, {3}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {3, 2}, true, false});

    float dataV[8] = {0, 0, 1, 1, 2, 2, 3, 3};
    uint32_t idxV[3] = {2, 0, 3};
    tdata->write(dataV, sizeof(dataV));
    tindices->write(idxV, sizeof(idxV));

    auto fence = context->dispatch(*graph, {{"data", tdata}, {"indices", tindices}}, {{"out", tout}});
    fence->wait();

    float result[6];
    tout->read(result, sizeof(result));
    float expected[6] = {2, 2, 0, 0, 3, 3};
    for (int i = 0; i < 6; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]);
}

TEST(GpuGenericOps, Gemm)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto a = builder.input("a", {cnn::DataType::Float32, {2, 2}});
    auto b = builder.input("b", {cnn::DataType::Float32, {2, 2}});
    auto c = builder.input("c", {cnn::DataType::Float32, {2, 2}});
    auto graph = builder.build({{"out", builder.gemm(a, b, c, 2.0f, 0.5f)}});

    auto ta = context->createTensor({cnn::DataType::Float32, {2, 2}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {2, 2}, false, true});
    auto tc = context->createTensor({cnn::DataType::Float32, {2, 2}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {2, 2}, true, false});

    float av[4] = {1, 2, 3, 4};
    float bv[4] = {1, 0, 0, 1}; // identity
    float cv[4] = {10, 10, 10, 10};
    ta->write(av, sizeof(av));
    tb->write(bv, sizeof(bv));
    tc->write(cv, sizeof(cv));

    auto fence = context->dispatch(*graph, {{"a", ta}, {"b", tb}, {"c", tc}}, {{"out", tout}});
    fence->wait();

    float result[4];
    tout->read(result, sizeof(result));
    // alpha * (a @ I) + beta * c = 2*a + 0.5*10
    for (int i = 0; i < 4; i++)
        EXPECT_FLOAT_EQ(result[i], 2.0f * av[i] + 0.5f * cv[i]);
}

// C as a single row (cElems == N, broadcasting over every output row) — a
// different branch of gemm.comp's cv selection than the full-[M,N] case
// the previous test exercises.
TEST(GpuGenericOps, GemmBroadcastCRow)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto a = builder.input("a", {cnn::DataType::Float32, {2, 3}});
    auto b = builder.input("b", {cnn::DataType::Float32, {3, 2}});
    auto c = builder.input("c", {cnn::DataType::Float32, {2}});
    auto graph = builder.build({{"out", builder.gemm(a, b, c, 1.0f, 1.0f)}});

    auto ta = context->createTensor({cnn::DataType::Float32, {2, 3}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {3, 2}, false, true});
    auto tc = context->createTensor({cnn::DataType::Float32, {2}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {2, 2}, true, false});

    float av[6] = {1, 2, 3, 4, 5, 6};
    float bv[6] = {1, 0, 0, 1, 1, 1};
    float cv[2] = {100, 200};
    ta->write(av, sizeof(av));
    tb->write(bv, sizeof(bv));
    tc->write(cv, sizeof(cv));

    auto fence = context->dispatch(*graph, {{"a", ta}, {"b", tb}, {"c", tc}}, {{"out", tout}});
    fence->wait();

    float result[4];
    tout->read(result, sizeof(result));
    // a @ b: row0 = [1*1+2*0+3*1, 1*0+2*1+3*1] = [4, 5]; row1 = [4*1+5*0+6*1, 4*0+5*1+6*1] = [10, 11]
    float expected[4] = {4 + 100, 5 + 200, 10 + 100, 11 + 200};
    for (int i = 0; i < 4; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]);
}

TEST(GpuGenericOps, SoftmaxLastAxis)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {2, 3}});
    auto graph = builder.build({{"out", builder.softmax(x, -1)}});

    auto tx = context->createTensor({cnn::DataType::Float32, {2, 3}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {2, 3}, true, false});

    float xv[6] = {1, 2, 3, 1, 1, 1};
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    float result[6];
    tout->read(result, sizeof(result));

    for (int row = 0; row < 2; row++)
    {
        float sum = result[row * 3 + 0] + result[row * 3 + 1] + result[row * 3 + 2];
        EXPECT_NEAR(sum, 1.0f, 1e-5f);
    }
    EXPECT_NEAR(result[3], result[4], 1e-5f);
    EXPECT_NEAR(result[4], result[5], 1e-5f);
    EXPECT_LT(result[0], result[1]);
    EXPECT_LT(result[1], result[2]);
}

// Softmax over axis 0 (not the last dim) of a rank-3 tensor — specifically
// exercises softmax.comp's generic outer-decode (skipping a non-last
// dimension when unraveling the workgroup's row index), which a last-axis-
// only test like SoftmaxLastAxis above can't catch a bug in.
TEST(GpuGenericOps, SoftmaxNonLastAxis)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {2, 1, 3}});
    auto graph = builder.build({{"out", builder.softmax(x, 0)}});

    auto tx = context->createTensor({cnn::DataType::Float32, {2, 1, 3}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {2, 1, 3}, true, false});

    // x[0,0,:] = {1,2,3}, x[1,0,:] = {4,4,4} — softmax is taken over the
    // size-2 axis 0, independently for each of the 3 columns.
    float xv[6] = {1, 2, 3, 4, 4, 4};
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    float result[6];
    tout->read(result, sizeof(result));
    for (int col = 0; col < 3; col++)
    {
        float e0 = std::exp(xv[col] - std::max(xv[col], xv[3 + col]));
        float e1 = std::exp(xv[3 + col] - std::max(xv[col], xv[3 + col]));
        float expected0 = e0 / (e0 + e1);
        float expected1 = e1 / (e0 + e1);
        EXPECT_NEAR(result[col], expected0, 1e-5f);          // out[0, 0, col]
        EXPECT_NEAR(result[3 + col], expected1, 1e-5f);      // out[1, 0, col]
        EXPECT_NEAR(result[col] + result[3 + col], 1.0f, 1e-5f);
    }
}

TEST(GpuGenericOps, Conv2d)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {1, 1, 3, 3}});
    // OIHW: 1 output channel, 1 input channel, 2x2 kernel.
    float wv[4] = {1, 2, 3, 4};
    auto w = builder.constant({cnn::DataType::Float32, {1, 1, 2, 2}}, wv, sizeof(wv));
    cnn::Conv2dDescriptor desc;
    desc.strideX = 1;
    desc.strideY = 1;
    desc.dilationX = 1;
    desc.dilationY = 1;
    desc.paddingLeft = 0;
    desc.paddingRight = 0;
    desc.paddingTop = 0;
    desc.paddingBottom = 0;
    desc.groups = 1;
    auto graph = builder.build({{"out", builder.conv2d(x, w, desc)}});

    auto tx = context->createTensor({cnn::DataType::Float32, {1, 1, 3, 3}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {1, 1, 2, 2}, true, false});

    float xv[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    float result[4];
    tout->read(result, sizeof(result));
    // Hand-computed: see conv2d.comp comments for the coordinate math.
    EXPECT_FLOAT_EQ(result[0], 37.0f); // 1*1 + 2*2 + 4*3 + 5*4
    EXPECT_FLOAT_EQ(result[1], 47.0f); // 2*1 + 3*2 + 5*3 + 6*4
    EXPECT_FLOAT_EQ(result[2], 67.0f); // 4*1 + 5*2 + 7*3 + 8*4
    EXPECT_FLOAT_EQ(result[3], 77.0f); // 5*1 + 6*2 + 8*3 + 9*4
}

TEST(GpuGenericOps, MaxPool2d)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {1, 1, 4, 4}});
    cnn::Pool2dDescriptor desc;
    desc.kernelHeight = 2;
    desc.kernelWidth = 2;
    desc.strideX = 2;
    desc.strideY = 2;
    auto graph = builder.build({{"out", builder.maxPool2d(x, desc)}});

    auto tx = context->createTensor({cnn::DataType::Float32, {1, 1, 4, 4}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {1, 1, 2, 2}, true, false});

    float xv[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    float result[4];
    tout->read(result, sizeof(result));
    EXPECT_FLOAT_EQ(result[0], 6.0f);
    EXPECT_FLOAT_EQ(result[1], 8.0f);
    EXPECT_FLOAT_EQ(result[2], 14.0f);
    EXPECT_FLOAT_EQ(result[3], 16.0f);
}

TEST(GpuGenericOps, AvgPool2d)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {1, 1, 4, 4}});
    cnn::Pool2dDescriptor desc;
    desc.kernelHeight = 2;
    desc.kernelWidth = 2;
    desc.strideX = 2;
    desc.strideY = 2;
    auto graph = builder.build({{"out", builder.avgPool2d(x, desc)}});

    auto tx = context->createTensor({cnn::DataType::Float32, {1, 1, 4, 4}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {1, 1, 2, 2}, true, false});

    float xv[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    float result[4];
    tout->read(result, sizeof(result));
    EXPECT_FLOAT_EQ(result[0], 3.5f);
    EXPECT_FLOAT_EQ(result[1], 5.5f);
    EXPECT_FLOAT_EQ(result[2], 11.5f);
    EXPECT_FLOAT_EQ(result[3], 13.5f);
}

TEST(GpuGenericOps, ResizeBilinearAlignCorners)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {1, 1, 2, 2}});
    cnn::ResizeDescriptor desc;
    desc.outputHeight = 3;
    desc.outputWidth = 3;
    desc.mode = cnn::ResizeMode::Bilinear;
    desc.alignCorners = true;
    auto graph = builder.build({{"out", builder.resize(x, desc)}});

    auto tx = context->createTensor({cnn::DataType::Float32, {1, 1, 2, 2}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {1, 1, 3, 3}, true, false});

    float xv[4] = {1, 2, 3, 4};
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    float result[9];
    tout->read(result, sizeof(result));
    EXPECT_FLOAT_EQ(result[0], 1.0f);
    EXPECT_FLOAT_EQ(result[1], 1.5f);
    EXPECT_FLOAT_EQ(result[2], 2.0f);
    EXPECT_FLOAT_EQ(result[3], 2.0f);
    EXPECT_FLOAT_EQ(result[4], 2.5f);
    EXPECT_FLOAT_EQ(result[5], 3.0f);
    EXPECT_FLOAT_EQ(result[6], 3.0f);
    EXPECT_FLOAT_EQ(result[7], 3.5f);
    EXPECT_FLOAT_EQ(result[8], 4.0f);
}

TEST(GpuGenericOps, BatchNorm)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {1, 2, 2, 2}});
    float meanV[2] = {2.5f, 6.5f};
    float varV[2] = {1.25f, 1.25f};
    float scaleV[2] = {1.0f, 1.0f};
    float biasV[2] = {0.0f, 0.0f};
    auto mean = builder.constant({cnn::DataType::Float32, {2}}, meanV, sizeof(meanV));
    auto var = builder.constant({cnn::DataType::Float32, {2}}, varV, sizeof(varV));
    auto scale = builder.constant({cnn::DataType::Float32, {2}}, scaleV, sizeof(scaleV));
    auto bias = builder.constant({cnn::DataType::Float32, {2}}, biasV, sizeof(biasV));
    auto graph = builder.build({{"out", builder.batchNorm(x, mean, var, scale, bias, 1e-5f)}});

    auto tx = context->createTensor({cnn::DataType::Float32, {1, 2, 2, 2}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {1, 2, 2, 2}, true, false});

    float xv[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    float result[8];
    tout->read(result, sizeof(result));
    float invStd = 1.0f / std::sqrt(1.25f + 1e-5f);
    for (int c = 0; c < 2; c++)
    {
        float expected[4] = {-1.5f * invStd, -0.5f * invStd, 0.5f * invStd, 1.5f * invStd};
        for (int i = 0; i < 4; i++)
            EXPECT_NEAR(result[c * 4 + i], expected[i], 1e-4f);
    }
}

// Constants share one buffer, each at its own offset. The fused Conv2d + bias +
// Relu dispatch binds the bias itself, and read the start of that buffer (here
// `first`) instead.
TEST(GpuGenericOps, FusedConvBiasReluReadsItsOwnBias)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {1, 1, 2, 2}});
    float firstV[2] = {100, 200};
    auto first = builder.constant({cnn::DataType::Float32, {1, 2, 1, 1}}, firstV, sizeof(firstV));
    float wv[2] = {1, 2};
    auto w = builder.constant({cnn::DataType::Float32, {2, 1, 1, 1}}, wv, sizeof(wv));
    float biasV[2] = {-2, 3};
    auto bias = builder.reshape(builder.constant({cnn::DataType::Float32, {2}}, biasV, sizeof(biasV)), {1, 2, 1, 1});
    auto y = builder.relu(builder.add(builder.conv2d(x, w, cnn::Conv2dDescriptor{}), bias));
    auto graph = builder.build({{"out", builder.add(y, first)}});

    auto tx = context->createTensor({cnn::DataType::Float32, {1, 1, 2, 2}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {1, 2, 2, 2}, true, false});
    float xv[4] = {1, 2, 3, 4};
    tx->write(xv, sizeof(xv));
    context->dispatch(*graph, {{"x", tx}}, {{"out", tout}})->wait();

    float result[8];
    tout->read(result, sizeof(result));
    float expected[8] = {100, 100, 101, 102, 205, 207, 209, 211};
    for (int i = 0; i < 8; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]) << i;
}

// Folding BatchNorm into the convolution reads the constants' bytes, which are
// dropped once uploaded: both orders of creating them must work.
TEST(GpuGenericOps, FusedConvBatchNormRelu)
{
    for (bool normFirst : {false, true})
    {
        auto context = makeGpuGenericContext();
        cnn::GraphBuilder builder(context);
        auto x = builder.input("x", {cnn::DataType::Float32, {1, 1, 2, 2}});
        float wv[2] = {1, 2}, meanV[2] = {2, 4}, varV[2] = {4, 16}, scaleV[2] = {2, 4}, biasV[2] = {0.5f, 1};
        auto weights = [&] { return builder.constant({cnn::DataType::Float32, {2, 1, 1, 1}}, wv, sizeof(wv)); };
        auto perChannel = [&](const float *v) { return builder.constant({cnn::DataType::Float32, {2}}, v, 2 * sizeof(float)); };

        cnn::Operand y;
        if (normFirst)
        {
            auto mean = perChannel(meanV), var = perChannel(varV), scale = perChannel(scaleV), bias = perChannel(biasV);
            y = builder.batchNorm(builder.conv2d(x, weights(), cnn::Conv2dDescriptor{}), mean, var, scale, bias, 0.f);
        }
        else
        {
            auto conv = builder.conv2d(x, weights(), cnn::Conv2dDescriptor{});
            auto mean = perChannel(meanV), var = perChannel(varV), scale = perChannel(scaleV), bias = perChannel(biasV);
            y = builder.batchNorm(conv, mean, var, scale, bias, 0.f);
        }
        auto graph = builder.build({{"out", builder.relu(y)}});

        auto tx = context->createTensor({cnn::DataType::Float32, {1, 1, 2, 2}, false, true});
        auto tout = context->createTensor({cnn::DataType::Float32, {1, 2, 2, 2}, true, false});
        float xv[4] = {1, 2, 3, 4};
        tx->write(xv, sizeof(xv));
        context->dispatch(*graph, {{"x", tx}}, {{"out", tout}})->wait();

        float result[8];
        tout->read(result, sizeof(result));
        // (x * w - mean) / sqrt(var) * scale + bias, then relu.
        float expected[8] = {0, 0.5f, 1.5f, 2.5f, 0, 1, 3, 5};
        for (int i = 0; i < 8; i++)
            EXPECT_NEAR(result[i], expected[i], 1e-5f) << "normFirst=" << normFirst << " i=" << i;
    }
}

TEST(GpuGenericOps, InstanceNorm)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {1, 2, 2, 2}});
    float scaleV[2] = {2.0f, 3.0f};
    float biasV[2] = {10.0f, 100.0f};
    auto scale = builder.constant({cnn::DataType::Float32, {2}}, scaleV, sizeof(scaleV));
    auto bias = builder.constant({cnn::DataType::Float32, {2}}, biasV, sizeof(biasV));
    auto graph = builder.build({{"out", builder.instanceNorm(x, scale, bias, 1e-5f)}});

    auto tx = context->createTensor({cnn::DataType::Float32, {1, 2, 2, 2}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {1, 2, 2, 2}, true, false});

    float xv[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    float result[8];
    tout->read(result, sizeof(result));
    float invStd = 1.0f / std::sqrt(1.25f + 1e-5f);
    // Channel 0: scale=2, bias=10.
    EXPECT_NEAR(result[0], -1.5f * invStd * 2.0f + 10.0f, 1e-4f);
    EXPECT_NEAR(result[1], -0.5f * invStd * 2.0f + 10.0f, 1e-4f);
    EXPECT_NEAR(result[2], 0.5f * invStd * 2.0f + 10.0f, 1e-4f);
    EXPECT_NEAR(result[3], 1.5f * invStd * 2.0f + 10.0f, 1e-4f);
    // Channel 1: scale=3, bias=100.
    EXPECT_NEAR(result[4], -1.5f * invStd * 3.0f + 100.0f, 1e-4f);
    EXPECT_NEAR(result[5], -0.5f * invStd * 3.0f + 100.0f, 1e-4f);
    EXPECT_NEAR(result[6], 0.5f * invStd * 3.0f + 100.0f, 1e-4f);
    EXPECT_NEAR(result[7], 1.5f * invStd * 3.0f + 100.0f, 1e-4f);
}

TEST(GpuGenericOps, QuantizeLinear)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {5}});
    auto graph = builder.build({{"out", builder.quantizeLinear(x, 0.5f, 0)}});

    auto tx = context->createTensor({cnn::DataType::Float32, {5}, false, true});
    auto tout = context->createTensor({cnn::DataType::Int8, {5}, true, false});

    float xv[5] = {0.0f, 0.5f, 1.0f, -0.5f, 0.9f};
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    int8_t result[5];
    tout->read(result, sizeof(result));
    // round(x / 0.5): 0, 1, 2, -1, 2 (0.9/0.5=1.8 -> round=2)
    EXPECT_EQ(result[0], 0);
    EXPECT_EQ(result[1], 1);
    EXPECT_EQ(result[2], 2);
    EXPECT_EQ(result[3], -1);
    EXPECT_EQ(result[4], 2);
}

TEST(GpuGenericOps, DequantizeLinear)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Int8, {5}});
    auto graph = builder.build({{"out", builder.dequantizeLinear(x, 0.5f, 0)}});

    auto tx = context->createTensor({cnn::DataType::Int8, {5}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {5}, true, false});

    int8_t xv[5] = {0, 1, 2, -1, 2};
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    float result[5];
    tout->read(result, sizeof(result));
    EXPECT_FLOAT_EQ(result[0], 0.0f);
    EXPECT_FLOAT_EQ(result[1], 0.5f);
    EXPECT_FLOAT_EQ(result[2], 1.0f);
    EXPECT_FLOAT_EQ(result[3], -0.5f);
    EXPECT_FLOAT_EQ(result[4], 1.0f);
}

TEST(GpuGenericOps, QuantizeDequantizeRoundTrip)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {5}});
    auto q = builder.quantizeLinear(x, 0.5f, 0);
    auto graph = builder.build({{"out", builder.dequantizeLinear(q, 0.5f, 0)}});

    auto tx = context->createTensor({cnn::DataType::Float32, {5}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {5}, true, false});

    float xv[5] = {0.0f, 0.5f, 1.0f, -0.5f, 0.9f};
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    float result[5];
    tout->read(result, sizeof(result));
    // Rounding error only: each value was quantized then dequantized.
    EXPECT_FLOAT_EQ(result[0], 0.0f);
    EXPECT_FLOAT_EQ(result[1], 0.5f);
    EXPECT_FLOAT_EQ(result[2], 1.0f);
    EXPECT_FLOAT_EQ(result[3], -0.5f);
    EXPECT_FLOAT_EQ(result[4], 1.0f); // 0.9 rounds to 2 -> 1.0
}

TEST(GpuGenericOps, AddBroadcast)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto a = builder.input("a", {cnn::DataType::Float32, {3, 4}});
    auto b = builder.input("b", {cnn::DataType::Float32, {4}});
    auto graph = builder.build({{"out", builder.add(a, b)}});

    auto ta = context->createTensor({cnn::DataType::Float32, {3, 4}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {4}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {3, 4}, true, false});

    float av[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    float bv[4] = {10, 20, 30, 40};
    ta->write(av, sizeof(av));
    tb->write(bv, sizeof(bv));

    auto fence = context->dispatch(*graph, {{"a", ta}, {"b", tb}}, {{"out", tout}});
    fence->wait();

    float result[12];
    tout->read(result, sizeof(result));
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 4; c++)
            EXPECT_FLOAT_EQ(result[r * 4 + c], av[r * 4 + c] + bv[c]);
}

TEST(GpuGenericOps, MulBroadcast)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto a = builder.input("a", {cnn::DataType::Float32, {2, 3, 1}});
    auto b = builder.input("b", {cnn::DataType::Float32, {3, 4}});
    auto graph = builder.build({{"out", builder.mul(a, b)}});

    auto ta = context->createTensor({cnn::DataType::Float32, {2, 3, 1}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {3, 4}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {2, 3, 4}, true, false});

    float av[6] = {1, 2, 3, 4, 5, 6};
    float bv[12] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    ta->write(av, sizeof(av));
    tb->write(bv, sizeof(bv));

    auto fence = context->dispatch(*graph, {{"a", ta}, {"b", tb}}, {{"out", tout}});
    fence->wait();

    float result[24];
    tout->read(result, sizeof(result));
    for (int n = 0; n < 2; n++)
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 4; c++)
            {
                float aVal = av[n * 3 + r];
                float bVal = bv[r * 4 + c];
                EXPECT_FLOAT_EQ(result[(n * 3 + r) * 4 + c], aVal * bVal);
            }
}

TEST(GpuGenericOps, QuantizedMatmul)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    // activation: 1x3, weight: 3x2 (int8), scale=0.5, zeroPoint=0.
    auto a = builder.input("a", {cnn::DataType::Float32, {1, 3}});
    int8_t wv[6] = {1, 0, 0, 1, 1, 1}; // dequantized: 0.5*I plus third row all 0.5
    auto w = builder.constant({cnn::DataType::Int8, {3, 2}}, wv, sizeof(wv));
    auto graph = builder.build({{"out", builder.quantizedMatmul(a, w, 0.5f, 0)}});

    auto ta = context->createTensor({cnn::DataType::Float32, {1, 3}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {1, 2}, true, false});

    float av[3] = {2.0f, 3.0f, 4.0f};
    ta->write(av, sizeof(av));

    auto fence = context->dispatch(*graph, {{"a", ta}}, {{"out", tout}});
    fence->wait();

    float result[2];
    tout->read(result, sizeof(result));
    // dequantized weight = [[0.5,0],[0,0.5],[0.5,0.5]]
    // out[0] = 2*0.5 + 3*0 + 4*0.5 = 1 + 2 = 3
    // out[1] = 2*0 + 3*0.5 + 4*0.5 = 1.5 + 2 = 3.5
    EXPECT_FLOAT_EQ(result[0], 3.0f);
    EXPECT_FLOAT_EQ(result[1], 3.5f);
}

TEST(GpuGenericOnnx, ImportConvAddRelu)
{
    auto context = makeGpuGenericContext();
    std::string path = std::string(CAMPELLO_NN_TEST_FIXTURES_DIR) + "/conv_add_relu.onnx";
    auto result = cnn::importOnnxFromFile(context, path);

    ASSERT_EQ(result.inputs.size(), 1u);
    ASSERT_EQ(result.outputs.size(), 1u);
    ASSERT_TRUE(result.inputs.count("x"));
    ASSERT_TRUE(result.outputs.count("out"));

    std::vector<int64_t> expectedInShape = {1, 1, 4, 4};
    std::vector<int64_t> expectedOutShape = {1, 1, 3, 3};
    EXPECT_EQ(result.inputs["x"].shape, expectedInShape);
    EXPECT_EQ(result.inputs["x"].dataType, cnn::DataType::Float32);
    EXPECT_EQ(result.outputs["out"].shape, expectedOutShape);

    auto tx = context->createTensor({cnn::DataType::Float32, {1, 1, 4, 4}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {1, 1, 3, 3}, true, false});

    float xv[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*result.graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    float out[9];
    tout->read(out, sizeof(out));
    float expected[9] = {107, 109, 111, 115, 117, 119, 123, 125, 127};
    for (int i = 0; i < 9; i++)
        EXPECT_FLOAT_EQ(out[i], expected[i]);
}

// GpuBackend::dispatch() splits real-model-sized graphs into multiple command
// buffers, each submitted and waited on independently (see its
// kNodesPerCommandBufferChunk doc comment) -- a fix for GPU-watchdog timeouts
// on very long single command buffers. Every other test in this file builds
// graphs far smaller than the chunk threshold, so none of them actually
// exercise the split itself. This one chains enough nodes to cross several
// chunk boundaries and checks the result is still exactly correct end to end
// -- i.e. that splitting doesn't drop, reorder, or desynchronize any node's
// output relative to a later chunk that depends on it.
TEST(GpuGenericOps, ManyChainedNodesCrossesCommandBufferChunkBoundary)
{
    auto context = makeGpuGenericContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {1}});

    constexpr int kChainLength = 700; // several times the 300-node chunk size
    float one = 1.0f;
    cnn::Operand cur = x;
    for (int i = 0; i < kChainLength; ++i)
    {
        auto constOne = builder.constant({cnn::DataType::Float32, {1}, false, false}, &one, sizeof(one));
        cur = builder.add(cur, constOne);
    }
    auto graph = builder.build({{"out", cur}});

    auto tx = context->createTensor({cnn::DataType::Float32, {1}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {1}, true, false});
    float xv = 0.0f;
    tx->write(&xv, sizeof(xv));

    auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    float result = 0.0f;
    tout->read(&result, sizeof(result));
    EXPECT_FLOAT_EQ(result, static_cast<float>(kChainLength));
}

// GraphBuilder::constant()'s sharedKey lets Constant nodes reuse a single GPU
// buffer across every graph compiled against the same Context (see that
// method's doc comment) -- this is what lets a batched-prefill graph share
// llama's weights with an already-resident decode graph instead of doubling
// GPU weight memory. These tests prove reuse actually happens (not just that
// the numeric output stays correct, which wouldn't catch "always allocates
// fresh") by checking Context::debugGpuBufferCount() deltas: a shared
// Constant should cost the second graph zero extra buffers, while an
// unshared one still costs exactly one (its own consolidated-constant chunk).
TEST(GpuGenericOps, SharedKeyReusesBufferAcrossGraphs)
{
    auto context = makeGpuGenericContext();
    float wv[4] = {1.f, 2.f, 3.f, 4.f};

    cnn::GraphBuilder builderA(context);
    auto xa = builderA.input("x", {cnn::DataType::Float32, {4}});
    auto wa = builderA.constant({cnn::DataType::Float32, {4}, false, false}, wv, sizeof(wv), "shared_w");
    auto graphA = builderA.build({{"out", builderA.add(xa, wa)}});
    uint32_t countAfterA = context->debugGpuBufferCount();

    // Graph B reuses the same sharedKey with byte-identical size/dtype -- should
    // bind straight to A's already-uploaded buffer instead of uploading a second
    // copy, so building it should only cost its own Add node's output+params
    // buffers (2), not a 3rd buffer for the constant.
    cnn::GraphBuilder builderB(context);
    auto xb = builderB.input("x", {cnn::DataType::Float32, {4}});
    auto wb = builderB.constant({cnn::DataType::Float32, {4}, false, false}, wv, sizeof(wv), "shared_w");
    auto graphB = builderB.build({{"out", builderB.add(xb, wb)}});
    uint32_t countAfterB = context->debugGpuBufferCount();
    EXPECT_EQ(countAfterB - countAfterA, 2u) << "sharedKey reuse should add only the new graph's own "
                                                 "output+params buffers, not another constant buffer";

    // Graph C uses a *different* key for an identical constant -- this should
    // NOT be treated as shared, proving the metric above is actually sensitive
    // to sharing (not just coincidentally matching).
    cnn::GraphBuilder builderC(context);
    auto xc = builderC.input("x", {cnn::DataType::Float32, {4}});
    auto wc = builderC.constant({cnn::DataType::Float32, {4}, false, false}, wv, sizeof(wv), "not_shared_w");
    auto graphC = builderC.build({{"out", builderC.add(xc, wc)}});
    uint32_t countAfterC = context->debugGpuBufferCount();
    EXPECT_EQ(countAfterC - countAfterB, 3u) << "a distinct key should allocate its own constant buffer "
                                                 "plus its Add node's output+params buffers";

    // Correctness: every graph should still dispatch to the right numeric result.
    auto tx = context->createTensor({cnn::DataType::Float32, {4}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {4}, true, false});
    float xv[4] = {10.f, 20.f, 30.f, 40.f};
    tx->write(xv, sizeof(xv));

    for (auto *graph : {graphA.get(), graphB.get(), graphC.get()})
    {
        auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
        fence->wait();
        float result[4];
        tout->read(result, sizeof(result));
        for (int i = 0; i < 4; i++)
            EXPECT_FLOAT_EQ(result[i], xv[i] + wv[i]);
    }
}

TEST(GpuGenericOps, SharedKeyMismatchedSizeThrows)
{
    auto context = makeGpuGenericContext();
    float wv4[4] = {1.f, 2.f, 3.f, 4.f};
    float wv8[8] = {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f};

    cnn::GraphBuilder builderA(context);
    auto xa = builderA.input("x", {cnn::DataType::Float32, {4}});
    auto wa = builderA.constant({cnn::DataType::Float32, {4}, false, false}, wv4, sizeof(wv4), "mismatched_key");
    builderA.build({{"out", builderA.add(xa, wa)}});

    // Same key, different size -- must throw at compile time rather than
    // silently binding graph B's Add node to a wrong-shaped shared buffer.
    cnn::GraphBuilder builderB(context);
    auto xb = builderB.input("x", {cnn::DataType::Float32, {8}});
    auto wb = builderB.constant({cnn::DataType::Float32, {8}, false, false}, wv8, sizeof(wv8), "mismatched_key");
    EXPECT_THROW(builderB.build({{"out", builderB.add(xb, wb)}}), std::runtime_error);
}

// A graph keeps its bind groups, so the GPU must too, whatever else is dispatched in between.
TEST(GpuGenericOps, GraphDispatchedAgainAfterOthers)
{
    auto context = makeGpuGenericContext();
    struct Case
    {
        std::shared_ptr<cnn::Graph> graph;
        std::shared_ptr<cnn::Tensor> in, out;
        float add;
    };
    std::vector<Case> cases;
    float start = 0; // another input each time, or an old result would look right
    auto check = [&](const Case &c)
    {
        start += 1;
        float xv[4] = {start, start + 1, start + 2, start + 3};
        c.in->write(xv, sizeof(xv));
        context->dispatch(*c.graph, {{"x", c.in}}, {{"out", c.out}})->wait();
        float result[4];
        c.out->read(result, sizeof(result));
        for (int i = 0; i < 4; i++)
            ASSERT_EQ(result[i], start + i + c.add) << "graph that adds " << c.add << ", of " << cases.size();
    };
    for (int n = 0; n < 12; n++)
    {
        cnn::GraphBuilder builder(context);
        auto x = builder.input("x", {cnn::DataType::Float32, {4}});
        float add = 1000.f * (n + 1);
        float wv[4] = {add, add, add, add};
        auto w = builder.constant({cnn::DataType::Float32, {4}, false, false}, wv, sizeof(wv));
        Case c{builder.build({{"out", builder.add(x, w)}}),
               context->createTensor({cnn::DataType::Float32, {4}, false, true}),
               context->createTensor({cnn::DataType::Float32, {4}, true, false}), add};
        cases.push_back(c);
        for (const Case &each : cases)
            check(each);
    }
}

// More multiply-adds than fit in one command buffer, which Vulkan divides: rows of one
// matrix, or several of a batch.
TEST(GpuGenericOps, MatMulLargerThanACommandBuffer)
{
    auto context = makeGpuGenericContext();
    const int64_t k = 1000, n = 1003;
    for (const auto &[batch, m] : {std::pair<int64_t, int64_t>{1, 1030}, {9, 130}})
    {
        cnn::GraphBuilder builder(context);
        auto a = builder.input("a", {cnn::DataType::Float32, {batch, m, k}});
        auto b = builder.input("b", {cnn::DataType::Float32, {batch, k, n}});
        auto graph = builder.build({{"out", builder.matmul(a, b)}});

        // Each row of a picks one of b.
        std::vector<float> av(batch * m * k), bv(batch * k * n), result(batch * m * n);
        auto picked = [&](int64_t at, int64_t row) { return (row * 7 + at) % k; };
        for (int64_t at = 0; at < batch; at++)
            for (int64_t row = 0; row < m; row++)
                av[(at * m + row) * k + picked(at, row)] = 1.f;
        for (size_t i = 0; i < bv.size(); i++)
            bv[i] = (float)(i % 1000003);

        auto ta = context->createTensor({cnn::DataType::Float32, {batch, m, k}, false, true});
        auto tb = context->createTensor({cnn::DataType::Float32, {batch, k, n}, false, true});
        auto tout = context->createTensor({cnn::DataType::Float32, {batch, m, n}, true, false});
        ta->write(av.data(), av.size() * sizeof(float));
        tb->write(bv.data(), bv.size() * sizeof(float));
        context->dispatch(*graph, {{"a", ta}, {"b", tb}}, {{"out", tout}})->wait();
        tout->read(result.data(), result.size() * sizeof(float));
        for (int64_t at = 0; at < batch; at++)
            for (int64_t row = 0; row < m; row++)
                for (int64_t col = 0; col < n; col++)
                    ASSERT_EQ(result[(at * m + row) * n + col], bv[(at * k + picked(at, row)) * n + col])
                        << "batch " << at << " row " << row << " column " << col;
    }
}
