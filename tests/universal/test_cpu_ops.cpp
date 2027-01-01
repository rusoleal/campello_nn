#include <cmath>
#include <gtest/gtest.h>
#include "test_helpers.hpp"

TEST(CpuOps, Add)
{
    auto context = makeCpuContext();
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

TEST(CpuOps, Mul)
{
    auto context = makeCpuContext();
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

TEST(CpuOps, AddBroadcastRowVector)
{
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto a = builder.input("a", {cnn::DataType::Float32, {2, 3}});
    auto b = builder.input("b", {cnn::DataType::Float32, {3}});
    auto graph = builder.build({{"out", builder.add(a, b)}});

    auto ta = context->createTensor({cnn::DataType::Float32, {2, 3}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {3}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {2, 3}, true, false});

    float av[6] = {1, 2, 3, 4, 5, 6};
    float bv[3] = {10, 20, 30};
    ta->write(av, sizeof(av));
    tb->write(bv, sizeof(bv));

    auto fence = context->dispatch(*graph, {{"a", ta}, {"b", tb}}, {{"out", tout}});
    fence->wait();

    float result[6];
    tout->read(result, sizeof(result));
    float expected[6] = {11, 22, 33, 14, 25, 36};
    for (int i = 0; i < 6; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]);
}

TEST(CpuOps, MulBroadcastColumnVector)
{
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto a = builder.input("a", {cnn::DataType::Float32, {2, 3}});
    auto b = builder.input("b", {cnn::DataType::Float32, {2, 1}});
    auto graph = builder.build({{"out", builder.mul(a, b)}});

    auto ta = context->createTensor({cnn::DataType::Float32, {2, 3}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {2, 1}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {2, 3}, true, false});

    float av[6] = {1, 2, 3, 4, 5, 6};
    float bv[2] = {2, 3};
    ta->write(av, sizeof(av));
    tb->write(bv, sizeof(bv));

    auto fence = context->dispatch(*graph, {{"a", ta}, {"b", tb}}, {{"out", tout}});
    fence->wait();

    float result[6];
    tout->read(result, sizeof(result));
    float expected[6] = {2, 4, 6, 12, 15, 18};
    for (int i = 0; i < 6; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]);
}

TEST(CpuOps, MulBroadcastScalarAgainstRank3)
{
    // Matches campello_llm's llama_architecture.cpp attention-scaling pattern:
    // mul(scores, attnScale) where attnScale is a rank-1, single-element
    // constant broadcast against a full rank-3 attention-scores tensor.
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto a = builder.input("a", {cnn::DataType::Float32, {2, 3, 4}});
    auto b = builder.input("b", {cnn::DataType::Float32, {1}});
    auto graph = builder.build({{"out", builder.mul(a, b)}});

    auto ta = context->createTensor({cnn::DataType::Float32, {2, 3, 4}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {1}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {2, 3, 4}, true, false});

    std::vector<float> av(24);
    for (int i = 0; i < 24; i++)
        av[i] = static_cast<float>(i + 1);
    float bv[1] = {0.5f};
    ta->write(av.data(), av.size() * sizeof(float));
    tb->write(bv, sizeof(bv));

    auto fence = context->dispatch(*graph, {{"a", ta}, {"b", tb}}, {{"out", tout}});
    fence->wait();

    float result[24];
    tout->read(result, sizeof(result));
    for (int i = 0; i < 24; i++)
        EXPECT_FLOAT_EQ(result[i], av[static_cast<size_t>(i)] * 0.5f) << "index " << i;
}

TEST(CpuOps, Gelu)
{
    auto context = makeCpuContext();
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
        float expected = 0.5f * xv[i] * (1.0f + std::erf(xv[i] * 0.70710678118654752f));
        EXPECT_NEAR(result[i], expected, 1e-5f);
    }
}

TEST(CpuOps, Relu)
{
    auto context = makeCpuContext();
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

TEST(CpuOps, Sigmoid)
{
    auto context = makeCpuContext();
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
        EXPECT_NEAR(result[i], expected, 1e-5f);
    }
}

TEST(CpuOps, Softmax)
{
    auto context = makeCpuContext();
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
    // Second row is uniform -> equal probabilities.
    EXPECT_NEAR(result[3], result[4], 1e-5f);
    EXPECT_NEAR(result[4], result[5], 1e-5f);
    // First row is increasing -> probabilities increase.
    EXPECT_LT(result[0], result[1]);
    EXPECT_LT(result[1], result[2]);
}

TEST(CpuOps, LayerNorm)
{
    auto context = makeCpuContext();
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

TEST(CpuOps, RmsNorm)
{
    auto context = makeCpuContext();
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

    float meanSquare = (1.f * 1.f + 2.f * 2.f + 3.f * 3.f + 4.f * 4.f) / 4.f; // 7.5
    float invRms = 1.0f / std::sqrt(meanSquare + 1e-5f);
    for (int i = 0; i < 4; i++)
        EXPECT_NEAR(result[i], xv[i] * invRms * scaleV[i], 1e-4f);
}

TEST(CpuOps, RotaryEmbedding)
{
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {1, 4}});
    auto cos = builder.input("cos", {cnn::DataType::Float32, {4}});
    auto sin = builder.input("sin", {cnn::DataType::Float32, {4}});
    auto graph = builder.build({{"out", builder.rotaryEmbedding(x, cos, sin)}});

    auto tx = context->createTensor({cnn::DataType::Float32, {1, 4}, false, true});
    auto tcos = context->createTensor({cnn::DataType::Float32, {4}, false, true});
    auto tsin = context->createTensor({cnn::DataType::Float32, {4}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {1, 4}, true, false});

    float xv[4] = {1, 2, 3, 4};
    float cosV[4] = {0.6f, 0.6f, 0.6f, 0.6f};
    float sinV[4] = {0.8f, 0.8f, 0.8f, 0.8f};
    tx->write(xv, sizeof(xv));
    tcos->write(cosV, sizeof(cosV));
    tsin->write(sinV, sizeof(sinV));

    auto fence = context->dispatch(*graph, {{"x", tx}, {"cos", tcos}, {"sin", tsin}}, {{"out", tout}});
    fence->wait();

    float result[4];
    tout->read(result, sizeof(result));

    // rotateHalf({1,2,3,4}) = {-3,-4,1,2}; out = x*cos + rotateHalf*sin
    float expected[4] = {1 * 0.6f + -3 * 0.8f, 2 * 0.6f + -4 * 0.8f, 3 * 0.6f + 1 * 0.8f, 4 * 0.6f + 2 * 0.8f};
    for (int i = 0; i < 4; i++)
        EXPECT_NEAR(result[i], expected[i], 1e-4f);
}

TEST(CpuOps, BatchNorm)
{
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {1, 2, 2, 2}});
    auto mean = builder.input("mean", {cnn::DataType::Float32, {2}});
    auto variance = builder.input("variance", {cnn::DataType::Float32, {2}});
    auto scale = builder.input("scale", {cnn::DataType::Float32, {2}});
    auto bias = builder.input("bias", {cnn::DataType::Float32, {2}});
    auto graph = builder.build({{"out", builder.batchNorm(x, mean, variance, scale, bias, 0.0f)}});

    auto tx = context->createTensor({cnn::DataType::Float32, {1, 2, 2, 2}, false, true});
    auto tmean = context->createTensor({cnn::DataType::Float32, {2}, false, true});
    auto tvariance = context->createTensor({cnn::DataType::Float32, {2}, false, true});
    auto tscale = context->createTensor({cnn::DataType::Float32, {2}, false, true});
    auto tbias = context->createTensor({cnn::DataType::Float32, {2}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {1, 2, 2, 2}, true, false});

    // Channel 0: {1,2,3,4}; Channel 1: {10,20,30,40}. mean/variance are GIVEN
    // (inference-mode running stats), not computed from x.
    float xv[8] = {1, 2, 3, 4, 10, 20, 30, 40};
    float meanV[2] = {2.5f, 25.f};
    float varianceV[2] = {0.25f, 0.25f};
    float scaleV[2] = {2.f, 0.5f};
    float biasV[2] = {1.f, -1.f};
    tx->write(xv, sizeof(xv));
    tmean->write(meanV, sizeof(meanV));
    tvariance->write(varianceV, sizeof(varianceV));
    tscale->write(scaleV, sizeof(scaleV));
    tbias->write(biasV, sizeof(biasV));

    auto fence = context->dispatch(
        *graph,
        {{"x", tx}, {"mean", tmean}, {"variance", tvariance}, {"scale", tscale}, {"bias", tbias}},
        {{"out", tout}});
    fence->wait();

    float result[8];
    tout->read(result, sizeof(result));
    // out = (x - mean) / sqrt(variance) * scale + bias
    float expected[8] = {-5, -1, 3, 7, -16, -6, 4, 14};
    for (int i = 0; i < 8; i++)
        EXPECT_NEAR(result[i], expected[i], 1e-4f);
}

TEST(CpuOps, InstanceNorm)
{
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {1, 2, 2, 2}});
    auto scale = builder.input("scale", {cnn::DataType::Float32, {2}});
    auto bias = builder.input("bias", {cnn::DataType::Float32, {2}});
    auto graph = builder.build({{"out", builder.instanceNorm(x, scale, bias, 1e-5f)}});

    auto tx = context->createTensor({cnn::DataType::Float32, {1, 2, 2, 2}, false, true});
    auto tscale = context->createTensor({cnn::DataType::Float32, {2}, false, true});
    auto tbias = context->createTensor({cnn::DataType::Float32, {2}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {1, 2, 2, 2}, true, false});

    // Channel 0: {1,2,3,4} -> mean 2.5, var 1.25; Channel 1: {10,20,30,40} -> mean 25, var 125.
    // Unlike batchNorm, these stats are computed from x itself (per (N,C), over H,W).
    float xv[8] = {1, 2, 3, 4, 10, 20, 30, 40};
    float scaleV[2] = {1, 1};
    float biasV[2] = {0, 0};
    tx->write(xv, sizeof(xv));
    tscale->write(scaleV, sizeof(scaleV));
    tbias->write(biasV, sizeof(biasV));

    auto fence = context->dispatch(*graph, {{"x", tx}, {"scale", tscale}, {"bias", tbias}}, {{"out", tout}});
    fence->wait();

    float result[8];
    tout->read(result, sizeof(result));
    float mean0 = 2.5f, var0 = 1.25f, invStd0 = 1.0f / std::sqrt(var0 + 1e-5f);
    float mean1 = 25.f, var1 = 125.f, invStd1 = 1.0f / std::sqrt(var1 + 1e-5f);
    float expected[8];
    for (int i = 0; i < 4; i++)
        expected[i] = (xv[i] - mean0) * invStd0;
    for (int i = 4; i < 8; i++)
        expected[i] = (xv[i] - mean1) * invStd1;
    for (int i = 0; i < 8; i++)
        EXPECT_NEAR(result[i], expected[i], 1e-3f);
}

TEST(CpuOps, MatMul)
{
    auto context = makeCpuContext();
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

TEST(CpuOps, GqaMatMulNonTransposed)
{
    // batchA=4, batchB=2, groupSize=2, M=1, K=2, N=2. Heads 0,1 share kv head 0
    // (identity matrix); heads 2,3 share kv head 1 (2x scale matrix).
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto a = builder.input("a", {cnn::DataType::Float32, {4, 1, 2}});
    auto b = builder.input("b", {cnn::DataType::Float32, {2, 2, 2}});
    auto graph = builder.build({{"out", builder.gqaMatMul(a, b, false)}});

    auto ta = context->createTensor({cnn::DataType::Float32, {4, 1, 2}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {2, 2, 2}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {4, 1, 2}, true, false});

    float av[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    float bv[8] = {1, 0, 0, 1, 2, 0, 0, 2}; // kv0 = identity, kv1 = 2x scale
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

TEST(CpuOps, GqaMatMulTransposed)
{
    // Same batching as above but b is [batchB, N, K] and out = a @ b^T -- the
    // shape GQA attention scores (q @ kCompact^T) actually needs.
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto a = builder.input("a", {cnn::DataType::Float32, {4, 1, 2}});
    auto b = builder.input("b", {cnn::DataType::Float32, {2, 2, 2}});
    auto graph = builder.build({{"out", builder.gqaMatMul(a, b, true)}});

    auto ta = context->createTensor({cnn::DataType::Float32, {4, 1, 2}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {2, 2, 2}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {4, 1, 2}, true, false});

    float av[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    float bv[8] = {1, 2, 3, 4, 5, 6, 7, 8}; // kv0 rows=[1,2],[3,4]; kv1 rows=[5,6],[7,8]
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

TEST(CpuOps, GqaMatMulMatchesRepeatKvHeadsThenMatMul)
{
    // Equivalence check against the pattern gqaMatMul() replaces: physically
    // repeating each kv head groupSize times via slice()+concat(), transposing,
    // then a regular matmul() -- must produce identical results to gqaMatMul()
    // reading the compact (unrepeated) tensor directly.
    auto context = makeCpuContext();
    constexpr int64_t batchA = 6, batchB = 2, groupSize = batchA / batchB, M = 1, K = 3, N = 4;

    cnn::GraphBuilder builder(context);
    auto q = builder.input("q", {cnn::DataType::Float32, {batchA, M, K}});
    auto kCompact = builder.input("kCompact", {cnn::DataType::Float32, {batchB, N, K}});

    // Reference path: slice+concat each kv head groupSize times, then transpose+matmul.
    std::vector<cnn::Operand> repeated;
    for (int64_t kv = 0; kv < batchB; kv++)
    {
        cnn::Operand head = builder.slice(kCompact, {kv, 0, 0}, {1, N, K});
        for (int64_t g = 0; g < groupSize; g++)
            repeated.push_back(head);
    }
    cnn::Operand kFull = builder.concat(repeated, 0); // [batchA, N, K]
    cnn::Operand kFullT = builder.transpose(kFull, {0, 2, 1}); // [batchA, K, N]
    cnn::Operand referenceOut = builder.matmul(q, kFullT);

    cnn::Operand fusedOut = builder.gqaMatMul(q, kCompact, true);

    auto graph = builder.build({{"reference", referenceOut}, {"fused", fusedOut}});

    auto tq = context->createTensor({cnn::DataType::Float32, {batchA, M, K}, false, true});
    auto tk = context->createTensor({cnn::DataType::Float32, {batchB, N, K}, false, true});
    auto tref = context->createTensor({cnn::DataType::Float32, {batchA, M, N}, true, false});
    auto tfused = context->createTensor({cnn::DataType::Float32, {batchA, M, N}, true, false});

    std::vector<float> qv(batchA * M * K), kv(batchB * N * K);
    for (size_t i = 0; i < qv.size(); i++)
        qv[i] = static_cast<float>(i + 1);
    for (size_t i = 0; i < kv.size(); i++)
        kv[i] = static_cast<float>(2 * i - 5);
    tq->write(qv.data(), qv.size() * sizeof(float));
    tk->write(kv.data(), kv.size() * sizeof(float));

    auto fence = context->dispatch(*graph, {{"q", tq}, {"kCompact", tk}}, {{"reference", tref}, {"fused", tfused}});
    fence->wait();

    std::vector<float> refResult(batchA * M * N), fusedResult(batchA * M * N);
    tref->read(refResult.data(), refResult.size() * sizeof(float));
    tfused->read(fusedResult.data(), fusedResult.size() * sizeof(float));
    for (size_t i = 0; i < refResult.size(); i++)
        EXPECT_FLOAT_EQ(refResult[i], fusedResult[i]) << "mismatch at index " << i;
}

TEST(CpuOps, GqaMatMulLargeJobSpaceExercisesRealThreadSplit)
{
    // Stage 2 of the graph-team redesign gives gqaMatMul a real ith/nth
    // contiguous split over the (h,m) job space (see ops.cpp's
    // evalGqaMatMul). The tests above use batchA in the single digits with
    // M==1 -- on any machine with more than a few hardware threads,
    // computeChunkRange() gives most participants a zero-sized (or size-1)
    // slice there, which wouldn't catch a chunk-boundary bug. batchA=36 with
    // M=5 gives a 180-job space (deliberately not a multiple of any plausible
    // thread count), guaranteeing real multi-way splitting across however
    // many cores this test runs on. Same equivalence check as
    // GqaMatMulMatchesRepeatKvHeadsThenMatMul above, just at real scale.
    // groupSize must evenly divide batchA/batchB (gqaMatMul's own
    // requirement, see its doc comment) -- 36/4=9 exactly.
    auto context = makeCpuContext();
    constexpr int64_t batchA = 36, batchB = 4, groupSize = batchA / batchB, M = 5, K = 6, N = 8;

    cnn::GraphBuilder builder(context);
    auto q = builder.input("q", {cnn::DataType::Float32, {batchA, M, K}});
    auto kCompact = builder.input("kCompact", {cnn::DataType::Float32, {batchB, N, K}});

    std::vector<cnn::Operand> repeated;
    for (int64_t kv = 0; kv < batchB; kv++)
    {
        cnn::Operand head = builder.slice(kCompact, {kv, 0, 0}, {1, N, K});
        for (int64_t g = 0; g < groupSize; g++)
            repeated.push_back(head);
    }
    cnn::Operand kFull = builder.concat(repeated, 0); // [batchA, N, K]
    cnn::Operand kFullT = builder.transpose(kFull, {0, 2, 1}); // [batchA, K, N]
    cnn::Operand referenceOut = builder.matmul(q, kFullT);

    cnn::Operand fusedOut = builder.gqaMatMul(q, kCompact, true);

    auto graph = builder.build({{"reference", referenceOut}, {"fused", fusedOut}});

    auto tq = context->createTensor({cnn::DataType::Float32, {batchA, M, K}, false, true});
    auto tk = context->createTensor({cnn::DataType::Float32, {batchB, N, K}, false, true});
    auto tref = context->createTensor({cnn::DataType::Float32, {batchA, M, N}, true, false});
    auto tfused = context->createTensor({cnn::DataType::Float32, {batchA, M, N}, true, false});

    std::vector<float> qv(static_cast<size_t>(batchA * M * K)), kv(static_cast<size_t>(batchB * N * K));
    for (size_t i = 0; i < qv.size(); i++)
        qv[i] = static_cast<float>(static_cast<int>(i % 13) - 6);
    for (size_t i = 0; i < kv.size(); i++)
        kv[i] = static_cast<float>(static_cast<int>(i % 17) - 8);
    tq->write(qv.data(), qv.size() * sizeof(float));
    tk->write(kv.data(), kv.size() * sizeof(float));

    auto fence = context->dispatch(*graph, {{"q", tq}, {"kCompact", tk}}, {{"reference", tref}, {"fused", tfused}});
    fence->wait();

    std::vector<float> refResult(static_cast<size_t>(batchA * M * N)), fusedResult(static_cast<size_t>(batchA * M * N));
    tref->read(refResult.data(), refResult.size() * sizeof(float));
    tfused->read(fusedResult.data(), fusedResult.size() * sizeof(float));
    for (size_t i = 0; i < refResult.size(); i++)
        EXPECT_FLOAT_EQ(refResult[i], fusedResult[i]) << "mismatch at index " << i;
}

TEST(CpuOps, Gemm)
{
    auto context = makeCpuContext();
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

TEST(CpuOps, Reshape)
{
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {2, 3}});
    auto graph = builder.build({{"out", builder.reshape(x, {3, 2})}});

    auto tx = context->createTensor({cnn::DataType::Float32, {2, 3}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {3, 2}, true, false});

    float xv[6] = {1, 2, 3, 4, 5, 6};
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    float result[6];
    tout->read(result, sizeof(result));
    for (int i = 0; i < 6; i++)
        EXPECT_FLOAT_EQ(result[i], xv[i]);
}

TEST(CpuOps, Transpose)
{
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {2, 3}});
    auto graph = builder.build({{"out", builder.transpose(x, {1, 0})}});

    auto tx = context->createTensor({cnn::DataType::Float32, {2, 3}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {3, 2}, true, false});

    float xv[6] = {1, 2, 3, 4, 5, 6}; // [[1,2,3],[4,5,6]]
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    float result[6];
    tout->read(result, sizeof(result));
    // transposed: [[1,4],[2,5],[3,6]]
    float expected[6] = {1, 4, 2, 5, 3, 6};
    for (int i = 0; i < 6; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]);
}

TEST(CpuOps, TransposeRank3TrailingAxisUnchanged)
{
    // perm={1,0,2}: swaps the first two axes, leaves the last axis in
    // place -- exactly the pattern campello_llm's llama_architecture.cpp uses
    // for q/k/v/ctx reshaping (transpose(reshape(x, {1,heads,headDim}),
    // {1,0,2})). A block-copy-based implementation (mirroring evalConcat's
    // optimization) should treat this as one memcpy per outer index; this
    // test must keep passing whether or not that fast path exists.
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {2, 3, 2}});
    auto graph = builder.build({{"out", builder.transpose(x, {1, 0, 2})}});

    auto tx = context->createTensor({cnn::DataType::Float32, {2, 3, 2}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {3, 2, 2}, true, false});

    // x[0] = rows (0,1),(2,3),(4,5); x[1] = rows (6,7),(8,9),(10,11)
    float xv[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    float result[12];
    tout->read(result, sizeof(result));
    // out[j][i][k] = x[i][j][k]: out[0]=(x[0][0],x[1][0])=(0,1,6,7),
    // out[1]=(x[0][1],x[1][1])=(2,3,8,9), out[2]=(x[0][2],x[1][2])=(4,5,10,11)
    float expected[12] = {0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11};
    for (int i = 0; i < 12; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]) << "index " << i;
}

TEST(CpuOps, TransposeRank3FullPermutation)
{
    // perm={2,0,1}: every axis moves, no trailing-unchanged-axis shortcut
    // applies -- exercises the general (non-block-copy) path.
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {2, 3, 4}});
    auto graph = builder.build({{"out", builder.transpose(x, {2, 0, 1})}});

    auto tx = context->createTensor({cnn::DataType::Float32, {2, 3, 4}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {4, 2, 3}, true, false});

    std::vector<float> xv(24);
    for (int i = 0; i < 24; i++)
        xv[i] = static_cast<float>(i);
    tx->write(xv.data(), xv.size() * sizeof(float));

    auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    float result[24];
    tout->read(result, sizeof(result));
    // out[k][i][j] = x[i][j][k], x flat index = i*12 + j*4 + k
    float expected[24];
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 3; j++)
            for (int k = 0; k < 4; k++)
                expected[k * 6 + i * 3 + j] = static_cast<float>(i * 12 + j * 4 + k);
    for (int i = 0; i < 24; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]) << "index " << i;
}

TEST(CpuOps, Concat)
{
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto a = builder.input("a", {cnn::DataType::Float32, {1, 2}});
    auto b = builder.input("b", {cnn::DataType::Float32, {1, 3}});
    auto graph = builder.build({{"out", builder.concat({a, b}, 1)}});

    auto ta = context->createTensor({cnn::DataType::Float32, {1, 2}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {1, 3}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {1, 5}, true, false});

    float av[2] = {1, 2};
    float bv[3] = {3, 4, 5};
    ta->write(av, sizeof(av));
    tb->write(bv, sizeof(bv));

    auto fence = context->dispatch(*graph, {{"a", ta}, {"b", tb}}, {{"out", tout}});
    fence->wait();

    float result[5];
    tout->read(result, sizeof(result));
    float expected[5] = {1, 2, 3, 4, 5};
    for (int i = 0; i < 5; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]);
}

TEST(CpuOps, ConcatAxis0MultipleInputs)
{
    // axis==0 (the outermost dim): outerSize==1 for every input, so this
    // exercises the degenerate "one big memcpy per input" case of a
    // block-copy-based concat implementation.
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto a = builder.input("a", {cnn::DataType::Float32, {2, 3}});
    auto b = builder.input("b", {cnn::DataType::Float32, {1, 3}});
    auto c = builder.input("c", {cnn::DataType::Float32, {3, 3}});
    auto graph = builder.build({{"out", builder.concat({a, b, c}, 0)}});

    auto ta = context->createTensor({cnn::DataType::Float32, {2, 3}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {1, 3}, false, true});
    auto tc = context->createTensor({cnn::DataType::Float32, {3, 3}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {6, 3}, true, false});

    float av[6] = {1, 2, 3, 4, 5, 6};
    float bv[3] = {7, 8, 9};
    float cv[9] = {10, 11, 12, 13, 14, 15, 16, 17, 18};
    ta->write(av, sizeof(av));
    tb->write(bv, sizeof(bv));
    tc->write(cv, sizeof(cv));

    auto fence = context->dispatch(*graph, {{"a", ta}, {"b", tb}, {"c", tc}}, {{"out", tout}});
    fence->wait();

    float result[18];
    tout->read(result, sizeof(result));
    float expected[18] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18};
    for (int i = 0; i < 18; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]) << "index " << i;
}

TEST(CpuOps, ConcatMiddleAxisMultipleOuterBlocks)
{
    // axis==1 on a rank-3 tensor with outerSize=2 (dim0) and innerSize=2
    // (dim2) -- mirrors the KV-cache append pattern
    // (concat({kCacheIn, kNew}, 1) in campello_llm's llama_architecture.cpp)
    // where a block-copy implementation must correctly stride between outer
    // iterations in both the input and the (larger) output, not just handle
    // the single-outer-block case.
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto a = builder.input("a", {cnn::DataType::Float32, {2, 3, 2}});
    auto b = builder.input("b", {cnn::DataType::Float32, {2, 1, 2}});
    auto graph = builder.build({{"out", builder.concat({a, b}, 1)}});

    auto ta = context->createTensor({cnn::DataType::Float32, {2, 3, 2}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {2, 1, 2}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {2, 4, 2}, true, false});

    // a[0] = rows (0,1),(2,3),(4,5); a[1] = rows (6,7),(8,9),(10,11)
    float av[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    // b[0] = row (100,101); b[1] = row (200,201)
    float bv[4] = {100, 101, 200, 201};
    ta->write(av, sizeof(av));
    tb->write(bv, sizeof(bv));

    auto fence = context->dispatch(*graph, {{"a", ta}, {"b", tb}}, {{"out", tout}});
    fence->wait();

    float result[16];
    tout->read(result, sizeof(result));
    float expected[16] = {
        0, 1, 2, 3, 4, 5, 100, 101,       // outer block 0: a[0]'s 3 rows, then b[0]'s row
        6, 7, 8, 9, 10, 11, 200, 201,     // outer block 1: a[1]'s 3 rows, then b[1]'s row
    };
    for (int i = 0; i < 16; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]) << "index " << i;
}

TEST(CpuOps, ConcatLastAxis)
{
    // axis==rank-1 (innerSize==1): mirrors rotaryEmbedding()'s internal
    // concat({negatedSecondHalf, firstHalf}, lastAxis) usage.
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto a = builder.input("a", {cnn::DataType::Float32, {2, 2}});
    auto b = builder.input("b", {cnn::DataType::Float32, {2, 3}});
    auto graph = builder.build({{"out", builder.concat({a, b}, 1)}});

    auto ta = context->createTensor({cnn::DataType::Float32, {2, 2}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {2, 3}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {2, 5}, true, false});

    float av[4] = {1, 2, 10, 20};
    float bv[6] = {3, 4, 5, 30, 40, 50};
    ta->write(av, sizeof(av));
    tb->write(bv, sizeof(bv));

    auto fence = context->dispatch(*graph, {{"a", ta}, {"b", tb}}, {{"out", tout}});
    fence->wait();

    float result[10];
    tout->read(result, sizeof(result));
    float expected[10] = {1, 2, 3, 4, 5, 10, 20, 30, 40, 50};
    for (int i = 0; i < 10; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]) << "index " << i;
}

TEST(CpuOps, Slice)
{
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {4}});
    auto graph = builder.build({{"out", builder.slice(x, {1}, {2})}});

    auto tx = context->createTensor({cnn::DataType::Float32, {4}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {2}, true, false});

    float xv[4] = {10, 20, 30, 40};
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    float result[2];
    tout->read(result, sizeof(result));
    EXPECT_FLOAT_EQ(result[0], 20);
    EXPECT_FLOAT_EQ(result[1], 30);
}

TEST(CpuOps, Conv2d)
{
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {1, 1, 3, 3}});
    auto w = builder.input("w", {cnn::DataType::Float32, {1, 1, 2, 2}});
    auto graph = builder.build({{"out", builder.conv2d(x, w, cnn::Conv2dDescriptor{})}});

    auto tx = context->createTensor({cnn::DataType::Float32, {1, 1, 3, 3}, false, true});
    auto tw = context->createTensor({cnn::DataType::Float32, {1, 1, 2, 2}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {1, 1, 2, 2}, true, false});

    float xv[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    float wv[4] = {1, 0, 0, 1}; // picks the diagonal of each 2x2 window
    tx->write(xv, sizeof(xv));
    tw->write(wv, sizeof(wv));

    auto fence = context->dispatch(*graph, {{"x", tx}, {"w", tw}}, {{"out", tout}});
    fence->wait();

    float result[4];
    tout->read(result, sizeof(result));
    float expected[4] = {6, 8, 12, 14};
    for (int i = 0; i < 4; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]);
}

TEST(CpuOps, MaxPool2d)
{
    auto context = makeCpuContext();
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
    float expected[4] = {6, 8, 14, 16};
    for (int i = 0; i < 4; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]);
}

TEST(CpuOps, AvgPool2d)
{
    auto context = makeCpuContext();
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
    float expected[4] = {3.5f, 5.5f, 11.5f, 13.5f};
    for (int i = 0; i < 4; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]);
}

TEST(CpuOps, ResizeBilinearAlignCorners)
{
    auto context = makeCpuContext();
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
    float expected[9] = {1, 1.5f, 2, 2, 2.5f, 3, 3, 3.5f, 4};
    for (int i = 0; i < 9; i++)
        EXPECT_NEAR(result[i], expected[i], 1e-5f);
}

TEST(CpuOps, ResizeNearestAlignCorners)
{
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {1, 1, 2, 2}});
    cnn::ResizeDescriptor desc;
    desc.outputHeight = 4;
    desc.outputWidth = 4;
    desc.mode = cnn::ResizeMode::Nearest;
    desc.alignCorners = true;
    auto graph = builder.build({{"out", builder.resize(x, desc)}});

    auto tx = context->createTensor({cnn::DataType::Float32, {1, 1, 2, 2}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {1, 1, 4, 4}, true, false});

    float xv[4] = {1, 2, 3, 4};
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    float result[16];
    tout->read(result, sizeof(result));
    float expected[16] = {
        1, 1, 2, 2,
        1, 1, 2, 2,
        3, 3, 4, 4,
        3, 3, 4, 4};
    for (int i = 0; i < 16; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]);
}

// Picks dimensions where floor() and round-to-nearest genuinely disagree (2x2->3x3,
// scale=2/3), to verify nearestRoundsDown actually changes behavior, matching ONNX
// Resize's nearest_mode="floor" (used by real models, e.g. YuNet's upsample nodes).
TEST(CpuOps, ResizeNearestFloorAsymmetric)
{
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {1, 1, 2, 2}});
    cnn::ResizeDescriptor desc;
    desc.outputHeight = 3;
    desc.outputWidth = 3;
    desc.mode = cnn::ResizeMode::Nearest;
    desc.centerResult = false;
    desc.alignCorners = false;
    desc.nearestRoundsDown = true;
    auto graph = builder.build({{"out", builder.resize(x, desc)}});

    auto tx = context->createTensor({cnn::DataType::Float32, {1, 1, 2, 2}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {1, 1, 3, 3}, true, false});

    float xv[4] = {1, 2, 3, 4};
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    float result[9];
    tout->read(result, sizeof(result));
    float expected[9] = {1, 1, 2, 1, 1, 2, 3, 3, 4};
    for (int i = 0; i < 9; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]);
}

TEST(CpuOps, Gather)
{
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto data = builder.input("data", {cnn::DataType::Float32, {4, 2}}); // 4-entry embedding table, dim 2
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

TEST(CpuOps, GatherUint32Indices)
{
    auto context = makeCpuContext();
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
