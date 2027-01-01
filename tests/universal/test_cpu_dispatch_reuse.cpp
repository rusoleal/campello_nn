#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <random>
#include "test_helpers.hpp"

// Regression coverage for CpuBackend's per-node persistent buffer reuse
// (CpuGraph::nodeValues, see cpu_backend.cpp/ops.cpp): every existing CPU op
// test builds a graph once and dispatches it exactly once, so none of them
// would have caught a bug where a second dispatch() against the same
// compiled graph reads/writes stale data left over from a previous call.

TEST(CpuDispatchReuse, SecondDispatchNotContaminatedByFirst)
{
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto a = builder.input("a", {cnn::DataType::Float32, {4}});
    auto b = builder.input("b", {cnn::DataType::Float32, {4}});
    auto graph = builder.build({{"out", builder.mul(builder.add(a, b), a)}});

    auto ta = context->createTensor({cnn::DataType::Float32, {4}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {4}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {4}, true, false});

    float aFirst[4] = {1, 2, 3, 4};
    float bFirst[4] = {10, 20, 30, 40};
    ta->write(aFirst, sizeof(aFirst));
    tb->write(bFirst, sizeof(bFirst));
    auto fence1 = context->dispatch(*graph, {{"a", ta}, {"b", tb}}, {{"out", tout}});
    fence1->wait();

    // Second dispatch, same compiled graph, deliberately very different
    // (negative) values -- a stale/reused buffer would leak first-dispatch
    // content into this result.
    float aSecond[4] = {-5, -1, 0.5f, 100};
    float bSecond[4] = {2, -2, 4, -8};
    ta->write(aSecond, sizeof(aSecond));
    tb->write(bSecond, sizeof(bSecond));
    auto fence2 = context->dispatch(*graph, {{"a", ta}, {"b", tb}}, {{"out", tout}});
    fence2->wait();

    float result[4];
    tout->read(result, sizeof(result));
    for (int i = 0; i < 4; i++)
    {
        float expected = (aSecond[i] + bSecond[i]) * aSecond[i];
        EXPECT_NEAR(result[i], expected, 1e-4f) << "index " << i;
    }
}

TEST(CpuDispatchReuse, RepeatedDispatchMatchesFreshGraphEachTime)
{
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto a = builder.input("a", {cnn::DataType::Float32, {6}});
    auto b = builder.input("b", {cnn::DataType::Float32, {6}});
    auto graph = builder.build({{"out", builder.relu(builder.add(a, b))}});

    auto ta = context->createTensor({cnn::DataType::Float32, {6}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {6}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {6}, true, false});

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);

    for (int trial = 0; trial < 8; trial++)
    {
        float av[6], bv[6];
        for (int i = 0; i < 6; i++)
        {
            av[i] = dist(rng);
            bv[i] = dist(rng);
        }
        ta->write(av, sizeof(av));
        tb->write(bv, sizeof(bv));
        auto fence = context->dispatch(*graph, {{"a", ta}, {"b", tb}}, {{"out", tout}});
        fence->wait();

        float result[6];
        tout->read(result, sizeof(result));
        for (int i = 0; i < 6; i++)
        {
            float expected = std::max(av[i] + bv[i], 0.0f);
            EXPECT_NEAR(result[i], expected, 1e-5f) << "trial " << trial << " index " << i;
        }
    }
}

TEST(CpuDispatchReuse, MatMulAccumulationResetsAcrossDispatches)
{
    // Targets evalMatMulImpl's k==0-overwrite-vs-accumulate special case:
    // dispatching twice against the same weight with different activations
    // must not leave the second result contaminated by the first
    // (e.g. second == first + second, if a stale output buffer were summed
    // into instead of overwritten).
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto activation = builder.input("activation", {cnn::DataType::Float32, {1, 3}});
    float weightData[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}; // 3x3 identity
    auto weight = builder.constant({cnn::DataType::Float32, {3, 3}, false, false}, weightData, sizeof(weightData));
    auto graph = builder.build({{"out", builder.matmul(activation, weight)}});

    auto tact = context->createTensor({cnn::DataType::Float32, {1, 3}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {1, 3}, true, false});

    float first[3] = {1, 2, 3};
    tact->write(first, sizeof(first));
    auto fence1 = context->dispatch(*graph, {{"activation", tact}}, {{"out", tout}});
    fence1->wait();
    float resultFirst[3];
    tout->read(resultFirst, sizeof(resultFirst));
    for (int i = 0; i < 3; i++)
        EXPECT_FLOAT_EQ(resultFirst[i], first[i]);

    float second[3] = {10, -20, 30};
    tact->write(second, sizeof(second));
    auto fence2 = context->dispatch(*graph, {{"activation", tact}}, {{"out", tout}});
    fence2->wait();
    float resultSecond[3];
    tout->read(resultSecond, sizeof(resultSecond));
    for (int i = 0; i < 3; i++)
    {
        EXPECT_FLOAT_EQ(resultSecond[i], second[i]);
        // Guard against the specific failure mode: result silently became
        // first + second instead of a fresh overwrite.
        EXPECT_NE(resultSecond[i], first[i] + second[i]);
    }
}

TEST(CpuDispatchReuse, ConstantWeightResidentAcrossManyDispatches)
{
    // Guards PR1's compile-time Constant decode: the weight must stay
    // correctly resident in its persistent nodeValues[] slot (and
    // node.constantBytes must not be needed again) across many dispatches.
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto activation = builder.input("activation", {cnn::DataType::Float32, {1, 2}});
    float weightData[4] = {2, 0, 0, 3}; // diag(2, 3)
    auto weight = builder.constant({cnn::DataType::Float32, {2, 2}, false, false}, weightData, sizeof(weightData));
    auto graph = builder.build({{"out", builder.matmul(activation, weight)}});

    auto tact = context->createTensor({cnn::DataType::Float32, {1, 2}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {1, 2}, true, false});

    for (int trial = 0; trial < 5; trial++)
    {
        float av[2] = {static_cast<float>(trial + 1), static_cast<float>(-trial - 1)};
        tact->write(av, sizeof(av));
        auto fence = context->dispatch(*graph, {{"activation", tact}}, {{"out", tout}});
        fence->wait();
        float result[2];
        tout->read(result, sizeof(result));
        EXPECT_NEAR(result[0], av[0] * 2.0f, 1e-5f) << "trial " << trial;
        EXPECT_NEAR(result[1], av[1] * 3.0f, 1e-5f) << "trial " << trial;
    }
}

TEST(CpuDispatchReuse, ReshapeOverwritesFullBuffer)
{
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {6}});
    auto graph = builder.build({{"out", builder.reshape(x, {2, 3})}});

    auto tx = context->createTensor({cnn::DataType::Float32, {6}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {2, 3}, true, false});

    float first[6] = {1, 2, 3, 4, 5, 6};
    tx->write(first, sizeof(first));
    auto fence1 = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence1->wait();

    float second[6] = {-1, -2, -3, -4, -5, -6};
    tx->write(second, sizeof(second));
    auto fence2 = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence2->wait();

    float result[6];
    tout->read(result, sizeof(result));
    for (int i = 0; i < 6; i++)
        EXPECT_FLOAT_EQ(result[i], second[i]);
}

TEST(CpuDispatchReuse, ConcatOverwritesFullBuffer)
{
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto a = builder.input("a", {cnn::DataType::Float32, {2}});
    auto b = builder.input("b", {cnn::DataType::Float32, {2}});
    auto graph = builder.build({{"out", builder.concat({a, b}, 0)}});

    auto ta = context->createTensor({cnn::DataType::Float32, {2}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {2}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {4}, true, false});

    float aFirst[2] = {1, 2};
    float bFirst[2] = {3, 4};
    ta->write(aFirst, sizeof(aFirst));
    tb->write(bFirst, sizeof(bFirst));
    auto fence1 = context->dispatch(*graph, {{"a", ta}, {"b", tb}}, {{"out", tout}});
    fence1->wait();

    float aSecond[2] = {-10, -20};
    float bSecond[2] = {-30, -40};
    ta->write(aSecond, sizeof(aSecond));
    tb->write(bSecond, sizeof(bSecond));
    auto fence2 = context->dispatch(*graph, {{"a", ta}, {"b", tb}}, {{"out", tout}});
    fence2->wait();

    float result[4];
    tout->read(result, sizeof(result));
    float expected[4] = {aSecond[0], aSecond[1], bSecond[0], bSecond[1]};
    for (int i = 0; i < 4; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]);
}

TEST(CpuDispatchReuse, OutputBufferPreallocatedAndReusedAcrossManyDispatches)
{
    // Guards CpuBackend::compileGraph()'s pre-sizing of every non-Input node's
    // nodeValues[] slot up front (not just Constant) -- a multi-node chain
    // exercises several intermediate (non-output, non-input) node buffers,
    // each of which must stay correctly sized/tagged across many dispatches
    // with no per-dispatch resize/re-tag happening in evalXxx itself.
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto a = builder.input("a", {cnn::DataType::Float32, {5}});
    auto b = builder.input("b", {cnn::DataType::Float32, {5}});
    // Chain: relu(sigmoid(a) * (a + b)) -- several intermediate nodes.
    auto sum = builder.add(a, b);
    auto sig = builder.sigmoid(a);
    auto prod = builder.mul(sig, sum);
    auto graph = builder.build({{"out", builder.relu(prod)}});

    auto ta = context->createTensor({cnn::DataType::Float32, {5}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {5}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {5}, true, false});

    std::mt19937 rng(2024);
    std::uniform_real_distribution<float> dist(-4.0f, 4.0f);

    for (int trial = 0; trial < 64; trial++)
    {
        float av[5], bv[5];
        for (int i = 0; i < 5; i++)
        {
            av[i] = dist(rng);
            bv[i] = dist(rng);
        }
        ta->write(av, sizeof(av));
        tb->write(bv, sizeof(bv));
        auto fence = context->dispatch(*graph, {{"a", ta}, {"b", tb}}, {{"out", tout}});
        fence->wait();

        float result[5];
        tout->read(result, sizeof(result));
        for (int i = 0; i < 5; i++)
        {
            float sigmoid = 1.0f / (1.0f + std::exp(-av[i]));
            float expected = std::max(sigmoid * (av[i] + bv[i]), 0.0f);
            EXPECT_NEAR(result[i], expected, 1e-4f) << "trial " << trial << " index " << i;
        }
    }
}
