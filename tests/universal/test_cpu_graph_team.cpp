#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <random>
#include <vector>
#include "cpu/thread_pool.hpp"
#include "test_helpers.hpp"

// Regression coverage for the graph-team cooperative dispatch mechanism
// (ThreadPool::runGraph()/graphBarrier(), CpuBackend::dispatch() -- see
// thread_pool.hpp/cpp and cpu_backend.cpp): distinct from
// test_cpu_thread_pool_hybrid.cpp, which targets the per-call FastSlot
// CAS/atomic handoff protocol used by parallelFor(). This file targets the
// separate graphGeneration/ComputeBarrier protocol used once per whole
// dispatch() call, exercising many sequential barrier crossings within one
// call and many back-to-back calls in a tight loop (the pattern real LLM
// decode produces, one dispatch() per generated token).

TEST(CpuGraphTeam, LongChainGraphCorrectness)
{
    // No existing test dispatches a graph anywhere near this many chained
    // nodes in one call -- every existing op test is essentially
    // one-op-per-graph. This stresses many sequential graphBarrier()
    // crossings within a single runGraph() call.
    constexpr int kChainLength = 300;
    constexpr int64_t n = 8;

    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {n}});

    float biasData[n] = {0.01f, -0.02f, 0.03f, -0.04f, 0.05f, -0.06f, 0.07f, -0.08f};
    auto bias = builder.constant({cnn::DataType::Float32, {n}, false, false}, biasData, sizeof(biasData));

    cnn::Operand cur = x;
    for (int i = 0; i < kChainLength; i++)
    {
        cur = builder.add(cur, bias);
        cur = builder.relu(cur);
    }
    auto graph = builder.build({{"out", cur}});

    auto tx = context->createTensor({cnn::DataType::Float32, {n}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {n}, true, false});

    float xv[n];
    for (int64_t i = 0; i < n; i++)
        xv[i] = static_cast<float>(i) - 4.0f;
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    float result[n];
    tout->read(result, sizeof(result));

    // Independently reproduce the same chain in plain scalar code.
    float expected[n];
    for (int64_t i = 0; i < n; i++)
        expected[i] = xv[i];
    for (int i = 0; i < kChainLength; i++)
    {
        for (int64_t k = 0; k < n; k++)
        {
            expected[k] = expected[k] + biasData[k];
            expected[k] = std::max(expected[k], 0.0f);
        }
    }

    for (int64_t i = 0; i < n; i++)
        EXPECT_NEAR(result[i], expected[i], 1e-3f) << "index " << i;
}

TEST(CpuGraphTeam, RapidFireDispatchStaysCorrect)
{
    // Real LLM decode calls dispatch() once per generated token, back to
    // back, with no delay -- this is the pattern most likely to surface a
    // lost wakeup or stale-generation race in the graphGeneration/
    // ComputeBarrier protocol specifically (distinct from FastSlot's own
    // rapid-fire test in test_cpu_thread_pool_hybrid.cpp).
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto a = builder.input("a", {cnn::DataType::Float32, {6}});
    auto b = builder.input("b", {cnn::DataType::Float32, {6}});
    auto graph = builder.build({{"out", builder.relu(builder.add(a, b))}});

    auto ta = context->createTensor({cnn::DataType::Float32, {6}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {6}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {6}, true, false});

    std::mt19937 rng(9001);
    std::uniform_real_distribution<float> dist(-5.0f, 5.0f);

    for (int iteration = 0; iteration < 3000; iteration++)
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
            EXPECT_NEAR(result[i], expected, 1e-5f) << "iteration " << iteration << " index " << i;
        }
    }
}

TEST(CpuGraphTeam, InterleavedWithParallelForStaysCorrect)
{
    // dispatch()'s graph-team mechanism and parallelFor()'s FastSlot
    // mechanism share the same underlying ThreadPool/worker threads (just
    // different handoff protocols) -- interleave both in a tight loop to
    // guard against cross-contamination between the two (e.g. a worker
    // mistaking one protocol's signal for the other's).
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto a = builder.input("a", {cnn::DataType::Float32, {4}});
    auto b = builder.input("b", {cnn::DataType::Float32, {4}});
    auto graph = builder.build({{"out", builder.add(a, b)}});

    auto ta = context->createTensor({cnn::DataType::Float32, {4}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {4}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {4}, true, false});

    constexpr int64_t kParallelForN = 5000; // large enough to clear parallelFor's grain thresholds

    for (int iteration = 0; iteration < 50; iteration++)
    {
        float av[4] = {1.0f * iteration, 2.0f, 3.0f, 4.0f};
        float bv[4] = {10.0f, 20.0f, 30.0f, 40.0f};
        ta->write(av, sizeof(av));
        tb->write(bv, sizeof(bv));
        auto fence = context->dispatch(*graph, {{"a", ta}, {"b", tb}}, {{"out", tout}});
        fence->wait();

        float result[4];
        tout->read(result, sizeof(result));
        for (int i = 0; i < 4; i++)
            EXPECT_FLOAT_EQ(result[i], av[i] + bv[i]);

        std::vector<int64_t> parallelForResult(static_cast<size_t>(kParallelForN), -1);
        cnn::parallelFor(0, kParallelForN, 8, [&](int64_t begin, int64_t end)
                          {
            for (int64_t k = begin; k < end; k++)
                parallelForResult[static_cast<size_t>(k)] = k * 3; });
        for (int64_t k = 0; k < kParallelForN; k++)
            ASSERT_EQ(parallelForResult[static_cast<size_t>(k)], k * 3) << "iteration " << iteration << " index " << k;
    }
}
