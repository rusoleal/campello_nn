#include <atomic>
#include <chrono>
#include <future>
#include <thread>
#include <vector>
#include <gtest/gtest.h>
#include "cpu/thread_pool.hpp"
#include "test_helpers.hpp"

// Regression coverage for the hybrid spin-then-block ThreadPool (see
// src/cpu/thread_pool.cpp): the per-worker FastSlot CAS/atomic handoff
// protocol and the spin<->block transition are the two places a subtle bug
// (a lost wakeup, or a worker reading a slot's payload while a new producer
// is overwriting it) would be genuinely hard to catch. These tests target
// exactly those two failure classes, plus the CAS-failure fallback path that
// is otherwise dead code in the single-producer production workload. None of
// these assert on wall-clock spin-vs-block timing or CPU% -- only
// correctness, with generous deadline guards used purely to catch a genuine
// deadlock/lost-wakeup, never as a performance check.

TEST(CpuThreadPoolHybrid, RapidFireBackToBackCallsStayCorrect)
{
    // Real LLM decode calls parallelFor() ~289 times in rapid, back-to-back
    // succession per token -- this is the pattern most likely to surface a
    // lost wakeup or a stale-slot race in the CAS/atomic handoff protocol.
    constexpr int64_t n = 1000;
    constexpr int64_t grain = 8; // numChunks = min(threadCount(), n/grain) -- real parallel dispatch

    std::vector<int64_t> results(static_cast<size_t>(n));
    for (int iteration = 0; iteration < 5000; iteration++)
    {
        std::fill(results.begin(), results.end(), -1);
        cnn::parallelFor(0, n, grain, [&](int64_t begin, int64_t end)
                          {
            for (int64_t k = begin; k < end; k++)
                results[static_cast<size_t>(k)] = k * 2 + iteration % 7; });

        for (int64_t k = 0; k < n; k++)
        {
            ASSERT_EQ(results[static_cast<size_t>(k)], k * 2 + iteration % 7)
                << "iteration " << iteration << " index " << k;
        }
    }
}

TEST(CpuThreadPoolHybrid, ColdStartAfterIdleStaysCorrect)
{
    // Forces every worker through the full spin -> Blocked -> (notified) ->
    // Spinning transition several times, guarding the "worker about to block
    // exactly as a new task arrives" race specifically.
    constexpr int64_t n = 800;
    constexpr int64_t grain = 8;

    for (int round = 0; round < 4; round++)
    {
        // Comfortably longer than the spin budget (thousands of pause/yield
        // iterations, expected to resolve in well under a millisecond) --
        // three-plus orders of magnitude of margin, not flaky.
        std::this_thread::sleep_for(std::chrono::milliseconds(20));

        auto future = std::async(std::launch::async, [&]()
        {
            std::vector<int64_t> results(static_cast<size_t>(n), -1);
            cnn::parallelFor(0, n, grain, [&](int64_t begin, int64_t end)
                              {
                for (int64_t k = begin; k < end; k++)
                    results[static_cast<size_t>(k)] = k + round; });
            for (int64_t k = 0; k < n; k++)
            {
                if (results[static_cast<size_t>(k)] != k + round)
                    return false;
            }
            return true;
        });

        ASSERT_EQ(future.wait_for(std::chrono::seconds(10)), std::future_status::ready)
            << "round " << round << " -- parallelFor did not complete (possible lost wakeup)";
        EXPECT_TRUE(future.get()) << "round " << round;
    }
}

TEST(CpuThreadPoolHybrid, ConcurrentProducersFallBackCorrectly)
{
    // Only realistic way to exercise the CAS-claim-failure fallback path
    // (falls back to ThreadPool::submit()'s legacy queue) -- dead code in
    // production (InferenceQueue runs a single worker thread), since the
    // fast-slot fast path assumes chunk `i` is always addressed by at most
    // one producer at a time.
    constexpr int64_t n = 600;
    constexpr int64_t grain = 8;
    constexpr int numProducerThreads = 4;
    constexpr auto stressDuration = std::chrono::milliseconds(300);

    std::atomic<bool> failed{false};
    std::vector<std::thread> producers;
    auto deadline = std::chrono::steady_clock::now() + stressDuration;

    for (int p = 0; p < numProducerThreads; p++)
    {
        producers.emplace_back([&, p]()
        {
            std::vector<int64_t> results(static_cast<size_t>(n));
            while (std::chrono::steady_clock::now() < deadline && !failed.load())
            {
                std::fill(results.begin(), results.end(), -1);
                cnn::parallelFor(0, n, grain, [&](int64_t begin, int64_t end)
                                  {
                    for (int64_t k = begin; k < end; k++)
                        results[static_cast<size_t>(k)] = k + p; });

                for (int64_t k = 0; k < n; k++)
                {
                    if (results[static_cast<size_t>(k)] != k + p)
                    {
                        failed.store(true);
                        break;
                    }
                }
            }
        });
    }

    for (auto &t : producers)
        t.join();

    EXPECT_FALSE(failed.load());
}
