#pragma once

#include <cstdint>
#include <functional>

namespace systems::leal::campello_nn
{

#if !(defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__))
#define CAMPELLO_NN_CPU_THREADING_ENABLED 1
#endif

#ifdef CAMPELLO_NN_CPU_THREADING_ENABLED
    /// Real implementation, defined in thread_pool.cpp (kept out of the header
    /// so <thread>/<latch>/<mutex> stay out of every TU that includes this file).
    /// Forward-declared here (rather than only in the .cpp) so `ThreadPool` below
    /// can `friend` it -- the hybrid spin-then-block dispatch path needs direct
    /// access to `Impl`'s per-worker fast-slot fields, not just the public
    /// threadCount()/submit() API.
    void parallelForImpl(int64_t begin, int64_t end, int64_t grainSize,
                          const std::function<void(int64_t, int64_t)> &body);

    /// Real implementations, defined in thread_pool.cpp -- see runGraph()'s
    /// doc comment below. Forward-declared here so ThreadPool can friend them.
    void runGraphImpl(const std::function<void(int, int)> &nodeLoopBody);
    void graphBarrier();
#endif

    /**
     * @brief Fixed-size worker pool backing `parallelFor()` below.
     *
     * Internal to the CPU backend — not exposed via any public header. A single
     * process-wide instance is shared by every `CpuBackend::dispatch()` call (see
     * `sharedThreadPool()`), so there's no per-dispatch thread creation cost.
     */
    class ThreadPool
    {
    public:
        ThreadPool();
        ~ThreadPool();

        ThreadPool(const ThreadPool &) = delete;
        ThreadPool &operator=(const ThreadPool &) = delete;

        /// Number of worker threads (== std::thread::hardware_concurrency(), at least 1).
        unsigned threadCount() const;

        /// Enqueues `task` to run on a worker thread. Used only as
        /// parallelForImpl()'s fallback path when a fast slot is momentarily
        /// claimed by another producer -- dead code in the single-producer
        /// production workload (see CpuBackend::dispatch()'s caller,
        /// InferenceQueue, which runs a single worker thread), exercised only by
        /// the concurrent-producer stress test.
        void submit(std::function<void()> task);

    private:
#ifdef CAMPELLO_NN_CPU_THREADING_ENABLED
        friend void parallelForImpl(int64_t begin, int64_t end, int64_t grainSize,
                                     const std::function<void(int64_t, int64_t)> &body);
        friend void runGraphImpl(const std::function<void(int, int)> &nodeLoopBody);
        friend void graphBarrier();
#endif
        struct Impl;
        Impl *impl;
    };

    /// Process-wide pool instance, lazily constructed on first use.
    ThreadPool &sharedThreadPool();

    /**
     * @brief Fork-join parallel-for over `[begin, end)`, chunked by `grainSize`.
     *
     * `body(chunkBegin, chunkEnd)` is invoked once per chunk, possibly concurrently
     * from multiple threads — every targeted kernel in `ops.cpp` writes only to a
     * disjoint output range per chunk and reads shared (but not concurrently
     * written) input tensors, so no extra synchronization is needed inside `body`.
     *
     * If `end - begin` doesn't fill at least two `grainSize`-sized chunks, `body`
     * is called once inline with the full range and the thread pool is never
     * touched — this is what keeps every existing small-tensor test on a plain
     * serial path with zero behavior change.
     *
     * **Invariant:** `body` must never itself call `parallelFor()` (no nested
     * usage exists anywhere in `ops.cpp` — every chunk body is pure math over a
     * sub-range, never a recursive call back into `evalNode()`). Nesting would
     * risk deadlocking against this same pool's worker threads.
     *
     * On Emscripten builds without pthreads enabled (`cmake/wasm.cmake` doesn't
     * pass `-pthread`/`-sUSE_PTHREADS=1`), `std::thread` isn't usable at all, so
     * this degrades to always calling `body(begin, end)` inline — see
     * `CAMPELLO_NN_CPU_THREADING_ENABLED` above.
     */
    template <typename F>
    void parallelFor(int64_t begin, int64_t end, int64_t grainSize, F &&body)
    {
#ifdef CAMPELLO_NN_CPU_THREADING_ENABLED
        parallelForImpl(begin, end, grainSize, std::function<void(int64_t, int64_t)>(body));
#else
        body(begin, end);
#endif
    }

    /**
     * @brief One dispatch event for a *whole* compute graph: every available
     * thread (the calling thread playing `ith==0`, plus every pool worker
     * playing `ith==1..nth-1`) calls `nodeLoopBody(ith, nth)` -- the same
     * closure, once each -- for the duration of one `CpuBackend::dispatch()`
     * call. This mirrors ggml/llama.cpp's actual threading model
     * (`ggml_graph_compute_thread()`/`ggml_graph_compute_kickoff()`): one
     * outer wake per whole graph, not one per individual parallelizable op,
     * with every node's own compute function deciding how to split
     * `[0,nth)` internally (see `ComputeParams` in ops.hpp) rather than
     * calling back into `parallelFor()`.
     *
     * `nodeLoopBody` should cross `graphBarrier()` between successive nodes
     * it processes, and its own last statement should be a trailing
     * `graphBarrier()` crossing -- `runGraph()` returns only once every
     * participant has crossed that trailing barrier, so no separate join is
     * needed (mirrors `ggml_graph_compute()` doing nothing after calling
     * `ggml_graph_compute_thread()` on the main thread).
     *
     * **Invariant:** `nodeLoopBody` (and anything it calls) must never call
     * `parallelFor()` -- every worker thread is parked inside this team's
     * node loop, not servicing `parallelFor()`'s fast-slot/queue handoff, so
     * nesting would deadlock. Debug/asserted against via a thread-local guard
     * in the .cpp.
     */
    inline void runGraph(const std::function<void(int, int)> &nodeLoopBody)
    {
#ifdef CAMPELLO_NN_CPU_THREADING_ENABLED
        runGraphImpl(nodeLoopBody);
#else
        nodeLoopBody(0, 1);
#endif
    }

#ifndef CAMPELLO_NN_CPU_THREADING_ENABLED
    inline void graphBarrier() {}
#endif

} // namespace systems::leal::campello_nn
