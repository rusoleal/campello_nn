#include "thread_pool.hpp"

#ifdef CAMPELLO_NN_CPU_THREADING_ENABLED

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <latch>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define CAMPELLO_NN_CPU_RELAX_X86 1
#elif defined(__aarch64__) || defined(__arm__)
#define CAMPELLO_NN_CPU_RELAX_ARM 1
#endif

using namespace systems::leal::campello_nn;

namespace
{
    // Portable "pause" hint for a tight spin-wait: tells the CPU this is a
    // spin loop (reduces power/lets SMT siblings run) without yielding the
    // thread to the OS scheduler the way std::this_thread::yield() does.
    // Falls back to yield() on architectures without a dedicated hint.
    inline void cpuRelax()
    {
#if defined(CAMPELLO_NN_CPU_RELAX_X86)
        _mm_pause();
#elif defined(CAMPELLO_NN_CPU_RELAX_ARM)
        asm volatile("yield" ::: "memory");
#else
        std::this_thread::yield();
#endif
    }

    // Bounds of the two-phase spin window before a worker falls back to a real
    // OS block. Real single-token LLM decode calls parallelFor() ~289 times
    // per token, but only 2 op kinds (GgmlQuantizedMatmul/GqaMatMul) actually
    // reach the pool -- between consecutive such calls, a meaningful amount of
    // *other*, non-parallelized per-node dispatch work runs serially (reshape/
    // transpose/concat/norm/etc.), and that inter-call gap is what the spin
    // window needs to bridge, not just raw OS wake latency. Measured directly
    // (temporary instrumented build counting CAS successes vs. how often a
    // worker had already gone Blocked by the next call): at the initial guess
    // of 2000/200 iterations, workers fell back to Blocked on essentially
    // every single call (blockedNotify tracked casSuccess 1:1) -- the window
    // was far too short. Raised by two orders of magnitude here, workers
    // mostly stayed Spinning across consecutive calls (blockedNotify stayed
    // flat while casSuccess kept climbing). Empirically tuned against this
    // machine/workload; revisit if a future profile on different hardware or
    // a coarser-grained dispatch redesign changes the typical inter-call gap.
    constexpr int kSpinPauseIterations = 200000;
    constexpr int kSpinYieldIterations = 20000;

    enum class WorkerWaitState : uint8_t
    {
        Spinning,
        Blocked
    };

    // One per worker thread, index-addressed -- parallelForImpl always assigns
    // chunk `i` to worker `i` (numChunks <= threadCount()), a fixed
    // producer->worker mapping rather than a general N-producer/N-consumer
    // queue, which is what lets the hot path avoid any shared mutex/deque.
    struct alignas(64) FastSlot
    {
        // Producer-side mutual exclusion: CAS false->true to claim the slot
        // for writing. Cleared by the worker (release) only after it has
        // copied the payload fields into its own locals, so a new producer's
        // claim can never race a worker still reading the old payload.
        std::atomic<bool> claimed{false};
        // Producer->worker handoff signal, set true (release) only *after*
        // the payload fields below are fully written -- this is the flag a
        // worker's acquire-load actually spins on. `claimed` alone would not
        // be enough: a worker observing `claimed == true` immediately after
        // the producer's CAS (before the payload writes below) would
        // otherwise race the producer still writing that payload.
        std::atomic<bool> hasTask{false};
        std::atomic<WorkerWaitState> waitState{WorkerWaitState::Spinning};
        const std::function<void(int64_t, int64_t)> *body = nullptr;
        int64_t chunkBegin = 0;
        int64_t chunkEnd = 0;
        std::latch *done = nullptr;
    };

    // Reusable spin-only barrier for the graph-team's per-node synchronization
    // (see runGraph()'s doc comment in thread_pool.hpp) -- deliberately
    // distinct from FastSlot's spin-then-BLOCK design above: this barrier is
    // crossed potentially thousands of times *within* one runGraph() call,
    // while every participating thread is already known to be awake, so it
    // must never fall back to a mutex/condvar wait (that would re-pay OS wake
    // latency on almost every graph node, exactly the cost this whole
    // mechanism exists to eliminate). Mirrors ggml's ggml_barrier() exactly:
    // two atomic counters, pure spin, no block path at all.
    struct alignas(64) ComputeBarrier
    {
        alignas(64) std::atomic<int> nArrived{0};
        // Deliberately never reset across separate runGraph() calls (matches
        // ggml_barrier()'s n_barrier_passed) -- each barrier "crossing round"
        // is uniquely identified by a distinct pre-increment value, and
        // crossing rounds are strictly sequential (the confirmed
        // single-caller-thread contract means a new runGraph() call can't
        // start until the previous one's trailing barrier has fully
        // released), so a lagging thread's captured snapshot is always
        // satisfied by exactly the increment for its own round.
        alignas(64) std::atomic<int> nPassed{0};
    };

    inline void computeBarrierWait(ComputeBarrier &b, int nth)
    {
        if (nth <= 1)
            return;
        int snapshot = b.nPassed.load(std::memory_order_relaxed);
        int arrived = b.nArrived.fetch_add(1, std::memory_order_seq_cst);
        if (arrived == nth - 1)
        {
            b.nArrived.store(0, std::memory_order_relaxed);
            b.nPassed.fetch_add(1, std::memory_order_seq_cst);
            return;
        }
        while (b.nPassed.load(std::memory_order_relaxed) == snapshot)
            cpuRelax();
        // What the other threads wrote before they arrived must be visible from here on:
        // the relaxed loads above don't ensure it, and ARM does reorder them.
        std::atomic_thread_fence(std::memory_order_acquire);
    }

    // Guards against the deadlock class thread_pool.hpp's parallelFor() doc
    // comment already warns about: every worker thread is parked inside the
    // graph team's node loop while a runGraph() call is active, not servicing
    // parallelFor()'s fast-slot/queue handoff, so calling parallelFor() (on
    // any thread) from within a runGraph() call would hang. Set true/false
    // around every thread's nodeLoopBody invocation (both the caller's own
    // and each worker's), checked at the top of parallelForImpl().
    thread_local bool tl_insideGraphTeam = false;
} // namespace

struct ThreadPool::Impl
{
    std::vector<std::thread> workers;
    std::deque<std::function<void()>> queue;
    std::mutex mutex;
    std::condition_variable cv;
    std::atomic<bool> stop{false};
    std::vector<FastSlot> fastSlots;

    // Graph-team state (see runGraph()/graphBarrier() in thread_pool.hpp):
    // graphGeneration is bumped once per runGraph() call; graphBody/graphNth
    // are read by every worker exactly once, right when it notices a new
    // generation, into its own locals -- so a subsequent runGraph() call
    // overwriting these fields can never race a worker still using the
    // previous call's values (by the time any thread returns from runGraph(),
    // every participant has already crossed the trailing barrier and is no
    // longer touching these fields at all, only spinning on graphBarrierState
    // -- see ComputeBarrier's comment for why that's safe even across calls).
    std::atomic<uint64_t> graphGeneration{0};
    const std::function<void(int, int)> *graphBody = nullptr;
    int graphNth = 1;
    ComputeBarrier graphBarrierState;

    void workerLoop(size_t workerIndex, size_t totalWorkers)
    {
        FastSlot &slot = fastSlots[workerIndex];
        // Deliberately NOT graphGeneration.load() here: a worker thread can
        // start running (this function actually begins executing) well after
        // the pool's constructor returns -- if the calling thread's very
        // first runGraph() call has already bumped graphGeneration to 1 by
        // the time this worker's std::thread is finally scheduled, reading
        // the live value here would capture 1 too, and this worker would
        // never see a "change" for that first dispatch at all (silently
        // missing it, causing every barrier in that round to wait forever
        // for a participant that's never coming). Starting from the constant
        // 0 sidesteps the race entirely, since generation only ever counts
        // up from 0 via fetch_add -- the first real dispatch always bumps it
        // to 1, so "0 != current" is guaranteed true for a fresh worker
        // regardless of exactly when it starts relative to that first call.
        uint64_t lastSeenGraphGeneration = 0;

        // runGraphImpl() sizes the team at exactly `workers.size()` total
        // participants (the calling thread as ith==0, plus workers 0..size-2
        // as ith==1..size-1) -- deliberately ONE FEWER than the full worker
        // count, so team size == hardware_concurrency() exactly (no
        // oversubscription). The excluded last worker never checks
        // graphGeneration at all and is never part of any barrier -- it
        // stays fully available for FastSlot/legacy-queue parallelFor()
        // duty. This matters a lot in practice: with team size ==
        // threadCount()+1, every barrier crossing has to wait for whichever
        // of the N+1 busy-spinning threads the OS last preempted (since N+1
        // threads compete for only N cores), measured at ~2ms/crossing --
        // catastrophic for a real decode graph's ~2900 nodes. Excluding one
        // worker removes the oversubscription entirely.
        bool participatesInGraphTeam = (workerIndex + 1 < totalWorkers);

        for (;;)
        {
            bool haveTask = false;
            bool haveGraphWork = false;

            auto checkWork = [&]() -> bool
            {
                if (slot.hasTask.load(std::memory_order_acquire))
                {
                    haveTask = true;
                    return true;
                }
                if (participatesInGraphTeam && graphGeneration.load(std::memory_order_acquire) != lastSeenGraphGeneration)
                {
                    haveGraphWork = true;
                    return true;
                }
                return false;
            };

            for (int i = 0; i < kSpinPauseIterations; i++)
            {
                if (checkWork())
                    break;
                if (stop.load(std::memory_order_relaxed))
                    return;
                cpuRelax();
            }

            if (!haveTask && !haveGraphWork)
            {
                for (int i = 0; i < kSpinYieldIterations; i++)
                {
                    if (checkWork())
                        break;
                    if (stop.load(std::memory_order_relaxed))
                        return;
                    std::this_thread::yield();
                }
            }

            std::function<void()> legacyTask;
            bool haveLegacyTask = false;

            if (!haveTask && !haveGraphWork)
            {
                std::unique_lock<std::mutex> lock(mutex);
                slot.waitState.store(WorkerWaitState::Blocked, std::memory_order_release);
                if (!checkWork() && queue.empty() && !stop.load(std::memory_order_relaxed))
                {
                    // Closes the spin/block race: any producer that reads
                    // `waitState == Blocked` does so no earlier than this
                    // point, and must acquire `mutex` (held here) before its
                    // notify_all() -- the standard condvar no-lost-wakeup
                    // argument. Any producer that instead reads `Spinning`
                    // did its hasTask store strictly before that read
                    // (program order + acquire/release), so this re-check
                    // below already covers that case without needing a notify.
                    cv.wait(lock, [this, &slot, &lastSeenGraphGeneration, participatesInGraphTeam]
                            { return stop.load(std::memory_order_relaxed) || !queue.empty() ||
                                     slot.hasTask.load(std::memory_order_acquire) ||
                                     (participatesInGraphTeam &&
                                      graphGeneration.load(std::memory_order_acquire) != lastSeenGraphGeneration); });
                }
                slot.waitState.store(WorkerWaitState::Spinning, std::memory_order_relaxed);

                if (slot.hasTask.load(std::memory_order_acquire))
                {
                    haveTask = true;
                }
                else if (participatesInGraphTeam && graphGeneration.load(std::memory_order_acquire) != lastSeenGraphGeneration)
                {
                    haveGraphWork = true;
                }
                else if (!queue.empty())
                {
                    legacyTask = std::move(queue.front());
                    queue.pop_front();
                    haveLegacyTask = true;
                }
                else if (stop.load(std::memory_order_relaxed))
                {
                    return;
                }
            }

            if (haveLegacyTask)
            {
                legacyTask();
                continue;
            }

            if (haveGraphWork)
            {
                lastSeenGraphGeneration = graphGeneration.load(std::memory_order_acquire);
                int ith = static_cast<int>(workerIndex) + 1;
                int nth = graphNth;
                const std::function<void(int, int)> *body = graphBody;
                tl_insideGraphTeam = true;
                (*body)(ith, nth);
                tl_insideGraphTeam = false;
                continue;
            }

            if (haveTask)
            {
                // Copy the payload into locals before clearing either flag --
                // once `claimed` is released, a new producer may immediately
                // overwrite the slot's fields, including while this chunk of
                // work is still running (the slot itself is no longer touched
                // past this point, only these locals are).
                const std::function<void(int64_t, int64_t)> *body = slot.body;
                int64_t chunkBegin = slot.chunkBegin;
                int64_t chunkEnd = slot.chunkEnd;
                std::latch *done = slot.done;
                slot.hasTask.store(false, std::memory_order_relaxed);
                slot.claimed.store(false, std::memory_order_release);
                (*body)(chunkBegin, chunkEnd);
                done->count_down();
            }
        }
    }
};

ThreadPool::ThreadPool() : impl(new Impl())
{
    unsigned n = std::max(1u, std::thread::hardware_concurrency());
    impl->fastSlots = std::vector<FastSlot>(n);
    impl->workers.reserve(n);
    // Pass `n` (a captured value, fixed at this point) into workerLoop rather
    // than having it read `workers.size()` live -- a freshly spawned thread
    // can start executing workerLoop() while THIS loop is still in the
    // middle of adding later workers via emplace_back(), so `workers.size()`
    // read from inside an early-started thread could observe a partial count
    // (e.g. 1, if worker 0 starts running before workers 1..5 are added),
    // silently miscomputing which workers participate in the graph team.
    for (unsigned i = 0; i < n; i++)
        impl->workers.emplace_back([this, i, n] { impl->workerLoop(i, n); });
}

ThreadPool::~ThreadPool()
{
    {
        std::lock_guard<std::mutex> lock(impl->mutex);
        impl->stop.store(true, std::memory_order_relaxed);
    }
    impl->cv.notify_all();
    for (auto &t : impl->workers)
        t.join();
    delete impl;
}

unsigned ThreadPool::threadCount() const
{
    return static_cast<unsigned>(impl->workers.size());
}

void ThreadPool::submit(std::function<void()> task)
{
    {
        std::lock_guard<std::mutex> lock(impl->mutex);
        impl->queue.push_back(std::move(task));
    }
    impl->cv.notify_one();
}

ThreadPool &systems::leal::campello_nn::sharedThreadPool()
{
    static ThreadPool pool;
    return pool;
}

void systems::leal::campello_nn::parallelForImpl(
    int64_t begin, int64_t end, int64_t grainSize,
    const std::function<void(int64_t, int64_t)> &body)
{
    if (tl_insideGraphTeam)
        throw std::runtime_error(
            "campello_nn: parallelFor() called from inside runGraph()'s node-team loop -- "
            "every worker thread is parked servicing the graph team, not parallelFor()'s "
            "fast-slot/queue handoff, so this would deadlock");

    int64_t total = end - begin;
    ThreadPool &pool = sharedThreadPool();
    int64_t maxChunks = static_cast<int64_t>(pool.threadCount());

    int64_t numChunks = std::min(maxChunks, total / std::max<int64_t>(1, grainSize));
    if (numChunks < 2)
    {
        body(begin, end);
        return;
    }

    int64_t chunkSize = (total + numChunks - 1) / numChunks;
    numChunks = (total + chunkSize - 1) / chunkSize;

    std::latch done(numChunks - 1);
    for (int64_t i = 0; i < numChunks - 1; i++)
    {
        int64_t chunkBegin = begin + i * chunkSize;
        int64_t chunkEnd = std::min(chunkBegin + chunkSize, end);

        FastSlot &slot = pool.impl->fastSlots[static_cast<size_t>(i)];
        bool expected = false;
        if (slot.claimed.compare_exchange_strong(expected, true, std::memory_order_acq_rel))
        {
            slot.body = &body;
            slot.chunkBegin = chunkBegin;
            slot.chunkEnd = chunkEnd;
            slot.done = &done;
            slot.hasTask.store(true, std::memory_order_release);
            if (slot.waitState.load(std::memory_order_acquire) == WorkerWaitState::Blocked)
            {
                std::lock_guard<std::mutex> lock(pool.impl->mutex);
                pool.impl->cv.notify_all();
            }
        }
        else
        {
            // Slot already claimed by a concurrent producer -- dead code in
            // the confirmed single-producer production workload (see
            // ThreadPool::submit()'s doc comment), exercised only by the
            // concurrent-producer stress test. Falls back to the
            // general-purpose queue exactly as before this change.
            pool.submit([&body, chunkBegin, chunkEnd, &done]
                        { body(chunkBegin, chunkEnd); done.count_down(); });
        }
    }

    // Run the last chunk inline on the calling thread instead of submitting it,
    // so the calling thread does useful work while waiting rather than idling.
    int64_t lastBegin = begin + (numChunks - 1) * chunkSize;
    body(lastBegin, end);

    done.wait();
}

void systems::leal::campello_nn::runGraphImpl(const std::function<void(int, int)> &nodeLoopBody)
{
    ThreadPool &pool = sharedThreadPool();
    // Deliberately `threadCount()`, not `threadCount()+1`: team size (calling
    // thread as ith==0, plus workers 0..threadCount()-2 as ith==1..nth-1) is
    // sized to match the core count exactly, not oversubscribe it by one --
    // see workerLoop()'s `participatesInGraphTeam` comment for why that one
    // thread of oversubscription turns every barrier crossing catastrophic
    // (measured ~2ms/crossing). The last worker (index threadCount()-1) never
    // participates in graph-team duty, staying available for
    // parallelFor()'s FastSlot/legacy-queue handoff instead.
    int nth = static_cast<int>(pool.threadCount());

    if (nth <= 1)
    {
        // Only possible if the pool has exactly 1 worker thread total (e.g.
        // a single-core machine) -- no room for any worker to join the team
        // without reintroducing oversubscription, so run fully serial.
        nodeLoopBody(0, 1);
        return;
    }

    pool.impl->graphNth = nth;
    pool.impl->graphBody = &nodeLoopBody;
    // release: everything written above (graphNth/graphBody) must be visible
    // to any worker that observes this new generation value.
    pool.impl->graphGeneration.fetch_add(1, std::memory_order_release);
    {
        // Always take the mutex here because workers may be doing hybrid
        // poll/wait (mirrors the exact same rationale as parallelForImpl's
        // fast-slot notify above) -- wakes any worker currently Blocked.
        std::lock_guard<std::mutex> lock(pool.impl->mutex);
        pool.impl->cv.notify_all();
    }

    tl_insideGraphTeam = true;
    nodeLoopBody(0, nth);
    tl_insideGraphTeam = false;
    // No separate join needed: nodeLoopBody's own trailing graphBarrier()
    // crossing only returns once every one of the nth participants has
    // arrived, so by the time this call returns, every worker's own call
    // into nodeLoopBody has already returned too (see ComputeBarrier's
    // comment for why this holds even across back-to-back runGraph() calls).
}

void systems::leal::campello_nn::graphBarrier()
{
    ThreadPool &pool = sharedThreadPool();
    computeBarrierWait(pool.impl->graphBarrierState, pool.impl->graphNth);
}

#endif // CAMPELLO_NN_CPU_THREADING_ENABLED
