#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>
#include "../pi/ir.hpp"
#include "cpu_value.hpp"
#include "strides.hpp"

namespace systems::leal::campello_nn
{

    // Identifies one participant in the graph-team's cooperative node loop
    // (see thread_pool.hpp's runGraph()): `ith` in [0,nth), `nth` the total
    // number of participating threads for this dispatch() call (the calling
    // thread plus every pool worker). Ops that split their own work across
    // threads use these directly (contiguous per-thread slice of their own
    // parallelization axis); the others just check `ith == 0`.
    struct ComputeParams
    {
        int ith;
        int nth;
    };

    // Contiguous (not strided) per-thread slice of a `total`-sized job space
    // for a `ComputeParams`-driven op: keeps each thread's read/write region a
    // single contiguous block (unit-stride SIMD, cache/prefetcher-friendly)
    // instead of round-robin, which would break vectorization and cause
    // cache-line ping-pong between threads.
    inline void computeChunkRange(int64_t total, int ith, int nth, int64_t &begin, int64_t &end)
    {
        int64_t chunk = (total + nth - 1) / nth;
        begin = std::min<int64_t>(static_cast<int64_t>(ith) * chunk, total);
        end = std::min<int64_t>(begin + chunk, total);
    }

    // Calls `body(begin, end)` with this thread's share of [0, total), if it has one.
    // `grain` is how many are worth a thread: below two of them, thread 0 does it all.
    // Shares start at multiples of `unit`.
    template <class Body>
    void forMyShare(int64_t total, int64_t grain, int64_t unit, ComputeParams cp, Body &&body)
    {
        const int64_t shares = std::clamp<int64_t>(total / std::max<int64_t>(grain, 1), 1, cp.nth);
        if (cp.ith >= shares)
            return;
        const int64_t units = (total + unit - 1) / unit;
        const int64_t begin = units * cp.ith / shares * unit;
        const int64_t end = std::min(units * (cp.ith + 1) / shares * unit, total);
        if (begin < end)
            body(begin, end);
    }

    /**
     * @brief Evaluates one IR node on the CPU, reading already-computed `values[node.inputs[*]]`
     * and writing the result into `values[selfIndex]`.
     *
     * Does not handle `Input`/`Constant` — those are populated directly by the caller
     * (binding the dispatch-time tensor / baked constant bytes) before this runs.
     *
     * Called once per graph-team participant (see `ComputeParams`) for every
     * non-Input/Constant node, every `dispatch()` call: most ops split their work
     * among the threads (see `forMyShare()`).
     */
    void evalNode(const Node &node, size_t selfIndex, std::vector<CpuValue> &values, ComputeParams cp);

    /// Throws if the CPU has no kernel for the node's data type. Called before the threads
    /// start: an exception in one of them would end the program.
    void requireSupportedType(const Node &node);

    // Temporary profiling hook (CAMPELLO_NN_PROFILE_NODEKIND=1): prints a
    // per-OpKind time breakdown for the node evaluations since the last call
    // and resets the accumulators. No-op when the env var isn't set. See
    // campello_cpu_threading_investigation memory for why this exists.
    void dumpAndResetNodeKindProfile();

    // "Get-or-allocate": ensures `v` is exactly this Float32/Int8 shape, resizing
    // only if the byte size doesn't already match. `v` is always one of
    // CpuGraph::nodeValues' persistent per-node slots. Called exactly once per
    // node, from CpuBackend::compileGraph() (cpu_backend.cpp) -- not from
    // evalXxx() at dispatch() time -- since every node's shape/dtype is static
    // once a graph is compiled, and evalXxx bodies may run under multiple
    // threads simultaneously (see thread_pool.hpp's graph-team dispatch), where
    // every thread calling this on the same values[selfIndex] would otherwise
    // be a data race.
    inline void ensureFloatValue(CpuValue &v, const std::vector<int64_t> &shape)
    {
        v.dataType = DataType::Float32;
        v.shape = shape;
        size_t bytes = (size_t)numElements(shape) * sizeof(float);
        if (v.bytes.size() != bytes)
            v.bytes.resize(bytes);
    }

    inline void ensureInt8Value(CpuValue &v, const std::vector<int64_t> &shape)
    {
        v.dataType = DataType::Int8;
        v.shape = shape;
        size_t bytes = (size_t)numElements(shape);
        if (v.bytes.size() != bytes)
            v.bytes.resize(bytes);
    }

} // namespace systems::leal::campello_nn
