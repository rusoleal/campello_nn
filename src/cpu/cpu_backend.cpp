#include <cstring>
#include <stdexcept>
#include <utility>
#include <campello_nn/float16.hpp>
#include "cpu_backend.hpp"
#include "cpu_tensor.hpp"
#include "cpu_graph.hpp"
#include "cpu_fence.hpp"
#include "cpu_value.hpp"
#include "ops.hpp"
#include "strides.hpp"
#include "thread_pool.hpp"

using namespace systems::leal::campello_nn;

namespace
{
    size_t elementByteSize(DataType dt)
    {
        switch (dt)
        {
        case DataType::Float32:
        case DataType::Int32:
        case DataType::Uint32:
            return 4;
        case DataType::Float16:
            return 2;
        case DataType::Int8:
            return 1;
        }
        throw std::runtime_error("campello_nn: unknown DataType");
    }

    // The CPU backend computes every op in Float32 internally (the reference/
    // correctness path, not a performance path) — Float16 tensors are decoded to
    // Float32 right when an Input/Constant node is populated, and re-encoded only
    // when writing the final result into a Float16-declared output Tensor. Every
    // kernel in ops.cpp is therefore unaware Float16 exists at all.
    void decodeIntoValue(const std::vector<uint8_t> &srcBytes, DataType declaredType, CpuValue &dst)
    {
        if (declaredType == DataType::Float16)
        {
            size_t count = srcBytes.size() / sizeof(uint16_t);
            if (dst.bytes.size() != count * sizeof(float))
                dst.bytes.resize(count * sizeof(float));
            const uint16_t *h = (const uint16_t *)srcBytes.data();
            float *f = (float *)dst.bytes.data();
            for (size_t k = 0; k < count; k++)
                f[k] = decodeFloat16(h[k]);
            dst.dataType = DataType::Float32;
        }
        else
        {
            if (dst.bytes.size() != srcBytes.size())
                dst.bytes.resize(srcBytes.size());
            std::memcpy(dst.bytes.data(), srcBytes.data(), srcBytes.size());
            dst.dataType = declaredType;
        }
    }

    // Compile-time-only variant: moves srcBytes into dst instead of copying,
    // since the caller (compileGraph(), decoding a Constant node once) uniquely
    // owns node.constantBytes and never needs it again afterward — unlike
    // decodeIntoValue()'s Input-path caller, whose source (a CpuTensor's buffer)
    // must survive the call.
    void decodeConstantIntoValue(std::vector<uint8_t> &srcBytes, DataType declaredType, CpuValue &dst)
    {
        if (declaredType == DataType::Float16)
        {
            size_t count = srcBytes.size() / sizeof(uint16_t);
            dst.bytes.resize(count * sizeof(float));
            const uint16_t *h = (const uint16_t *)srcBytes.data();
            float *f = (float *)dst.bytes.data();
            for (size_t k = 0; k < count; k++)
                f[k] = decodeFloat16(h[k]);
            dst.dataType = DataType::Float32;
        }
        else
        {
            dst.bytes = std::move(srcBytes);
            dst.dataType = declaredType;
        }
    }

    void encodeFromValue(const CpuValue &src, DataType declaredType, std::vector<uint8_t> &dstBytes)
    {
        if (declaredType == DataType::Float16)
        {
            size_t count = src.bytes.size() / sizeof(float);
            dstBytes.resize(count * sizeof(uint16_t));
            const float *f = (const float *)src.bytes.data();
            uint16_t *h = (uint16_t *)dstBytes.data();
            for (size_t k = 0; k < count; k++)
                h[k] = encodeFloat16(f[k]);
        }
        else
        {
            dstBytes = src.bytes;
        }
    }
}

void *CpuBackend::createTensor(const TensorDescriptor &desc)
{
    auto t = new CpuTensor();
    t->desc = desc;
    t->bytes.resize(elementByteSize(desc.dataType) * numElements(desc.shape));
    return t;
}

void CpuBackend::destroyTensor(void *native)
{
    delete (CpuTensor *)native;
}

void CpuBackend::writeTensor(void *native, const void *data, size_t size)
{
    auto t = (CpuTensor *)native;
    if (size > t->bytes.size())
        throw std::runtime_error("campello_nn: write() exceeds tensor capacity");
    std::memcpy(t->bytes.data(), data, size);
}

void CpuBackend::readTensor(void *native, void *data, size_t size)
{
    auto t = (CpuTensor *)native;
    if (size > t->bytes.size())
        throw std::runtime_error("campello_nn: read() exceeds tensor capacity");
    std::memcpy(data, t->bytes.data(), size);
}

void *CpuBackend::compileGraph(GraphIR ir)
{
    auto g = new CpuGraph();
    // Every Constant node (model weights) is decoded exactly once, here, into
    // its persistent nodeValues[] slot -- dispatch() no longer touches
    // node.constantBytes at all, so this can't be a per-token cost regardless
    // of how many times this compiled graph is dispatched. constantBytes is
    // cleared right after each is consumed, so the raw quantized/encoded bytes
    // never exist twice in memory (matching GpuBackend/MpsBackend's
    // compileGraph()), matching the same rationale as those backends' earlier
    // memory fix.
    //
    // Every other (non-Input) node's output slot is also pre-sized/tagged here,
    // not lazily on first dispatch() as evalXxx used to do via
    // ensureFloatValue()/ensureInt8Value() -- once an op can run under multiple
    // threads simultaneously (see thread_pool.hpp's graph-team dispatch), every
    // participating thread calling those on the *same* values[selfIndex] would
    // be a real data race (concurrent resize()). Node shapes/dtypes are static
    // once compiled, so this is a one-time cost, not a per-dispatch one. Input
    // slots are intentionally left unsized here -- they're populated by
    // decodeIntoValue() at dispatch() time (thread-0-only, never contended),
    // which already grows them to the right size on first use.
    g->nodeValues.resize(ir.nodes.size());
    for (size_t i = 0; i < ir.nodes.size(); i++)
    {
        Node &node = ir.nodes[i];
        if (node.kind == OpKind::Constant)
        {
            decodeConstantIntoValue(node.constantBytes, node.dataType, g->nodeValues[i]);
            g->nodeValues[i].shape = node.shape;
            node.constantBytes.clear();
            node.constantBytes.shrink_to_fit();
        }
        else if (node.kind != OpKind::Input)
        {
            if (node.dataType == DataType::Int8)
                ensureInt8Value(g->nodeValues[i], node.shape);
            else
                ensureFloatValue(g->nodeValues[i], node.shape);
        }
    }
    g->ir = std::move(ir);
    return g;
}

void CpuBackend::destroyGraph(void *native)
{
    delete (CpuGraph *)native;
}

void *CpuBackend::dispatch(
    void *compiledGraph,
    const std::unordered_map<std::string, void *> &inputs,
    const std::unordered_map<std::string, void *> &outputs)
{
    auto g = (CpuGraph *)compiledGraph;
    size_t n = g->ir.nodes.size();
    std::vector<CpuValue> &values = g->nodeValues;

    // Before the threads start, so that the caller can catch what this throws.
    for (const Node &node : g->ir.nodes)
    {
        requireSupportedType(node);
        if (node.kind == OpKind::Input && inputs.find(node.name) == inputs.end())
            throw std::runtime_error("campello_nn: dispatch() missing input tensor '" + node.name + "'");
    }

    // One dispatch event for the whole graph (matches ggml/llama.cpp's actual
    // threading model -- see thread_pool.hpp's runGraph() doc comment):
    // every available thread (the calling thread as ith==0, plus every pool
    // worker) runs this same closure once, walking every node index in
    // lock-step. Input/Constant handling stays ith==0-only (Input genuinely
    // changes every dispatch and is cheap; Constant is already resident from
    // compileGraph()), but every thread still crosses the barrier at every
    // node index so indices never drift apart between threads -- mirrors
    // ggml skipping no-op nodes identically on every thread.
    auto nodeLoopBody = [&](int ith, int nth)
    {
        for (size_t i = 0; i < n; i++)
        {
            const Node &node = g->ir.nodes[i];
            if (ith == 0)
            {
                if (node.kind == OpKind::Input)
                {
                    auto t = (CpuTensor *)inputs.at(node.name);
                    decodeIntoValue(t->bytes, node.dataType, values[i]);
                    values[i].shape = node.shape;
                }
                else if (node.kind != OpKind::Constant)
                {
                    evalNode(node, i, values, ComputeParams{ith, nth});
                }
            }
            else if (node.kind != OpKind::Input && node.kind != OpKind::Constant)
            {
                evalNode(node, i, values, ComputeParams{ith, nth});
            }
            if (i + 1 < n)
                graphBarrier();
        }
        graphBarrier();
    };

    runGraph(nodeLoopBody);
    dumpAndResetNodeKindProfile();

    for (auto &[name, nodeIdx] : g->ir.outputs)
    {
        auto it = outputs.find(name);
        if (it == outputs.end())
            continue;
        auto t = (CpuTensor *)it->second;
        encodeFromValue(values[nodeIdx], g->ir.nodes[nodeIdx].dataType, t->bytes);
    }

    return new CpuFence{true};
}

bool CpuBackend::waitFence(void *fenceNative, uint64_t)
{
    return ((CpuFence *)fenceNative)->signaled;
}

bool CpuBackend::isFenceSignaled(void *fenceNative)
{
    return ((CpuFence *)fenceNative)->signaled;
}

void CpuBackend::destroyFence(void *fenceNative)
{
    delete (CpuFence *)fenceNative;
}
