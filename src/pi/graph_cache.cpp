#include <campello_nn/graph_cache.hpp>
#include <campello_nn/graph_builder.hpp>
#include <fstream>
#include <stdexcept>
#include "ir.hpp"
#include "ir_serialization.hpp"

using namespace systems::leal::campello_nn;

// Scans the serialized buffer twice — once here (a lightweight header-only
// pass for the input/output descriptor maps, via deserializeGraphIRHeader(),
// which never allocates/copies any node's constantBytes) and once inside
// GraphBuilder::deserialize() (the real, full parse for compilation, which
// does materialize constantBytes since that's the actual weight data the
// compiled graph needs). Previously this first pass called the *full*
// deserializeGraphIR() just to read node kind/name/dataType/shape off of
// it — for an LLM-sized graph, that meant briefly holding two complete extra
// copies of every weight tensor's bytes (this wasted one, plus the
// heap-allocated `bytes` buffer passed in from loadGraphFromFile() below)
// purely to compute the two maps below, none of which touch weight bytes at
// all. See ir_serialization.hpp's GraphIRNodeHeader for what's actually read.
GraphCacheResult systems::leal::campello_nn::loadGraphFromMemory(std::shared_ptr<Context> context, const uint8_t *data, size_t size)
{
    GraphIRHeader header = deserializeGraphIRHeader(data, size);

    GraphCacheResult result;
    for (const GraphIRNodeHeader &node : header.nodes)
        if (node.kind == OpKind::Input)
            result.inputs[node.name] = TensorDescriptor{node.dataType, node.shape, false, true};
    for (const auto &[name, nodeIndex] : header.outputs)
    {
        const GraphIRNodeHeader &node = header.nodes[nodeIndex];
        result.outputs[name] = TensorDescriptor{node.dataType, node.shape, true, false};
    }

    result.graph = GraphBuilder::deserialize(context, data, size);
    return result;
}

GraphCacheResult systems::leal::campello_nn::loadGraphFromFile(std::shared_ptr<Context> context, const std::string &path)
{
    std::ifstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("campello_nn: loadGraphFromFile() cannot open '" + path + "'");
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return loadGraphFromMemory(context, bytes.data(), bytes.size());
}

void systems::leal::campello_nn::saveGraphToFile(const std::vector<uint8_t> &serializedGraph, const std::string &path)
{
    std::ofstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("campello_nn: saveGraphToFile() cannot open '" + path + "' for writing");
    f.write((const char *)serializedGraph.data(), (std::streamsize)serializedGraph.size());
}
