#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>
#include "ir.hpp"

namespace systems::leal::campello_nn
{

    // Binary (de)serialization of the backend-agnostic GraphIR — lets a compiled
    // graph's IR be cached to disk and reloaded without re-running GraphBuilder
    // calls or re-parsing a source model file (ONNX/TFLite). Versioned via a
    // magic+version header; deserializeGraphIR() throws std::runtime_error on a
    // bad magic, an unsupported version, or a truncated buffer.
    std::vector<uint8_t> serializeGraphIR(const GraphIR &ir);
    GraphIR deserializeGraphIR(const uint8_t *data, size_t size);

    // Lightweight per-node metadata needed to build graph_cache.cpp's
    // input/output TensorDescriptor maps -- everything a Node has *except*
    // constantBytes/inputs/attrs. Deliberately not the full Node: reading
    // only this avoids allocating+copying every weight tensor's bytes just to
    // report shapes, which (for an LLM-sized graph) previously meant a full,
    // wasted multi-GB deserialization pass before the real one.
    struct GraphIRNodeHeader
    {
        OpKind kind;
        DataType dataType;
        std::vector<int64_t> shape;
        std::string name;
    };

    struct GraphIRHeader
    {
        std::vector<GraphIRNodeHeader> nodes;
        std::vector<std::pair<std::string, size_t>> outputs;
    };

    // Same validation (magic/version/truncation) as deserializeGraphIR(), but
    // skips over (never allocates/copies) every node's constantBytes and
    // non-shape attributes.
    GraphIRHeader deserializeGraphIRHeader(const uint8_t *data, size_t size);

} // namespace systems::leal::campello_nn
