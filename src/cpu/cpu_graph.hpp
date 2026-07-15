#pragma once

#include <vector>
#include "../pi/ir.hpp"
#include "cpu_value.hpp"

namespace systems::leal::campello_nn
{

    struct CpuGraph
    {
        GraphIR ir;

        // One persistent slot per IR node, allocated once in compileGraph() and
        // reused by every dispatch() call against this graph (node shapes are
        // static once compiled) — see cpu_backend.cpp. Constant nodes are decoded
        // directly into their slot at compile time and never touched again;
        // Input/compute nodes overwrite their slot's existing buffer in place on
        // every dispatch() instead of allocating a fresh one.
        std::vector<CpuValue> nodeValues;
    };

} // namespace systems::leal::campello_nn
