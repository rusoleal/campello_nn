#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>
#include <campello_nn/context.hpp>
#include <campello_nn/operand.hpp>
#include <campello_nn/graph.hpp>
#include <campello_nn/graph_info.hpp>
#include <campello_nn/descriptors/tensor_descriptor.hpp>
#include <campello_nn/descriptors/conv2d_descriptor.hpp>
#include <campello_nn/descriptors/pool2d_descriptor.hpp>
#include <campello_nn/descriptors/resize_descriptor.hpp>

namespace systems::leal::campello_nn
{

    /**
     * @brief Builds a compute graph of `Operand`s, then compiles it into a `Graph`.
     *
     * The core op set is the minimum needed to express a transformer block: attention
     * via `matmul`/`softmax`, `layerNorm`, `gelu`, and `gather` for embeddings.
     * `conv2d`/`maxPool2d`/`avgPool2d` extend this to vision/multimodal model support.
     */
    class GraphBuilder
    {
        void *native;

        friend GraphInfo internal::graphInfoForImport(const GraphBuilder &builder, const std::unordered_map<std::string, Operand> &outputs);

    public:
        explicit GraphBuilder(std::shared_ptr<Context> context);
        ~GraphBuilder();

        Operand input(const std::string &name, const TensorDescriptor &desc);

        /**
         * @brief Creates a Constant node from `data`/`size`, copied into the graph's IR.
         *
         * @param sharedKey If non-empty, backends that support it (currently only
         * GpuGeneric) may reuse a single backend buffer for every Constant across every
         * graph compiled against the same `Context` that passes the same `sharedKey` --
         * intended for weight tensors that are byte-identical across multiple graphs
         * built from the same underlying model (e.g. a decode graph and a batched-
         * prefill graph both binding the same `"model.layers.0...weight"` tensor),
         * avoiding a second resident copy of the weight. A mismatched size/dtype for a
         * repeated key throws at compile time rather than silently binding the wrong
         * buffer.
         *
         * **Caller-enforced precondition**: `sharedKey` values must be unique across
         * different logical weight sets that share a `Context` -- safe as long as one
         * `Context` is only ever used to compile graphs from a single loaded model (the
         * existing pattern everywhere in this codebase); reusing a `Context` across two
         * different checkpoints with colliding tensor names would silently serve the
         * first checkpoint's bytes into the second's graph. Leave empty (the default)
         * for anything that isn't a stable, cross-graph-identical weight.
         */
        Operand constant(const TensorDescriptor &desc, const void *data, size_t size,
                          const std::string &sharedKey = "");

        // elementwise / activation
        Operand add(Operand a, Operand b);
        Operand mul(Operand a, Operand b);
        Operand gelu(Operand x);
        Operand relu(Operand x);
        Operand sigmoid(Operand x);
        Operand softmax(Operand x, int32_t axis);
        Operand layerNorm(Operand x, Operand scale, Operand bias, float eps);
        // LLaMA-style RMSNorm: normalizes over the last axis like layerNorm, but
        // without mean-centering or a bias/shift term — out = x * rsqrt(mean(x^2) + eps) * scale.
        Operand rmsNorm(Operand x, Operand scale, float eps);
        // Rotary position embedding (GPT-NeoX/LLaMA "rotate-half" convention), composed
        // from existing ops (slice/concat/mul/add) rather than a dedicated IR op — works
        // on every backend automatically. `x`'s last dimension must be even; `cos`/`sin`
        // must be broadcastable against `x` (same rules as add()/mul()).
        // out = x * cos + rotateHalf(x) * sin, where rotateHalf splits the last dim in
        // half and returns concat(-secondHalf, firstHalf).
        Operand rotaryEmbedding(Operand x, Operand cos, Operand sin);

        // linear algebra
        Operand matmul(Operand a, Operand b);
        Operand gemm(Operand a, Operand b, Operand c, float alpha, float beta);

        // shape manipulation
        Operand reshape(Operand x, const std::vector<int64_t> &shape);
        Operand transpose(Operand x, const std::vector<int32_t> &perm);
        Operand concat(const std::vector<Operand> &xs, int32_t axis);
        Operand slice(Operand x, const std::vector<int64_t> &starts, const std::vector<int64_t> &sizes);
        Operand gather(Operand data, Operand indices, int32_t axis); // embedding lookup

        // vision
        Operand conv2d(Operand input, Operand weights, const Conv2dDescriptor &desc);
        Operand maxPool2d(Operand x, const Pool2dDescriptor &desc);
        Operand avgPool2d(Operand x, const Pool2dDescriptor &desc);
        Operand resize(Operand x, const ResizeDescriptor &desc);

        // NCHW; mean/variance are given (inference-mode running stats), not computed
        // from `x` — matching ONNX/PyTorch BatchNorm2d at inference time.
        Operand batchNorm(Operand x, Operand mean, Operand variance, Operand scale, Operand bias, float eps);
        // NCHW; mean/variance are computed per-(N,C) over the spatial (H,W) axes, like
        // layerNorm but over spatial axes with channel-broadcast scale/bias.
        Operand instanceNorm(Operand x, Operand scale, Operand bias, float eps);

        // quantization (per-tensor scale/zero-point, matching ONNX QuantizeLinear/
        // DequantizeLinear and MPSGraph's quantizeTensor:/dequantizeTensor: scalar overloads)
        Operand quantizeLinear(Operand x, float scale, int32_t zeroPoint);   // float -> Int8
        Operand dequantizeLinear(Operand x, float scale, int32_t zeroPoint); // Int8 -> Float32
        // Weight-only quantization: dequantizes weightInt8 then matmuls with activation.
        // Neither MPSGraph nor the CPU backend has a dedicated int8xint8 GEMM kernel, so
        // this is the realistic deployment pattern (int8 storage, float32 compute).
        Operand quantizedMatmul(Operand activation, Operand weightInt8, float weightScale, int32_t weightZeroPoint);

        // GGML block-quantized matmul. `weightRaw` must be a constant Operand created
        // from the raw GGUF tensor bytes with DataType::Int8 and shape {byteLength}.
        // `ggmlType` is the GGML quantization type enum value (e.g. 2 for Q4_0, 8 for
        // Q8_0, 12 for Q4_K). `weightShape` is the logical unquantized weight shape
        // [inFeatures, outFeatures]. The activation's last two dimensions must be
        // [..., M, inFeatures]; output is [..., M, outFeatures] in Float32.
        Operand ggmlQuantizedMatmul(Operand activation, Operand weightRaw, int32_t ggmlType,
                                    const std::vector<int64_t> &weightShape);

        // Grouped-query batched matmul: `a` is [batchA, M, K]; `bCompact` is
        // [batchB, N, K] if transposeB (computes a[h] @ bCompact[h/groupSize]^T) or
        // [batchB, K, N] otherwise (computes a[h] @ bCompact[h/groupSize]), where
        // groupSize = batchA / batchB (batchA must be an exact multiple of batchB).
        // Output is [batchA, M, N].
        //
        // This exists specifically so GQA attention (Llama-family models: fewer KV
        // heads than query heads) never has to physically replicate K/V up to the
        // full query head count via slice()+concat() before the batched attention
        // matmul — every attention head reads directly from its shared KV head's
        // buffer instead of a per-head copy, matching how llama.cpp's attention
        // kernels handle GQA. Only implemented on the Cpu and GpuGeneric backends —
        // MPSGraph/DirectML graphs must keep using slice()+concat()+matmul(); check
        // `Context::deviceType()` before choosing which shape to build.
        Operand gqaMatMul(Operand a, Operand bCompact, bool transposeB);

        std::shared_ptr<Graph> build(const std::unordered_map<std::string, Operand> &outputs);

        // Serializes the same backend-agnostic IR `build()` would otherwise compile,
        // without compiling it — for caching to disk (see graph_cache.hpp). Bytes are
        // versioned; reload with `deserialize()` or graph_cache.hpp's `loadGraphFrom*`.
        //
        // If you need *both* the compiled graph and the serialized cache bytes (the
        // common "compile once, also write a .cache file" pattern), prefer
        // buildAndSerialize() instead of calling this followed by build(): calling
        // both separately means this function must take its own copy of the whole
        // IR (since build() still needs the original afterward) — for a weight-heavy
        // model, a real, measured multi-GB transient. buildAndSerialize() extracts
        // the IR once and reuses it for both, with no such copy.
        std::vector<uint8_t> serialize(const std::unordered_map<std::string, Operand> &outputs);

        // Compiles a graph directly from bytes produced by `serialize()`, skipping
        // GraphBuilder reconstruction (op-by-op calls or re-parsing a source model
        // file). Throws std::runtime_error on corrupt/unsupported-version data.
        static std::shared_ptr<Graph> deserialize(std::shared_ptr<Context> context, const uint8_t *data, size_t size);

        // Combines build() + serialize() into a single pass over one shared IR
        // instead of two separate calls each requiring their own full copy of it
        // (see serialize()'s doc comment above) — the preferred way to get both a
        // compiled graph and its cacheable bytes together, e.g. for a
        // build-or-load-from-cache decode graph. Consumes (moves out of) this
        // builder's IR exactly once, same as a bare build() call would.
        struct BuildAndSerializeResult
        {
            std::shared_ptr<Graph> graph;
            std::vector<uint8_t> serializedGraph;
        };
        BuildAndSerializeResult buildAndSerialize(const std::unordered_map<std::string, Operand> &outputs);
    };

} // namespace systems::leal::campello_nn
