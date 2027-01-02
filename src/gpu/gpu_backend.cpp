#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <campello_gpu/device.hpp>

#include "gpu_backend.hpp"
#include "../pi/ir.hpp"

#if defined(__APPLE__)
#include "shaders/relu_metallib.hpp"
#include "shaders/relu_f16_metallib.hpp"
#include "shaders/add_metallib.hpp"
#include "shaders/add_f16_metallib.hpp"
#include "shaders/matmul_metallib.hpp"
#include "shaders/matmul_f16_metallib.hpp"
#include "shaders/mul_metallib.hpp"
#include "shaders/mul_f16_metallib.hpp"
#include "shaders/sigmoid_metallib.hpp"
#include "shaders/sigmoid_f16_metallib.hpp"
#include "shaders/gelu_metallib.hpp"
#include "shaders/gelu_f16_metallib.hpp"
#include "shaders/layernorm_metallib.hpp"
#include "shaders/layernorm_f16_metallib.hpp"
#include "shaders/rmsnorm_metallib.hpp"
#include "shaders/rmsnorm_f16_metallib.hpp"
#include "shaders/transpose_metallib.hpp"
#include "shaders/transpose_f16_metallib.hpp"
#include "shaders/slice_metallib.hpp"
#include "shaders/slice_f16_metallib.hpp"
#include "shaders/concat_metallib.hpp"
#include "shaders/concat_f16_metallib.hpp"
#include "shaders/gather_metallib.hpp"
#include "shaders/gather_f16_metallib.hpp"
#include "shaders/gemm_metallib.hpp"
#include "shaders/gemm_f16_metallib.hpp"
#include "shaders/softmax_metallib.hpp"
#include "shaders/softmax_f16_metallib.hpp"
#include "shaders/conv2d_metallib.hpp"
#include "shaders/conv2d_f16_metallib.hpp"
#include "shaders/im2col_metallib.hpp"
#include "shaders/im2col_f16_metallib.hpp"
#include "shaders/conv_gemm_metallib.hpp"
#include "shaders/conv_gemm_f16_metallib.hpp"
#include "shaders/conv_fused_metallib.hpp"
#include "shaders/conv_fused_f16_metallib.hpp"
#include "shaders/conv_fused_bn_metallib.hpp"
#include "shaders/conv_fused_bn_f16_metallib.hpp"
#include "shaders/pool2d_metallib.hpp"
#include "shaders/pool2d_f16_metallib.hpp"
#include "shaders/resize_metallib.hpp"
#include "shaders/resize_f16_metallib.hpp"
#include "shaders/batchnorm_metallib.hpp"
#include "shaders/batchnorm_f16_metallib.hpp"
#include "shaders/instancenorm_metallib.hpp"
#include "shaders/instancenorm_f16_metallib.hpp"
#include "shaders/quantize_linear_metallib.hpp"
#include "shaders/quantize_linear_f16_metallib.hpp"
#include "shaders/dequantize_linear_metallib.hpp"
#include "shaders/dequantize_linear_f16_metallib.hpp"
#include "shaders/broadcast_binary_metallib.hpp"
#include "shaders/broadcast_binary_f16_metallib.hpp"
#include "shaders/ggml_quantized_matmul_metallib.hpp"
#include "shaders/ggml_quantized_matmul_f16_metallib.hpp"
#include "shaders/gqa_matmul_metallib.hpp"
#include "shaders/gqa_matmul_f16_metallib.hpp"
#elif !defined(_WIN32)
#include "shaders/relu_spv.hpp"
#include "shaders/relu_f16_spv.hpp"
#include "shaders/add_spv.hpp"
#include "shaders/add_f16_spv.hpp"
#include "shaders/matmul_spv.hpp"
#include "shaders/matmul_f16_spv.hpp"
#include "shaders/mul_spv.hpp"
#include "shaders/mul_f16_spv.hpp"
#include "shaders/sigmoid_spv.hpp"
#include "shaders/sigmoid_f16_spv.hpp"
#include "shaders/gelu_spv.hpp"
#include "shaders/gelu_f16_spv.hpp"
#include "shaders/layernorm_spv.hpp"
#include "shaders/layernorm_f16_spv.hpp"
#include "shaders/rmsnorm_spv.hpp"
#include "shaders/rmsnorm_f16_spv.hpp"
#include "shaders/transpose_spv.hpp"
#include "shaders/transpose_f16_spv.hpp"
#include "shaders/slice_spv.hpp"
#include "shaders/slice_f16_spv.hpp"
#include "shaders/concat_spv.hpp"
#include "shaders/concat_f16_spv.hpp"
#include "shaders/gather_spv.hpp"
#include "shaders/gather_f16_spv.hpp"
#include "shaders/gemm_spv.hpp"
#include "shaders/gemm_f16_spv.hpp"
#include "shaders/softmax_spv.hpp"
#include "shaders/softmax_f16_spv.hpp"
#include "shaders/conv2d_spv.hpp"
#include "shaders/conv2d_f16_spv.hpp"
#include "shaders/im2col_spv.hpp"
#include "shaders/im2col_f16_spv.hpp"
#include "shaders/conv_gemm_spv.hpp"
#include "shaders/conv_gemm_f16_spv.hpp"
#include "shaders/conv_fused_spv.hpp"
#include "shaders/conv_fused_f16_spv.hpp"
#include "shaders/conv_fused_bn_spv.hpp"
#include "shaders/conv_fused_bn_f16_spv.hpp"
#include "shaders/pool2d_spv.hpp"
#include "shaders/pool2d_f16_spv.hpp"
#include "shaders/resize_spv.hpp"
#include "shaders/resize_f16_spv.hpp"
#include "shaders/batchnorm_spv.hpp"
#include "shaders/batchnorm_f16_spv.hpp"
#include "shaders/instancenorm_spv.hpp"
#include "shaders/instancenorm_f16_spv.hpp"
#include "shaders/quantize_linear_spv.hpp"
#include "shaders/quantize_linear_f16_spv.hpp"
#include "shaders/dequantize_linear_spv.hpp"
#include "shaders/dequantize_linear_f16_spv.hpp"
#include "shaders/broadcast_binary_spv.hpp"
#include "shaders/broadcast_binary_f16_spv.hpp"
#include "shaders/gqa_matmul_spv.hpp"
#include "shaders/gqa_matmul_f16_spv.hpp"
#endif
// _WIN32 (DirectX12): no precompiled bytecode shipped yet — src/gpu/shaders/
// *.hlsl are written against real D3D12/HLSL semantics but unverified (no
// Windows toolchain available where they were written). GpuBackend throws a
// clear message on that platform instead of silently failing — see
// loadShaderModule() below.

using namespace systems::leal::campello_nn;
namespace cgpu = systems::leal::campello_gpu;

namespace
{
    // campello_gpu's BufferUsage/ShaderStage are plain `enum class` types with no
    // operator| overload anywhere in the library (confirmed by searching its
    // headers and sources directly — its own internal code combines flags via
    // `(int)usage & (int)BufferUsage::X` bit tests, so callers are expected to
    // do the same). This is a real gap in the dependency, not an oversight here.
    cgpu::BufferUsage combineUsage(cgpu::BufferUsage a, cgpu::BufferUsage b)
    {
        return static_cast<cgpu::BufferUsage>(static_cast<int>(a) | static_cast<int>(b));
    }

    // No mapRead/mapWrite here — nothing in this backend ever calls a mapping
    // API directly, and campello_gpu's Buffer::download() (as of v0.14.0)
    // correctly encodes a `synchronizeResource:` blit before reading
    // MTLResourceStorageModeManaged buffers (the default storage mode without
    // those flags), so there's no longer a reason to force MTLResourceStorageModeShared
    // here — Managed mode is the more efficient default on discrete-GPU Metal hardware,
    // and Vulkan's Device::createBuffer() doesn't distinguish the two anyway.
    cgpu::BufferUsage tensorBufferUsage()
    {
        return combineUsage(combineUsage(cgpu::BufferUsage::storage, cgpu::BufferUsage::copySrc),
                             cgpu::BufferUsage::copyDst);
    }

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
        throw std::runtime_error("campello_nn: GpuBackend: unknown DataType");
    }

    bool isFloat32Or16(DataType dt)
    {
        return dt == DataType::Float32 || dt == DataType::Float16;
    }

    void requireFloat32Or16(DataType dt, const char *opName)
    {
        if (!isFloat32Or16(dt))
        {
            throw std::runtime_error(
                std::string("campello_nn: GpuBackend: ") + opName +
                " only supports Float32 or Float16 in this round");
        }
    }

    int64_t numElements(const std::vector<int64_t> &shape)
    {
        int64_t n = 1;
        for (auto d : shape)
            n *= d;
        return n;
    }

    // Row-major strides of `shape` (stride[rank-1] = 1, stride[d] =
    // stride[d+1] * shape[d+1]) — same convention src/cpu/ops.cpp's
    // rowMajorStrides() uses, recomputed here since this TU has no access to
    // that internal CPU-backend helper.
    std::vector<int64_t> rowMajorStrides(const std::vector<int64_t> &shape)
    {
        std::vector<int64_t> strides(shape.size());
        int64_t acc = 1;
        for (size_t d = shape.size(); d-- > 0;)
        {
            strides[d] = acc;
            acc *= shape[d];
        }
        return strides;
    }

    // Transpose/Slice's generic per-dim remap is capped at this rank — both
    // ops' Params structs carry MAX_RANK flat scalar fields (divisor0..7,
    // etc., see transpose.comp's comment for why they're not real arrays).
    // Every real model this library has imported (ONNX/TFLite) stays well
    // under this; throw rather than guess past it, same precedent as every
    // other unsupported-variant case in this codebase.
    constexpr size_t kMaxRank = 8;

    struct GpuTensor
    {
        std::shared_ptr<cgpu::Buffer> buffer;
        uint64_t byteSize;
    };

    // dispatch() blocks on a real campello_gpu::Fence before returning (see
    // there), so by the time a GpuFence exists the work is already done —
    // same "always pre-signaled" shape as CpuFence/MpsBackend's/
    // DirectMlBackend's fences, all of which are synchronous-dispatch-then-
    // pre-signaled too.
    struct GpuFence
    {
        bool signaled = true;
    };

    // One per OpKind implemented this round — built lazily on first use, reused
    // for every node of that kind in every graph (same "build pipeline once"
    // precedent as the MPSGraph/DirectML backends).
    struct OpResources
    {
        std::shared_ptr<cgpu::BindGroupLayout> bindGroupLayout;
        std::shared_ptr<cgpu::PipelineLayout> pipelineLayout;
        std::shared_ptr<cgpu::ComputePipeline> pipeline;
    };

    // Uniform params layouts — must match the corresponding shader's `Params`
    // struct exactly (see src/gpu/shaders/*.{comp,metal,hlsl}). Padded to 16
    // bytes, a safe alignment for both GLSL std140/Metal/HLSL cbuffer rules.
    struct ParamsElementwise
    {
        uint32_t count, pad0, pad1, pad2;
    };
    struct ParamsMatMul
    {
        uint32_t m, k, n, batchCount;
        uint32_t tileWidth;            // Metal only
        uint32_t firstRow, firstBatch; // Vulkan only, see MatmulPart
        uint32_t pad0;
    };
    // GgmlQuantizedMatmul: one threadgroup per output element (dispatchX =
    // outFeatures, not ceil(outFeatures/width) — see
    // ggml_quantized_matmul.metal's doc comment), cooperatively reducing over
    // k instead of one thread per output column. `rows` already folds
    // batchCount*M (the weight matrix has no batch dimension) and `ggmlType`
    // selects which GGML block format to dequantize.
    struct ParamsGgmlQuantizedMatmul
    {
        uint32_t rows, k, n, ggmlType;
        // reductionWidth: threads per threadgroup cooperatively reducing one
        // output element's k-dimension dot product -- must exactly equal the
        // pipeline's threadExecutionWidth (see the dispatch-sizing call site).
        uint32_t reductionWidth;
        uint32_t pad0, pad1, pad2;
    };
    // GqaMatMul: one threadgroup per output element (dispatchX = n, not
    // ceil(n/width) — see gqa_matmul.metal's doc comment), cooperatively
    // reducing over k instead of one thread per output column. `b` has only
    // `batchA / groupSize` batches (never physically replicated up to batchA —
    // see GraphBuilder::gqaMatMul()'s doc comment) and `transposeB` selects
    // which of `b`'s two possible layouts gqa_matmul.metal/.comp read.
    struct ParamsGqaMatMul
    {
        uint32_t m, k, n, batchA;
        // On Metal: reductionWidth, threads per threadgroup cooperatively
        // reducing one output element's k-dimension dot product (must exactly
        // equal the pipeline's threadExecutionWidth). On other platforms
        // (still the old per-thread-column kernel): tileWidth, output columns
        // per threadgroup. See the dispatch-sizing call site's #if.
        uint32_t groupSize, transposeB, reductionWidth;
        uint32_t pad0;
    };
    // For LayerNorm/RmsNorm's row-per-workgroup dispatch (see those shaders'
    // comments). Mixed uint32/float is fine here — a flat sequence of 4-byte
    // scalars packs identically under GLSL std140, HLSL cbuffer, and MSL
    // constant-struct rules at this size (no vec2/vec3 alignment surprises).
    struct ParamsNorm
    {
        uint32_t lastDim;
        float eps;
        uint32_t pad1, pad2;
    };
    // Transpose's generic arbitrary-rank permute (see transpose.comp's
    // comment for the divisor/gatherStride math). Flat named fields, not
    // real arrays — GLSL std140/HLSL cbuffers pad array elements to 16
    // bytes inside a uniform block, Metal's `constant` structs don't, so a
    // real array would need a different byte layout per backend. Plain
    // scalar fields avoid the question entirely (same reasoning as
    // ParamsNorm just scaled up to kMaxRank fields).
    struct ParamsTranspose
    {
        uint32_t rank, count;
        uint32_t divisor0, divisor1, divisor2, divisor3, divisor4, divisor5, divisor6, divisor7;
        uint32_t gather0, gather1, gather2, gather3, gather4, gather5, gather6, gather7;
    };
    // Slice's generic per-dim decode — same shape as ParamsTranspose plus a
    // fixed `baseOffset` (see slice.comp's comment).
    struct ParamsSlice
    {
        uint32_t rank, count, baseOffset, pad0;
        uint32_t divisor0, divisor1, divisor2, divisor3, divisor4, divisor5, divisor6, divisor7;
        uint32_t mult0, mult1, mult2, mult3, mult4, mult5, mult6, mult7;
    };
    // Concat's per-input-dispatch outer/axis/inner split (see concat.comp's
    // comment) — one of these per concat input, not per node.
    struct ParamsConcat
    {
        uint32_t count, axisSizeIn, axisSizeOut, innerSize, axisOffset, pad0, pad1, pad2;
    };
    // Gather's outer/axisSize/innerSize split, matching evalGather's own
    // decomposition in src/cpu/ops.cpp (see gather.comp's comment).
    struct ParamsGather
    {
        uint32_t outerSize, axisSize, innerSize, numIndices;
    };
    // Gemm's alpha/beta/C-broadcast extension of plain matmul (see
    // gemm.comp's comment). Mixed uint32/float, same precedent as
    // ParamsNorm.
    struct ParamsGemm
    {
        uint32_t m, k, n, cElems;
        float alpha, beta;
        uint32_t firstRow; // Vulkan only, see MatmulPart
        uint32_t pad0;
    };
    // Softmax's row-per-workgroup dispatch with an arbitrary (not
    // necessarily last) reduction axis — same flat-named-field/kMaxRank
    // treatment as ParamsTranspose/ParamsSlice (see softmax.comp's
    // comment), plus the axis's own size/stride and the outer dispatch
    // dimension's total.
    struct ParamsSoftmax
    {
        uint32_t outerRank, axisSize, axisStride, outerTotal;
        uint32_t divisor0, divisor1, divisor2, divisor3, divisor4, divisor5, divisor6, divisor7;
        uint32_t origStride0, origStride1, origStride2, origStride3, origStride4, origStride5, origStride6, origStride7;
    };
    // Conv2d: NCHW input, OIHW weights, explicit padding/stride/dilation/groups.
    // Matches conv2d.comp's Params block field-for-field.
    struct ParamsConv
    {
        uint32_t N, O, C, H, W, Cg, KH, KW, outH, outW;
        uint32_t strideX, strideY, dilationX, dilationY, paddingLeft, paddingTop;
        uint32_t inPerGroup, outPerGroup;
        uint32_t tileWidth;
        uint32_t pad0, pad1, pad2;
    };
    // im2col for the im2col+GEMM conv2d path (groups == 1).
    // Matches im2col.{comp,metal,hlsl}.
    struct ParamsIm2Col
    {
        uint32_t N, C, H, W;
        uint32_t KH, KW;
        uint32_t outH, outW;
        uint32_t strideX, strideY;
        uint32_t dilationX, dilationY;
        uint32_t paddingLeft, paddingTop;
        uint32_t tileWidth;
    };
    // GEMM step of im2col-based conv2d (groups == 1).
    // Matches conv_gemm.{comp,metal,hlsl}.
    struct ParamsConvGemm
    {
        uint32_t M, K, O;
        uint32_t outH, outW;
        uint32_t tileWidth;
        uint32_t pad0, pad1, pad2;
    };
    // Shared by MaxPool2d and AvgPool2d; `isMax` selects the behavior.
    // Matches pool2d.comp's Params block field-for-field.
    struct ParamsPool
    {
        uint32_t H, W, outH, outW;
        uint32_t kernelHeight, kernelWidth, strideX, strideY, paddingLeft, paddingTop;
        uint32_t isMax;
    };
    // Resize: nearest/bilinear with centerResult/alignCorners/nearestRoundsDown.
    // Matches resize.comp's Params block field-for-field.
    struct ParamsResize
    {
        uint32_t H, W, outH, outW;
        uint32_t mode, centerResult, alignCorners, nearestRoundsDown;
    };
    // BatchNorm: given mean/variance/scale/bias, per-channel affine over NCHW.
    // Matches batchnorm.comp's Params block field-for-field.
    struct ParamsBatchNorm
    {
        uint32_t count;
        uint32_t C;
        uint32_t spatial;
        float eps;
    };
    // InstanceNorm: computes mean/variance per-(N,C) spatial plane.
    // Matches instancenorm.comp's Params block field-for-field.
    struct ParamsInstanceNorm
    {
        uint32_t spatial;
        uint32_t C;
        float eps;
        uint32_t pad0;
    };
    // Shared params layout for QuantizeLinear (Float32 → Int8) and
    // DequantizeLinear (Int8 → Float32). Mixed uint/float/int packs to 16 bytes
    // under GLSL std140, HLSL cbuffer, and MSL constant-struct rules.
    struct ParamsQuantizeDequantize
    {
        uint32_t count;
        float scale;
        int32_t zeroPoint;
        uint32_t pad0;
    };

    // 4 + 8*3 = 28 uint32_t uniform block.
    struct ParamsBroadcast
    {
        uint32_t count;
        uint32_t rank;
        uint32_t mode; // 0 = add, 1 = mul
        uint32_t pad0;
        uint32_t shape[8];
        uint32_t strideA[8];
        uint32_t strideB[8];
    };

    struct OpKindDataTypeKey
    {
        OpKind kind;
        DataType dataType;
        bool operator==(const OpKindDataTypeKey &other) const
        {
            return kind == other.kind && dataType == other.dataType;
        }
    };

    struct OpKindDataTypeKeyHash
    {
        size_t operator()(const OpKindDataTypeKey &k) const
        {
            return std::hash<int>{}(static_cast<int>(k.kind)) ^
                   (std::hash<int>{}(static_cast<int>(k.dataType)) << 1);
        }
    };

    struct ShaderBytes
    {
        const unsigned char *data;
        unsigned long size;
        const char *entryPoint;
    };

    // Picks the precompiled shader for `kind` matching the platform campello_gpu
    // selected at compile time for this TU (Metal on Apple, SPIR-V everywhere
    // else except DirectX12 — see the #if block above). Entry point names match
    // what's actually declared in each shader source: GLSL's compute entry is
    // always named "main" (a GLSL requirement); the Metal/HLSL sources here are
    // both named "computeMain" by choice.
    ShaderBytes shaderBytesFor(OpKind kind, DataType dt)
    {
        const bool f16 = (dt == DataType::Float16);
#if defined(__APPLE__)
        switch (kind)
        {
        case OpKind::Relu:
            return f16 ? ShaderBytes{relu_f16_metallib_bytes, relu_f16_metallib_bytes_len, "computeMain"}
                       : ShaderBytes{relu_metallib_bytes, relu_metallib_bytes_len, "computeMain"};
        case OpKind::Add:
            return f16 ? ShaderBytes{add_f16_metallib_bytes, add_f16_metallib_bytes_len, "computeMain"}
                       : ShaderBytes{add_metallib_bytes, add_metallib_bytes_len, "computeMain"};
        case OpKind::MatMul:
            return f16 ? ShaderBytes{matmul_f16_metallib_bytes, matmul_f16_metallib_bytes_len, "computeMain"}
                       : ShaderBytes{matmul_metallib_bytes, matmul_metallib_bytes_len, "computeMain"};
        case OpKind::Mul:
            return f16 ? ShaderBytes{mul_f16_metallib_bytes, mul_f16_metallib_bytes_len, "computeMain"}
                       : ShaderBytes{mul_metallib_bytes, mul_metallib_bytes_len, "computeMain"};
        case OpKind::Sigmoid:
            return f16 ? ShaderBytes{sigmoid_f16_metallib_bytes, sigmoid_f16_metallib_bytes_len, "computeMain"}
                       : ShaderBytes{sigmoid_metallib_bytes, sigmoid_metallib_bytes_len, "computeMain"};
        case OpKind::Gelu:
            return f16 ? ShaderBytes{gelu_f16_metallib_bytes, gelu_f16_metallib_bytes_len, "computeMain"}
                       : ShaderBytes{gelu_metallib_bytes, gelu_metallib_bytes_len, "computeMain"};
        case OpKind::LayerNorm:
            return f16 ? ShaderBytes{layernorm_f16_metallib_bytes, layernorm_f16_metallib_bytes_len, "computeMain"}
                       : ShaderBytes{layernorm_metallib_bytes, layernorm_metallib_bytes_len, "computeMain"};
        case OpKind::RmsNorm:
            return f16 ? ShaderBytes{rmsnorm_f16_metallib_bytes, rmsnorm_f16_metallib_bytes_len, "computeMain"}
                       : ShaderBytes{rmsnorm_metallib_bytes, rmsnorm_metallib_bytes_len, "computeMain"};
        case OpKind::Transpose:
            return f16 ? ShaderBytes{transpose_f16_metallib_bytes, transpose_f16_metallib_bytes_len, "computeMain"}
                       : ShaderBytes{transpose_metallib_bytes, transpose_metallib_bytes_len, "computeMain"};
        case OpKind::Slice:
            return f16 ? ShaderBytes{slice_f16_metallib_bytes, slice_f16_metallib_bytes_len, "computeMain"}
                       : ShaderBytes{slice_metallib_bytes, slice_metallib_bytes_len, "computeMain"};
        case OpKind::Concat:
            return f16 ? ShaderBytes{concat_f16_metallib_bytes, concat_f16_metallib_bytes_len, "computeMain"}
                       : ShaderBytes{concat_metallib_bytes, concat_metallib_bytes_len, "computeMain"};
        case OpKind::Gather:
            return f16 ? ShaderBytes{gather_f16_metallib_bytes, gather_f16_metallib_bytes_len, "computeMain"}
                       : ShaderBytes{gather_metallib_bytes, gather_metallib_bytes_len, "computeMain"};
        case OpKind::Gemm:
            return f16 ? ShaderBytes{gemm_f16_metallib_bytes, gemm_f16_metallib_bytes_len, "computeMain"}
                       : ShaderBytes{gemm_metallib_bytes, gemm_metallib_bytes_len, "computeMain"};
        case OpKind::Softmax:
            return f16 ? ShaderBytes{softmax_f16_metallib_bytes, softmax_f16_metallib_bytes_len, "computeMain"}
                       : ShaderBytes{softmax_metallib_bytes, softmax_metallib_bytes_len, "computeMain"};
        case OpKind::Conv2d:
            return f16 ? ShaderBytes{conv2d_f16_metallib_bytes, conv2d_f16_metallib_bytes_len, "computeMain"}
                       : ShaderBytes{conv2d_metallib_bytes, conv2d_metallib_bytes_len, "computeMain"};
        case OpKind::MaxPool2d:
        case OpKind::AvgPool2d:
            return f16 ? ShaderBytes{pool2d_f16_metallib_bytes, pool2d_f16_metallib_bytes_len, "computeMain"}
                       : ShaderBytes{pool2d_metallib_bytes, pool2d_metallib_bytes_len, "computeMain"};
        case OpKind::Resize:
            return f16 ? ShaderBytes{resize_f16_metallib_bytes, resize_f16_metallib_bytes_len, "computeMain"}
                       : ShaderBytes{resize_metallib_bytes, resize_metallib_bytes_len, "computeMain"};
        case OpKind::BatchNorm:
            return f16 ? ShaderBytes{batchnorm_f16_metallib_bytes, batchnorm_f16_metallib_bytes_len, "computeMain"}
                       : ShaderBytes{batchnorm_metallib_bytes, batchnorm_metallib_bytes_len, "computeMain"};
        case OpKind::InstanceNorm:
            return f16 ? ShaderBytes{instancenorm_f16_metallib_bytes, instancenorm_f16_metallib_bytes_len, "computeMain"}
                       : ShaderBytes{instancenorm_metallib_bytes, instancenorm_metallib_bytes_len, "computeMain"};
        case OpKind::QuantizeLinear:
            return f16 ? ShaderBytes{quantize_linear_f16_metallib_bytes, quantize_linear_f16_metallib_bytes_len, "computeMain"}
                       : ShaderBytes{quantize_linear_metallib_bytes, quantize_linear_metallib_bytes_len, "computeMain"};
        case OpKind::DequantizeLinear:
            return f16 ? ShaderBytes{dequantize_linear_f16_metallib_bytes, dequantize_linear_f16_metallib_bytes_len, "computeMain"}
                       : ShaderBytes{dequantize_linear_metallib_bytes, dequantize_linear_metallib_bytes_len, "computeMain"};
        case OpKind::GgmlQuantizedMatmul:
            // Activation/output are always Float32 (mirrors MpsBackend's equivalent
            // custom kernel) — ignore `f16` and always return the FP32 variant.
            return ShaderBytes{ggml_quantized_matmul_metallib_bytes, ggml_quantized_matmul_metallib_bytes_len, "computeMain"};
        case OpKind::GqaMatMul:
            return f16 ? ShaderBytes{gqa_matmul_f16_metallib_bytes, gqa_matmul_f16_metallib_bytes_len, "computeMain"}
                       : ShaderBytes{gqa_matmul_metallib_bytes, gqa_matmul_metallib_bytes_len, "computeMain"};
        default:
            throw std::runtime_error("campello_nn: GpuBackend: unsupported OpKind");
        }
#elif defined(_WIN32)
        (void)kind;
        (void)f16;
        throw std::runtime_error(
            "campello_nn: GpuBackend: no precompiled DirectX12 shader bytecode shipped yet "
            "(src/gpu/shaders/*.hlsl are written but unverified — see TODO.md)");
#else
        switch (kind)
        {
        case OpKind::Relu:
            return f16 ? ShaderBytes{relu_f16_spv_bytes, relu_f16_spv_bytes_len, "main"}
                       : ShaderBytes{relu_spv_bytes, relu_spv_bytes_len, "main"};
        case OpKind::Add:
            return f16 ? ShaderBytes{add_f16_spv_bytes, add_f16_spv_bytes_len, "main"}
                       : ShaderBytes{add_spv_bytes, add_spv_bytes_len, "main"};
        case OpKind::MatMul:
            return f16 ? ShaderBytes{matmul_f16_spv_bytes, matmul_f16_spv_bytes_len, "main"}
                       : ShaderBytes{matmul_spv_bytes, matmul_spv_bytes_len, "main"};
        case OpKind::Mul:
            return f16 ? ShaderBytes{mul_f16_spv_bytes, mul_f16_spv_bytes_len, "main"}
                       : ShaderBytes{mul_spv_bytes, mul_spv_bytes_len, "main"};
        case OpKind::Sigmoid:
            return f16 ? ShaderBytes{sigmoid_f16_spv_bytes, sigmoid_f16_spv_bytes_len, "main"}
                       : ShaderBytes{sigmoid_spv_bytes, sigmoid_spv_bytes_len, "main"};
        case OpKind::Gelu:
            return f16 ? ShaderBytes{gelu_f16_spv_bytes, gelu_f16_spv_bytes_len, "main"}
                       : ShaderBytes{gelu_spv_bytes, gelu_spv_bytes_len, "main"};
        case OpKind::LayerNorm:
            return f16 ? ShaderBytes{layernorm_f16_spv_bytes, layernorm_f16_spv_bytes_len, "main"}
                       : ShaderBytes{layernorm_spv_bytes, layernorm_spv_bytes_len, "main"};
        case OpKind::RmsNorm:
            return f16 ? ShaderBytes{rmsnorm_f16_spv_bytes, rmsnorm_f16_spv_bytes_len, "main"}
                       : ShaderBytes{rmsnorm_spv_bytes, rmsnorm_spv_bytes_len, "main"};
        case OpKind::Transpose:
            return f16 ? ShaderBytes{transpose_f16_spv_bytes, transpose_f16_spv_bytes_len, "main"}
                       : ShaderBytes{transpose_spv_bytes, transpose_spv_bytes_len, "main"};
        case OpKind::Slice:
            return f16 ? ShaderBytes{slice_f16_spv_bytes, slice_f16_spv_bytes_len, "main"}
                       : ShaderBytes{slice_spv_bytes, slice_spv_bytes_len, "main"};
        case OpKind::Concat:
            return f16 ? ShaderBytes{concat_f16_spv_bytes, concat_f16_spv_bytes_len, "main"}
                       : ShaderBytes{concat_spv_bytes, concat_spv_bytes_len, "main"};
        case OpKind::Gather:
            return f16 ? ShaderBytes{gather_f16_spv_bytes, gather_f16_spv_bytes_len, "main"}
                       : ShaderBytes{gather_spv_bytes, gather_spv_bytes_len, "main"};
        case OpKind::Gemm:
            return f16 ? ShaderBytes{gemm_f16_spv_bytes, gemm_f16_spv_bytes_len, "main"}
                       : ShaderBytes{gemm_spv_bytes, gemm_spv_bytes_len, "main"};
        case OpKind::Softmax:
            return f16 ? ShaderBytes{softmax_f16_spv_bytes, softmax_f16_spv_bytes_len, "main"}
                       : ShaderBytes{softmax_spv_bytes, softmax_spv_bytes_len, "main"};
        case OpKind::Conv2d:
            return f16 ? ShaderBytes{conv2d_f16_spv_bytes, conv2d_f16_spv_bytes_len, "main"}
                       : ShaderBytes{conv2d_spv_bytes, conv2d_spv_bytes_len, "main"};
        case OpKind::MaxPool2d:
        case OpKind::AvgPool2d:
            return f16 ? ShaderBytes{pool2d_f16_spv_bytes, pool2d_f16_spv_bytes_len, "main"}
                       : ShaderBytes{pool2d_spv_bytes, pool2d_spv_bytes_len, "main"};
        case OpKind::Resize:
            return f16 ? ShaderBytes{resize_f16_spv_bytes, resize_f16_spv_bytes_len, "main"}
                       : ShaderBytes{resize_spv_bytes, resize_spv_bytes_len, "main"};
        case OpKind::BatchNorm:
            return f16 ? ShaderBytes{batchnorm_f16_spv_bytes, batchnorm_f16_spv_bytes_len, "main"}
                       : ShaderBytes{batchnorm_spv_bytes, batchnorm_spv_bytes_len, "main"};
        case OpKind::InstanceNorm:
            return f16 ? ShaderBytes{instancenorm_f16_spv_bytes, instancenorm_f16_spv_bytes_len, "main"}
                       : ShaderBytes{instancenorm_spv_bytes, instancenorm_spv_bytes_len, "main"};
        case OpKind::QuantizeLinear:
            return f16 ? ShaderBytes{quantize_linear_f16_spv_bytes, quantize_linear_f16_spv_bytes_len, "main"}
                       : ShaderBytes{quantize_linear_spv_bytes, quantize_linear_spv_bytes_len, "main"};
        case OpKind::DequantizeLinear:
            return f16 ? ShaderBytes{dequantize_linear_f16_spv_bytes, dequantize_linear_f16_spv_bytes_len, "main"}
                       : ShaderBytes{dequantize_linear_spv_bytes, dequantize_linear_spv_bytes_len, "main"};
        case OpKind::GqaMatMul:
            return f16 ? ShaderBytes{gqa_matmul_f16_spv_bytes, gqa_matmul_f16_spv_bytes_len, "main"}
                       : ShaderBytes{gqa_matmul_spv_bytes, gqa_matmul_spv_bytes_len, "main"};
        default:
            throw std::runtime_error("campello_nn: GpuBackend: unsupported OpKind");
        }
#endif
    }

    // Internal helpers used only by the GpuBackend implementation, not real IR ops.
    enum class GpuInternalOp
    {
        Im2Col,
        ConvGemm,
        ConvFused,
        ConvFusedBn,
    };

    ShaderBytes shaderBytesForInternal(GpuInternalOp op, DataType dt)
    {
        const bool f16 = (dt == DataType::Float16);
#if defined(__APPLE__)
        switch (op)
        {
        case GpuInternalOp::Im2Col:
            return f16 ? ShaderBytes{im2col_f16_metallib_bytes, im2col_f16_metallib_bytes_len, "computeMain"}
                       : ShaderBytes{im2col_metallib_bytes, im2col_metallib_bytes_len, "computeMain"};
        case GpuInternalOp::ConvGemm:
            return f16 ? ShaderBytes{conv_gemm_f16_metallib_bytes, conv_gemm_f16_metallib_bytes_len, "computeMain"}
                       : ShaderBytes{conv_gemm_metallib_bytes, conv_gemm_metallib_bytes_len, "computeMain"};
        case GpuInternalOp::ConvFused:
            return f16 ? ShaderBytes{conv_fused_f16_metallib_bytes, conv_fused_f16_metallib_bytes_len, "computeMain"}
                       : ShaderBytes{conv_fused_metallib_bytes, conv_fused_metallib_bytes_len, "computeMain"};
        case GpuInternalOp::ConvFusedBn:
            return f16 ? ShaderBytes{conv_fused_bn_f16_metallib_bytes, conv_fused_bn_f16_metallib_bytes_len, "computeMain"}
                       : ShaderBytes{conv_fused_bn_metallib_bytes, conv_fused_bn_metallib_bytes_len, "computeMain"};
        }
#elif defined(_WIN32)
        (void)op;
        (void)f16;
        throw std::runtime_error(
            "campello_nn: GpuBackend: no precompiled DirectX12 shader bytecode shipped yet "
            "(src/gpu/shaders/*.hlsl are written but unverified — see TODO.md)");
#else
        switch (op)
        {
        case GpuInternalOp::Im2Col:
            return f16 ? ShaderBytes{im2col_f16_spv_bytes, im2col_f16_spv_bytes_len, "main"}
                       : ShaderBytes{im2col_spv_bytes, im2col_spv_bytes_len, "main"};
        case GpuInternalOp::ConvGemm:
            return f16 ? ShaderBytes{conv_gemm_f16_spv_bytes, conv_gemm_f16_spv_bytes_len, "main"}
                       : ShaderBytes{conv_gemm_spv_bytes, conv_gemm_spv_bytes_len, "main"};
        case GpuInternalOp::ConvFused:
            return f16 ? ShaderBytes{conv_fused_f16_spv_bytes, conv_fused_f16_spv_bytes_len, "main"}
                       : ShaderBytes{conv_fused_spv_bytes, conv_fused_spv_bytes_len, "main"};
        case GpuInternalOp::ConvFusedBn:
            return f16 ? ShaderBytes{conv_fused_bn_f16_spv_bytes, conv_fused_bn_f16_spv_bytes_len, "main"}
                       : ShaderBytes{conv_fused_bn_spv_bytes, conv_fused_bn_spv_bytes_len, "main"};
        }
#endif
        throw std::runtime_error("campello_nn: GpuBackend: unsupported GpuInternalOp");
    }

    // Every op's binding layout: `numInputs` read-only storage buffers, then one
    // read/write storage buffer (the output), then one uniform buffer (params) —
    // same shape for every op in this round, so one helper covers Relu/Add/MatMul
    // rather than special-casing each op's layout construction.
    std::shared_ptr<cgpu::BindGroupLayout> buildBindGroupLayout(cgpu::Device &device, uint32_t numInputs)
    {
        cgpu::BindGroupLayoutDescriptor desc;
        for (uint32_t i = 0; i < numInputs; i++)
        {
            cgpu::EntryObject e{};
            e.binding = i;
            e.visibility = cgpu::ShaderStage::compute;
            e.type = cgpu::EntryObjectType::buffer;
            e.data.buffer.hasDinamicOffaset = false;
            e.data.buffer.minBindingSize = 0;
            e.data.buffer.type = cgpu::EntryObjectBufferType::readOnlyStorage;
            desc.entries.push_back(e);
        }
        {
            cgpu::EntryObject out{};
            out.binding = numInputs;
            out.visibility = cgpu::ShaderStage::compute;
            out.type = cgpu::EntryObjectType::buffer;
            out.data.buffer.hasDinamicOffaset = false;
            out.data.buffer.minBindingSize = 0;
            out.data.buffer.type = cgpu::EntryObjectBufferType::storage;
            desc.entries.push_back(out);
        }
        {
            cgpu::EntryObject params{};
            params.binding = numInputs + 1;
            params.visibility = cgpu::ShaderStage::compute;
            params.type = cgpu::EntryObjectType::buffer;
            params.data.buffer.hasDinamicOffaset = false;
            params.data.buffer.minBindingSize = 0;
            params.data.buffer.type = cgpu::EntryObjectBufferType::uniform;
            desc.entries.push_back(params);
        }
        auto layout = device.createBindGroupLayout(desc);
        if (!layout)
            throw std::runtime_error("campello_nn: GpuBackend: createBindGroupLayout failed");
        return layout;
    }

    uint32_t numInputsFor(OpKind kind)
    {
        switch (kind)
        {
        case OpKind::Relu:
        case OpKind::Sigmoid:
        case OpKind::Gelu:
        case OpKind::Transpose:
        case OpKind::Slice:
        case OpKind::Softmax:
        case OpKind::Concat: // each concatPieces dispatch binds exactly one input — see dispatch()
        case OpKind::MaxPool2d:
        case OpKind::AvgPool2d:
        case OpKind::Resize:
        case OpKind::QuantizeLinear:
        case OpKind::DequantizeLinear:
            return 1;
        case OpKind::Add:
        case OpKind::Mul:
        case OpKind::MatMul:
        case OpKind::RmsNorm: // x, scale
        case OpKind::Gather:  // data, indices
        case OpKind::GgmlQuantizedMatmul: // activation, raw quantized weight
        case OpKind::GqaMatMul: // a, bCompact
            return 2;
        case OpKind::LayerNorm: // x, scale, bias
        case OpKind::Gemm:      // a, b, c
            return 3;
        case OpKind::Conv2d: // input, weights
            return 2;
        case OpKind::BatchNorm: // x, mean, variance, scale, bias
            return 5;
        case OpKind::InstanceNorm: // x, scale, bias
            return 3;
        default:
            throw std::runtime_error("campello_nn: GpuBackend: unsupported OpKind");
        }
    }

    // One compiled node's resources. `output`/`paramsBuffer` are allocated once
    // at compileGraph() time (both depend only on the static IR shape, not on
    // dispatch-time input values). `bindGroup` is deliberately NOT cached here —
    // campello_gpu's BindGroup is immutable once created (WebGPU-shaped: to
    // rebind a different buffer you create a new BindGroup, unlike D3D12's
    // rebindable descriptor tables that DirectMlBackend's resolveBuffer()
    // pattern relies on), and a node's actual input buffers may trace back to an
    // Input node whose real Tensor differs per dispatch() call. So `dispatch()`
    // rebuilds every real op's BindGroup fresh, every call — simpler and
    // correct, at the cost of optimizing away rebuilds for inputs that
    // provably never change between calls (e.g. pure-Constant subgraphs) —
    // deliberately not done in this vertical-slice round, see TODO.md.
    // Concat has a variable number of real inputs per node (unlike every
    // other op, which has a fixed arity for a given OpKind), so it can't
    // reuse the single-BindGroupLayout-per-OpKind/single-dispatch model the
    // rest of this backend relies on. Instead it's compiled as N independent
    // "copy one input into its axis-offset slice of the (shared) output"
    // pieces — see concat.comp — each with its own params buffer (axisOffset
    // and that input's own axis size differ per piece) but reusing the same
    // 1-input OpResources (Concat's numInputsFor() == 1).
    struct ConcatPiece
    {
        size_t inputIdx;
        std::shared_ptr<cgpu::Buffer> paramsBuffer;
        uint64_t dispatchX;
    };

    // One compiled node's resources. `output`/`paramsBuffer` are allocated once
    // at compileGraph() time (both depend only on the static IR shape, not on
    // dispatch-time input values). Bind groups are cached per-CompiledGraph in
    // `CompiledGraph::bindGroupCache`: campello_gpu's BindGroup is immutable once
    // created, so a different binding configuration gets a different cache key.
#if !defined(__APPLE__)
    // How the Vulkan shaders divide their work: WORKGROUP_SIZE in dtype_common.glsl.inc,
    // and the 8 x 8 blocks of 4 x 4 outputs in matmul_block.glsl.inc.
    constexpr uint64_t kWorkgroupSize = 64;
    constexpr uint64_t kMatmulWorkgroupSide = 32;

    // Android's drivers stop work that keeps the GPU for about two seconds, and the device
    // is lost with it. So no command buffer has more multiply-adds than this, unless a single
    // dispatch that can't be divided does: some tenths of a second on a slow GPU.
    constexpr uint64_t kMaxWorkPerCommandBuffer = 1'000'000'000;

    constexpr uint64_t divideUp(uint64_t a, uint64_t b) { return (a + b - 1) / b; }

    // Part of a matmul or gemm that is too large for one command buffer.
    struct MatmulPart
    {
        std::shared_ptr<cgpu::Buffer> paramsBuffer;
        uint64_t dispatchX, dispatchY, dispatchZ;
        uint64_t work;
    };

    // Calls `add(firstRow, rows, firstBatch, batches)` for each part: whole batches if they
    // fit, or else some rows of one.
    template <typename Add>
    void divideMatmul(uint64_t m, uint64_t k, uint64_t n, uint64_t batchCount, Add &&add)
    {
        const uint64_t perRow = std::max<uint64_t>(1, k * n);
        const uint64_t batches = std::max<uint64_t>(1, kMaxWorkPerCommandBuffer / (perRow * std::max<uint64_t>(1, m)));
        const uint64_t side = kMatmulWorkgroupSide;
        const uint64_t rows = perRow * m <= kMaxWorkPerCommandBuffer
                                  ? m
                                  : std::max<uint64_t>(1, kMaxWorkPerCommandBuffer / perRow / side) * side;
        for (uint64_t batch = 0; batch < batchCount; batch += batches)
            for (uint64_t row = 0; row < m; row += rows)
                add(row, std::min(rows, m - row), batch, std::min(batches, batchCount - batch));
    }

    // Whether the op's shader takes `dispatchX` as a number of invocations along one axis.
    bool hasOneAxis(OpKind kind)
    {
        switch (kind)
        {
        case OpKind::Add:
        case OpKind::Mul:
        case OpKind::Relu:
        case OpKind::Sigmoid:
        case OpKind::Gelu:
        case OpKind::Softmax:
        case OpKind::LayerNorm:
        case OpKind::RmsNorm:
        case OpKind::BatchNorm:
        case OpKind::InstanceNorm:
        case OpKind::Transpose:
        case OpKind::Slice:
        case OpKind::Gather:
        case OpKind::QuantizeLinear:
        case OpKind::DequantizeLinear:
            return true;
        default:
            return false;
        }
    }

    // About how many of the multiply-adds of a matmul take as long as this op.
    uint64_t workOf(const GraphIR &ir, const Node &node)
    {
        const uint64_t outputs = (uint64_t)numElements(node.shape);
        switch (node.kind)
        {
        case OpKind::Input:
        case OpKind::Constant:
        case OpKind::Reshape:
            return 0;
        case OpKind::Conv2d:
        {
            // Their shaders compute one output at a time, which is several times slower.
            const auto &weights = ir.nodes[node.inputs[1]].shape;
            return 8 * outputs * (uint64_t)(numElements(weights) / std::max<int64_t>(1, weights[0]));
        }
        case OpKind::GqaMatMul:
            return 4 * outputs * (uint64_t)ir.nodes[node.inputs[0]].shape.back();
        default:
            return 16 * outputs;
        }
    }
#endif

    struct CompiledNode
    {
        OpKind kind;
        DataType dataType;
        bool usesBroadcastBinary = false; // true for Add/Mul that need broadcasting
        bool usesIm2Col = false;          // true for Conv2d using the im2col+GEMM path
        bool fusedWithBiasRelu = false;   // true for Conv2d fused with Add[bias] + ReLU
        std::shared_ptr<cgpu::Buffer> output;       // null for Input
        // Only meaningful for OpKind::Constant nodes packed into a shared,
        // multi-constant buffer by the consolidation pass in compileGraph()
        // (see its doc comment) -- `output` then points at that *shared*
        // buffer, and `outputOffset`/`outputSize` locate this node's own
        // region within it. Zero/zero for every other node (including
        // constants that stayed individually allocated), where `output`'s
        // own full length is this node's size, same as before consolidation
        // existed.
        uint64_t outputOffset = 0;
        uint64_t outputSize = 0;
        std::shared_ptr<cgpu::Buffer> paramsBuffer;  // null for Input/Constant/Concat
        // Only used when usesIm2Col == true:
        std::shared_ptr<cgpu::Buffer> im2ColOutput;       // im2col intermediate matrix
        std::shared_ptr<cgpu::Buffer> convGemmParamsBuffer; // params for conv_gemm shader
        // Only used when fusedWithBiasRelu == true:
        size_t fusedAddIdx = SIZE_MAX;
        size_t fusedReluIdx = SIZE_MAX;
        size_t fusedBiasInputIdx = SIZE_MAX;
        std::shared_ptr<cgpu::Buffer> fusedBiasBuffer;
        // The bias may be packed into a shared constant buffer, see outputOffset.
        uint64_t fusedBiasOffset = 0;
        uint64_t fusedBiasSize = 0;
        // Only used when fusedWithBatchNormRelu == true:
        bool fusedWithBatchNormRelu = false;
        size_t fusedBatchNormIdx = SIZE_MAX;
        size_t fusedBatchNormReluIdx = SIZE_MAX;
        std::shared_ptr<cgpu::Buffer> fusedScaleBuffer;
        std::shared_ptr<cgpu::Buffer> fusedFoldedBiasBuffer;
        uint64_t dispatchX = 0, dispatchY = 1, dispatchZ = 1;
        // Only used for OpKind::GgmlQuantizedMatmul: the weight matrix's inner
        // (contraction) dimension, needed at dispatch() time (alongside
        // dispatchX==outFeatures and dispatchY==rows) to compute per-row-chunk
        // byte offsets into the activation/output buffers when the M*N*K work
        // is too large for one command buffer -- see dispatch()'s
        // kMaxGgmlQuantizedMatmulMacsPerDispatch doc comment.
        uint64_t ggmlQuantizedMatmulInFeatures = 0;
        uint64_t im2colDispatchX = 1, im2colDispatchY = 1;
        uint64_t convGemmDispatchX = 1, convGemmDispatchY = 1;
        std::vector<ConcatPiece> concatPieces; // only populated for OpKind::Concat
#if !defined(__APPLE__)
        std::vector<MatmulPart> matmulParts; // only populated for OpKind::MatMul and Gemm
        uint64_t work = 0;                   // about as many multiply-adds, for the other ops
#endif

        // In-place fusion: output aliases an earlier node's buffer instead of
        // allocating a fresh one. Used for elementwise ops (Add/Relu) that
        // follow a Conv2d, so intermediate buffers/memory traffic are avoided.
        bool inPlaceOutput = false;
        size_t inPlaceSource = SIZE_MAX; // valid when inPlaceOutput is true
    };

    // Key for the per-CompiledGraph bind-group cache. A bind group is uniquely
    // determined by its layout and the ordered set of (buffer, offset, size)
    // bindings. Buffer object identity is captured via shared_ptr::get().
    struct BindGroupCacheKey
    {
        void *layout = nullptr;
        std::vector<std::tuple<void *, uint64_t, uint64_t>> bindings;

        bool operator==(const BindGroupCacheKey &other) const
        {
            return layout == other.layout && bindings == other.bindings;
        }
    };

    struct BindGroupCacheKeyHash
    {
        size_t operator()(const BindGroupCacheKey &k) const
        {
            size_t h = std::hash<void *>{}(k.layout);
            for (const auto &b : k.bindings)
            {
                h ^= std::hash<void *>{}(std::get<0>(b)) + 0x9e3779b9 + (h << 6) + (h >> 2);
                h ^= std::hash<uint64_t>{}(std::get<1>(b)) + 0x9e3779b9 + (h << 6) + (h >> 2);
                h ^= std::hash<uint64_t>{}(std::get<2>(b)) + 0x9e3779b9 + (h << 6) + (h >> 2);
            }
            return h;
        }
    };

    struct CompiledGraph
    {
        GraphIR ir;
        std::vector<CompiledNode> nodes;
        std::unordered_map<BindGroupCacheKey, std::shared_ptr<cgpu::BindGroup>, BindGroupCacheKeyHash> bindGroupCache;
    };
}

struct GpuBackend::Impl
{
    std::shared_ptr<cgpu::Device> device;
    std::unordered_map<OpKindDataTypeKey, OpResources, OpKindDataTypeKeyHash> opResources;
    std::unordered_map<OpKindDataTypeKey, OpResources, OpKindDataTypeKeyHash> internalOpResources;
    std::unordered_map<DataType, OpResources> broadcastBinaryResources;

    // One entry per distinct Constant `sharedKey` (see GraphBuilder::constant()'s
    // doc comment) ever compiled against this Impl's Context. Populated the first
    // time a graph compiles a Constant with a given key, consulted by every later
    // graph compiled against the same Context so they bind the exact same buffer
    // region instead of uploading a second copy -- this is how the decode graph and
    // a later batched-prefill graph end up sharing one resident copy of the model's
    // weights. Never evicted (matches "weights live as long as the Context does",
    // already true today for a single resident graph). Kept alive independently of
    // any one CompiledGraph's lifetime via this shared_ptr, so destroying the graph
    // that first populated an entry doesn't invalidate it for graphs still using it.
    struct SharedConstantEntry
    {
        std::shared_ptr<cgpu::Buffer> buffer;
        uint64_t offset;
        uint64_t size;
        DataType dataType;
    };
    std::unordered_map<std::string, SharedConstantEntry> sharedConstants;

    OpResources &resourcesFor(OpKind kind, DataType dt)
    {
        OpKindDataTypeKey key{kind, dt};
        auto it = opResources.find(key);
        if (it != opResources.end())
            return it->second;

        OpResources res;
        uint32_t numInputs = numInputsFor(kind);
        res.bindGroupLayout = buildBindGroupLayout(*device, numInputs);

        cgpu::PipelineLayoutDescriptor playoutDesc;
        playoutDesc.bindGroupLayouts = {res.bindGroupLayout};
        res.pipelineLayout = device->createPipelineLayout(playoutDesc);
        if (!res.pipelineLayout)
            throw std::runtime_error("campello_nn: GpuBackend: createPipelineLayout failed");

        ShaderBytes sb = shaderBytesFor(kind, dt);
        auto module = device->createShaderModule(sb.data, sb.size);
        if (!module)
            throw std::runtime_error("campello_nn: GpuBackend: createShaderModule failed");

        cgpu::ComputePipelineDescriptor cpDesc;
        cpDesc.compute.module = module;
        cpDesc.compute.entryPoint = sb.entryPoint;
        cpDesc.layout = res.pipelineLayout;
        res.pipeline = device->createComputePipeline(cpDesc);
        if (!res.pipeline)
            throw std::runtime_error("campello_nn: GpuBackend: createComputePipeline failed");

        auto [it2, ok] = opResources.emplace(key, std::move(res));
        (void)ok;
        return it2->second;
    }

    OpResources &resourcesForInternal(GpuInternalOp op, DataType dt)
    {
        OpKindDataTypeKey key{static_cast<OpKind>(op), dt};
        auto it = internalOpResources.find(key);
        if (it != internalOpResources.end())
            return it->second;

        OpResources res;
        uint32_t numInputs = 2;
        if (op == GpuInternalOp::Im2Col)
            numInputs = 1;
        else if (op == GpuInternalOp::ConvFused)
            numInputs = 3;
        else if (op == GpuInternalOp::ConvFusedBn)
            numInputs = 4;
        res.bindGroupLayout = buildBindGroupLayout(*device, numInputs);

        cgpu::PipelineLayoutDescriptor playoutDesc;
        playoutDesc.bindGroupLayouts = {res.bindGroupLayout};
        res.pipelineLayout = device->createPipelineLayout(playoutDesc);
        if (!res.pipelineLayout)
            throw std::runtime_error("campello_nn: GpuBackend: createPipelineLayout failed (internal)");

        ShaderBytes sb = shaderBytesForInternal(op, dt);
        auto module = device->createShaderModule(sb.data, sb.size);
        if (!module)
            throw std::runtime_error("campello_nn: GpuBackend: createShaderModule failed (internal)");

        cgpu::ComputePipelineDescriptor cpDesc;
        cpDesc.compute.module = module;
        cpDesc.compute.entryPoint = sb.entryPoint;
        cpDesc.layout = res.pipelineLayout;
        res.pipeline = device->createComputePipeline(cpDesc);
        if (!res.pipeline)
            throw std::runtime_error("campello_nn: GpuBackend: createComputePipeline failed (internal)");

        auto [it2, ok] = internalOpResources.emplace(key, std::move(res));
        (void)ok;
        return it2->second;
    }

    OpResources &broadcastBinaryResourcesFor(DataType dt)
    {
        auto it = broadcastBinaryResources.find(dt);
        if (it != broadcastBinaryResources.end())
            return it->second;

        OpResources res;
        uint32_t numInputs = 2;
        res.bindGroupLayout = buildBindGroupLayout(*device, numInputs);

        cgpu::PipelineLayoutDescriptor playoutDesc;
        playoutDesc.bindGroupLayouts = {res.bindGroupLayout};
        res.pipelineLayout = device->createPipelineLayout(playoutDesc);
        if (!res.pipelineLayout)
            throw std::runtime_error("campello_nn: GpuBackend: createPipelineLayout failed (broadcast)");

        const bool f16 = (dt == DataType::Float16);
        // Wrapped in an immediately-invoked lambda (rather than declaring `sb`
        // separately per #if/#elif/#else branch) so the _WIN32 branch's throw
        // doesn't leave `sb` undeclared for the code below that unconditionally
        // reads sb.data/sb.size/sb.entryPoint — MSVC correctly rejects that as
        // "undeclared identifier" since throw doesn't syntactically provide a
        // value the way the other two branches' ShaderBytes{...} does.
        ShaderBytes sb = [&]() -> ShaderBytes
        {
#if defined(__APPLE__)
            return f16 ? ShaderBytes{broadcast_binary_f16_metallib_bytes, broadcast_binary_f16_metallib_bytes_len, "computeMain"}
                       : ShaderBytes{broadcast_binary_metallib_bytes, broadcast_binary_metallib_bytes_len, "computeMain"};
#elif defined(_WIN32)
            (void)f16;
            throw std::runtime_error(
                "campello_nn: GpuBackend: no precompiled DirectX12 shader bytecode shipped yet "
                "(src/gpu/shaders/*.hlsl are written but unverified — see TODO.md)");
#else
            return f16 ? ShaderBytes{broadcast_binary_f16_spv_bytes, broadcast_binary_f16_spv_bytes_len, "main"}
                       : ShaderBytes{broadcast_binary_spv_bytes, broadcast_binary_spv_bytes_len, "main"};
#endif
        }();
        auto module = device->createShaderModule(sb.data, sb.size);
        if (!module)
            throw std::runtime_error("campello_nn: GpuBackend: createShaderModule failed (broadcast)");

        cgpu::ComputePipelineDescriptor cpDesc;
        cpDesc.compute.module = module;
        cpDesc.compute.entryPoint = sb.entryPoint;
        cpDesc.layout = res.pipelineLayout;
        res.pipeline = device->createComputePipeline(cpDesc);
        if (!res.pipeline)
            throw std::runtime_error("campello_nn: GpuBackend: createComputePipeline failed (broadcast)");

        auto [it2, ok] = broadcastBinaryResources.emplace(dt, std::move(res));
        (void)ok;
        return it2->second;
    }
};

GpuBackend::GpuBackend()
{
    impl = new Impl();
    impl->device = cgpu::Device::createDefaultDevice(nullptr);
    if (!impl->device)
        throw std::runtime_error("campello_nn: GpuBackend: no campello_gpu device available");
}

GpuBackend::~GpuBackend()
{
    delete impl;
}

void *GpuBackend::createTensor(const TensorDescriptor &desc)
{
    uint64_t size = (uint64_t)elementByteSize(desc.dataType) * (uint64_t)numElements(desc.shape);
    auto buf = impl->device->createBuffer(size, tensorBufferUsage());
    if (!buf)
        throw std::runtime_error("campello_nn: GpuBackend: createBuffer failed");
    return new GpuTensor{buf, size};
}

void GpuBackend::destroyTensor(void *native)
{
    delete (GpuTensor *)native;
}

void GpuBackend::writeTensor(void *native, const void *data, size_t size)
{
    auto t = (GpuTensor *)native;
    if (!t->buffer->upload(0, size, const_cast<void *>(data)))
        throw std::runtime_error("campello_nn: GpuBackend: Buffer::upload failed");
}

void GpuBackend::readTensor(void *native, void *data, size_t size)
{
    auto t = (GpuTensor *)native;
    if (!t->buffer->download(0, size, data))
        throw std::runtime_error("campello_nn: GpuBackend: Buffer::download failed");
}

void *GpuBackend::compileGraph(GraphIR ir)
{
    auto compiled = new CompiledGraph();
    // compiled->ir is populated by moving `ir` at the very end of this function
    // (see the matching comment there) rather than copying it here up front —
    // every Constant node's raw bytes get cleared out of `ir` as they're
    // uploaded to their GPU buffer below, so what actually gets moved in is
    // already stripped of the (multi-gigabyte, for a real LLM's weights) dead
    // weight a naive copy-at-the-top would have carried for this whole
    // function's duration.
    size_t n = ir.nodes.size();
    compiled->nodes.resize(n);

    // Build a map from each node's index to the list of nodes that consume it.
    std::vector<std::vector<size_t>> consumers(n);
    for (size_t i = 0; i < n; i++)
    {
        for (size_t inIdx : ir.nodes[i].inputs)
        {
            if (inIdx < n)
                consumers[inIdx].push_back(i);
        }
    }

    // Detect Conv2d -> Add[bias] -> activation patterns so the elementwise
    // ops can reuse the Conv2d output buffer in-place. This avoids allocating
    // and writing intermediate buffers without needing a custom conv shader.
    // The ONNX importer produces: Conv2d(x,w) -> Reshape(bias_const) -> Add -> Relu/Sigmoid.
    std::function<bool(size_t)> isBiasConstantChain = [&](size_t idx) -> bool
    {
        if (idx >= n)
            return false;
        const Node &node = ir.nodes[idx];
        if (node.kind == OpKind::Constant)
            return true;
        if (node.kind == OpKind::Reshape && node.inputs.size() == 1)
            return isBiasConstantChain(node.inputs[0]);
        return false;
    };

    for (size_t i = 0; i < n; i++)
    {
        const Node &node = ir.nodes[i];
        if (node.kind != OpKind::Conv2d)
            continue;

        // Conv2d must have exactly one consumer (the Add) for in-place fusion.
        if (consumers[i].size() != 1)
            continue;
        size_t addIdx = consumers[i][0];
        const Node &addNode = ir.nodes[addIdx];
        if (addNode.kind != OpKind::Add || addNode.inputs.size() != 2)
            continue;

        // Identify which Add input is the conv output and which is the bias.
        size_t biasInputIdx = (addNode.inputs[0] == i) ? addNode.inputs[1] : addNode.inputs[0];
        if (!isBiasConstantChain(biasInputIdx))
            continue;

        // Mark Add to write in-place to the Conv2d output buffer.
        compiled->nodes[addIdx].inPlaceOutput = true;
        compiled->nodes[addIdx].inPlaceSource = i;

        // If Add is followed by a single Relu/Sigmoid, mark that as in-place too.
        if (consumers[addIdx].size() == 1)
        {
            size_t actIdx = consumers[addIdx][0];
            OpKind actKind = ir.nodes[actIdx].kind;
            if (actKind == OpKind::Relu || actKind == OpKind::Sigmoid)
            {
                compiled->nodes[actIdx].inPlaceOutput = true;
                compiled->nodes[actIdx].inPlaceSource = i;
            }

            // Fuse Conv2d + Add[bias] + ReLU into a single dispatch when possible.
            if (actKind == OpKind::Relu)
            {
                compiled->nodes[i].fusedWithBiasRelu = true;
                compiled->nodes[i].fusedAddIdx = addIdx;
                compiled->nodes[i].fusedReluIdx = actIdx;
                compiled->nodes[i].fusedBiasInputIdx = biasInputIdx;
            }
        }
    }

    // Detect Conv2d -> BatchNorm -> ReLU patterns and fold the BN affine params
    // into the Conv2d. At inference time BN is:
    //   y = (x - mean) * rsqrt(var + eps) * scale + bias
    //     = x * scale_factor + folded_bias
    // where scale_factor = scale * rsqrt(var + eps)
    //       folded_bias  = bias - mean * scale_factor
    // The folded params are uploaded as GPU buffers and consumed by conv_fused_bn.
    for (size_t i = 0; i < n; i++)
    {
        const Node &node = ir.nodes[i];
        if (node.kind != OpKind::Conv2d)
            continue;
        if (compiled->nodes[i].fusedWithBiasRelu)
            continue;

        // Conv2d must have exactly one consumer (BatchNorm).
        if (consumers[i].size() != 1)
            continue;
        size_t bnIdx = consumers[i][0];
        const Node &bnNode = ir.nodes[bnIdx];
        if (bnNode.kind != OpKind::BatchNorm || bnNode.inputs.size() != 5)
            continue;

        // BatchNorm must have exactly one consumer (ReLU).
        if (consumers[bnIdx].size() != 1)
            continue;
        size_t reluIdx = consumers[bnIdx][0];
        if (ir.nodes[reluIdx].kind != OpKind::Relu)
            continue;

        // All BN parameters must be Constants.
        size_t meanIdx = bnNode.inputs[1];
        size_t varIdx = bnNode.inputs[2];
        size_t scaleIdx = bnNode.inputs[3];
        size_t biasIdx = bnNode.inputs[4];
        if (ir.nodes[meanIdx].kind != OpKind::Constant ||
            ir.nodes[varIdx].kind != OpKind::Constant ||
            ir.nodes[scaleIdx].kind != OpKind::Constant ||
            ir.nodes[biasIdx].kind != OpKind::Constant)
            continue;
        // The fold below reads them as floats.
        if (ir.nodes[meanIdx].dataType != DataType::Float32 ||
            ir.nodes[varIdx].dataType != DataType::Float32 ||
            ir.nodes[scaleIdx].dataType != DataType::Float32 ||
            ir.nodes[biasIdx].dataType != DataType::Float32)
            continue;

        // The BN channel count must match the Conv output channel count.
        const std::vector<int64_t> &wShape = ir.nodes[node.inputs[1]].shape;
        uint32_t O = (uint32_t)wShape[0];
        if (numElements(ir.nodes[meanIdx].shape) != O ||
            numElements(ir.nodes[varIdx].shape) != O ||
            numElements(ir.nodes[scaleIdx].shape) != O ||
            numElements(ir.nodes[biasIdx].shape) != O)
            continue;

        // Fold now: uploading the constants (below) clears their bytes.
        const float *mean = reinterpret_cast<const float *>(ir.nodes[meanIdx].constantBytes.data());
        const float *var = reinterpret_cast<const float *>(ir.nodes[varIdx].constantBytes.data());
        const float *scale = reinterpret_cast<const float *>(ir.nodes[scaleIdx].constantBytes.data());
        const float *bias = reinterpret_cast<const float *>(ir.nodes[biasIdx].constantBytes.data());
        std::vector<float> scaleFactor(O);
        std::vector<float> foldedBias(O);
        for (uint32_t o = 0; o < O; o++)
        {
            scaleFactor[o] = scale[o] / sqrtf(var[o] + bnNode.floatAttr0);
            foldedBias[o] = bias[o] - mean[o] * scaleFactor[o];
        }
        CompiledNode &convCn = compiled->nodes[i];
        convCn.fusedScaleBuffer = impl->device->createBuffer(O * sizeof(float), tensorBufferUsage(), scaleFactor.data());
        convCn.fusedFoldedBiasBuffer = impl->device->createBuffer(O * sizeof(float), tensorBufferUsage(), foldedBias.data());
        if (!convCn.fusedScaleBuffer || !convCn.fusedFoldedBiasBuffer)
            throw std::runtime_error("campello_nn: GpuBackend: createBuffer (folded BN params) failed");

        compiled->nodes[i].fusedWithBatchNormRelu = true;
        compiled->nodes[i].fusedBatchNormIdx = bnIdx;
        compiled->nodes[i].fusedBatchNormReluIdx = reluIdx;
    }

    // Enforce a single compute dtype per graph for this round (no mixed FP32/FP16).
    // Quantize/Dequantize are exempt because they are intentionally cross-dtype.
    std::optional<DataType> graphComputeDataType;
    for (size_t i = 0; i < n; i++)
    {
        const Node &node = ir.nodes[i];
        if (node.kind == OpKind::Input || node.kind == OpKind::Constant ||
            node.kind == OpKind::Reshape || node.kind == OpKind::QuantizeLinear ||
            node.kind == OpKind::DequantizeLinear)
            continue;
        if (!graphComputeDataType)
            graphComputeDataType = node.dataType;
        else if (*graphComputeDataType != node.dataType)
            throw std::runtime_error(
                "campello_nn: GpuBackend: mixed-precision graphs (Float32 + Float16) "
                "are not supported in this round");
    }

    // Consolidated-constant-buffer pre-pass: every Constant node used to get
    // its own individual createBuffer() call -- for a real weight-heavy model
    // (llama3.1_8b: ~292 separate weight tensors), that's a lot of small
    // allocations, each with its own fixed per-buffer overhead/alignment
    // padding, and a lot of distinct bind groups (see getOrCreateBindGroup()
    // above) since a bind group is keyed by exact buffer identity. Packing
    // multiple constants into a handful of larger buffers, each constant
    // addressed by (buffer, offset) instead of owning a whole buffer,
    // mirrors the fix already landed for the MPS backend (mps_backend.mm's
    // uploadConstantBuffers()) -- see that function's doc comment for the
    // maxBufferLength ceiling this same chunking logic guards against
    // (packing everything into one single buffer isn't safe: a real model's
    // total weight size can exceed a single MTLBuffer's allowed length, and
    // createBuffer() silently returning null for an oversized request would
    // otherwise crash on the following upload).
    //
    // Unlike MPS, GpuGeneric's bind groups already support an arbitrary
    // (buffer, offset, size) triple per binding (see cgpu::BufferBinding),
    // so there's no MPSGraph-style "some constants must stay individual
    // because the consuming API can't take an offset" carve-out needed here
    // -- except Conv2d (fused or not), whose input-resolution code paths
    // below weren't updated to read a node's outputOffset/outputSize (only
    // the paths the LLM decode graph actually exercises were: the generic
    // per-node default case, Concat, and Reshape aliasing). Conv2d isn't in
    // that graph's hot path at all (it's for vision models), so its
    // constants simply keep today's already-correct individually-allocated
    // behavior rather than risking an offset bug in an unexercised path.
    {
        std::vector<bool> mustStayIndividual(n, false);
        for (size_t i = 0; i < n; i++)
        {
            if (ir.nodes[i].kind != OpKind::Conv2d)
                continue;
            for (size_t inputIdx : ir.nodes[i].inputs)
            {
                // A Reshape is an alias of its input, so look through it.
                while (inputIdx < n && ir.nodes[inputIdx].kind == OpKind::Reshape)
                    inputIdx = ir.nodes[inputIdx].inputs[0];
                if (inputIdx < n)
                    mustStayIndividual[inputIdx] = true;
            }
        }

        // campello_gpu doesn't expose a portable "max single allocation size"
        // query (Metal's MTLDevice.maxBufferLength has no equivalent in the
        // Device interface), so unlike MPS's real-device-reported ceiling,
        // this is a fixed conservative bound picked to be safe across Metal/
        // Vulkan/DirectX targets rather than tuned to any one device.
        constexpr uint64_t kMaxChunkBytes = 256ull * 1024 * 1024;
        constexpr uint64_t kAlignment = 256; // conservative, cache-line-friendly offset alignment
        auto alignUp = [](uint64_t v, uint64_t a) { return (v + a - 1) / a * a; };

        struct PendingConstant
        {
            size_t nodeIdx;
            uint64_t size;
        };
        std::vector<PendingConstant> pending;
        for (size_t i = 0; i < n; i++)
        {
            const Node &node = ir.nodes[i];
            if (node.kind != OpKind::Constant || node.constantBytes.empty() || mustStayIndividual[i])
                continue;

            // Cross-graph reuse: `node.name` doubles as GraphBuilder::constant()'s
            // sharedKey for Constant nodes (see that method's doc comment). If a
            // previous graph compiled against this same Context already uploaded a
            // constant under this exact key, bind straight to it instead of
            // uploading (and permanently retaining) a second copy -- this is how a
            // batched-prefill graph shares llama's weights with the already-resident
            // decode graph instead of doubling GPU weight memory.
            if (!node.name.empty())
            {
                auto it = impl->sharedConstants.find(node.name);
                if (it != impl->sharedConstants.end())
                {
                    const auto &entry = it->second;
                    if (entry.size != node.constantBytes.size() || entry.dataType != node.dataType)
                        throw std::runtime_error(
                            "campello_nn: GpuBackend: Constant sharedKey '" + node.name +
                            "' was previously bound with a different size/dataType -- refusing to "
                            "silently reuse a mismatched buffer (sharedKey must be unique per distinct "
                            "weight; see GraphBuilder::constant()'s doc comment)");
                    CompiledNode &cn = compiled->nodes[i];
                    cn.output = entry.buffer;
                    cn.outputOffset = entry.offset;
                    cn.outputSize = entry.size;
                    ir.nodes[i].constantBytes.clear();
                    ir.nodes[i].constantBytes.shrink_to_fit();
                    continue;
                }
            }

            pending.push_back({i, node.constantBytes.size()});
        }

        // Greedily pack constants into chunks no larger than kMaxChunkBytes
        // each. A single constant bigger than that (e.g. lm_head/embed_tokens
        // on a real LLM) gets a solo buffer sized to itself, same as before
        // consolidation existed for it specifically.
        size_t idx = 0;
        while (idx < pending.size())
        {
            std::vector<std::pair<size_t, uint64_t>> chunkOffsets; // (nodeIdx, offset)
            uint64_t chunkSize = 0;
            while (idx < pending.size())
            {
                uint64_t candidateEnd = alignUp(chunkSize + pending[idx].size, kAlignment);
                if (!chunkOffsets.empty() && candidateEnd > kMaxChunkBytes)
                    break;
                chunkOffsets.emplace_back(pending[idx].nodeIdx, chunkSize);
                chunkSize = candidateEnd;
                ++idx;
            }

            std::shared_ptr<cgpu::Buffer> buffer = impl->device->createBuffer(chunkSize, tensorBufferUsage());
            if (!buffer)
                throw std::runtime_error("campello_nn: GpuBackend: failed to allocate a " +
                                          std::to_string(chunkSize) + "-byte consolidated constant buffer chunk");
            for (auto &[nodeIdx, offset] : chunkOffsets)
            {
                Node &node = ir.nodes[nodeIdx];
                if (!buffer->upload(offset, node.constantBytes.size(), (void *)node.constantBytes.data()))
                    throw std::runtime_error("campello_nn: GpuBackend: failed to upload into consolidated "
                                              "constant buffer chunk");
                CompiledNode &cn = compiled->nodes[nodeIdx];
                cn.output = buffer;
                cn.outputOffset = offset;
                cn.outputSize = node.constantBytes.size();
                if (!node.name.empty())
                    impl->sharedConstants[node.name] = {buffer, offset, cn.outputSize, node.dataType};
                node.constantBytes.clear();
                node.constantBytes.shrink_to_fit();
            }
        }
    }

    for (size_t i = 0; i < n; i++)
    {
        // Mutable: the Constant case below clears node.constantBytes right
        // after uploading it, once it's no longer needed (see that case's
        // comment). Every other case only reads `node`, same as before.
        Node &node = ir.nodes[i];
        CompiledNode &cn = compiled->nodes[i];
        cn.kind = node.kind;
        // The dtype used to select a shader variant. For QuantizeLinear the shader
        // reads a Float32/Float16 input, so the variant follows the input dtype.
        cn.dataType = node.dataType;
        if (node.kind == OpKind::QuantizeLinear)
            cn.dataType = ir.nodes[node.inputs[0]].dataType;

        switch (node.kind)
        {
        case OpKind::Input:
            continue; // resolved at dispatch time from the caller's `inputs` map

        case OpKind::Constant:
        {
            // Already packed into a shared buffer by the consolidation
            // pre-pass above (cn.output/outputOffset/outputSize set there,
            // node.constantBytes already cleared) -- nothing left to do here.
            if (cn.output)
                continue;

            uint64_t size = (uint64_t)elementByteSize(node.dataType) * (uint64_t)numElements(node.shape);
            // campello_gpu's createBuffer(size=0) returns nullptr on at least the
            // Metal backend (newBuffer(0, ...) returns nil). Some imported models
            // (e.g. YuNet) contain zero-element initializers that are dead in the
            // graph; allocate a 1-byte placeholder so bindings stay valid.
            uint64_t allocSize = size == 0 ? 1 : size;
            // The data-ful createBuffer() always calls upload(); passing a null
            // pointer with a non-zero size would crash inside memcpy. For zero-
            // byte constants use the no-initial-data overload instead.
            cn.output = size == 0
                ? impl->device->createBuffer(allocSize, tensorBufferUsage())
                : impl->device->createBuffer(allocSize, tensorBufferUsage(), (void *)node.constantBytes.data());
            if (!cn.output)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (constant) failed");
            cn.outputOffset = 0;
            cn.outputSize = size;
            // The bytes are now uploaded into cn.output and never read again --
            // dispatch()'s Constant case resolves straight to cn.output, not
            // back through node.constantBytes (the Conv2d+BatchNorm fold reads
            // them, but before any constant is uploaded). Clearing here
            // avoids every weight's raw bytes staying resident twice (once
            // here, once in the GPU buffer) for the compiled graph's whole
            // lifetime -- for llama3.1_8b's ~4.6GB of quantized weights that's
            // ~4.6GB of pure waste, found while chasing GpuGeneric's memory
            // usage far above what the same weights need.
            node.constantBytes.clear();
            node.constantBytes.shrink_to_fit();
            continue;
        }

        case OpKind::Reshape:
            // Zero-cost alias, same precedent as the DirectML backend's
            // resolveBuffer(): no shader, no buffer of its own — dispatch()
            // resolves it by aliasing its source node's buffer directly.
            continue;

        case OpKind::Relu:
        case OpKind::Sigmoid:
        {
            requireFloat32Or16(node.dataType, node.kind == OpKind::Relu ? "relu()" : "sigmoid()");
            impl->resourcesFor(node.kind, node.dataType);
            uint64_t count = (uint64_t)numElements(node.shape);
            if (cn.inPlaceOutput)
            {
                cn.output = compiled->nodes[cn.inPlaceSource].output;
                if (!cn.output)
                    throw std::runtime_error("campello_nn: GpuBackend: in-place relu/sigmoid source has no buffer");
            }
            else
            {
                cn.output = impl->device->createBuffer(count * elementByteSize(node.dataType), tensorBufferUsage());
                if (!cn.output)
                    throw std::runtime_error("campello_nn: GpuBackend: createBuffer (relu/sigmoid output) failed");
            }
            ParamsElementwise p{(uint32_t)count, 0, 0, 0};
            cn.paramsBuffer = impl->device->createBuffer(sizeof(p), cgpu::BufferUsage::uniform, &p);
            if (!cn.paramsBuffer)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (relu/sigmoid params) failed");
            cn.dispatchX = (count + 3) / 4;
            continue;
        }

        case OpKind::Add:
        case OpKind::Mul:
        {
            requireFloat32Or16(node.dataType, node.kind == OpKind::Add ? "add()" : "mul()");

            const std::vector<int64_t> &aShape = ir.nodes[node.inputs[0]].shape;
            const std::vector<int64_t> &bShape = ir.nodes[node.inputs[1]].shape;
            bool broadcast = (aShape != node.shape || bShape != node.shape);
            uint64_t count = (uint64_t)numElements(node.shape);
            if (cn.inPlaceOutput)
            {
                cn.output = compiled->nodes[cn.inPlaceSource].output;
                if (!cn.output)
                    throw std::runtime_error(
                        std::string("campello_nn: GpuBackend: in-place ") +
                        (node.kind == OpKind::Add ? "add" : "mul") + " source has no buffer");
            }
            else
            {
                cn.output = impl->device->createBuffer(count * elementByteSize(node.dataType), tensorBufferUsage());
                if (!cn.output)
                    throw std::runtime_error(
                        std::string("campello_nn: GpuBackend: createBuffer (") +
                        (node.kind == OpKind::Add ? "add" : "mul") + " output) failed");
            }

            if (broadcast)
            {
                cn.usesBroadcastBinary = true;
                impl->broadcastBinaryResourcesFor(node.dataType);

                size_t rank = node.shape.size();
                if (rank > 8)
                    throw std::runtime_error(
                        "campello_nn: GpuBackend: broadcast binary supports at most rank-8 tensors");

                auto makeStrides = [](const std::vector<int64_t> &shape)
                {
                    std::vector<int64_t> strides(shape.size(), 1);
                    for (int i = (int)shape.size() - 2; i >= 0; --i)
                        strides[i] = strides[i + 1] * shape[i + 1];
                    return strides;
                };

                std::vector<int64_t> aStrides = makeStrides(aShape);
                std::vector<int64_t> bStrides = makeStrides(bShape);

                ParamsBroadcast p{};
                p.count = (uint32_t)count;
                p.rank = (uint32_t)rank;
                p.mode = (node.kind == OpKind::Add) ? 0u : 1u;
                p.pad0 = 0;

                for (size_t i = 0; i < 8; i++)
                {
                    p.shape[i] = 1;
                    p.strideA[i] = 0;
                    p.strideB[i] = 0;
                }
                for (size_t i = 0; i < rank; i++)
                {
                    p.shape[i] = (uint32_t)node.shape[i];
                    size_t aDim = i + aShape.size() - rank;
                    size_t bDim = i + bShape.size() - rank;
                    if (aShape.size() > 0 && aDim < aShape.size())
                    {
                        if (aShape[aDim] == node.shape[i])
                            p.strideA[i] = (uint32_t)aStrides[aDim];
                        // else broadcast (dim == 1) -> stride stays 0
                    }
                    if (bShape.size() > 0 && bDim < bShape.size())
                    {
                        if (bShape[bDim] == node.shape[i])
                            p.strideB[i] = (uint32_t)bStrides[bDim];
                        // else broadcast (dim == 1) -> stride stays 0
                    }
                }

                cn.paramsBuffer = impl->device->createBuffer(sizeof(p), cgpu::BufferUsage::uniform, &p);
                if (!cn.paramsBuffer)
                    throw std::runtime_error(
                        std::string("campello_nn: GpuBackend: createBuffer (") +
                        (node.kind == OpKind::Add ? "add" : "mul") + " broadcast params) failed");
                cn.dispatchX = count;
            }
            else
            {
                impl->resourcesFor(node.kind, node.dataType);
                ParamsElementwise p{(uint32_t)count, 0, 0, 0};
                cn.paramsBuffer = impl->device->createBuffer(sizeof(p), cgpu::BufferUsage::uniform, &p);
                if (!cn.paramsBuffer)
                    throw std::runtime_error(
                        std::string("campello_nn: GpuBackend: createBuffer (") +
                        (node.kind == OpKind::Add ? "add" : "mul") + " params) failed");
                cn.dispatchX = (count + 3) / 4;
            }
            continue;
        }

        case OpKind::MatMul:
        {
            requireFloat32Or16(node.dataType, "matmul()");
            const std::vector<int64_t> &aShape = ir.nodes[node.inputs[0]].shape;
            const std::vector<int64_t> &bShape = ir.nodes[node.inputs[1]].shape;
            if (aShape.size() < 2 || bShape.size() < 2)
                throw std::runtime_error("campello_nn: GpuBackend: matmul() operands must have rank >= 2");
            if (aShape.size() != bShape.size())
                throw std::runtime_error(
                    "campello_nn: GpuBackend: matmul() operands must have the same rank "
                    "(no implicit broadcasting yet)");
            size_t rank = aShape.size();
            for (size_t i = 0; i < rank - 2; i++)
                if (aShape[i] != bShape[i])
                    throw std::runtime_error(
                        "campello_nn: GpuBackend: matmul() batch dimensions must match");

            impl->resourcesFor(OpKind::MatMul, node.dataType);
            uint64_t m = (uint64_t)aShape[rank - 2];
            uint64_t k = (uint64_t)aShape[rank - 1];
            uint64_t outN = (uint64_t)bShape[rank - 1];
            uint64_t batchCount = 1;
            for (size_t i = 0; i < rank - 2; i++)
                batchCount *= (uint64_t)aShape[i];

            uint64_t outElems = batchCount * m * outN;
            cn.output = impl->device->createBuffer(outElems * elementByteSize(node.dataType), tensorBufferUsage());
            if (!cn.output)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (matmul output) failed");
#if defined(__APPLE__)
            uint32_t tileWidth = impl->resourcesFor(OpKind::MatMul, node.dataType).pipeline->getWorkgroupSize().x;
            if (tileWidth < 1)
                tileWidth = 1;
            // Cap at a reasonable maximum to keep params compact and avoid
            // pathological dispatch shapes on unusual devices.
            constexpr uint32_t kMaxTileWidth = 64;
            if (tileWidth > kMaxTileWidth)
                tileWidth = kMaxTileWidth;
            ParamsMatMul p{(uint32_t)m, (uint32_t)k, (uint32_t)outN, (uint32_t)batchCount, tileWidth, 0, 0, 0};
            cn.paramsBuffer = impl->device->createBuffer(sizeof(p), cgpu::BufferUsage::uniform, &p);
            if (!cn.paramsBuffer)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (matmul params) failed");
            cn.dispatchX = (outN + tileWidth - 1) / tileWidth;
            cn.dispatchY = m;
            cn.dispatchZ = batchCount;
#else
            divideMatmul(m, k, outN, batchCount, [&](uint64_t row, uint64_t rows, uint64_t batch, uint64_t batches) {
                ParamsMatMul p{(uint32_t)m, (uint32_t)k, (uint32_t)outN, (uint32_t)(batch + batches), 0,
                               (uint32_t)row, (uint32_t)batch, 0};
                auto params = impl->device->createBuffer(sizeof(p), cgpu::BufferUsage::uniform, &p);
                if (!params)
                    throw std::runtime_error("campello_nn: GpuBackend: createBuffer (matmul params) failed");
                cn.matmulParts.push_back({params, divideUp(outN, kMatmulWorkgroupSide), divideUp(rows, kMatmulWorkgroupSide),
                                          batches, rows * k * outN * batches});
            });
#endif
            continue;
        }

        case OpKind::GqaMatMul:
        {
            requireFloat32Or16(node.dataType, "gqaMatMul()");
            const std::vector<int64_t> &aShape = ir.nodes[node.inputs[0]].shape;
            const std::vector<int64_t> &bShape = ir.nodes[node.inputs[1]].shape;
            if (aShape.size() != 3 || bShape.size() != 3)
                throw std::runtime_error("campello_nn: GpuBackend: gqaMatMul() operands must be rank 3");

            bool transposeB = node.axis != 0;
            uint64_t m = (uint64_t)aShape[1];
            uint64_t k = (uint64_t)aShape[2];
            uint64_t batchA = (uint64_t)aShape[0];
            uint64_t batchB = (uint64_t)bShape[0];
            uint64_t outN = (uint64_t)(transposeB ? bShape[1] : bShape[2]);
            if (batchB == 0 || batchA % batchB != 0)
                throw std::runtime_error("campello_nn: GpuBackend: gqaMatMul() batchA must be a multiple of batchB");
            uint64_t groupSize = batchA / batchB;

            auto &res = impl->resourcesFor(OpKind::GqaMatMul, node.dataType);
            uint64_t outElems = batchA * m * outN;
            cn.output = impl->device->createBuffer(outElems * elementByteSize(node.dataType), tensorBufferUsage());
            if (!cn.output)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (gqaMatMul output) failed");
#if defined(__APPLE__)
            // gqa_matmul.metal uses one threadgroup per output element, with
            // `reductionWidth` lanes cooperatively reducing over k via an
            // explicit threadgroup-memory tree (see that file's doc comment
            // for why not simd_sum()) -- unlike the old (and still current,
            // on other platforms below) per-thread-column kernel, this value
            // must be *exactly* the pipeline's real threadExecutionWidth
            // (never clamped/adjusted), since campello_gpu's
            // dispatchWorkgroups() always spawns exactly that many threads
            // per threadgroup internally (see ComputePassEncoder::
            // dispatchWorkgroups()) and the reduction only combines however
            // many lanes actually ran.
            // Metal-only for now: gqa_matmul.comp (Vulkan)/.hlsl (DirectX,
            // itself not wired up yet — see shaderBytesFor()'s _WIN32 branch)
            // still implement the original per-thread-column algorithm, so
            // this dispatch shape would silently misbehave there.
            uint32_t reductionWidth = res.pipeline->getWorkgroupSize().x;
            if (reductionWidth < 1)
                throw std::runtime_error("campello_nn: GpuBackend: gqaMatMul() pipeline reports "
                                          "threadExecutionWidth() < 1");
            ParamsGqaMatMul p{(uint32_t)m, (uint32_t)k, (uint32_t)outN, (uint32_t)batchA,
                              (uint32_t)groupSize, transposeB ? 1u : 0u, reductionWidth, 0};
            cn.paramsBuffer = impl->device->createBuffer(sizeof(p), cgpu::BufferUsage::uniform, &p);
            if (!cn.paramsBuffer)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (gqaMatMul params) failed");
            cn.dispatchX = outN;
#else
            const uint32_t tileWidth = (uint32_t)kWorkgroupSize;
            ParamsGqaMatMul p{(uint32_t)m, (uint32_t)k, (uint32_t)outN, (uint32_t)batchA,
                              (uint32_t)groupSize, transposeB ? 1u : 0u, tileWidth, 0};
            cn.paramsBuffer = impl->device->createBuffer(sizeof(p), cgpu::BufferUsage::uniform, &p);
            if (!cn.paramsBuffer)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (gqaMatMul params) failed");
            cn.dispatchX = (outN + tileWidth - 1) / tileWidth;
#endif
            cn.dispatchY = m;
            cn.dispatchZ = batchA;
            continue;
        }

        case OpKind::GgmlQuantizedMatmul:
        {
            if (node.dataType != DataType::Float32)
                throw std::runtime_error(
                    "campello_nn: GpuBackend: ggmlQuantizedMatmul() requires Float32 activation");
            if (node.intAttr0.size() != 2)
                throw std::runtime_error(
                    "campello_nn: GpuBackend: ggmlQuantizedMatmul() weightShape (intAttr0) missing");
            if (node.shape.size() < 2)
                throw std::runtime_error(
                    "campello_nn: GpuBackend: ggmlQuantizedMatmul() output rank must be >= 2");

            int64_t inFeatures = node.intAttr0[0];
            int64_t outFeatures = node.intAttr0[1];
            int64_t M = node.shape[node.shape.size() - 2];
            int64_t batchCount = 1;
            for (size_t d = 0; d + 2 < node.shape.size(); ++d)
                batchCount *= node.shape[d];
            uint64_t rows = (uint64_t)(batchCount * M);

            auto &res = impl->resourcesFor(OpKind::GgmlQuantizedMatmul, node.dataType);
            uint64_t outElems = rows * (uint64_t)outFeatures;
            cn.output = impl->device->createBuffer(outElems * elementByteSize(node.dataType), tensorBufferUsage());
            if (!cn.output)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (ggmlQuantizedMatmul output) failed");
            // ggml_quantized_matmul.metal uses one threadgroup per output
            // element (dispatchX = outFeatures, not ceil(outFeatures/width)),
            // with `reductionWidth` lanes cooperatively reducing over k via
            // an explicit threadgroup-memory tree (see that file's doc
            // comment for why not simd_sum()) -- this value must be *exactly*
            // the pipeline's real threadExecutionWidth (never clamped/
            // adjusted), for the same reason as gqaMatMul() above. This op is
            // Metal-only already (shaderBytesFor() throws for it on every
            // other platform), so there's no other-platform kernel to keep in
            // sync here.
            uint32_t reductionWidth = res.pipeline->getWorkgroupSize().x;
            if (reductionWidth < 1)
                throw std::runtime_error("campello_nn: GpuBackend: ggmlQuantizedMatmul() pipeline reports "
                                          "threadExecutionWidth() < 1");
            ParamsGgmlQuantizedMatmul p{(uint32_t)rows, (uint32_t)inFeatures, (uint32_t)outFeatures,
                                        (uint32_t)node.axis, reductionWidth, 0, 0, 0};
            cn.paramsBuffer = impl->device->createBuffer(sizeof(p), cgpu::BufferUsage::uniform, &p);
            if (!cn.paramsBuffer)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (ggmlQuantizedMatmul params) failed");
            cn.dispatchX = outFeatures;
            cn.dispatchY = rows;
            cn.dispatchZ = 1;
            cn.ggmlQuantizedMatmulInFeatures = (uint64_t)inFeatures;
            continue;
        }

        case OpKind::Gelu:
        {
            requireFloat32Or16(node.dataType, "gelu()");
            impl->resourcesFor(node.kind, node.dataType);
            uint64_t count = (uint64_t)numElements(node.shape);
            cn.output = impl->device->createBuffer(count * elementByteSize(node.dataType), tensorBufferUsage());
            if (!cn.output)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (output) failed");
            ParamsElementwise p{(uint32_t)count, 0, 0, 0};
            cn.paramsBuffer = impl->device->createBuffer(sizeof(p), cgpu::BufferUsage::uniform, &p);
            if (!cn.paramsBuffer)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (params) failed");
            cn.dispatchX = (count + 3) / 4;
            continue;
        }

        case OpKind::LayerNorm:
        {
            requireFloat32Or16(node.dataType, "layerNorm()");
            impl->resourcesFor(OpKind::LayerNorm, node.dataType);
            int64_t lastDim = node.shape.back();
            int64_t outerTotal = numElements(node.shape) / lastDim;
            cn.output = impl->device->createBuffer((uint64_t)numElements(node.shape) * elementByteSize(node.dataType), tensorBufferUsage());
            if (!cn.output)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (layerNorm output) failed");
            ParamsNorm p{(uint32_t)lastDim, node.floatAttr0, 0, 0};
            cn.paramsBuffer = impl->device->createBuffer(sizeof(p), cgpu::BufferUsage::uniform, &p);
            if (!cn.paramsBuffer)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (layerNorm params) failed");
            cn.dispatchX = (uint64_t)outerTotal;
            continue;
        }

        case OpKind::RmsNorm:
        {
            requireFloat32Or16(node.dataType, "rmsNorm()");
            impl->resourcesFor(OpKind::RmsNorm, node.dataType);
            int64_t lastDim = node.shape.back();
            int64_t outerTotal = numElements(node.shape) / lastDim;
            cn.output = impl->device->createBuffer((uint64_t)numElements(node.shape) * elementByteSize(node.dataType), tensorBufferUsage());
            if (!cn.output)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (rmsNorm output) failed");
            ParamsNorm p{(uint32_t)lastDim, node.floatAttr0, 0, 0};
            cn.paramsBuffer = impl->device->createBuffer(sizeof(p), cgpu::BufferUsage::uniform, &p);
            if (!cn.paramsBuffer)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (rmsNorm params) failed");
            cn.dispatchX = (uint64_t)outerTotal;
            continue;
        }

        case OpKind::Transpose:
        {
            requireFloat32Or16(node.dataType, "transpose()");
            size_t rank = node.shape.size();
            if (rank > kMaxRank)
                throw std::runtime_error("campello_nn: GpuBackend: transpose() rank > 8 is not implemented in this round");
            const std::vector<int64_t> &inShape = ir.nodes[node.inputs[0]].shape;
            std::vector<int64_t> inStrides = rowMajorStrides(inShape);
            std::vector<int64_t> outStrides = rowMajorStrides(node.shape);
            const auto &perm = node.intAttr0;
            impl->resourcesFor(OpKind::Transpose, node.dataType);
            uint64_t count = (uint64_t)numElements(node.shape);
            cn.output = impl->device->createBuffer(count * elementByteSize(node.dataType), tensorBufferUsage());
            if (!cn.output)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (transpose output) failed");
            uint32_t divisor[kMaxRank] = {0}, gather[kMaxRank] = {0};
            for (size_t d = 0; d < rank; d++)
            {
                divisor[d] = (uint32_t)outStrides[d];
                gather[d] = (uint32_t)inStrides[perm[d]];
            }
            ParamsTranspose p{(uint32_t)rank, (uint32_t)count,
                               divisor[0], divisor[1], divisor[2], divisor[3], divisor[4], divisor[5], divisor[6], divisor[7],
                               gather[0], gather[1], gather[2], gather[3], gather[4], gather[5], gather[6], gather[7]};
            cn.paramsBuffer = impl->device->createBuffer(sizeof(p), cgpu::BufferUsage::uniform, &p);
            if (!cn.paramsBuffer)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (transpose params) failed");
            cn.dispatchX = count;
            continue;
        }

        case OpKind::Slice:
        {
            requireFloat32Or16(node.dataType, "slice()");
            size_t rank = node.shape.size();
            if (rank > kMaxRank)
                throw std::runtime_error("campello_nn: GpuBackend: slice() rank > 8 is not implemented in this round");
            const std::vector<int64_t> &inShape = ir.nodes[node.inputs[0]].shape;
            std::vector<int64_t> inStrides = rowMajorStrides(inShape);
            std::vector<int64_t> outStrides = rowMajorStrides(node.shape);
            const auto &starts = node.intAttr0;
            int64_t baseOffset = 0;
            for (size_t d = 0; d < rank; d++)
                baseOffset += starts[d] * inStrides[d];
            impl->resourcesFor(OpKind::Slice, node.dataType);
            uint64_t count = (uint64_t)numElements(node.shape);
            cn.output = impl->device->createBuffer(count * elementByteSize(node.dataType), tensorBufferUsage());
            if (!cn.output)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (slice output) failed");
            uint32_t divisor[kMaxRank] = {0}, mult[kMaxRank] = {0};
            for (size_t d = 0; d < rank; d++)
            {
                divisor[d] = (uint32_t)outStrides[d];
                mult[d] = (uint32_t)inStrides[d];
            }
            ParamsSlice p{(uint32_t)rank, (uint32_t)count, (uint32_t)baseOffset, 0,
                          divisor[0], divisor[1], divisor[2], divisor[3], divisor[4], divisor[5], divisor[6], divisor[7],
                          mult[0], mult[1], mult[2], mult[3], mult[4], mult[5], mult[6], mult[7]};
            cn.paramsBuffer = impl->device->createBuffer(sizeof(p), cgpu::BufferUsage::uniform, &p);
            if (!cn.paramsBuffer)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (slice params) failed");
            cn.dispatchX = count;
            continue;
        }

        case OpKind::Concat:
        {
            requireFloat32Or16(node.dataType, "concat()");
            // node.axis is already resolved to a non-negative index by
            // GraphBuilder::concat() (graph_builder.cpp), so no further
            // normalization is needed here.
            int64_t axis = node.axis;
            int64_t axisSizeOut = node.shape[axis];
            int64_t innerSize = 1;
            for (size_t d = axis + 1; d < node.shape.size(); d++)
                innerSize *= node.shape[d];
            impl->resourcesFor(OpKind::Concat, node.dataType);
            uint64_t count = (uint64_t)numElements(node.shape);
            cn.output = impl->device->createBuffer(count * elementByteSize(node.dataType), tensorBufferUsage());
            if (!cn.output)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (concat output) failed");
            int64_t axisOffset = 0;
            for (size_t inputIdx : node.inputs)
            {
                const std::vector<int64_t> &pieceShape = ir.nodes[inputIdx].shape;
                int64_t axisSizeIn = pieceShape[axis];
                uint64_t pieceCount = (uint64_t)numElements(pieceShape);
                ParamsConcat p{(uint32_t)pieceCount, (uint32_t)axisSizeIn, (uint32_t)axisSizeOut,
                               (uint32_t)innerSize, (uint32_t)axisOffset, 0, 0, 0};
                auto paramsBuf = impl->device->createBuffer(sizeof(p), cgpu::BufferUsage::uniform, &p);
                if (!paramsBuf)
                    throw std::runtime_error("campello_nn: GpuBackend: createBuffer (concat piece params) failed");
#if !defined(__APPLE__)
                pieceCount = divideUp(pieceCount, kWorkgroupSize);
#endif
                cn.concatPieces.push_back({inputIdx, paramsBuf, pieceCount});
                axisOffset += axisSizeIn;
            }
            continue;
        }

        case OpKind::Gather:
        {
            requireFloat32Or16(node.dataType, "gather()");
            const std::vector<int64_t> &dataShape = ir.nodes[node.inputs[0]].shape;
            const std::vector<int64_t> &indicesShape = ir.nodes[node.inputs[1]].shape;
            // node.axis is already resolved to a non-negative index by
            // GraphBuilder::gather() (graph_builder.cpp).
            int64_t axis = node.axis;
            int64_t outerSize = 1;
            for (int64_t d = 0; d < axis; d++)
                outerSize *= dataShape[d];
            int64_t axisSize = dataShape[axis];
            int64_t innerSize = 1;
            for (size_t d = axis + 1; d < dataShape.size(); d++)
                innerSize *= dataShape[d];
            int64_t numIndices = numElements(indicesShape);
            impl->resourcesFor(OpKind::Gather, node.dataType);
            uint64_t count = (uint64_t)numElements(node.shape);
            cn.output = impl->device->createBuffer(count * elementByteSize(node.dataType), tensorBufferUsage());
            if (!cn.output)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (gather output) failed");
            ParamsGather p{(uint32_t)outerSize, (uint32_t)axisSize, (uint32_t)innerSize, (uint32_t)numIndices};
            cn.paramsBuffer = impl->device->createBuffer(sizeof(p), cgpu::BufferUsage::uniform, &p);
            if (!cn.paramsBuffer)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (gather params) failed");
            cn.dispatchX = count;
            continue;
        }

        case OpKind::Gemm:
        {
            requireFloat32Or16(node.dataType, "gemm()");
            // GraphBuilder::gemm() (graph_builder.cpp) already requires a/b
            // to be rank-2 with no transA/transB — nothing further to
            // validate here.
            const std::vector<int64_t> &aShape = ir.nodes[node.inputs[0]].shape;
            const std::vector<int64_t> &bShape = ir.nodes[node.inputs[1]].shape;
            const std::vector<int64_t> &cShape = ir.nodes[node.inputs[2]].shape;
            uint64_t m = (uint64_t)aShape[0], k = (uint64_t)aShape[1], outN = (uint64_t)bShape[1];
            uint64_t cElems = (uint64_t)numElements(cShape);
            impl->resourcesFor(OpKind::Gemm, node.dataType);
            cn.output = impl->device->createBuffer(m * outN * elementByteSize(node.dataType), tensorBufferUsage());
            if (!cn.output)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (gemm output) failed");
#if defined(__APPLE__)
            ParamsGemm p{(uint32_t)m, (uint32_t)k, (uint32_t)outN, (uint32_t)cElems, node.floatAttr0, node.floatAttr1, 0, 0};
            cn.paramsBuffer = impl->device->createBuffer(sizeof(p), cgpu::BufferUsage::uniform, &p);
            if (!cn.paramsBuffer)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (gemm params) failed");
            cn.dispatchX = outN;
            cn.dispatchY = m;
#else
            divideMatmul(m, k, outN, 1, [&](uint64_t row, uint64_t rows, uint64_t, uint64_t) {
                ParamsGemm p{(uint32_t)m, (uint32_t)k, (uint32_t)outN, (uint32_t)cElems,
                             node.floatAttr0, node.floatAttr1, (uint32_t)row, 0};
                auto params = impl->device->createBuffer(sizeof(p), cgpu::BufferUsage::uniform, &p);
                if (!params)
                    throw std::runtime_error("campello_nn: GpuBackend: createBuffer (gemm params) failed");
                cn.matmulParts.push_back({params, divideUp(outN, kMatmulWorkgroupSide), divideUp(rows, kMatmulWorkgroupSide),
                                          1, rows * k * outN});
            });
#endif
            continue;
        }

        case OpKind::Softmax:
        {
            requireFloat32Or16(node.dataType, "softmax()");
            size_t rank = node.shape.size();
            if (rank > kMaxRank + 1) // outer (rank-1 dims) must itself fit kMaxRank
                throw std::runtime_error("campello_nn: GpuBackend: softmax() rank too high for this round");
            std::vector<int64_t> strides = rowMajorStrides(node.shape);
            // node.axis is already resolved to a non-negative index by
            // GraphBuilder::softmax() (graph_builder.cpp).
            int64_t axis = node.axis;
            uint64_t axisSize = (uint64_t)node.shape[axis];
            uint64_t axisStride = (uint64_t)strides[axis];
            std::vector<int64_t> outerShape;
            std::vector<int64_t> outerOrigStride;
            for (size_t d = 0; d < rank; d++)
            {
                if ((int64_t)d == axis)
                    continue;
                outerShape.push_back(node.shape[d]);
                outerOrigStride.push_back(strides[d]);
            }
            std::vector<int64_t> outerDivisor = rowMajorStrides(outerShape);
            uint64_t outerTotal = (uint64_t)numElements(outerShape);
            impl->resourcesFor(OpKind::Softmax, node.dataType);
            uint64_t count = (uint64_t)numElements(node.shape);
            cn.output = impl->device->createBuffer(count * elementByteSize(node.dataType), tensorBufferUsage());
            if (!cn.output)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (softmax output) failed");
            uint32_t divisor[kMaxRank] = {0}, origStride[kMaxRank] = {0};
            for (size_t d = 0; d < outerShape.size(); d++)
            {
                divisor[d] = (uint32_t)outerDivisor[d];
                origStride[d] = (uint32_t)outerOrigStride[d];
            }
            ParamsSoftmax p{(uint32_t)outerShape.size(), (uint32_t)axisSize, (uint32_t)axisStride, (uint32_t)outerTotal,
                            divisor[0], divisor[1], divisor[2], divisor[3], divisor[4], divisor[5], divisor[6], divisor[7],
                            origStride[0], origStride[1], origStride[2], origStride[3],
                            origStride[4], origStride[5], origStride[6], origStride[7]};
            cn.paramsBuffer = impl->device->createBuffer(sizeof(p), cgpu::BufferUsage::uniform, &p);
            if (!cn.paramsBuffer)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (softmax params) failed");
            cn.dispatchX = outerTotal;
            continue;
        }

        case OpKind::Conv2d:
        {
            requireFloat32Or16(node.dataType, "conv2d()");
            const std::vector<int64_t> &xShape = ir.nodes[node.inputs[0]].shape;
            const std::vector<int64_t> &wShape = ir.nodes[node.inputs[1]].shape;
            if (xShape.size() != 4 || wShape.size() != 4 || node.shape.size() != 4)
                throw std::runtime_error("campello_nn: GpuBackend: conv2d() expects rank-4 tensors");
            const Conv2dDescriptor &p = node.convParams;
            uint32_t N = (uint32_t)xShape[0];
            uint32_t C = (uint32_t)xShape[1];
            uint32_t H = (uint32_t)xShape[2];
            uint32_t W = (uint32_t)xShape[3];
            uint32_t O = (uint32_t)wShape[0];
            uint32_t Cg = (uint32_t)wShape[1];
            uint32_t KH = (uint32_t)wShape[2];
            uint32_t KW = (uint32_t)wShape[3];
            uint32_t outH = (uint32_t)node.shape[2];
            uint32_t outW = (uint32_t)node.shape[3];
            uint32_t groups = (uint32_t)p.groups;
            uint32_t inPerGroup = C / groups;
            uint32_t outPerGroup = O / groups;
            uint64_t outCount = (uint64_t)numElements(node.shape);
            cn.output = impl->device->createBuffer(outCount * elementByteSize(node.dataType), tensorBufferUsage());
            if (!cn.output)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (conv2d output) failed");

            // Fuse Conv2d + BatchNorm + ReLU into a single dispatch when the pattern
            // was detected above.
            if (cn.fusedWithBatchNormRelu)
            {
                // The folded buffers were made when the pattern was detected.
                auto &fusedBnRes = impl->resourcesForInternal(GpuInternalOp::ConvFusedBn, node.dataType);
                uint32_t tileWidth = fusedBnRes.pipeline->getWorkgroupSize().x;
                if (tileWidth < 1)
                    tileWidth = 1;
                constexpr uint32_t kMaxTileWidth = 32;
                if (tileWidth > kMaxTileWidth)
                    tileWidth = kMaxTileWidth;
                ParamsConv params{N, O, C, H, W, Cg, KH, KW, outH, outW,
                                  (uint32_t)p.strideX, (uint32_t)p.strideY,
                                  (uint32_t)p.dilationX, (uint32_t)p.dilationY,
                                  (uint32_t)p.paddingLeft, (uint32_t)p.paddingTop,
                                  inPerGroup, outPerGroup,
                                  tileWidth, 0, 0, 0};
                cn.paramsBuffer = impl->device->createBuffer(sizeof(params), cgpu::BufferUsage::uniform, &params);
                if (!cn.paramsBuffer)
                    throw std::runtime_error("campello_nn: GpuBackend: createBuffer (conv_fused_bn params) failed");
                uint32_t tileColsPerRow = (outW + tileWidth - 1) / tileWidth;
                cn.dispatchX = (uint64_t)tileColsPerRow * N * O;
                cn.dispatchY = outH;
                cn.dispatchZ = 1;
                continue;
            }

            // Fuse Conv2d + Add[bias] + ReLU into a single dispatch when the pattern
            // was detected in the in-place fusion pass above. This wins on vision
            // backbones (ResNet-50) by eliminating two dispatches and two bind-group
            // builds per block.
            if (cn.fusedWithBiasRelu)
            {
                // The bias node is an input to Add, so it can appear after Conv2d in
                // the topologically sorted IR. Resolve it now (Constant or Reshape of
                // Constant) and fall back to non-fused if we can't.
                size_t biasIdx = cn.fusedBiasInputIdx;
                cn.fusedBiasBuffer = nullptr;
                while (biasIdx != SIZE_MAX)
                {
                    const Node &biasNode = ir.nodes[biasIdx];
                    if (biasNode.kind == OpKind::Constant)
                    {
                        cn.fusedBiasBuffer = compiled->nodes[biasIdx].output;
                        cn.fusedBiasOffset = compiled->nodes[biasIdx].outputOffset;
                        cn.fusedBiasSize = compiled->nodes[biasIdx].outputSize;
                        break;
                    }
                    if (biasNode.kind == OpKind::Reshape && !biasNode.inputs.empty())
                    {
                        biasIdx = biasNode.inputs[0];
                        continue;
                    }
                    break;
                }
                if (!cn.fusedBiasBuffer)
                    cn.fusedWithBiasRelu = false;
            }

            if (cn.fusedWithBiasRelu)
            {
                auto &fusedRes = impl->resourcesForInternal(GpuInternalOp::ConvFused, node.dataType);
                uint32_t tileWidth = fusedRes.pipeline->getWorkgroupSize().x;
                if (tileWidth < 1)
                    tileWidth = 1;
                constexpr uint32_t kMaxTileWidth = 32;
                if (tileWidth > kMaxTileWidth)
                    tileWidth = kMaxTileWidth;
                ParamsConv params{N, O, C, H, W, Cg, KH, KW, outH, outW,
                                  (uint32_t)p.strideX, (uint32_t)p.strideY,
                                  (uint32_t)p.dilationX, (uint32_t)p.dilationY,
                                  (uint32_t)p.paddingLeft, (uint32_t)p.paddingTop,
                                  inPerGroup, outPerGroup,
                                  tileWidth, 0, 0, 0};
                cn.paramsBuffer = impl->device->createBuffer(sizeof(params), cgpu::BufferUsage::uniform, &params);
                if (!cn.paramsBuffer)
                    throw std::runtime_error("campello_nn: GpuBackend: createBuffer (conv_fused params) failed");
                uint32_t tileColsPerRow = (outW + tileWidth - 1) / tileWidth;
                cn.dispatchX = (uint64_t)tileColsPerRow * N * O;
                cn.dispatchY = outH;
                cn.dispatchZ = 1;
                continue;
            }

            // Decide between the im2col+GEMM path and the direct-convolution path.
            // For now im2col is limited to groups == 1; grouped conv falls back to
            // the direct shader.
            //
            // The direct-convolution shader dispatches tileWidth threads per output
            // row; when outW is much smaller than tileWidth most of those threads are
            // idle. The im2col+GEMM path has a more uniform dispatch shape and wins
            // on those small-spatial-dim convolutions (e.g., YuNet), while the direct
            // shader remains faster for large feature-map convolutions (e.g., early
            // ResNet-50 layers) where thread utilization is already good.
            auto &res = impl->resourcesFor(OpKind::Conv2d, node.dataType);
            uint32_t convTileWidth = res.pipeline->getWorkgroupSize().x;
            if (convTileWidth < 1)
                convTileWidth = 1;
            constexpr uint32_t kMaxTileWidth = 32;
            if (convTileWidth > kMaxTileWidth)
                convTileWidth = kMaxTileWidth;

            uint32_t M = N * outH * outW;
            uint32_t K = Cg * KH * KW;
            bool useIm2Col = (groups == 1) && (KH > 1 || KW > 1) &&
                             (outW <= convTileWidth / 4) &&
                             (M >= 8) && (O >= 2) && (K >= 9);

            if (useIm2Col)
            {
                cn.usesIm2Col = true;
                auto &im2colRes = impl->resourcesForInternal(GpuInternalOp::Im2Col, node.dataType);
                auto &convGemmRes = impl->resourcesForInternal(GpuInternalOp::ConvGemm, node.dataType);

                uint64_t im2ColElems = (uint64_t)M * (uint64_t)K;
                cn.im2ColOutput = impl->device->createBuffer(im2ColElems * elementByteSize(node.dataType), tensorBufferUsage());
                if (!cn.im2ColOutput)
                    throw std::runtime_error("campello_nn: GpuBackend: createBuffer (im2col output) failed");

                constexpr uint32_t kGemmMaxTileWidth = 64;
                uint32_t im2colTileWidth = im2colRes.pipeline->getWorkgroupSize().x;
                if (im2colTileWidth < 1)
                    im2colTileWidth = 1;
                if (im2colTileWidth > kGemmMaxTileWidth)
                    im2colTileWidth = kGemmMaxTileWidth;
                uint32_t convGemmTileWidth = convGemmRes.pipeline->getWorkgroupSize().x;
                if (convGemmTileWidth < 1)
                    convGemmTileWidth = 1;
                if (convGemmTileWidth > kGemmMaxTileWidth)
                    convGemmTileWidth = kGemmMaxTileWidth;

                ParamsIm2Col im2colParams{N, C, H, W, KH, KW, outH, outW,
                                          (uint32_t)p.strideX, (uint32_t)p.strideY,
                                          (uint32_t)p.dilationX, (uint32_t)p.dilationY,
                                          (uint32_t)p.paddingLeft, (uint32_t)p.paddingTop,
                                          im2colTileWidth};
                cn.paramsBuffer = impl->device->createBuffer(sizeof(im2colParams), cgpu::BufferUsage::uniform, &im2colParams);
                if (!cn.paramsBuffer)
                    throw std::runtime_error("campello_nn: GpuBackend: createBuffer (im2col params) failed");

                ParamsConvGemm convGemmParams{M, K, O, outH, outW, convGemmTileWidth, 0, 0, 0};
                cn.convGemmParamsBuffer = impl->device->createBuffer(sizeof(convGemmParams), cgpu::BufferUsage::uniform, &convGemmParams);
                if (!cn.convGemmParamsBuffer)
                    throw std::runtime_error("campello_nn: GpuBackend: createBuffer (conv_gemm params) failed");

                cn.im2colDispatchX = (K + im2colTileWidth - 1) / im2colTileWidth;
                cn.im2colDispatchY = M;
                cn.convGemmDispatchX = (O + convGemmTileWidth - 1) / convGemmTileWidth;
                cn.convGemmDispatchY = M;
                continue;
            }
            uint32_t tileWidth = convTileWidth;
            ParamsConv params{N, O, C, H, W, Cg, KH, KW, outH, outW,
                              (uint32_t)p.strideX, (uint32_t)p.strideY,
                              (uint32_t)p.dilationX, (uint32_t)p.dilationY,
                              (uint32_t)p.paddingLeft, (uint32_t)p.paddingTop,
                              inPerGroup, outPerGroup,
                              tileWidth, 0, 0, 0};
            cn.paramsBuffer = impl->device->createBuffer(sizeof(params), cgpu::BufferUsage::uniform, &params);
            if (!cn.paramsBuffer)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (conv2d params) failed");
            uint32_t tileColsPerRow = (outW + tileWidth - 1) / tileWidth;
            cn.dispatchX = (uint64_t)tileColsPerRow * N * O;
            cn.dispatchY = outH;
            cn.dispatchZ = 1;
            continue;
        }

        case OpKind::MaxPool2d:
        case OpKind::AvgPool2d:
        {
            requireFloat32Or16(node.dataType, "pool2d()");
            const std::vector<int64_t> &xShape = ir.nodes[node.inputs[0]].shape;
            if (xShape.size() != 4 || node.shape.size() != 4)
                throw std::runtime_error("campello_nn: GpuBackend: pool2d() expects rank-4 tensors");
            const Pool2dDescriptor &p = node.poolParams;
            uint32_t H = (uint32_t)xShape[2];
            uint32_t W = (uint32_t)xShape[3];
            uint32_t outH = (uint32_t)node.shape[2];
            uint32_t outW = (uint32_t)node.shape[3];
            uint32_t N = (uint32_t)node.shape[0];
            uint32_t C = (uint32_t)node.shape[1];
            OpKind poolKind = node.kind;
            impl->resourcesFor(poolKind, node.dataType);
            uint64_t outCount = (uint64_t)numElements(node.shape);
            cn.output = impl->device->createBuffer(outCount * elementByteSize(node.dataType), tensorBufferUsage());
            if (!cn.output)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (pool2d output) failed");
            ParamsPool params{H, W, outH, outW,
                              (uint32_t)p.kernelHeight, (uint32_t)p.kernelWidth,
                              (uint32_t)p.strideX, (uint32_t)p.strideY,
                              (uint32_t)p.paddingLeft, (uint32_t)p.paddingTop,
                              poolKind == OpKind::MaxPool2d ? 1u : 0u};
            cn.paramsBuffer = impl->device->createBuffer(sizeof(params), cgpu::BufferUsage::uniform, &params);
            if (!cn.paramsBuffer)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (pool2d params) failed");
            cn.dispatchX = outW;
            cn.dispatchY = outH;
            cn.dispatchZ = (uint64_t)N * C;
            continue;
        }

        case OpKind::Resize:
        {
            requireFloat32Or16(node.dataType, "resize()");
            const std::vector<int64_t> &xShape = ir.nodes[node.inputs[0]].shape;
            if (xShape.size() != 4 || node.shape.size() != 4)
                throw std::runtime_error("campello_nn: GpuBackend: resize() expects rank-4 tensors");
            const ResizeDescriptor &p = node.resizeParams;
            uint32_t H = (uint32_t)xShape[2];
            uint32_t W = (uint32_t)xShape[3];
            uint32_t outH = (uint32_t)node.shape[2];
            uint32_t outW = (uint32_t)node.shape[3];
            uint32_t N = (uint32_t)node.shape[0];
            uint32_t C = (uint32_t)node.shape[1];
            impl->resourcesFor(OpKind::Resize, node.dataType);
            uint64_t outCount = (uint64_t)numElements(node.shape);
            cn.output = impl->device->createBuffer(outCount * elementByteSize(node.dataType), tensorBufferUsage());
            if (!cn.output)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (resize output) failed");
            ParamsResize params{H, W, outH, outW,
                                p.mode == ResizeMode::Nearest ? 0u : 1u,
                                p.centerResult ? 1u : 0u,
                                p.alignCorners ? 1u : 0u,
                                p.nearestRoundsDown ? 1u : 0u};
            cn.paramsBuffer = impl->device->createBuffer(sizeof(params), cgpu::BufferUsage::uniform, &params);
            if (!cn.paramsBuffer)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (resize params) failed");
            cn.dispatchX = outW;
            cn.dispatchY = outH;
            cn.dispatchZ = (uint64_t)N * C;
            continue;
        }

        case OpKind::BatchNorm:
        {
            requireFloat32Or16(node.dataType, "batchNorm()");
            if (node.shape.size() != 4)
                throw std::runtime_error("campello_nn: GpuBackend: batchNorm() expects rank-4 tensors");
            uint32_t N = (uint32_t)node.shape[0];
            uint32_t C = (uint32_t)node.shape[1];
            uint32_t H = (uint32_t)node.shape[2];
            uint32_t W = (uint32_t)node.shape[3];
            uint32_t spatial = H * W;
            uint64_t count = (uint64_t)numElements(node.shape);
            impl->resourcesFor(OpKind::BatchNorm, node.dataType);
            cn.output = impl->device->createBuffer(count * elementByteSize(node.dataType), tensorBufferUsage());
            if (!cn.output)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (batchNorm output) failed");
            ParamsBatchNorm params{(uint32_t)count, C, spatial, node.floatAttr0};
            cn.paramsBuffer = impl->device->createBuffer(sizeof(params), cgpu::BufferUsage::uniform, &params);
            if (!cn.paramsBuffer)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (batchNorm params) failed");
            cn.dispatchX = count;
            continue;
        }

        case OpKind::InstanceNorm:
        {
            requireFloat32Or16(node.dataType, "instanceNorm()");
            if (node.shape.size() != 4)
                throw std::runtime_error("campello_nn: GpuBackend: instanceNorm() expects rank-4 tensors");
            uint32_t N = (uint32_t)node.shape[0];
            uint32_t C = (uint32_t)node.shape[1];
            uint32_t H = (uint32_t)node.shape[2];
            uint32_t W = (uint32_t)node.shape[3];
            uint32_t spatial = H * W;
            impl->resourcesFor(OpKind::InstanceNorm, node.dataType);
            uint64_t count = (uint64_t)numElements(node.shape);
            cn.output = impl->device->createBuffer(count * elementByteSize(node.dataType), tensorBufferUsage());
            if (!cn.output)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (instanceNorm output) failed");
            ParamsInstanceNorm params{spatial, C, node.floatAttr0, 0};
            cn.paramsBuffer = impl->device->createBuffer(sizeof(params), cgpu::BufferUsage::uniform, &params);
            if (!cn.paramsBuffer)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (instanceNorm params) failed");
            cn.dispatchX = (uint64_t)N * C;
            continue;
        }

        case OpKind::QuantizeLinear:
        {
            // Input is Float32/Float16; output is Int8. The IR node's dataType is Int8.
            if (node.dataType != DataType::Int8)
                throw std::runtime_error("campello_nn: GpuBackend: quantizeLinear() output must be Int8");
            const Node &inputNode = ir.nodes[node.inputs[0]];
            if (!isFloat32Or16(inputNode.dataType))
                throw std::runtime_error("campello_nn: GpuBackend: quantizeLinear() input must be Float32 or Float16");
            impl->resourcesFor(OpKind::QuantizeLinear, inputNode.dataType);
            uint64_t count = (uint64_t)numElements(node.shape);
            cn.output = impl->device->createBuffer(count * elementByteSize(DataType::Int8), tensorBufferUsage());
            if (!cn.output)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (quantizeLinear output) failed");
            ParamsQuantizeDequantize params{(uint32_t)count, node.floatAttr0, (int32_t)node.floatAttr1, 0};
            cn.paramsBuffer = impl->device->createBuffer(sizeof(params), cgpu::BufferUsage::uniform, &params);
            if (!cn.paramsBuffer)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (quantizeLinear params) failed");
            cn.dispatchX = count;
            continue;
        }

        case OpKind::DequantizeLinear:
        {
            // Input is Int8; output is Float32/Float16. The IR node's dataType is the output dtype.
            if (!isFloat32Or16(node.dataType))
                throw std::runtime_error("campello_nn: GpuBackend: dequantizeLinear() output must be Float32 or Float16");
            const Node &inputNode = ir.nodes[node.inputs[0]];
            if (inputNode.dataType != DataType::Int8)
                throw std::runtime_error("campello_nn: GpuBackend: dequantizeLinear() input must be Int8");
            impl->resourcesFor(OpKind::DequantizeLinear, node.dataType);
            uint64_t count = (uint64_t)numElements(node.shape);
            cn.output = impl->device->createBuffer(count * elementByteSize(node.dataType), tensorBufferUsage());
            if (!cn.output)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (dequantizeLinear output) failed");
            ParamsQuantizeDequantize params{(uint32_t)count, node.floatAttr0, (int32_t)node.floatAttr1, 0};
            cn.paramsBuffer = impl->device->createBuffer(sizeof(params), cgpu::BufferUsage::uniform, &params);
            if (!cn.paramsBuffer)
                throw std::runtime_error("campello_nn: GpuBackend: createBuffer (dequantizeLinear params) failed");
            cn.dispatchX = count;
            continue;
        }

        default:
            throw std::runtime_error(
                std::string("campello_nn: GpuBackend: OpKind '") + toString(node.kind) +
                "' is not implemented yet (this round's coverage: Input/Constant/Relu/Add/Mul/Sigmoid/"
                "Gelu/LayerNorm/RmsNorm/MatMul/Reshape/Transpose/Slice/Concat/Gather/Gemm/Softmax/"
                "Conv2d/MaxPool2d/AvgPool2d/Resize/BatchNorm/InstanceNorm — "
                "see TODO.md)");
        }
    }

#if !defined(__APPLE__)
    for (size_t i = 0; i < n; i++)
    {
        CompiledNode &cn = compiled->nodes[i];
        if (hasOneAxis(cn.kind))
            cn.dispatchX = divideUp(cn.dispatchX, kWorkgroupSize);
        if (cn.matmulParts.empty())
            cn.work = workOf(ir, ir.nodes[i]);
    }
#endif

    // Move, not copy: `ir`'s Constant nodes already had their bytes cleared
    // above right after each one's GPU upload, so this transfers whatever's
    // left (shapes/kinds/attrs — cheap) without duplicating any weight data.
    compiled->ir = std::move(ir);
    return compiled;
}

void GpuBackend::destroyGraph(void *native)
{
    delete (CompiledGraph *)native;
}

void *GpuBackend::dispatch(
    void *compiledGraph,
    const std::unordered_map<std::string, void *> &inputs,
    const std::unordered_map<std::string, void *> &outputs)
{
    auto g = (CompiledGraph *)compiledGraph;
    size_t n = g->ir.nodes.size();
    std::vector<std::shared_ptr<cgpu::Buffer>> resolved(n);
    // Parallel to `resolved`: byte offset/size of this node's data *within*
    // resolved[i] -- 0/(resolved[i]->getLength()) for everything except a
    // Constant packed into a shared multi-constant buffer by compileGraph()'s
    // consolidation pass (see CompiledNode::outputOffset's doc comment), or a
    // Reshape aliasing such a constant. Kept as parallel arrays (not folded
    // into `resolved`'s element type) so every existing `resolved[i]` read
    // that doesn't care about offsets (the large majority -- non-constant
    // intermediate buffers are never consolidated) needn't change at all.
    std::vector<uint64_t> resolvedOffset(n, 0);
    std::vector<uint64_t> resolvedSize(n, 0);

    auto encoder = impl->device->createCommandEncoder();
    auto pass = encoder->beginComputePass();

    // Bind-group cache: the same binding configuration always produces the same
    // immutable BindGroup, so reuse previously-created groups across dispatch()
    // calls. The cache is per-CompiledGraph and keyed by layout + buffer bindings.
    auto getOrCreateBindGroup = [&](const cgpu::BindGroupDescriptor &desc) -> std::shared_ptr<cgpu::BindGroup>
    {
        BindGroupCacheKey key;
        key.layout = desc.layout.get();
        key.bindings.reserve(desc.entries.size());
        for (const auto &entry : desc.entries)
        {
            const auto &bb = std::get<cgpu::BufferBinding>(entry.resource);
            key.bindings.push_back({bb.buffer.get(), bb.offset, bb.size});
        }
        auto it = g->bindGroupCache.find(key);
        if (it != g->bindGroupCache.end())
            return it->second;
        // Persistent: the others are recycled some command buffers later.
        auto bg = impl->device->createBindGroup(desc, true);
        if (!bg)
            throw std::runtime_error("campello_nn: GpuBackend: createBindGroup failed (cached)");
        g->bindGroupCache.emplace(std::move(key), bg);
        return bg;
    };

    // A whole real-model decode graph (e.g. llama3.1_8b's 32 layers) previously
    // encoded every node into ONE command buffer -- non-preemptible, and on
    // this project's slower/loaded hardware, sometimes long enough to trip
    // macOS's IOAccelerator GPU watchdog (kIOAccelCommandBufferCallbackError
    // Timeout), which silently fails the whole dispatch (see
    // Fence::didFail()'s doc comment and the GpuGeneric silent-GPU-failure
    // investigation). Splitting into fixed-size chunks, each submitted and
    // waited on before the next is encoded, bounds each individual command
    // buffer's GPU time regardless of total graph size, at the cost of losing
    // any cross-chunk command-buffer-level overlap (there wasn't any before
    // either -- the whole dispatch was already fully synchronous end to end).
    // Picked empirically: ~2000 nodes for a real 32-layer decode graph took
    // ~30-37s end to end on a clean run vs. an ~80-90s observed watchdog
    // trigger point, so 300 nodes/chunk (~6-7 chunks) keeps each chunk's GPU
    // time to a small fraction of that margin.
    constexpr size_t kNodesPerCommandBufferChunk = 300;
#if !defined(__APPLE__)
    uint64_t workInCommandBuffer = 0;
#endif
    auto flushChunk = [&]() {
        pass->end();
        auto cmdBuffer = encoder->finish();
        auto chunkFence = impl->device->createFence();
        impl->device->submit(cmdBuffer, chunkFence);
        chunkFence->wait();
        if (chunkFence->didFail())
        {
            throw std::runtime_error("campello_nn: GpuBackend::dispatch(): GPU command buffer failed -- "
                                      "output tensors do not reflect this dispatch. Reason: " +
                                      chunkFence->failureReason());
        }
        encoder = impl->device->createCommandEncoder();
        pass = encoder->beginComputePass();
#if !defined(__APPLE__)
        workInCommandBuffer = 0;
#endif
    };
#if !defined(__APPLE__)
    // Before each dispatch. The pass may be a new one after this: set the pipeline again.
    auto makeRoomFor = [&](uint64_t work) {
        if (workInCommandBuffer > 0 && workInCommandBuffer + work > kMaxWorkPerCommandBuffer)
            flushChunk();
        workInCommandBuffer += work;
    };
#endif

    for (size_t i = 0; i < n; i++)
    {
        if (i > 0 && i % kNodesPerCommandBufferChunk == 0)
        {
            flushChunk();
        }

        const Node &node = g->ir.nodes[i];
        CompiledNode &cn = g->nodes[i];

        // Fused Conv2d + Add[bias] + ReLU sets the Add/ReLU resolved entries
        // when it dispatches the Conv2d node, so skip them here.
        if (resolved[i])
            continue;

        if (node.kind == OpKind::Input)
        {
            auto it = inputs.find(node.name);
            if (it == inputs.end())
                throw std::runtime_error("campello_nn: GpuBackend: dispatch() missing input tensor '" + node.name + "'");
            resolved[i] = ((GpuTensor *)it->second)->buffer;
            resolvedOffset[i] = 0;
            resolvedSize[i] = resolved[i]->getLength();
            continue;
        }
        if (node.kind == OpKind::Constant)
        {
            resolved[i] = cn.output;
            resolvedOffset[i] = cn.outputOffset;
            resolvedSize[i] = cn.outputSize;
            continue;
        }
        if (node.kind == OpKind::Reshape)
        {
            // node.inputs[0] is always an earlier index (the IR is built in
            // dependency order), so it's already been resolved by this point
            // in the loop — no recursion needed (unlike DirectML's
            // resolveBuffer(), which resolves lazily and so does need to
            // walk Reshape-of-Reshape chains itself).
            resolved[i] = resolved[node.inputs[0]];
            resolvedOffset[i] = resolvedOffset[node.inputs[0]];
            resolvedSize[i] = resolvedSize[node.inputs[0]];
            continue;
        }
#if !defined(__APPLE__)
        makeRoomFor(cn.work);
#endif
        if (node.kind == OpKind::Concat)
        {
            // Variable arity, so unlike every other op this is N separate
            // dispatches against the same OpResources (Concat's
            // numInputsFor() == 1) rather than one dispatch with N bound
            // inputs — see CompiledNode::concatPieces's comment.
            OpResources &res = impl->resourcesFor(OpKind::Concat, cn.dataType);
            pass->setPipeline(res.pipeline);
            for (auto &piece : cn.concatPieces)
            {
                auto &buf = resolved[piece.inputIdx];
                // resolvedSize's default of 0 means "not a consolidated
                // Constant/Input/Reshape-of-one -- use the whole buffer",
                // since only compileGraph()'s consolidation pass ever
                // produces a non-zero-but-partial size (see resolvedSize's
                // doc comment above); 0 is never a valid real buffer size.
                uint64_t pieceSize = resolvedSize[piece.inputIdx] ? resolvedSize[piece.inputIdx] : buf->getLength();
                cgpu::BindGroupDescriptor bgDesc;
                bgDesc.layout = res.bindGroupLayout;
                bgDesc.entries.push_back({0, cgpu::BufferBinding{buf, resolvedOffset[piece.inputIdx], pieceSize}});
                bgDesc.entries.push_back({1, cgpu::BufferBinding{cn.output, 0, cn.output->getLength()}});
                bgDesc.entries.push_back(
                    {2, cgpu::BufferBinding{piece.paramsBuffer, 0, piece.paramsBuffer->getLength()}});
                auto bindGroup = getOrCreateBindGroup(bgDesc);
                pass->setBindGroup(0, bindGroup, {}, 0, 0);
                pass->dispatchWorkgroups(piece.dispatchX, 1, 1);
            }
            resolved[i] = cn.output;
            continue;
        }

        if (node.kind == OpKind::GgmlQuantizedMatmul)
        {
            // A single dispatch here does rows*outFeatures*inFeatures MACs in one
            // non-preemptible command buffer. That's fine for decode (rows==1,
            // e.g. one token's worth of gate_proj: 1*14336*4096 ~= 58.7M MACs,
            // comfortably fast) but a real problem for batched prefill (rows ==
            // chunkCapacity, e.g. 255): measured directly on llama3.1_8b's real
            // gate/up-proj (rows=255, outFeatures=14336, inFeatures=4096, ~=15.0B
            // MACs) taking 6.2s and tripping macOS's IOAccelerator GPU watchdog
            // (kIOAccelCommandBufferCallbackErrorTimeout) -- confirmed via
            // temporary per-node timing instrumentation that this is a SINGLE
            // node's own dispatch exceeding the timeout, not an accumulation
            // across many nodes (kNodesPerCommandBufferChunk down to 1 still
            // failed). The smaller [rows=255,outFeatures=4096]
            // (~=4.3B MACs) succeeded at 1.8s, so the real per-command-buffer
            // ceiling on this hardware sits somewhere between those two points.
            //
            // Fix: split the `rows` dimension into chunks bounded by total MACs
            // (not just row count -- inFeatures/outFeatures both vary per layer,
            // e.g. down_proj has inFeatures=14336, so a row-count-only budget
            // would be wrong for it), each chunk its own command buffer via
            // flushChunk(). No shader changes needed: activation/output are
            // addressed via a buffer *offset* into the same underlying buffers
            // (row-major, contiguous row stride), so the shader's `row =
            // groupId.y` index (relative to whatever sub-range is bound) is
            // already correct as-is -- see ggml_quantized_matmul.metal's
            // computeMain(). `params.rows` (used only for a `row >= params.rows`
            // bounds check) stays the node's *total* row count across every
            // chunk, which remains a valid (if conservatively large) bound for
            // any smaller chunk's actual dispatchY, so one shared paramsBuffer
            // works for every chunk -- no per-chunk params allocation needed.
            //
            // Budget tuning: each `flushChunk()` is a fully synchronous submit+
            // wait round trip with zero cross-chunk overlap, so a too-small
            // budget trades the crash for a *severe* real-model slowdown --
            // measured directly: llama3.1_8b's real batched prefill completed
            // (no timeout) at 3B, but took 879s, ~4.25x slower than the naive
            // one-token-at-a-time sequential fallback it was supposed to beat
            // (207s), almost certainly dominated by per-flush overhead across
            // the ~650+ chunks that budget produces for a 32-layer graph.
            // Tried raising to 6B to cut chunk count -- **reintroduced the
            // exact timeout on the real model** (confirmed directly, not
            // inferred), despite 6B still being well under the two isolated
            // synthetic data points that originally bracketed the failure
            // (4.3B-MAC dispatch succeeded at 1835ms, 15.0B-MAC failed at
            // 6195ms) -- the real watchdog threshold on a full 32-layer
            // dispatch pattern is evidently tighter than those two isolated
            // single-node measurements implied (plausibly due to cumulative
            // GPU/driver state across a long dispatch sequence, or contention
            // with whatever else this integrated GPU is doing, e.g. driving
            // the display). Reverted to the only value CONFIRMED safe against
            // the real end-to-end model (not just isolated synthetic shapes).
            // The 879s performance problem is real and still open -- fixing it
            // needs a different approach than "raise this constant" (e.g.
            // reducing per-flush overhead itself, or an async/overlapped
            // submission scheme), not attempted this session -- see
            // campello_gpugeneric_batched_prefill_gpu_timeout session notes.
            constexpr uint64_t kMaxGgmlQuantizedMatmulMacsPerDispatch = 3'000'000'000ull;

            OpResources &res = impl->resourcesFor(OpKind::GgmlQuantizedMatmul, cn.dataType);
            uint64_t outFeatures = cn.dispatchX;
            uint64_t totalRows = cn.dispatchY;
            uint64_t inFeatures = cn.ggmlQuantizedMatmulInFeatures;

            auto &actBuf = resolved[node.inputs[0]];
            uint64_t actBaseOffset = resolvedOffset[node.inputs[0]];
            auto &weightBuf = resolved[node.inputs[1]];
            uint64_t weightOffset = resolvedOffset[node.inputs[1]];
            uint64_t weightSize = resolvedSize[node.inputs[1]] ? resolvedSize[node.inputs[1]] : weightBuf->getLength();

            uint64_t macsPerRow = std::max<uint64_t>(1, inFeatures * outFeatures);
            uint64_t chunkRows = std::max<uint64_t>(1, kMaxGgmlQuantizedMatmulMacsPerDispatch / macsPerRow);

            pass->setPipeline(res.pipeline);
            for (uint64_t rowStart = 0; rowStart < totalRows; rowStart += chunkRows)
            {
                uint64_t rowsThisChunk = std::min(chunkRows, totalRows - rowStart);

                cgpu::BindGroupDescriptor bgDesc;
                bgDesc.layout = res.bindGroupLayout;
                uint64_t actChunkOffset = actBaseOffset + rowStart * inFeatures * sizeof(float);
                uint64_t actChunkSize = rowsThisChunk * inFeatures * sizeof(float);
                bgDesc.entries.push_back({0, cgpu::BufferBinding{actBuf, actChunkOffset, actChunkSize}});
                bgDesc.entries.push_back({1, cgpu::BufferBinding{weightBuf, weightOffset, weightSize}});
                uint64_t outChunkOffset = rowStart * outFeatures * sizeof(float);
                uint64_t outChunkSize = rowsThisChunk * outFeatures * sizeof(float);
                bgDesc.entries.push_back({2, cgpu::BufferBinding{cn.output, outChunkOffset, outChunkSize}});
                bgDesc.entries.push_back(
                    {3, cgpu::BufferBinding{cn.paramsBuffer, 0, cn.paramsBuffer->getLength()}});

                auto bindGroup = getOrCreateBindGroup(bgDesc);
                pass->setBindGroup(0, bindGroup, {}, 0, 0);
                pass->dispatchWorkgroups(outFeatures, rowsThisChunk, 1);

                // Flush between chunks (not after the last one -- the normal
                // end-of-loop/kNodesPerCommandBufferChunk machinery handles
                // that) so no single command buffer's GPU time can approach
                // the watchdog threshold regardless of how large a batched
                // prefill's chunkCapacity is.
                if (rowStart + rowsThisChunk < totalRows)
                {
                    flushChunk();
                    pass->setPipeline(res.pipeline);
                }
            }

            resolved[i] = cn.output;
            continue;
        }

        if (node.kind == OpKind::Conv2d && cn.fusedWithBatchNormRelu)
        {
            // Fused Conv2d + BatchNorm + ReLU path.
            OpResources &fusedBnRes = impl->resourcesForInternal(GpuInternalOp::ConvFusedBn, cn.dataType);

            auto &inputBuf = resolved[node.inputs[0]];
            auto &weightBuf = resolved[node.inputs[1]];
            auto &scaleBuf = cn.fusedScaleBuffer;
            auto &foldedBiasBuf = cn.fusedFoldedBiasBuffer;
            if (!inputBuf || !weightBuf || !scaleBuf || !foldedBiasBuf || !cn.output || !cn.paramsBuffer)
                throw std::runtime_error("campello_nn: GpuBackend: null buffer binding in conv_fused_bn dispatch");

            cgpu::BindGroupDescriptor bgDesc;
            bgDesc.layout = fusedBnRes.bindGroupLayout;
            bgDesc.entries.push_back({0, cgpu::BufferBinding{inputBuf, 0, inputBuf->getLength()}});
            bgDesc.entries.push_back({1, cgpu::BufferBinding{weightBuf, 0, weightBuf->getLength()}});
            bgDesc.entries.push_back({2, cgpu::BufferBinding{scaleBuf, 0, scaleBuf->getLength()}});
            bgDesc.entries.push_back({3, cgpu::BufferBinding{foldedBiasBuf, 0, foldedBiasBuf->getLength()}});
            bgDesc.entries.push_back({4, cgpu::BufferBinding{cn.output, 0, cn.output->getLength()}});
            bgDesc.entries.push_back({5, cgpu::BufferBinding{cn.paramsBuffer, 0, cn.paramsBuffer->getLength()}});
            auto bindGroup = getOrCreateBindGroup(bgDesc);
            pass->setPipeline(fusedBnRes.pipeline);
            pass->setBindGroup(0, bindGroup, {}, 0, 0);
            pass->dispatchWorkgroups(cn.dispatchX, cn.dispatchY, cn.dispatchZ);

            resolved[i] = cn.output;
            resolved[cn.fusedBatchNormIdx] = cn.output;
            resolved[cn.fusedBatchNormReluIdx] = cn.output;
            continue;
        }

        if (node.kind == OpKind::Conv2d && cn.fusedWithBiasRelu)
        {
            // Fused Conv2d + Add[bias] + ReLU path.
            OpResources &fusedRes = impl->resourcesForInternal(GpuInternalOp::ConvFused, cn.dataType);

            auto &inputBuf = resolved[node.inputs[0]];
            auto &weightBuf = resolved[node.inputs[1]];
            auto &biasBuf = cn.fusedBiasBuffer;
            if (!inputBuf || !weightBuf || !biasBuf || !cn.output || !cn.paramsBuffer)
                throw std::runtime_error("campello_nn: GpuBackend: null buffer binding in conv_fused dispatch");

            cgpu::BindGroupDescriptor bgDesc;
            bgDesc.layout = fusedRes.bindGroupLayout;
            bgDesc.entries.push_back({0, cgpu::BufferBinding{inputBuf, 0, inputBuf->getLength()}});
            bgDesc.entries.push_back({1, cgpu::BufferBinding{weightBuf, 0, weightBuf->getLength()}});
            bgDesc.entries.push_back({2, cgpu::BufferBinding{biasBuf, cn.fusedBiasOffset, cn.fusedBiasSize}});
            bgDesc.entries.push_back({3, cgpu::BufferBinding{cn.output, 0, cn.output->getLength()}});
            bgDesc.entries.push_back({4, cgpu::BufferBinding{cn.paramsBuffer, 0, cn.paramsBuffer->getLength()}});
            auto bindGroup = getOrCreateBindGroup(bgDesc);
            pass->setPipeline(fusedRes.pipeline);
            pass->setBindGroup(0, bindGroup, {}, 0, 0);
            pass->dispatchWorkgroups(cn.dispatchX, cn.dispatchY, cn.dispatchZ);

            resolved[i] = cn.output;
            resolved[cn.fusedAddIdx] = cn.output;
            resolved[cn.fusedReluIdx] = cn.output;
            continue;
        }

        if (node.kind == OpKind::Conv2d && cn.usesIm2Col)
        {
            // im2col + GEMM path (groups == 1).
            OpResources &im2colRes = impl->resourcesForInternal(GpuInternalOp::Im2Col, cn.dataType);
            OpResources &convGemmRes = impl->resourcesForInternal(GpuInternalOp::ConvGemm, cn.dataType);

            auto &inputBuf = resolved[node.inputs[0]];
            auto &weightBuf = resolved[node.inputs[1]];

            // im2col dispatch
            cgpu::BindGroupDescriptor im2colBgDesc;
            im2colBgDesc.layout = im2colRes.bindGroupLayout;
            im2colBgDesc.entries.push_back({0, cgpu::BufferBinding{inputBuf, 0, inputBuf->getLength()}});
            im2colBgDesc.entries.push_back({1, cgpu::BufferBinding{cn.im2ColOutput, 0, cn.im2ColOutput->getLength()}});
            im2colBgDesc.entries.push_back({2, cgpu::BufferBinding{cn.paramsBuffer, 0, cn.paramsBuffer->getLength()}});
            auto im2colBindGroup = getOrCreateBindGroup(im2colBgDesc);
            pass->setPipeline(im2colRes.pipeline);
            pass->setBindGroup(0, im2colBindGroup, {}, 0, 0);
            pass->dispatchWorkgroups(cn.im2colDispatchX, cn.im2colDispatchY, 1);

            // GEMM dispatch
            cgpu::BindGroupDescriptor gemmBgDesc;
            gemmBgDesc.layout = convGemmRes.bindGroupLayout;
            gemmBgDesc.entries.push_back({0, cgpu::BufferBinding{cn.im2ColOutput, 0, cn.im2ColOutput->getLength()}});
            gemmBgDesc.entries.push_back({1, cgpu::BufferBinding{weightBuf, 0, weightBuf->getLength()}});
            gemmBgDesc.entries.push_back({2, cgpu::BufferBinding{cn.output, 0, cn.output->getLength()}});
            gemmBgDesc.entries.push_back({3, cgpu::BufferBinding{cn.convGemmParamsBuffer, 0, cn.convGemmParamsBuffer->getLength()}});
            auto gemmBindGroup = getOrCreateBindGroup(gemmBgDesc);
            pass->setPipeline(convGemmRes.pipeline);
            pass->setBindGroup(0, gemmBindGroup, {}, 0, 0);
            pass->dispatchWorkgroups(cn.convGemmDispatchX, cn.convGemmDispatchY, 1);

            resolved[i] = cn.output;
            continue;
        }

        OpResources &res = cn.usesBroadcastBinary
                              ? impl->broadcastBinaryResourcesFor(cn.dataType)
                              : impl->resourcesFor(cn.kind, cn.dataType);

        cgpu::BindGroupDescriptor bgDesc;
        bgDesc.layout = res.bindGroupLayout;
        uint32_t binding = 0;
        for (size_t inputIdx : node.inputs)
        {
            auto &buf = resolved[inputIdx];
            uint64_t inputSize = resolvedSize[inputIdx] ? resolvedSize[inputIdx] : buf->getLength();
            bgDesc.entries.push_back({binding++, cgpu::BufferBinding{buf, resolvedOffset[inputIdx], inputSize}});
        }
        bgDesc.entries.push_back({binding++, cgpu::BufferBinding{cn.output, 0, cn.output->getLength()}});

#if !defined(__APPLE__)
        if (!cn.matmulParts.empty())
        {
            for (const MatmulPart &part : cn.matmulParts)
            {
                cgpu::BindGroupDescriptor partDesc = bgDesc;
                partDesc.entries.push_back(
                    {binding, cgpu::BufferBinding{part.paramsBuffer, 0, part.paramsBuffer->getLength()}});
                auto partBindGroup = getOrCreateBindGroup(partDesc);
                makeRoomFor(part.work);
                pass->setPipeline(res.pipeline);
                pass->setBindGroup(0, partBindGroup, {}, 0, 0);
                pass->dispatchWorkgroups(part.dispatchX, part.dispatchY, part.dispatchZ);
            }
            resolved[i] = cn.output;
            continue;
        }
#endif

        bgDesc.entries.push_back({binding++, cgpu::BufferBinding{cn.paramsBuffer, 0, cn.paramsBuffer->getLength()}});

        auto bindGroup = getOrCreateBindGroup(bgDesc);

        pass->setPipeline(res.pipeline);
        pass->setBindGroup(0, bindGroup, {}, 0, 0);
        pass->dispatchWorkgroups(cn.dispatchX, cn.dispatchY, cn.dispatchZ);

        resolved[i] = cn.output;
    }

    pass->end();

    for (auto &[name, nodeIdx] : g->ir.outputs)
    {
        auto it = outputs.find(name);
        if (it == outputs.end())
            continue;
        auto dst = (GpuTensor *)it->second;
        encoder->copyBufferToBuffer(resolved[nodeIdx], resolvedOffset[nodeIdx], dst->buffer, 0, dst->byteSize);
    }

    auto cmdBuffer = encoder->finish();
    // Blocks here (synchronous dispatch, same convention the CPU/MPSGraph/
    // DirectML backends already use) via a real campello_gpu::Fence. As of
    // campello_gpu v0.14.0, Device::submit() resets a freshly created fence to
    // unsignaled right before commit, so wait() here actually waits for the
    // submission instead of returning immediately.
    auto fence = impl->device->createFence();
    impl->device->submit(cmdBuffer, fence);
    fence->wait();
    // wait() returning is not by itself proof the dispatch succeeded: the GPU
    // driver invokes the completion callback on failure (timeout, page fault,
    // device removed, ...) exactly as on success, so a failed submission still
    // signals its fence -- see campello_gpu's Fence::didFail() doc comment.
    // Without this check, a failed dispatch would silently hand back whatever
    // was already sitting in the destination buffers (e.g. a prior step's
    // output), which is indistinguishable from a real result to the caller.
    // Confirmed as the root cause of an intermittent wrong-token bug on real
    // multi-layer decode graphs (see campello_llm's memory-parity/GpuGeneric
    // investigation): identical dispatches occasionally produced different
    // logits run to run, always resolving to a prior step's stale output.
    if (fence->didFail())
    {
        throw std::runtime_error("campello_nn: GpuBackend::dispatch(): GPU command buffer failed -- "
                                  "output tensors do not reflect this dispatch. Reason: " +
                                  fence->failureReason());
    }

    return new GpuFence();
}

bool GpuBackend::waitFence(void *fenceNative, uint64_t)
{
    return ((GpuFence *)fenceNative)->signaled;
}

bool GpuBackend::isFenceSignaled(void *fenceNative)
{
    return ((GpuFence *)fenceNative)->signaled;
}

void GpuBackend::destroyFence(void *fenceNative)
{
    delete (GpuFence *)fenceNative;
}

uint32_t GpuBackend::debugResourceCount()
{
    return impl->device->getResourceCounters().bufferCount;
}
