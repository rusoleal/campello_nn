#include <iostream>
#include <campello_nn/context.hpp>
#include "context_data.hpp"
#include "resource_data.hpp"
#include "../cpu/cpu_backend.hpp"
#ifdef CAMPELLO_NN_GPU_GENERIC_AVAILABLE
#include "../gpu/gpu_backend.hpp"
#endif
#ifdef __APPLE__
#include "../metal/mps_backend.hpp"
#elif defined(_WIN32)
#include "../directml/directml_backend.hpp"
#endif

using namespace systems::leal::campello_nn;

Context::Context(void *pd)
{
    native = pd;
}

Context::~Context()
{
    delete (ContextData *)native;
}

std::shared_ptr<Context> Context::create(const ContextDescriptor &desc)
{
    std::unique_ptr<Backend> backend;

    // DeviceType::GpuGeneric always routes to the campello_gpu-based backend,
    // on every platform — independent of the platform-specific branches below,
    // which only ever apply to Cpu/Gpu/Npu/Default. See that enum value's doc
    // comment: this is an explicitly-selected addition for benchmarking
    // against the native backends, not a replacement for them.
    //
    // CAMPELLO_NN_GPU_GENERIC_AVAILABLE (set by the top-level CMakeLists.txt)
    // is undefined when campello_gpu itself has no real backend for this
    // platform build (e.g. Linux without the Vulkan SDK — campello_gpu falls
    // back to a dummy INTERFACE library with no compiled symbols there, see
    // that project's linux.cmake) — gpu_backend.cpp isn't even compiled into
    // campello_nn in that case, so GpuBackend must never be referenced here.
#ifdef CAMPELLO_NN_GPU_GENERIC_AVAILABLE
    if (desc.deviceType == DeviceType::GpuGeneric)
    {
        backend = std::make_unique<GpuBackend>();
    }
    else
#else
    if (desc.deviceType == DeviceType::GpuGeneric)
    {
        std::cerr << "campello_nn: DeviceType::GpuGeneric requested but campello_gpu has no real "
                     "backend for this build (e.g. Vulkan SDK not found); falling back to Cpu.\n";
        backend = std::make_unique<CpuBackend>();
    }
    else
#endif
#ifdef __APPLE__
    // MPSGraph's own placement pass (MPSGraphOptimizationLevel1, the framework
    // default) can already dispatch eligible ops to the GPU or ANE, so Gpu/Npu/
    // Default all route to the same MPSGraph backend; only Cpu stays on CpuBackend.
    {
        if (desc.deviceType == DeviceType::Cpu)
            backend = std::make_unique<CpuBackend>();
        else
            backend = std::make_unique<MpsBackend>();
    }
#elif defined(_WIN32)
    // DirectML picks its own adapter (hardware preferred, WARP fallback) rather
    // than mapping Gpu/Npu/Default to distinct devices — same one-backend-covers-
    // every-non-Cpu-DeviceType shape as the MPSGraph branch above.
    {
        if (desc.deviceType == DeviceType::Cpu)
            backend = std::make_unique<CpuBackend>();
        else
            backend = std::make_unique<DirectMlBackend>();
    }
#else
    {
        if (desc.deviceType != DeviceType::Cpu && desc.deviceType != DeviceType::Default)
        {
            std::cerr << "campello_nn: no accelerator backend implemented yet for the requested "
                         "DeviceType; falling back to Cpu.\n";
        }
        backend = std::make_unique<CpuBackend>();
    }
#endif

    auto data = new ContextData{std::move(backend), desc.deviceType};
    return std::shared_ptr<Context>(new Context((void *)data));
}

DeviceType Context::deviceType() const
{
    auto data = (ContextData *)native;
    return data->deviceType;
}

std::shared_ptr<Tensor> Context::createTensor(const TensorDescriptor &desc)
{
    auto data = (ContextData *)native;
    void *raw = data->backend->createTensor(desc);
    auto td = new TensorData{data->backend.get(), raw};
    return std::shared_ptr<Tensor>(new Tensor((void *)td, desc));
}

std::shared_ptr<Fence> Context::dispatch(
    const Graph &graph,
    const std::unordered_map<std::string, std::shared_ptr<Tensor>> &inputs,
    const std::unordered_map<std::string, std::shared_ptr<Tensor>> &outputs)
{
    auto data = (ContextData *)native;
    auto gdata = (GraphData *)graph.native;

    std::unordered_map<std::string, void *> inputNatives;
    for (auto &[name, tensor] : inputs)
        inputNatives[name] = ((TensorData *)tensor->native)->native;

    std::unordered_map<std::string, void *> outputNatives;
    for (auto &[name, tensor] : outputs)
        outputNatives[name] = ((TensorData *)tensor->native)->native;

    void *fenceNative = data->backend->dispatch(gdata->native, inputNatives, outputNatives);
    auto fd = new FenceData{data->backend.get(), fenceNative};
    return std::shared_ptr<Fence>(new Fence((void *)fd));
}

uint32_t Context::debugGpuBufferCount() const
{
    auto data = (ContextData *)native;
    return data->backend->debugResourceCount();
}
