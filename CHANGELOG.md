# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

## [0.7.1] - 2027-01-02

### Changed
- `GpuGeneric` on Vulkan: the shaders use the whole GPU. Each ran one invocation per workgroup, which leaves most
  of it idle; now `matmul` and `gemm` compute blocks of 4 x 4 outputs, in workgroups of 64. Convolutions, pooling
  and `resize` are as before. On a Galaxy Tab S7 FE, a LeWorldModel rollout takes 2.0 s, against 3.1 s on its CPU.
- campello_gpu 1.2.1, which reports work that the driver stopped.

### Fixed
- `GpuGeneric` on Android returned zeros, without an error, for models that kept the GPU for more than about two
  seconds: the driver stops such work and the device is lost. Work is now submitted in parts that take a fraction
  of that, and a large `matmul` or `gemm` is divided between several.
- `GpuGeneric` on Vulkan: a graph that is dispatched more than once, or has more than 300 operations, could read
  and write the wrong buffers. It kept bind groups that `campello_gpu` recycles; they are persistent now.

## [0.7.0] - 2027-01-01

### Changed
- CPU: models with float weights run several times faster, with the same results bit for bit. `matmul` and
  `gemm` work on blocks that fit in the cache, `slice` doesn't allocate memory for each element any more, and
  almost every op uses all the threads rather than one. On a 6-core Intel Mac, a LeWorldModel rollout went from
  13.4 s to about 0.5 s.

### Fixed
- CPU: `dispatch()` with a data type that an op can't compute, or without one of the inputs, left the threads
  waiting after it threw. Both are checked before they start now.
- CPU: on ARM, a thread could go on to the next op without seeing all that the others had written in the last one.

## [0.6.1] - 2027-01-01

### Added
- DirectML: `rmsNorm`, which LLaMA-style models need. GGML-quantized weights still don't work there.

### Fixed
- Release builds for Windows on ARM: MSVC crashed on the decoding of Q6_K weights.
- CI runs the tests on Windows; until now, it only built them.

## [0.6.0] - 2027-01-01

### Added
- `GraphBuilder::constant()` takes a `sharedKey`: graphs compiled against one `Context` share the
  buffer of a weight with the same key (`GpuGeneric`).
- `GraphBuilder::buildAndSerialize()`: the compiled graph and its cache bytes from one copy of the IR.

### Changed
- CPU: a graph runs on one thread team instead of a thread pool hand-off per operation, and Q4_K and
  Q6_K matmuls use ggml's integer AVX2 kernels. Those round the activation to 8 bits, as ggml does,
  so their results are approximate on AVX2. Together with faster decoding, `llama3.1_8b` went from
  15.9 s to about 0.22 s per token.
- `GpuGeneric`: constants are packed into shared buffers, long graphs and large quantized matmuls are
  split into several command buffers (macOS stops one that runs too long), and on Metal the GGML
  quantized and GQA matmuls reduce each output element over a whole threadgroup.
- `campello_gpu` 1.2.0 (was 0.18.0), and `campello_image` 0.14.0 (was 0.5.0) in the model tests
  and the benchmark.
- macOS/iOS: OBJCXX isn't enabled any more; `mps_backend.mm` compiles as CXX, and clang picks
  Objective-C++ from the extension. `campello_gpu` has `.mm` files now, and enabling the language
  after fetching it broke CMake's generate step.

### Fixed
- Q6_K weights were decoded in the wrong order, on every backend.
- `GpuGeneric`, with constants packed into shared buffers: a Conv2d fused with its bias and Relu
  read the start of the shared buffer instead of its bias (YuNet saw a face in every image), and
  folding BatchNorm into a Conv2d crashed (ResNet-50).
- Tests: the GPU backends' Q4_K and Q6_K matmuls are checked against an exact decoder, not against
  the CPU backend, which rounds the activation to 8 bits on AVX2 since its ggml-parity kernels.

## [0.5.0] - 2026-07-12

### Added
- `OpKind::GgmlQuantizedMatmul` / `GraphBuilder::ggmlQuantizedMatmul(activation, weightRaw,
  ggmlType, weightShape)`: weight-only matmul against a raw GGUF block-quantized tensor (Q4_0,
  Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K), dequantizing on the fly
  instead of requiring a pre-decoded Float32 constant — the weight stays in its on-disk quantized
  footprint until the matmul kernel touches it. Implemented on Cpu, GpuGeneric (Metal + Vulkan/SPV
  shaders, `src/gpu/shaders/ggml_quantized_matmul.*`), and MPSGraph (custom Metal kernel segment,
  `src/metal/ggml_quant_metal.hpp`) — not DirectML.
- `OpKind::GqaMatMul` / `GraphBuilder::gqaMatMul(a, bCompact, transposeB)`: grouped-query batched
  matmul for GQA attention (Llama-family models with fewer KV heads than query heads). Reads `b`
  at its compact `[batchB, ...]` shape and has each of `a`'s `batchA` rows/heads index its shared
  KV head (`h / groupSize`) directly inside the kernel, so K/V never need to be physically
  replicated up to the full query head count via `slice()`+`concat()` before the attention matmul
  — the memory cost that pattern carries scales with context length and layer count and was found
  to dominate `GpuGeneric`'s resident memory for real LLM inference. Implemented on Cpu and
  GpuGeneric (Metal + Vulkan/SPV) only; MPSGraph/DirectML throw if built for them, matching
  `GgmlQuantizedMatmul`'s DirectML gap — callers should check `Context::deviceType()` before
  choosing which graph shape to build.
- `Context::deviceType()`: exposes the `DeviceType` a `Context` was created with, so callers
  building a graph ahead of dispatch time (like the `GqaMatMul` case above) can tell which
  backend-specific op set is actually safe to use.

### Fixed
- `src/gpu/gpu_backend.cpp` was missing `#include <cmath>`; the Conv2d+BatchNorm folding code's
  `sqrtf()` call built fine under Apple Clang (pulled in transitively) but failed on Linux/GCC
  (`'sqrtf' was not declared in this scope`), breaking the Linux universal-tests CI job.
- **Pre-existing, unrelated to the above:** fixing the `sqrtf` error surfaced a second Linux CI
  break underneath it — `gpu_backend.cpp` was unconditionally compiled and linked against
  `campello_gpu::campello_gpu` on every non-Emscripten platform, but `campello_gpu`'s own
  `linux.cmake` deliberately falls back to an empty `INTERFACE` library (no compiled symbols) when
  the Vulkan SDK isn't found, so the link step failed with dozens of `undefined reference to
  campello_gpu::Device::...` errors on the Vulkan-less Linux CI runner. The top-level
  `CMakeLists.txt` now detects a real vs. `INTERFACE`-stub `campello_gpu` target (via
  `get_target_property(... TYPE)`, since `Vulkan_FOUND` itself isn't visible outside that
  subdirectory's scope) and only compiles `gpu_backend.cpp` / defines
  `CAMPELLO_NN_GPU_GENERIC_AVAILABLE` when one exists; `Context::create()` falls back to `Cpu` with
  a warning for `DeviceType::GpuGeneric` requests otherwise, mirroring the existing
  no-accelerator-backend fallback further down the same function. Verified locally by forcing the
  fallback path on macOS (`gpu_backend.cpp` correctly excluded, `context.cpp`'s fallback branch
  compiles and links, all 77 universal tests pass) — an actual Vulkan-less Linux run wasn't
  available to test directly.
- **Two more pre-existing Windows/MSVC-only build breaks**, surfaced once the two fixes above let
  CI reach that far:
  - `src/cpu/ggml_dequant.cpp` used `std::to_string`/string concatenation without `#include
    <string>` — MSVC's standard library doesn't pull it in transitively the way libc++/libstdc++
    happened to (`error C2039: 'to_string': is not a member of 'std'`). Added the include (and to
    `gpu_backend.cpp`, which had the same gap but happened to compile anyway).
  - `GpuBackend::broadcastBinaryResourcesFor()` had its own inline `#if defined(__APPLE__) ...
    #else ...#endif` (Metal vs. SPV) instead of the file's usual 3-way `__APPLE__`/`_WIN32`/other
    split every other op's shader selection uses — on Windows this fell into the `#else` branch and
    referenced `broadcast_binary*_spv_bytes` symbols that are never `#include`d there (SPV headers
    are gated to non-Windows), failing with `error C2065: '...spv_bytes': undeclared identifier`.
    Now throws the same "no precompiled DirectX12 shader bytecode shipped yet" error every other op
    already does on Windows, instead of referencing nonexistent symbols. **Follow-up fix to this
    fix:** the first attempt just added a bare `throw` in a `#elif defined(_WIN32)` branch, leaving
    the `ShaderBytes sb` variable undeclared on that path for the code below that unconditionally
    reads `sb.data`/`sb.size`/`sb.entryPoint` (`error C2065: 'sb': undeclared identifier`, caught by
    an actual Windows CI run of this exact fix) — wrapped the whole `#if`/`#elif`/`#else` selection
    in an immediately-invoked lambda so `sb` is declared exactly once regardless of which branch
    compiles, matching the shape the throw-on-Windows branches elsewhere in this file already use
    without this problem (they return directly from a `switch` instead of assigning a shared local).
- **A fourth pre-existing Windows issue**, this one at runtime rather than compile/link time: once
  the build actually succeeded, `campello_nn_universal_tests.exe` failed to even launch during
  `gtest_discover_tests()`'s post-build test-enumeration step (`Exit code 0xc0000135` =
  `STATUS_DLL_NOT_FOUND`). Windows has no rpath/install_name equivalent — `campello_gpu` (built
  `SHARED` there) and `DirectML.dll` must be physically copied next to any executable that
  (transitively) links `campello_nn`, and `campello_nn_universal_tests` had no such copy step at
  all; `campello_nn_gpu_generic_tests` was in the same situation, and even
  `campello_nn_model_tests`/`campello_nn_integration_tests` were each only copying *one* of the two
  required DLLs. Added a shared `campello_nn_copy_windows_runtime_dlls()` CMake function
  (`tests/CMakeLists.txt`) copying both, applied to all four test executables, replacing the
  ad-hoc per-target copy steps that each only handled part of the problem.
- **A real, pre-existing dangling-reference bug**, finally surfaced once tests actually ran on
  Windows: `GraphBuilder::rotaryEmbedding()` held a `const Node&` obtained from `nodeOf()` — a
  reference into `data->ir.nodes` (a `std::vector<Node>`) — across calls to `slice()`/`constant()`/
  `mul()`/`concat()`/`add()`, each of which can `push_back` into that same vector and reallocate
  it. Reading `nx.dataType` after two such calls intermittently read back whatever garbage
  happened to occupy the freed memory. This is genuine undefined behavior, not a Windows-specific
  behavior difference — it silently "worked" on macOS/Linux because their allocators happened to
  leave the old bytes intact, while MSVC's Debug CRT deliberately poisons freed heap memory
  specifically to catch bugs like this, so it manifested as `CpuOps.RotaryEmbedding` throwing
  `"rotaryEmbedding() only supports Float32/Float16 input"` for a genuinely Float32 input. Fixed by
  copying `shape`/`dataType` out of the reference before any of the other builder calls, rather
  than holding the reference across them. Audited every other `GraphBuilder` method for the same
  pattern (a held `nodeOf()` reference plus an internal call to another method that can push
  `data->ir.nodes`) — `rotaryEmbedding()` was the only one affected; every other method either
  never calls another builder method internally, or (`quantizedMatmul()`) never holds a node
  reference across the one it does call.
- `CAMPELLO_NN_DIRECTML_DLL` (`cmake/windows.cmake`) is now also exposed as a `campello_nn` target
  property, not just a directory-scoped variable — a downstream project pulling this repo in via
  `FetchContent` (`campello_llm`, `campello_llm_app`, ...) processes `windows.cmake` inside its own
  nested `add_subdirectory()` scope, where a plain `set()` here is invisible outside it. Needed so
  those consumers' own executables can copy `DirectML.dll`/`campello_gpu.dll` next to themselves on
  Windows (see the `campello_llm` changelog for the concrete case this was needed for).
- `gtest_discover_tests()`'s default 5-second `DISCOVERY_TIMEOUT` was too tight on Windows CI
  runners for every test executable (`Result: Process terminated due to timeout` enumerating
  `campello_nn_universal_tests`, right after the DLL-copy fix above resolved the previous failure at
  that exact step) — a freshly built `.exe`/`.dll` pair can get held up by antivirus/Defender
  scanning on first execution. Raised to 60 seconds for every test executable.
- `Backend::compileGraph()` changed from `compileGraph(const GraphIR &ir)` to
  `compileGraph(GraphIR ir)` (by value) across all five backends (Cpu, GpuGeneric, MPSGraph,
  DirectML, Android), each now moving `ir` into its compiled graph's stored copy instead of deep-
  copying it. The `GraphBuilder::build()`/`deserialize()` callers were updated to move into the
  call for the same reason. Previously, a weight-heavy model's `Constant` bytes were copied by
  value at every handoff in the chain `GraphBuilderData::ir` → `build()`'s local copy →
  `compileGraph()`'s stored copy — up to 3-4x a real model's weight footprint resident
  simultaneously, independent of context length or batch size. `GpuGeneric`/MPSGraph additionally
  now clear each `Constant` node's raw bytes right after its one-time GPU upload (MPSGraph already
  did this for its quantized-kernel path; extended here to its plain-MPSGraph-embedding path and
  to `GpuGeneric`, which had no such clearing at all). Verified on real `llama3.1_8b` (Q4_K_M
  GGUF) inference via `GpuGeneric`: steady-state resident memory dropped from an unbounded climb
  past 11.9GB (still rising when killed) to a flat 6.4GB through a full load-and-generate cycle.
- **Caller impact:** any code calling `builder.serialize(outputs)` *after* `builder.build(outputs)`
  on the same `GraphBuilder` will now serialize an empty graph, since `build()` consumes the
  builder's IR — call `serialize()` first if both are needed (three call sites in `campello_llm`
  needed this reordering).

## [0.4.0] - 2026-07-04

### Added
- Native `GpuGeneric` Float16 compute support. `src/gpu/shaders/*.{comp,metal,hlsl}` were ported
  to a `T`/`T2`/`T4` macro system, `scripts/compile_gpu_shaders.py` now emits both FP32 and FP16
  precompiled binaries (`*_spv.hpp` / `*_metallib.hpp`), and `GpuBackend` selects the variant by
  `(OpKind, dataType)` with a uniform-dtype-per-graph policy for compute nodes.
- `tests/platform/test_gpu_generic_float16_ops.cpp`: parity tests for `Add`, `Mul`, `Gelu`,
  `MatMul`, `LayerNorm`, `RmsNorm`, and `Conv2d` on `DeviceType::GpuGeneric`.
- `benchmarks/benchmark_backends.cpp` now reports the `GpuGeneric` FP32-vs-FP16 median speedup
  and `maxAbsDiff` for the transformer-block workload.

### Changed
- Bumped `campello_gpu` dependency from `v0.14.0` to `v0.18.0`.
- `GpuGeneric` `matmul`/`gemm` FP16 tile-size tuning was attempted (2-column-per-thread layout);
  it regressed latency on the test Intel UHD 630 GPU and was reverted. The default vectorized
  K-loop with scalar per-thread output remains.

### Notes
- `campello_llm` (Phase 5) is now tracked as a separate project; the `campello_nn` op-set prep
  (`RmsNorm`, `RotaryEmbedding`) remains in place.

## [0.3.0] - 2026-06-26

### Fixed
- `GpuBackend::compileGraph()` no longer passes a null pointer to `campello_gpu`'s data-carrying
  `createBuffer()` overload for zero-byte constants (dead ONNX initializers). This caused a crash
  during import of real models such as YuNet on `DeviceType::GpuGeneric`.

### Added
- `tests/platform/test_gpu_generic_models.cpp`: end-to-end YuNet face-detection test running on the
  generic `campello_gpu` backend (`DeviceType::GpuGeneric`), mirroring the existing CPU/MPSGraph
  model tests.
- `benchmarks/benchmark_backends.cpp` and `BUILD_BENCHMARKS` CMake option: compares latency of
  `Cpu`, `GpuGeneric`, and native `Gpu` backends on the same transformer-block graph and on the
  real YuNet face-detection model, reporting min/median/mean/max and max absolute/score
  difference against the CPU reference.

### Changed
- Bumped `campello_gpu` dependency from `v0.13.2` to `v0.14.0`; removed the temporary
  `CAMPELLO_NN_CAMPELLO_GPU_LOCAL_DIR` local-checkout override from `CMakeLists.txt` now that the
  required Metal fence/download fixes are in the released tag.
- `GpuGeneric` matmul now uses 1D column tiling (8 columns per workgroup), improving the
  transformer-block benchmark latency on macOS/Metal by ~1.7×.
- `GpuGeneric` conv2d now uses 1D output tiling (8 flattened output elements per workgroup),
  improving the YuNet benchmark latency on macOS/Metal by ~3.9×.
- `GpuGeneric` conv2d now uses an `im2col + GEMM` path for `groups == 1` convolutions with
  small output width (`outW <= tileWidth / 4`), where the direct-convolution shader has poor
  thread utilization. On macOS/Metal (Intel UHD 630) this drops YuNet latency from ~617 ms to
  ~199 ms (~3.1×); ResNet-50 stays neutral at ~1.15 s vs. ~1.10 s before.
- `GpuGeneric` now fuses `Conv2d -> Add[bias] -> ReLU` into a single dispatch when the pattern is
  detected. This eliminates two dispatches and their bind-group builds per fused block. The pattern
  matches 18 Conv blocks in YuNet but does not match the exported ResNet-50 v1-7 (Conv→BatchNorm→
  ReLU), so YuNet stays at ~199 ms and ResNet-50 stays at ~1.15 s on macOS/Metal.
- `GpuGeneric` now caches `cgpu::BindGroup` objects across `dispatch()` calls in a per-graph cache
  keyed by bind-group layout and buffer bindings. This removes per-dispatch bind-group recreation
  overhead, but on macOS/Metal (Intel UHD 630) the latency change is within noise, confirming that
  the remaining gap is shader execution time rather than host-side dispatch overhead.
- `GpuGeneric` now folds inference-time BatchNorm into the preceding Conv2d and fuses the whole
  `Conv → BatchNorm → ReLU` block into a single dispatch. ResNet-50 v1-7 latency on macOS/Metal
  (Intel UHD 630) improved from ~1.156 s to ~1.098 s (~5%); YuNet and the transformer block are
  unchanged.
- `GpuGeneric` matmul and conv2d now size their tiles to the backend's actual workgroup width
  via the new `campello_gpu::ComputePipeline::getWorkgroupSize()` query, eliminating idle threads
  on Metal. On macOS/Metal (Intel UHD 630) this makes `GpuGeneric` faster than the CPU backend on
  YuNet for the first time (~675 ms CPU vs. ~654 ms `GpuGeneric`).
- `GpuGeneric` now detects `Conv2d -> Add[bias] -> Relu/Sigmoid` patterns and aliases the
  elementwise outputs to the Conv2d output buffer in-place, avoiding intermediate buffer
  allocations and memory round-trips. YuNet benchmark latency on macOS/Metal improved from
  ~697 ms to ~673 ms (~3.5%).
- `GpuGeneric` conv2d dispatch switched from a flattened 1D output grid to a 2D spatial-tile
  grid (`dispatchX = tileColsPerRow * N * O`, `dispatchY = outH`) and the shader was rewritten
  with a shared-memory tiled path behind a `USE_SHARED_MEMORY` toggle. The shared-memory path
  is currently disabled by default on Metal/Vulkan/DirectX because it regressed YuNet latency
  on Intel integrated graphics (likely barrier/smem overhead on unified memory). With the
  shared path off, the 2D dispatch still improved YuNet latency on macOS/Metal from ~673 ms
  to ~617 ms (~8%). The shared-memory implementation is left in place for re-enablement/tuning
  on discrete GPUs.
- **ONNX importer:** added support for `Flatten`, `GlobalAveragePool`, and `Gemm` with
  `transA`/`transB` (inserting explicit `transpose()` ops when needed). This enables importing
  standard ResNet-style image-classification models.
- **Benchmark:** added a third workload, ResNet-50 v1 image classification (224×224 ONNX,
  ImageNet preprocessing), alongside the existing transformer-block and YuNet workloads.
  On macOS/Metal (Intel UHD 630): CPU ~4.3 s, `GpuGeneric` ~1.1 s (~3.8× faster than CPU),
  MPSGraph ~185 ms.

---

## [0.2.0] - 2026-06-23

### Added
- `GraphInfo`/`NodeInfo`/`OpKind` (`inc/campello_nn/graph_info.hpp`): a public, display-safe
  mirror of the internal graph IR (`src/pi/ir.hpp`) for callers that need to inspect or visualize
  an imported graph's topology — op list, per-node shape/dtype/attributes, edges — without needing
  execution access to it. Built for `campello_editor`'s ONNX/TFLite graph viewer, but general-purpose.
- `OnnxImportResult::info` / `TfliteImportResult::info`: both importers now populate a `GraphInfo`
  alongside the compiled `Graph`, describing the graph exactly as built (not a re-derivation).
- `OpKind` is now declared in the public `graph_info.hpp` rather than only `ir.hpp` — a single
  definition shared by the internal IR and the public introspection API, instead of two enums
  that would need to stay in sync.

### Notes
- Purely additive: existing `OnnxImportResult`/`TfliteImportResult`/`Graph` usage is unaffected.
  `NodeInfo::constantByteSize` deliberately omits the actual constant bytes (a real model's
  weights can be hundreds of megabytes) — only the byte count is exposed for display purposes.

---

## [0.1.0] - 2026-06-22

### Added
- Initial release: WebNN-shaped compute-graph API (`Context`, `GraphBuilder`, `Operand`, `Graph`,
  `Tensor`, `Fence`).
- CPU reference backend (Float32, Float16, Int8 quantization).
- MPSGraph backend (macOS/iOS).
- ONNX import (`importOnnxFromFile`/`importOnnxFromMemory`), validated end-to-end against a real
  pretrained model (YuNet face detection) on real photos.
- TFLite import (`importTfliteFromFile`/`importTfliteFromMemory`), validated against MediaPipe
  BlazeFace.
- Graph caching: `GraphBuilder::serialize()`/`deserialize()` and `graph_cache.hpp`'s
  `saveGraphToFile`/`loadGraphFromFile`/`loadGraphFromMemory`.

[Unreleased]: https://github.com/rusoleal/campello_nn/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/rusoleal/campello_nn/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/rusoleal/campello_nn/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/rusoleal/campello_nn/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/rusoleal/campello_nn/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/rusoleal/campello_nn/releases/tag/v0.1.0
