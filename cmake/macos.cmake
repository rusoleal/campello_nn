# macOS / iOS — MPSGraph backend (TODO.md Phase 3a).
#
# MPSGraph has no Apple-provided C++ binding (unlike Metal/metal-cpp), so
# src/metal/mps_backend.mm is Objective-C++. OBJCXX is deliberately not enabled:
# enable_language() after campello_gpu has been fetched (it has .mm files of its
# own) leaves CMAKE_OBJCXX_COMPILE_OBJECT unset in its directory, and
# the generate step fails; the same happens to a project that fetches this one.
# Without OBJCXX, CMake compiles .mm as CXX (with CMAKE_CXX_STANDARD) and clang
# picks Objective-C++ from the extension. campello_gpu does the same.
add_library(${PROJECT_NAME} STATIC
    ${CAMPELLO_NN_CORE_SOURCES}
    src/metal/mps_backend.mm
)

set_source_files_properties(src/metal/mps_backend.mm PROPERTIES COMPILE_FLAGS "-fobjc-arc")

target_link_libraries(${PROJECT_NAME}
    "-framework Foundation" "-framework Metal" "-framework MetalPerformanceShaders"
    "-framework MetalPerformanceShadersGraph"
)

target_include_directories(${PROJECT_NAME} PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>"
)
