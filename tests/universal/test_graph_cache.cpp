#include <gtest/gtest.h>
#include <filesystem>
#include <campello_nn/graph_builder.hpp>
#include <campello_nn/graph_cache.hpp>
#include "test_helpers.hpp"

TEST(GraphCache, BuildAndSerializeProducesWorkingGraphAndMatchingBytes)
{
    // Regression coverage for GraphBuilder::buildAndSerialize() -- the
    // combined build()+serialize() path added to avoid the full extra IR
    // copy serialize() used to need when called separately before build()
    // (see graph_builder.hpp's doc comment on serialize()). Must produce a
    // graph that dispatches correctly *and* serializedGraph bytes that
    // round-trip to the same result via loadGraphFromMemory() -- i.e. behave
    // identically to the old separate serialize()-then-build() sequence.
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {1, 4}});
    float constVals[4] = {10.f, 20.f, 30.f, 40.f};
    auto c = builder.constant({cnn::DataType::Float32, {1, 4}, false, false}, constVals, sizeof(constVals));
    auto combined = builder.buildAndSerialize({{"out", builder.add(x, c)}});

    auto tx = context->createTensor({cnn::DataType::Float32, {1, 4}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {1, 4}, true, false});
    float xv[4] = {1, 2, 3, 4};
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*combined.graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();
    float result[4];
    tout->read(result, sizeof(result));
    float expected[4] = {11, 22, 33, 44};
    for (int i = 0; i < 4; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]) << "direct graph, index " << i;

    // The serialized bytes must independently round-trip to the same result.
    auto cached = cnn::loadGraphFromMemory(context, combined.serializedGraph.data(), combined.serializedGraph.size());
    ASSERT_EQ(cached.inputs.size(), 1u);
    EXPECT_EQ(cached.inputs.at("x").shape, (std::vector<int64_t>{1, 4}));
    auto tout2 = context->createTensor({cnn::DataType::Float32, {1, 4}, true, false});
    auto fence2 = context->dispatch(*cached.graph, {{"x", tx}}, {{"out", tout2}});
    fence2->wait();
    float result2[4];
    tout2->read(result2, sizeof(result2));
    for (int i = 0; i < 4; i++)
        EXPECT_FLOAT_EQ(result2[i], expected[i]) << "deserialized graph, index " << i;
}

TEST(GraphCache, RoundTripGelu)
{
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {1, 4}});
    auto bytes = builder.serialize({{"out", builder.gelu(x)}});

    auto cached = cnn::loadGraphFromMemory(context, bytes.data(), bytes.size());
    ASSERT_EQ(cached.inputs.size(), 1u);
    ASSERT_EQ(cached.outputs.size(), 1u);
    EXPECT_EQ(cached.inputs.at("x").shape, (std::vector<int64_t>{1, 4}));
    EXPECT_EQ(cached.outputs.at("out").shape, (std::vector<int64_t>{1, 4}));

    auto tx = context->createTensor({cnn::DataType::Float32, {1, 4}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {1, 4}, true, false});
    float xv[4] = {-2.f, -0.5f, 0.5f, 2.f};
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*cached.graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();
    float result[4];
    tout->read(result, sizeof(result));

    // Same graph built directly (no cache round trip), for comparison.
    cnn::GraphBuilder freshBuilder(context);
    auto freshX = freshBuilder.input("x", {cnn::DataType::Float32, {1, 4}});
    auto freshGraph = freshBuilder.build({{"out", freshBuilder.gelu(freshX)}});
    auto freshOut = context->createTensor({cnn::DataType::Float32, {1, 4}, true, false});
    auto freshFence = context->dispatch(*freshGraph, {{"x", tx}}, {{"out", freshOut}});
    freshFence->wait();
    float expected[4];
    freshOut->read(expected, sizeof(expected));

    for (int i = 0; i < 4; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]);
}

TEST(GraphCache, RoundTripConvPoolResizeDescriptors)
{
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {1, 1, 3, 3}});
    auto w = builder.input("w", {cnn::DataType::Float32, {1, 1, 2, 2}});
    auto conv = builder.conv2d(x, w, cnn::Conv2dDescriptor{});
    cnn::ResizeDescriptor resizeDesc;
    resizeDesc.outputHeight = 3;
    resizeDesc.outputWidth = 3;
    resizeDesc.mode = cnn::ResizeMode::Nearest;
    resizeDesc.nearestRoundsDown = true;
    auto resized = builder.resize(conv, resizeDesc);
    auto bytes = builder.serialize({{"out", resized}});

    auto cached = cnn::loadGraphFromMemory(context, bytes.data(), bytes.size());
    EXPECT_EQ(cached.outputs.at("out").shape, (std::vector<int64_t>{1, 1, 3, 3}));

    auto tx = context->createTensor({cnn::DataType::Float32, {1, 1, 3, 3}, false, true});
    auto tw = context->createTensor({cnn::DataType::Float32, {1, 1, 2, 2}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {1, 1, 3, 3}, true, false});
    float xv[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    float wv[4] = {1, 0, 0, 1};
    tx->write(xv, sizeof(xv));
    tw->write(wv, sizeof(wv));

    auto fence = context->dispatch(*cached.graph, {{"x", tx}, {"w", tw}}, {{"out", tout}});
    fence->wait();
    float result[9];
    tout->read(result, sizeof(result));

    cnn::GraphBuilder freshBuilder(context);
    auto freshX = freshBuilder.input("x", {cnn::DataType::Float32, {1, 1, 3, 3}});
    auto freshW = freshBuilder.input("w", {cnn::DataType::Float32, {1, 1, 2, 2}});
    auto freshConv = freshBuilder.conv2d(freshX, freshW, cnn::Conv2dDescriptor{});
    auto freshResized = freshBuilder.resize(freshConv, resizeDesc);
    auto freshGraph = freshBuilder.build({{"out", freshResized}});
    auto freshOut = context->createTensor({cnn::DataType::Float32, {1, 1, 3, 3}, true, false});
    auto freshFence = context->dispatch(*freshGraph, {{"x", tx}, {"w", tw}}, {{"out", freshOut}});
    freshFence->wait();
    float expected[9];
    freshOut->read(expected, sizeof(expected));

    for (int i = 0; i < 9; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]);
}

TEST(GraphCache, RoundTripPreservesConstantBytes)
{
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {1, 3}});
    float constVals[3] = {10.f, 20.f, 30.f};
    auto c = builder.constant({cnn::DataType::Float32, {1, 3}, false, false}, constVals, sizeof(constVals));
    auto bytes = builder.serialize({{"out", builder.add(x, c)}});

    auto cached = cnn::loadGraphFromMemory(context, bytes.data(), bytes.size());
    auto tx = context->createTensor({cnn::DataType::Float32, {1, 3}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {1, 3}, true, false});
    float xv[3] = {1, 2, 3};
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*cached.graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();
    float result[3];
    tout->read(result, sizeof(result));
    float expected[3] = {11, 22, 33};
    for (int i = 0; i < 3; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]);
}

TEST(GraphCache, FileRoundTrip)
{
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {1, 4}});
    auto bytes = builder.serialize({{"out", builder.relu(x)}});

    auto path = (std::filesystem::temp_directory_path() / "campello_nn_test_graph_cache.bin").string();
    cnn::saveGraphToFile(bytes, path);
    auto cached = cnn::loadGraphFromFile(context, path);
    std::filesystem::remove(path);

    auto tx = context->createTensor({cnn::DataType::Float32, {1, 4}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {1, 4}, true, false});
    float xv[4] = {-1.f, -0.5f, 0.5f, 1.f};
    tx->write(xv, sizeof(xv));

    auto fence = context->dispatch(*cached.graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();
    float result[4];
    tout->read(result, sizeof(result));
    float expected[4] = {0.f, 0.f, 0.5f, 1.f};
    for (int i = 0; i < 4; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]);
}

TEST(GraphCache, LoadGraphFromFileMissingFileThrows)
{
    auto context = makeCpuContext();
    EXPECT_THROW(cnn::loadGraphFromFile(context, "/nonexistent/path/campello_nn_missing.bin"), std::runtime_error);
}

TEST(GraphCache, CorruptMagicThrows)
{
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {1, 4}});
    auto bytes = builder.serialize({{"out", builder.gelu(x)}});
    bytes[0] ^= 0xFF; // corrupt the magic header
    EXPECT_THROW(cnn::loadGraphFromMemory(context, bytes.data(), bytes.size()), std::runtime_error);
}

TEST(GraphCache, TruncatedBufferThrows)
{
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {1, 4}});
    auto bytes = builder.serialize({{"out", builder.gelu(x)}});
    bytes.resize(bytes.size() / 2);
    EXPECT_THROW(cnn::loadGraphFromMemory(context, bytes.data(), bytes.size()), std::runtime_error);
}

TEST(GraphCache, LargeConstantRoundTripAndTruncationInsideIt)
{
    // Regression coverage for loadGraphFromMemory()'s lightweight header scan
    // (deserializeGraphIRHeader(), see ir_serialization.hpp/cpp): it must
    // still report correct dataType/shape for a node whose constantBytes is
    // actually large (a real quantized weight tensor, not the tiny constants
    // the other tests above use) despite never allocating/copying that
    // field, and it must still detect a buffer truncated *inside* that large
    // field (not just near the small fixed-size header at the front, which
    // the existing TruncatedBufferThrows test above already covers).
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {1, 4096}});
    std::vector<uint8_t> bigWeight(static_cast<size_t>(4096) * 4096, 0x42);
    auto w = builder.constant({cnn::DataType::Int8, {4096, 4096}, false, false}, bigWeight.data(), bigWeight.size());
    auto bytes = builder.serialize({{"out", builder.relu(x)}, {"w_only", w}});

    auto cached = cnn::loadGraphFromMemory(context, bytes.data(), bytes.size());
    ASSERT_EQ(cached.inputs.size(), 1u);
    EXPECT_EQ(cached.inputs.at("x").shape, (std::vector<int64_t>{1, 4096}));
    ASSERT_EQ(cached.outputs.size(), 2u);
    EXPECT_EQ(cached.outputs.at("w_only").dataType, cnn::DataType::Int8);
    EXPECT_EQ(cached.outputs.at("w_only").shape, (std::vector<int64_t>{4096, 4096}));

    // Truncate partway through the buffer such that the cut lands inside the
    // big constant's own byte payload (its length prefix is read correctly,
    // but the promised payload isn't fully present) -- must still throw, not
    // read past the end / return a truncated tensor silently.
    ASSERT_GT(bytes.size(), bigWeight.size());
    std::vector<uint8_t> truncated(bytes.begin(), bytes.begin() + static_cast<long>(bytes.size() - bigWeight.size() / 2));
    EXPECT_THROW(cnn::loadGraphFromMemory(context, truncated.data(), truncated.size()), std::runtime_error);
}
