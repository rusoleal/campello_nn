#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <gtest/gtest.h>
#include "test_helpers.hpp"

// These tests use shapes that are large enough for an op to split its work among the
// threads (see forMyShare() and the grains in src/cpu/simd_kernels.hpp); most of the
// other tests use small ones. Expected values are computed independently in each test
// (a brute-force reference loop), not by re-deriving the production formula, to
// actually catch indexing mistakes.

TEST(CpuThreading, AddLargeElementwise)
{
    const int n = 300000;
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto a = builder.input("a", {cnn::DataType::Float32, {n}});
    auto b = builder.input("b", {cnn::DataType::Float32, {n}});
    auto graph = builder.build({{"out", builder.add(a, b)}});

    auto ta = context->createTensor({cnn::DataType::Float32, {n}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {n}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {n}, true, false});

    std::vector<float> av(n), bv(n), expected(n);
    for (int i = 0; i < n; i++)
    {
        av[i] = (float)(i % 997) * 0.01f;
        bv[i] = (float)((i * 7 + 3) % 991) * 0.02f;
        expected[i] = av[i] + bv[i];
    }
    ta->write(av.data(), av.size() * sizeof(float));
    tb->write(bv.data(), bv.size() * sizeof(float));

    auto fence = context->dispatch(*graph, {{"a", ta}, {"b", tb}}, {{"out", tout}});
    fence->wait();

    std::vector<float> result(n);
    tout->read(result.data(), result.size() * sizeof(float));
    for (int i = 0; i < n; i++)
        EXPECT_FLOAT_EQ(result[i], expected[i]) << "at index " << i;
}

TEST(CpuThreading, MatMulLargeBatched)
{
    const int64_t batch = 4, M = 64, K = 64, N = 64;
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto a = builder.input("a", {cnn::DataType::Float32, {batch, M, K}});
    auto b = builder.input("b", {cnn::DataType::Float32, {batch, K, N}});
    auto graph = builder.build({{"out", builder.matmul(a, b)}});

    auto ta = context->createTensor({cnn::DataType::Float32, {batch, M, K}, false, true});
    auto tb = context->createTensor({cnn::DataType::Float32, {batch, K, N}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {batch, M, N}, true, false});

    std::vector<float> av(batch * M * K), bv(batch * K * N);
    for (size_t i = 0; i < av.size(); i++)
        av[i] = (float)((int)(i % 13) - 6);
    for (size_t i = 0; i < bv.size(); i++)
        bv[i] = (float)((int)(i % 7) - 3);
    ta->write(av.data(), av.size() * sizeof(float));
    tb->write(bv.data(), bv.size() * sizeof(float));

    auto fence = context->dispatch(*graph, {{"a", ta}, {"b", tb}}, {{"out", tout}});
    fence->wait();

    std::vector<float> result(batch * M * N);
    tout->read(result.data(), result.size() * sizeof(float));

    // Independent brute-force reference, same float accumulation order as the
    // production kernel (k innermost), so results should match exactly.
    for (int64_t bi = 0; bi < batch; bi++)
        for (int64_t m = 0; m < M; m++)
            for (int64_t n = 0; n < N; n++)
            {
                float sum = 0.f;
                for (int64_t k = 0; k < K; k++)
                    sum += av[bi * M * K + m * K + k] * bv[bi * K * N + k * N + n];
                EXPECT_FLOAT_EQ(result[bi * M * N + m * N + n], sum)
                    << "at batch=" << bi << " m=" << m << " n=" << n;
            }
}

TEST(CpuThreading, LayerNormManyRows)
{
    const int64_t rows = 256, lastDim = 32;
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {rows, lastDim}});
    auto scale = builder.input("scale", {cnn::DataType::Float32, {lastDim}});
    auto bias = builder.input("bias", {cnn::DataType::Float32, {lastDim}});
    auto graph = builder.build({{"out", builder.layerNorm(x, scale, bias, 1e-5f)}});

    auto tx = context->createTensor({cnn::DataType::Float32, {rows, lastDim}, false, true});
    auto tscale = context->createTensor({cnn::DataType::Float32, {lastDim}, false, true});
    auto tbias = context->createTensor({cnn::DataType::Float32, {lastDim}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {rows, lastDim}, true, false});

    std::vector<float> xv(rows * lastDim), scaleV(lastDim), biasV(lastDim);
    for (int64_t o = 0; o < rows; o++)
        for (int64_t k = 0; k < lastDim; k++)
            xv[o * lastDim + k] = std::sin((float)o * 0.1f + (float)k * 0.05f);
    for (int64_t k = 0; k < lastDim; k++)
    {
        scaleV[k] = 1.0f + (float)k * 0.01f;
        biasV[k] = (float)k * 0.02f;
    }
    tx->write(xv.data(), xv.size() * sizeof(float));
    tscale->write(scaleV.data(), scaleV.size() * sizeof(float));
    tbias->write(biasV.data(), biasV.size() * sizeof(float));

    auto fence = context->dispatch(*graph, {{"x", tx}, {"scale", tscale}, {"bias", tbias}}, {{"out", tout}});
    fence->wait();

    std::vector<float> result(rows * lastDim);
    tout->read(result.data(), result.size() * sizeof(float));

    for (int64_t o = 0; o < rows; o++)
    {
        double mean = 0.0;
        for (int64_t k = 0; k < lastDim; k++)
            mean += xv[o * lastDim + k];
        mean /= (double)lastDim;
        double var = 0.0;
        for (int64_t k = 0; k < lastDim; k++)
        {
            double d = xv[o * lastDim + k] - mean;
            var += d * d;
        }
        var /= (double)lastDim;
        double invStd = 1.0 / std::sqrt(var + 1e-5);
        for (int64_t k = 0; k < lastDim; k++)
        {
            double expected = (xv[o * lastDim + k] - mean) * invStd * scaleV[k] + biasV[k];
            EXPECT_NEAR(result[o * lastDim + k], (float)expected, 1e-3f) << "at row " << o << " k " << k;
        }
    }
}

TEST(CpuThreading, Conv2dManyOutputChannelsBatchOne)
{
    // N=1 deliberately: this is the common inference case, and the case that
    // would get zero parallelism if the outer loop were wrapped without first
    // flattening N*O (see ops.cpp's evalConv2d).
    const int64_t N = 1, C = 2, H = 9, W = 9, O = 16, KH = 3, KW = 3;
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {N, C, H, W}});
    auto w = builder.input("w", {cnn::DataType::Float32, {O, C, KH, KW}});
    auto graph = builder.build({{"out", builder.conv2d(x, w, cnn::Conv2dDescriptor{})}});

    int64_t outH = H - KH + 1, outW = W - KW + 1;
    auto tx = context->createTensor({cnn::DataType::Float32, {N, C, H, W}, false, true});
    auto tw = context->createTensor({cnn::DataType::Float32, {O, C, KH, KW}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {N, O, outH, outW}, true, false});

    std::vector<float> xv(N * C * H * W), wv(O * C * KH * KW);
    for (size_t i = 0; i < xv.size(); i++)
        xv[i] = (float)((int)(i % 11) - 5) * 0.1f;
    for (size_t i = 0; i < wv.size(); i++)
        wv[i] = (float)((int)(i % 5) - 2) * 0.2f;
    tx->write(xv.data(), xv.size() * sizeof(float));
    tw->write(wv.data(), wv.size() * sizeof(float));

    auto fence = context->dispatch(*graph, {{"x", tx}, {"w", tw}}, {{"out", tout}});
    fence->wait();

    std::vector<float> result(N * O * outH * outW);
    tout->read(result.data(), result.size() * sizeof(float));

    for (int64_t o = 0; o < O; o++)
        for (int64_t oh = 0; oh < outH; oh++)
            for (int64_t ow = 0; ow < outW; ow++)
            {
                float sum = 0.f;
                for (int64_t c = 0; c < C; c++)
                    for (int64_t kh = 0; kh < KH; kh++)
                        for (int64_t kw = 0; kw < KW; kw++)
                            sum += xv[(c * H + (oh + kh)) * W + (ow + kw)] *
                                   wv[((o * C + c) * KH + kh) * KW + kw];
                EXPECT_FLOAT_EQ(result[(o * outH + oh) * outW + ow], sum)
                    << "at o=" << o << " oh=" << oh << " ow=" << ow;
            }
}

TEST(CpuThreading, AvgPool2dManyChannelsBatchOne)
{
    // N=1 deliberately, same rationale as the Conv2d test above (flattened
    // N*C, not just the outer N loop).
    const int64_t N = 1, C = 32, H = 8, W = 8;
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    auto x = builder.input("x", {cnn::DataType::Float32, {N, C, H, W}});
    cnn::Pool2dDescriptor desc;
    desc.kernelHeight = 2;
    desc.kernelWidth = 2;
    desc.strideX = 2;
    desc.strideY = 2;
    auto graph = builder.build({{"out", builder.avgPool2d(x, desc)}});

    int64_t outH = H / 2, outW = W / 2;
    auto tx = context->createTensor({cnn::DataType::Float32, {N, C, H, W}, false, true});
    auto tout = context->createTensor({cnn::DataType::Float32, {N, C, outH, outW}, true, false});

    std::vector<float> xv(N * C * H * W);
    for (size_t i = 0; i < xv.size(); i++)
        xv[i] = (float)(i % 23);
    tx->write(xv.data(), xv.size() * sizeof(float));

    auto fence = context->dispatch(*graph, {{"x", tx}}, {{"out", tout}});
    fence->wait();

    std::vector<float> result(N * C * outH * outW);
    tout->read(result.data(), result.size() * sizeof(float));

    for (int64_t c = 0; c < C; c++)
        for (int64_t oh = 0; oh < outH; oh++)
            for (int64_t ow = 0; ow < outW; ow++)
            {
                float sum = 0.f;
                for (int64_t kh = 0; kh < 2; kh++)
                    for (int64_t kw = 0; kw < 2; kw++)
                        sum += xv[(c * H + (oh * 2 + kh)) * W + (ow * 2 + kw)];
                EXPECT_FLOAT_EQ(result[(c * outH + oh) * outW + ow], sum / 4.0f)
                    << "at c=" << c << " oh=" << oh << " ow=" << ow;
            }
}

namespace
{
    using Shape = std::vector<int64_t>;

    int64_t count(const Shape &shape)
    {
        int64_t n = 1;
        for (int64_t d : shape)
            n *= d;
        return n;
    }

    std::vector<float> someValues(int64_t n, int seed)
    {
        std::vector<float> values(n);
        for (int64_t i = 0; i < n; i++)
            values[i] = (float)((i * 7919 + seed * 104729) % 2003) * 0.001f - 1.0f;
        return values;
    }

    // Runs an op over inputs of these shapes, which are filled with someValues(, 0), (, 1)...
    template <class Make>
    std::vector<float> compute(const std::vector<Shape> &inputs, const Shape &output, Make &&make)
    {
        auto context = makeCpuContext();
        cnn::GraphBuilder builder(context);
        std::vector<cnn::Operand> operands;
        std::unordered_map<std::string, std::shared_ptr<cnn::Tensor>> tensors;
        for (size_t i = 0; i < inputs.size(); i++)
        {
            const std::string name = "in" + std::to_string(i);
            operands.push_back(builder.input(name, {cnn::DataType::Float32, inputs[i]}));
            tensors[name] = context->createTensor({cnn::DataType::Float32, inputs[i], false, true});
            const std::vector<float> values = someValues(count(inputs[i]), (int)i);
            tensors[name]->write(values.data(), values.size() * sizeof(float));
        }
        auto graph = builder.build({{"out", make(builder, operands)}});
        auto tout = context->createTensor({cnn::DataType::Float32, output, true, false});
        context->dispatch(*graph, tensors, {{"out", tout}})->wait();
        std::vector<float> result(count(output));
        tout->read(result.data(), result.size() * sizeof(float));
        return result;
    }
} // namespace

// The kernel works on tiles of 6 rows and 8 or 16 columns, 256 deep: sizes around
// them, and the ways of splitting the work (by batch, by row and by column).
TEST(CpuThreading, MatMulOfAllSizes)
{
    for (int64_t batch : {1, 5, 40})
        for (int64_t M : {1, 3, 4, 7, 100})
            for (int64_t K : {1, 64, 256, 300})
                for (int64_t N : {1, 15, 16, 33, 270})
                {
                    if (batch * M * K * N > 10000000)
                        continue;
                    const std::vector<float> a = someValues(batch * M * K, 0), b = someValues(batch * K * N, 1);
                    const std::vector<float> result =
                        compute({{batch, M, K}, {batch, K, N}}, {batch, M, N},
                                [](auto &builder, auto &in) { return builder.matmul(in[0], in[1]); });
                    for (int64_t i = 0; i < batch * M * N; i++)
                    {
                        const int64_t h = i / (M * N), m = i / N % M, n = i % N;
                        double expected = 0;
                        for (int64_t k = 0; k < K; k++)
                            expected += (double)a[(h * M + m) * K + k] * b[(h * K + k) * N + n];
                        ASSERT_NEAR(result[i], expected, 2e-4)
                            << batch << " x " << M << " x " << K << " x " << N << " at " << i;
                    }
                }
}

TEST(CpuThreading, GemmLarge)
{
    for (int64_t M : {2, 150})
        for (const Shape &cShape : {Shape{1}, Shape{400}, Shape{M, 400}})
        {
            const int64_t K = 200, N = 400;
            const std::vector<float> a = someValues(M * K, 0), b = someValues(K * N, 1), c = someValues(count(cShape), 2);
            const std::vector<float> result = compute({{M, K}, {K, N}, cShape}, {M, N}, [](auto &builder, auto &in) {
                return builder.gemm(in[0], in[1], in[2], 0.5f, 2.0f);
            });
            for (int64_t m = 0; m < M; m++)
                for (int64_t n = 0; n < N; n++)
                {
                    double sum = 0;
                    for (int64_t k = 0; k < K; k++)
                        sum += (double)a[m * K + k] * b[k * N + n];
                    const float cv = c.size() == 1 ? c[0] : c.size() == (size_t)N ? c[n] : c[m * N + n];
                    ASSERT_NEAR(result[m * N + n], 0.5 * sum + 2.0 * cv, 2e-4) << M << ": " << m << ", " << n;
                }
        }
}

TEST(CpuThreading, BroadcastsLarge)
{
    const Shape out = {30, 40, 50, 3};
    const std::vector<std::pair<Shape, Shape>> cases = {
        {out, {1}}, {{1}, out}, {out, {50, 3}}, {out, {30, 1, 50, 1}}, {{1, 40, 1, 3}, {30, 1, 50, 1}}, {out, {40, 1, 1}}};
    for (const auto &[aShape, bShape] : cases)
    {
        const std::vector<float> a = someValues(count(aShape), 0), b = someValues(count(bShape), 1);
        const std::vector<float> result =
            compute({aShape, bShape}, out, [](auto &builder, auto &in) { return builder.add(in[0], in[1]); });
        auto at = [&](const Shape &shape, const std::vector<int64_t> &index) {
            int64_t flat = 0;
            for (size_t d = 0; d < shape.size(); d++)
                flat = flat * shape[d] + (shape[d] == 1 ? 0 : index[4 - shape.size() + d]);
            return flat;
        };
        for (int64_t i = 0; i < count(out); i++)
        {
            const std::vector<int64_t> index = {i / 6000, i / 150 % 40, i / 3 % 50, i % 3};
            ASSERT_EQ(result[i], a[at(aShape, index)] + b[at(bShape, index)]) << "at " << i;
        }
    }
}

TEST(CpuThreading, TransposeAndSliceLarge)
{
    const Shape in = {20, 30, 40, 5};
    const std::vector<float> x = someValues(count(in), 0);
    const std::vector<float> moved = compute({in}, {40, 20, 5, 30}, [](auto &builder, auto &operands) {
        return builder.transpose(operands[0], {2, 0, 3, 1});
    });
    for (int64_t i = 0; i < count(in); i++)
    {
        const int64_t c = i / 3000, a = i / 150 % 20, d = i / 30 % 5, b = i % 30;
        ASSERT_EQ(moved[i], x[((a * 30 + b) * 40 + c) * 5 + d]) << "at " << i;
    }
    const std::vector<float> part = compute({in}, {19, 20, 33, 4}, [](auto &builder, auto &operands) {
        return builder.slice(operands[0], {1, 7, 3, 1}, {19, 20, 33, 4});
    });
    for (int64_t i = 0; i < (int64_t)part.size(); i++)
    {
        const int64_t a = 1 + i / 2640, b = 7 + i / 132 % 20, c = 3 + i / 4 % 33, d = 1 + i % 4;
        ASSERT_EQ(part[i], x[((a * 30 + b) * 40 + c) * 5 + d]) << "at " << i;
    }
}

// Each op reads what the other threads have just written. The input changes every time, so
// that a value left from the time before is wrong.
TEST(CpuThreading, EachOpSeesTheLastOne)
{
    const int64_t size = 300;
    const int pairs = 20;
    auto context = makeCpuContext();
    cnn::GraphBuilder builder(context);
    const float one = 1.0f;
    auto step = builder.constant({cnn::DataType::Float32, {1}, false, false}, &one, sizeof(one));
    auto value = builder.input("x", {cnn::DataType::Float32, {size, size}});
    for (int i = 0; i < 2 * pairs; i++)
        value = builder.add(builder.transpose(value, {1, 0}), step);
    auto graph = builder.build({{"out", value}});

    auto input = context->createTensor({cnn::DataType::Float32, {size, size}, false, true});
    auto output = context->createTensor({cnn::DataType::Float32, {size, size}, true, false});
    std::vector<float> x(size * size), result(size * size);
    for (int round = 0; round < 50; round++)
    {
        for (size_t i = 0; i < x.size(); i++)
            x[i] = (float)(i + 1000 * round);
        input->write(x.data(), x.size() * sizeof(float));
        context->dispatch(*graph, {{"x", input}}, {{"out", output}})->wait();
        output->read(result.data(), result.size() * sizeof(float));
        for (size_t i = 0; i < x.size(); i++)
            ASSERT_EQ(result[i], x[i] + 2 * pairs) << "at " << i << ", round " << round;
    }
}

// What can't be computed throws in the caller's thread, and the next graph still works.
TEST(CpuThreading, ErrorsReachTheCaller)
{
    auto context = makeCpuContext();
    auto tensor = context->createTensor({cnn::DataType::Int32, {4}, true, true});
    {
        cnn::GraphBuilder builder(context);
        auto x = builder.input("x", {cnn::DataType::Int32, {4}});
        auto graph = builder.build({{"out", builder.add(x, x)}});
        EXPECT_THROW(context->dispatch(*graph, {{"x", tensor}}, {{"out", tensor}}), std::runtime_error);
        EXPECT_THROW(context->dispatch(*graph, {}, {{"out", tensor}}), std::runtime_error);
    }
    const std::vector<float> doubled =
        compute({{100000}}, {100000}, [](auto &builder, auto &in) { return builder.add(in[0], in[0]); });
    const std::vector<float> x = someValues(100000, 0);
    for (size_t i = 0; i < x.size(); i++)
        ASSERT_EQ(doubled[i], 2 * x[i]);
}
