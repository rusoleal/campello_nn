#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>
#include "simd.hpp"

// Float32 matrix multiplication. Arch-templated, like simd_kernels.hpp, which uses it.
//
// Every output element is summed over k in order, with the same fused (or not)
// multiply-adds, whatever the blocking, the edges and the number of threads. So the
// result is the same, bit for bit, however the work is split.

namespace systems::leal::campello_nn
{

    template <class Arch>
    struct FloatMatmul
    {
        using Batch = xsimd::batch<float, Arch>;
        static constexpr int64_t width = Batch::size;

        // The kernel computes kRows x kColumns outputs at a time, which are kept in
        // registers: 12, and 3 more for its inputs, of the 16 there are on x86.
        static constexpr int64_t kRows = 6;
        static constexpr int64_t kColumns = 2 * width;

        // A panel of kDepth x kColumns of `b` stays in the L1 cache while a block of
        // kBlockRows of `a` goes by it, and the panels for kBlockColumns in the L2 or L3.
        static constexpr int64_t kDepth = 256;
        static constexpr int64_t kBlockRows = 96;
        static constexpr int64_t kBlockColumns = 256;

        /// out[rows, columns] = a[rows, depth] * b[depth, columns]. Strides are between rows.
        static void multiply(const float *a, int64_t aStride, const float *b, int64_t bStride, float *out,
                             int64_t outStride, int64_t rows, int64_t depth, int64_t columns)
        {
            // Packing b has to pay off.
            if (rows < 4)
            {
                for (int64_t m = 0; m < rows; m++)
                    multiplyRow(a + m * aStride, b, bStride, out + m * outStride, depth, columns);
                return;
            }

            thread_local std::vector<float> packed;
            const int64_t packedColumns = std::min((columns + kColumns - 1) / kColumns * kColumns, kBlockColumns);
            packed.resize(static_cast<std::size_t>(std::min(depth, kDepth) * packedColumns));

            for (int64_t n0 = 0; n0 < columns; n0 += kBlockColumns)
            {
                const int64_t blockColumns = std::min(kBlockColumns, columns - n0);
                for (int64_t k0 = 0; k0 < depth; k0 += kDepth)
                {
                    const int64_t blockDepth = std::min(kDepth, depth - k0);
                    pack(b + k0 * bStride + n0, bStride, packed.data(), blockDepth, blockColumns);
                    for (int64_t m0 = 0; m0 < rows; m0 += kBlockRows)
                    {
                        const int64_t blockEnd = std::min(m0 + kBlockRows, rows);
                        for (int64_t n = 0; n < blockColumns; n += kColumns)
                            for (int64_t m = m0; m < blockEnd; m += kRows)
                                tile(std::min(kRows, blockEnd - m), a + m * aStride + k0, aStride,
                                     packed.data() + n * blockDepth, out + m * outStride + n0 + n, outStride,
                                     blockDepth, std::min(kColumns, blockColumns - n), k0 == 0);
                    }
                }
            }
        }

    private:
        // One output row, reading b as it is.
        static void multiplyRow(const float *a, const float *b, int64_t bStride, float *out, int64_t depth,
                                int64_t columns)
        {
            const int64_t whole = columns / width * width;
            const int64_t rest = columns - whole;
            alignas(Arch::alignment()) float last[width] = {};
            std::fill(out, out + whole, 0.0f);
            for (int64_t k = 0; k < depth; k++)
            {
                const float *bRow = b + k * bStride;
                const Batch aValue(a[k]);
                for (int64_t n = 0; n < whole; n += width)
                    xsimd::fma(aValue, Batch::load_unaligned(bRow + n), Batch::load_unaligned(out + n))
                        .store_unaligned(out + n);
                if (rest != 0)
                {
                    alignas(Arch::alignment()) float bLast[width] = {};
                    std::copy_n(bRow + whole, rest, bLast);
                    xsimd::fma(aValue, Batch::load_aligned(bLast), Batch::load_aligned(last)).store_aligned(last);
                }
            }
            std::copy_n(last, rest, out + whole);
        }

        // Panels of kColumns, one after another, the last one filled with zeros.
        static void pack(const float *b, int64_t bStride, float *packed, int64_t depth, int64_t columns)
        {
            for (int64_t n = 0; n < columns; n += kColumns)
            {
                const int64_t count = std::min(kColumns, columns - n);
                for (int64_t k = 0; k < depth; k++, packed += kColumns)
                {
                    const float *row = b + k * bStride + n;
                    if (count == kColumns)
                    {
                        Batch::load_unaligned(row).store_unaligned(packed);
                        Batch::load_unaligned(row + width).store_unaligned(packed + width);
                    }
                    else
                    {
                        std::copy_n(row, count, packed);
                        std::fill(packed + count, packed + kColumns, 0.0f);
                    }
                }
            }
        }

        static void tile(int64_t rows, const float *a, int64_t aStride, const float *panel, float *out,
                         int64_t outStride, int64_t depth, int64_t columns, bool first)
        {
            if (columns == kColumns)
            {
                kernel(rows, a, aStride, panel, out, outStride, depth, first);
                return;
            }
            float whole[kRows * kColumns];
            if (!first)
                for (int64_t m = 0; m < rows; m++)
                {
                    std::copy_n(out + m * outStride, columns, whole + m * kColumns);
                    std::fill(whole + m * kColumns + columns, whole + (m + 1) * kColumns, 0.0f);
                }
            kernel(rows, a, aStride, panel, whole, kColumns, depth, first);
            for (int64_t m = 0; m < rows; m++)
                std::copy_n(whole + m * kColumns, columns, out + m * outStride);
        }

        static void kernel(int64_t rows, const float *a, int64_t aStride, const float *panel, float *out,
                           int64_t outStride, int64_t depth, bool first)
        {
            switch (rows)
            {
            case 1: return kernelRows<1>(a, aStride, panel, out, outStride, depth, first);
            case 2: return kernelRows<2>(a, aStride, panel, out, outStride, depth, first);
            case 3: return kernelRows<3>(a, aStride, panel, out, outStride, depth, first);
            case 4: return kernelRows<4>(a, aStride, panel, out, outStride, depth, first);
            case 5: return kernelRows<5>(a, aStride, panel, out, outStride, depth, first);
            default: return kernelRows<6>(a, aStride, panel, out, outStride, depth, first);
            }
        }

        // Written out, rather than with arrays and loops over the rows, so that every
        // compiler keeps the sums in registers.
        template <int Rows>
        static void kernelRows(const float *a, int64_t aStride, const float *panel, float *out, int64_t outStride,
                               int64_t depth, bool first)
        {
            const Batch zero(0.0f);
            auto start = [&](int row, int64_t column) {
                return first || row >= Rows ? zero : Batch::load_unaligned(out + row * outStride + column);
            };
            Batch a0 = start(0, 0), b0 = start(0, width);
            Batch a1 = start(1, 0), b1 = start(1, width);
            Batch a2 = start(2, 0), b2 = start(2, width);
            Batch a3 = start(3, 0), b3 = start(3, width);
            Batch a4 = start(4, 0), b4 = start(4, width);
            Batch a5 = start(5, 0), b5 = start(5, width);

            for (int64_t k = 0; k < depth; k++, panel += kColumns)
            {
                const Batch left = Batch::load_unaligned(panel);
                const Batch right = Batch::load_unaligned(panel + width);
                auto add = [&](int64_t row, Batch &l, Batch &r) {
                    const Batch value(a[row * aStride + k]);
                    l = xsimd::fma(value, left, l);
                    r = xsimd::fma(value, right, r);
                };
                add(0, a0, b0);
                if constexpr (Rows > 1)
                    add(1, a1, b1);
                if constexpr (Rows > 2)
                    add(2, a2, b2);
                if constexpr (Rows > 3)
                    add(3, a3, b3);
                if constexpr (Rows > 4)
                    add(4, a4, b4);
                if constexpr (Rows > 5)
                    add(5, a5, b5);
            }

            auto store = [&](int row, const Batch &l, const Batch &r) {
                if (row >= Rows)
                    return;
                l.store_unaligned(out + row * outStride);
                r.store_unaligned(out + row * outStride + width);
            };
            store(0, a0, b0);
            store(1, a1, b1);
            store(2, a2, b2);
            store(3, a3, b3);
            store(4, a4, b4);
            store(5, a5, b5);
        }
    };

} // namespace systems::leal::campello_nn
