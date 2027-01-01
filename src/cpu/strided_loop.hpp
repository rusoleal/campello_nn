#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>
#include "strides.hpp"

namespace systems::leal::campello_nn
{

    /**
     * @brief Walks an output in row-major order, a run at a time, along with one or
     * two inputs that are read with other strides (broadcast, transposed or sliced).
     *
     * Axes that are contiguous in all of them are merged, so that runs are as long as
     * possible. Within a run, the output advances by 1 and the inputs by `step`.
     *
     * `Arch` isn't used. It keeps the linker from giving the code that was compiled for
     * AVX2 to the callers that weren't.
     */
    template <std::size_t Inputs, class Arch>
    class StridedLoop
    {
    public:
        using Offsets = std::array<int64_t, Inputs>;

        /// `strides[axis][input]`: how far an input advances along an output axis.
        StridedLoop(const std::vector<int64_t> &shape, const std::vector<Offsets> &strides)
        {
            for (std::size_t d = 0; d < shape.size(); d++)
            {
                if (shape[d] == 1)
                    continue;
                bool contiguous = !axes_.empty();
                for (std::size_t i = 0; contiguous && i < Inputs; i++)
                    contiguous = axes_.back().stride[i] == strides[d][i] * shape[d];
                if (contiguous)
                    axes_.back() = {axes_.back().size * shape[d], strides[d]};
                else
                    axes_.push_back({shape[d], strides[d]});
            }
            if (axes_.empty())
                axes_.push_back({1, Offsets{}});
        }

        const Offsets &step() const { return axes_.back().stride; }

        /// Calls `run(outputOffset, inputOffsets, length)` for the output's [begin, end).
        template <class Run>
        void forRange(int64_t begin, int64_t end, Run &&run) const
        {
            if (begin >= end)
                return;
            const std::size_t outerCount = axes_.size() - 1;
            const int64_t inner = axes_.back().size;
            std::vector<int64_t> at(outerCount);
            Offsets offsets{};
            int64_t row = begin / inner;
            for (std::size_t d = outerCount; d-- > 0;)
            {
                at[d] = row % axes_[d].size;
                row /= axes_[d].size;
                for (std::size_t i = 0; i < Inputs; i++)
                    offsets[i] += at[d] * axes_[d].stride[i];
            }

            int64_t column = begin % inner;
            for (int64_t flat = begin; flat < end;)
            {
                const int64_t length = inner - column < end - flat ? inner - column : end - flat;
                Offsets start = offsets;
                for (std::size_t i = 0; i < Inputs; i++)
                    start[i] += column * step()[i];
                run(flat, start, length);
                flat += length;
                column = 0;
                for (std::size_t d = outerCount; d-- > 0;)
                {
                    for (std::size_t i = 0; i < Inputs; i++)
                        offsets[i] += axes_[d].stride[i];
                    if (++at[d] < axes_[d].size)
                        break;
                    for (std::size_t i = 0; i < Inputs; i++)
                        offsets[i] -= at[d] * axes_[d].stride[i];
                    at[d] = 0;
                }
            }
        }

    private:
        struct Axis
        {
            int64_t size;
            Offsets stride;
        };
        std::vector<Axis> axes_;
    };

} // namespace systems::leal::campello_nn
