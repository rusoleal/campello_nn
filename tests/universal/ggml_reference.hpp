#pragma once

#include <cstdint>
#include <cstring>
#include <vector>
#include "test_helpers.hpp"

// Independent reference decoders for Q4_K/Q6_K, matching the GGUF block
// format (see ggml_fused_matmul.hpp's doc comment for the byte layout).
// Deliberately not calling any production code (ggml_dequant.cpp or
// ggml_fused_matmul.hpp) — this is the oracle the tests check
// production output against, on the CPU and on the GPU backends.
inline void refGetScaleMinK4(int j, const uint8_t *q, uint8_t *d, uint8_t *m)
{
    if (j < 4)
    {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    }
    else
    {
        *d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

// Decodes one 144-byte Q4_K superblock (256 elements): d(f16,2)+dmin(f16,2)+scales[12]+qs[128].
inline std::vector<float> refDecodeQ4_KBlock(const uint8_t *blockRaw)
{
    uint16_t dBits, minBits;
    std::memcpy(&dBits, blockRaw, 2);
    std::memcpy(&minBits, blockRaw + 2, 2);
    float d = cnn::decodeFloat16(dBits);
    float dmin = cnn::decodeFloat16(minBits);
    const uint8_t *scales = blockRaw + 4;
    const uint8_t *q = blockRaw + 4 + 12;

    std::vector<float> out(256);
    int is = 0, outIdx = 0;
    for (int j = 0; j < 256; j += 64)
    {
        uint8_t sc, m;
        refGetScaleMinK4(is + 0, scales, &sc, &m);
        float d1 = d * static_cast<float>(sc);
        float m1 = dmin * static_cast<float>(m);
        refGetScaleMinK4(is + 1, scales, &sc, &m);
        float d2 = d * static_cast<float>(sc);
        float m2 = dmin * static_cast<float>(m);
        for (int l = 0; l < 32; ++l)
            out[outIdx++] = d1 * static_cast<float>(q[l] & 0x0F) - m1;
        for (int l = 0; l < 32; ++l)
            out[outIdx++] = d2 * static_cast<float>(q[l] >> 4) - m2;
        q += 32;
        is += 2;
    }
    return out;
}

// Decodes one 210-byte Q6_K superblock (256 elements): ql[128]+qh[64]+scales[16](int8)+d(f16,2).
// Output order matches ggml's actual reference dequantize_row_q6_K
// (upstream ggml/src/ggml-quants.c): for a fixed `l`, the four decoded
// values land at positions l+0, l+32, l+64, l+96 -- NOT interleaved
// (l*4+0..3). An earlier version of this oracle used the interleaved
// order, which matched production code's SAME bug at the time rather
// than catching it -- confirmed wrong by directly transcribing and
// running ggml's reference function against identical input bytes (see
// the investigation that found this: 252/256 positions differed, a pure
// permutation of the correct values).
inline std::vector<float> refDecodeQ6_KBlock(const uint8_t *blockRaw)
{
    const uint8_t *ql = blockRaw;
    const uint8_t *qh = blockRaw + 128;
    const auto *scales = reinterpret_cast<const int8_t *>(blockRaw + 128 + 64);
    uint16_t dBits;
    std::memcpy(&dBits, blockRaw + 128 + 64 + 16, 2);
    float d = cnn::decodeFloat16(dBits);

    std::vector<float> out(256);
    float *y = out.data();
    for (int n = 0; n < 256; n += 128)
    {
        for (int l = 0; l < 32; ++l)
        {
            int is = l / 16;
            int8_t q1 = static_cast<int8_t>((ql[l + 0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
            int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
            int8_t q3 = static_cast<int8_t>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
            int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
            y[l + 0] = d * static_cast<float>(scales[is + 0]) * static_cast<float>(q1);
            y[l + 32] = d * static_cast<float>(scales[is + 2]) * static_cast<float>(q2);
            y[l + 64] = d * static_cast<float>(scales[is + 4]) * static_cast<float>(q3);
            y[l + 96] = d * static_cast<float>(scales[is + 6]) * static_cast<float>(q4);
        }
        y += 128;
        ql += 64;
        qh += 32;
        scales += 8;
    }
    return out;
}

inline constexpr int64_t kQ4KBlockBytes = 144;
inline constexpr int64_t kQ6KBlockBytes = 210;

// Builds the expected [batch, outFeatures] result from raw weight bytes by
// decoding every block of every output row via the given per-block decoder,
// then doing a plain F32 dot product against the activation.
template <class DecodeBlockFn>
std::vector<float> refGgmlQuantizedMatmul(const std::vector<uint8_t> &weightBytes, int64_t blockElements,
                                          int64_t blockBytes, int64_t inFeatures, int64_t outFeatures,
                                          const std::vector<float> &activationV, int64_t batch,
                                          DecodeBlockFn decodeBlock)
{
    int64_t blocksPerRow = inFeatures / blockElements;
    int64_t rowBytes = blocksPerRow * blockBytes;
    std::vector<float> result(static_cast<size_t>(batch * outFeatures));
    for (int64_t b = 0; b < batch; ++b)
    {
        for (int64_t n = 0; n < outFeatures; ++n)
        {
            const uint8_t *row = weightBytes.data() + n * rowBytes;
            float sum = 0.f;
            for (int64_t blk = 0; blk < blocksPerRow; ++blk)
            {
                std::vector<float> decoded = decodeBlock(row + blk * blockBytes);
                for (int64_t l = 0; l < blockElements; ++l)
                    sum += activationV[static_cast<size_t>(b * inFeatures + blk * blockElements + l)] * decoded[static_cast<size_t>(l)];
            }
            result[static_cast<size_t>(b * outFeatures + n)] = sum;
        }
    }
    return result;
}

// Exact [batch, outFeatures] result for the types whose CPU kernel is only
// approximate (on AVX2 it quantizes the activation to 8 bits, as ggml does):
// the GPU backends decode to float, so they're checked against this and not
// against the CPU backend. Empty for the other types.
inline std::vector<float> refExactGgmlMatmul(int32_t ggmlType, const std::vector<uint8_t> &weightBytes,
                                             int64_t inFeatures, int64_t outFeatures,
                                             const std::vector<float> &activationV, int64_t batch)
{
    if (ggmlType == 12)
        return refGgmlQuantizedMatmul(weightBytes, 256, kQ4KBlockBytes, inFeatures, outFeatures, activationV, batch,
                                      refDecodeQ4_KBlock);
    if (ggmlType == 14)
        return refGgmlQuantizedMatmul(weightBytes, 256, kQ6KBlockBytes, inFeatures, outFeatures, activationV, batch,
                                      refDecodeQ6_KBlock);
    return {};
}
