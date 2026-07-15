// Raw AVX2 intrinsics for the ggml-parity int8 quantized matmul path -- see
// ggml_fused_matmul.hpp's "ggml-parity int8 path" doc comment for why this
// exists as hand-written intrinsics rather than portable xsimd code. Ported
// directly from ggml's actual production kernels
// (ggml_vec_dot_q4_K_q8_K / ggml_vec_dot_q6_K_q8_K,
// ggml/src/ggml-cpu/arch/x86/quants.c upstream), adapted to campello's block
// byte layout (identical to ggml's block_q4_K/block_q6_K -- campello's
// existing float-decode kernels were themselves ported verbatim from the
// same source) and to take separate q8Qs/q8Bsums/q8Scale pointers instead of
// a block_q8_K struct (campello quantizes a whole activation row at once
// into flat arrays, see quantizeActivationRowToQ8K).
//
// Compiled with -mavx2 -mfma (see CMakeLists.txt) -- must never be called
// without first checking cpuSupportsAvx2Fma() at runtime.
#include <cstdint>
#include <cstring>
#include <immintrin.h>

#include <campello_nn/float16.hpp>
#include "ggml_fused_matmul.hpp"

#ifdef CAMPELLO_NN_CPU_AVX2_DISPATCH_ENABLED

namespace
{
    inline float hsumFloat8(const __m256 x)
    {
        __m128 res = _mm256_extractf128_ps(x, 1);
        res = _mm_add_ps(res, _mm256_castps256_ps128(x));
        res = _mm_add_ps(res, _mm_movehl_ps(res, res));
        res = _mm_add_ss(res, _mm_movehdup_ps(res));
        return _mm_cvtss_f32(res);
    }

    // Broadcasts scales[2*i] to lanes 0-7 and scales[2*i+1] to lanes 8-15 of
    // a 16-byte shuffle result -- matches ggml's get_scale_shuffle_k4 (Q4_K).
    inline __m256i getScaleShuffleK4(int i)
    {
        static const std::uint8_t kShuffle[256] = {
            0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
            2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
            4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
            6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
            8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
            10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11, 10, 11,
            12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13, 12, 13,
            14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15, 14, 15};
        return _mm256_loadu_si256(reinterpret_cast<const __m256i *>(kShuffle) + i);
    }

    // Broadcasts scales[i] to all 8 lanes of an 8-byte half -- matches
    // ggml's get_scale_shuffle (Q6_K).
    inline __m128i getScaleShuffle(int i)
    {
        static const std::uint8_t kShuffle[128] = {
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
            2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
            4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
            6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
            8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
            10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11,
            12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13,
            14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15};
        return _mm_loadu_si128(reinterpret_cast<const __m128i *>(kShuffle) + i);
    }
} // namespace

float systems::leal::campello_nn::ggmlDotBlockQ4_K_AVX2Int8(const std::uint8_t *blockRaw, const std::int8_t *q8Qs,
                                                              const std::int16_t *q8Bsums, float q8Scale)
{
    std::uint16_t dBits, minBits;
    std::memcpy(&dBits, blockRaw, 2);
    std::memcpy(&minBits, blockRaw + 2, 2);

    static const std::uint32_t kmask1 = 0x3f3f3f3f;
    static const std::uint32_t kmask2 = 0x0f0f0f0f;
    static const std::uint32_t kmask3 = 0x03030303;
    std::uint32_t utmp[4];

    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256 acc = _mm256_setzero_ps();
    __m128 acc_m = _mm_setzero_ps();

    const float d = q8Scale * decodeFloat16(dBits);
    const float dmin = -q8Scale * decodeFloat16(minBits);

    std::memcpy(utmp, blockRaw + 4, 12);
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    const std::uint32_t uaux = utmp[1] & kmask1;
    utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[2] = uaux;
    utmp[0] &= kmask1;

    const std::uint8_t *q4 = blockRaw + 4 + 12;
    const std::int8_t *q8p = q8Qs;

    const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(
        static_cast<int>(utmp[3]), static_cast<int>(utmp[2]), static_cast<int>(utmp[1]), static_cast<int>(utmp[0])));

    const __m256i q8sums = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8Bsums));
    const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
    const __m128i prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
    acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);

    const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
    const __m256i scales = _mm256_set_m128i(sc128, sc128);

    __m256i sumi = _mm256_setzero_si256();
    for (int j = 0; j < 4; ++j)
    {
        const __m256i scale_l = _mm256_shuffle_epi8(scales, getScaleShuffleK4(2 * j + 0));
        const __m256i scale_h = _mm256_shuffle_epi8(scales, getScaleShuffleK4(2 * j + 1));

        const __m256i q4bits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q4));
        q4 += 32;
        const __m256i q4l = _mm256_and_si256(q4bits, m4);
        const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);

        const __m256i q8l = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8p));
        q8p += 32;
        __m256i p16l = _mm256_maddubs_epi16(q4l, q8l);
        p16l = _mm256_madd_epi16(scale_l, p16l);

        const __m256i q8h = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8p));
        q8p += 32;
        __m256i p16h = _mm256_maddubs_epi16(q4h, q8h);
        p16h = _mm256_madd_epi16(scale_h, p16h);
        const __m256i sumj = _mm256_add_epi32(p16l, p16h);

        sumi = _mm256_add_epi32(sumi, sumj);
    }

    __m256 vd = _mm256_set1_ps(d);
    acc = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(sumi), acc);

    acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));

    return hsumFloat8(acc) + _mm_cvtss_f32(acc_m);
}

float systems::leal::campello_nn::ggmlDotBlockQ6_K_AVX2Int8(const std::uint8_t *blockRaw, const std::int8_t *q8Qs,
                                                              const std::int16_t *q8Bsums, float q8Scale)
{
    std::uint16_t dBits;
    std::memcpy(&dBits, blockRaw + 128 + 64 + 16, 2);
    const float d = q8Scale * decodeFloat16(dBits);

    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i m15 = _mm256_set1_epi8(15);
    __m256 acc = _mm256_setzero_ps();

    const std::uint8_t *q4 = blockRaw;
    const std::uint8_t *qh = blockRaw + 128;
    const std::int8_t *q8p = q8Qs;

    const __m256i q8sums = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8Bsums));
    const __m128i scales128 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(blockRaw + 128 + 64));
    const __m256i scales_16 = _mm256_cvtepi8_epi16(scales128);
    const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);

    __m256i sumi = _mm256_setzero_si256();
    int is = 0;
    for (int j = 0; j < 2; ++j)
    {
        const __m256i q4bits1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q4));
        q4 += 32;
        const __m256i q4bits2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q4));
        q4 += 32;
        const __m256i q4bitsH = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(qh));
        qh += 32;

        const __m256i q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4);
        const __m256i q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(12)), 2);
        const __m256i q4h_2 = _mm256_and_si256(q4bitsH, _mm256_set1_epi8(48));
        const __m256i q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(-64)), 2);

        const __m256i q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
        const __m256i q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
        const __m256i q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
        const __m256i q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);

        const __m256i q8_0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8p));
        q8p += 32;
        const __m256i q8_1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8p));
        q8p += 32;
        const __m256i q8_2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8p));
        q8p += 32;
        const __m256i q8_3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q8p));
        q8p += 32;

        __m256i p16_0 = _mm256_maddubs_epi16(q4_0, q8_0);
        __m256i p16_1 = _mm256_maddubs_epi16(q4_1, q8_1);
        __m256i p16_2 = _mm256_maddubs_epi16(q4_2, q8_2);
        __m256i p16_3 = _mm256_maddubs_epi16(q4_3, q8_3);

        const __m128i scale_0 = _mm_shuffle_epi8(scales128, getScaleShuffle(is + 0));
        const __m128i scale_1 = _mm_shuffle_epi8(scales128, getScaleShuffle(is + 1));
        const __m128i scale_2 = _mm_shuffle_epi8(scales128, getScaleShuffle(is + 2));
        const __m128i scale_3 = _mm_shuffle_epi8(scales128, getScaleShuffle(is + 3));
        is += 4;

        p16_0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_0), p16_0);
        p16_1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_1), p16_1);
        p16_2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_2), p16_2);
        p16_3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_3), p16_3);

        sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
        sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_2, p16_3));
    }

    sumi = _mm256_sub_epi32(sumi, q8sclsub);
    acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi), acc);

    return hsumFloat8(acc);
}

#endif // CAMPELLO_NN_CPU_AVX2_DISPATCH_ENABLED
