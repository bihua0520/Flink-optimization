#include <immintrin.h>
#include <jni.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {

constexpr int zone_count = 265;
constexpr std::int64_t window_ms = 900'000;
constexpr std::size_t vector_bytes = 64;

struct Totals {
    std::int64_t count = 0;
    std::int64_t fare = 0;
};

const char* scalar_separator(const char* cursor, const char* end) {
    while (cursor != end && *cursor != ',' && *cursor != '\n') {
        ++cursor;
    }
    return cursor;
}

__attribute__((target("avx512f,avx512bw")))
std::uint64_t delimiter_mask(const char* bytes) {
    const __m512i block = _mm512_loadu_si512(bytes);
    return _mm512_cmpeq_epi8_mask(block, _mm512_set1_epi8(',')) |
           _mm512_cmpeq_epi8_mask(block, _mm512_set1_epi8('\n'));
}

class ScalarSeparators {
public:
    ScalarSeparators(const char* input, const char* end) : cursor(input), end(end) {}

    const char* next() {
        const char* separator = scalar_separator(cursor, end);
        cursor = separator == end ? end : separator + 1;
        return separator;
    }

private:
    const char* cursor;
    const char* end;
};

class VectorSeparators {
public:
    VectorSeparators(const char* input, const char* end) : block(input), end(end) {}

    const char* next() {
        while (mask == 0 && end - block >= static_cast<std::ptrdiff_t>(vector_bytes)) {
            mask = delimiter_mask(block);
            block += vector_bytes;
        }
        if (mask == 0) {
            const char* separator = scalar_separator(block, end);
            block = separator == end ? end : separator + 1;
            return separator;
        }
        const auto lane = __builtin_ctzll(mask);
        mask &= mask - 1;
        return block - vector_bytes + lane;
    }

private:
    const char* block;
    const char* end;
    std::uint64_t mask = 0;
};

unsigned decimal_digit(char value) {
    const auto digit = static_cast<unsigned>(value - '0');
    if (digit > 9) {
        throw std::runtime_error("Expected an ASCII decimal digit");
    }
    return digit;
}

std::int64_t signed_decimal(const char* start, const char* end) {
    if (start == end) {
        throw std::runtime_error("Empty CSV numeric field");
    }
    const bool negative = *start == '-';
    start += negative || *start == '+';
    if (start == end) {
        throw std::runtime_error("Missing digits after numeric sign");
    }

    std::uint64_t magnitude = 0;
    const auto signed_max = std::numeric_limits<std::int64_t>::max();
    const auto limit = static_cast<std::uint64_t>(signed_max) + negative;
    if (end - start < 19) {
        for (; start != end; ++start) {
            magnitude = magnitude * 10 + decimal_digit(*start);
        }
    } else {
        for (; start != end; ++start) {
            const unsigned digit = decimal_digit(*start);
            if (magnitude > limit / 10 ||
                (magnitude == limit / 10 && digit > limit % 10)) {
                throw std::runtime_error("CSV field exceeds signed 64-bit range");
            }
            magnitude = magnitude * 10 + digit;
        }
    }
    if (negative && magnitude == limit) {
        return std::numeric_limits<std::int64_t>::min();
    }
    return negative ? -static_cast<std::int64_t>(magnitude) : static_cast<std::int64_t>(magnitude);
}

std::int64_t scalar_timestamp(const char* start, const char* separator) {
    return signed_decimal(start, separator);
}

// Taxi epoch milliseconds typically have 13 ASCII digits. Treat other
// lengths or a signed timestamp with the same checked scalar parser.
__attribute__((target("ssse3")))
std::int64_t decimal_13(const char* start) {
    const __m128i active_digits = _mm_setr_epi8(
            -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0);
    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(start));
    const __m128i digits = _mm_and_si128(_mm_sub_epi8(bytes, _mm_set1_epi8('0')), active_digits);
    const __m128i valid = _mm_cmpeq_epi8(digits, _mm_min_epu8(digits, _mm_set1_epi8(9)));
    if (_mm_movemask_epi8(valid) != 0xffff) {
        return signed_decimal(start, start + 13);
    }
    const __m128i pairs = _mm_maddubs_epi16(digits, _mm_set1_epi16(0x010a));
    const __m128i groups = _mm_madd_epi16(pairs, _mm_set1_epi32(0x00010064));
    const auto first = _mm_cvtsi128_si32(groups);
    const auto second = _mm_cvtsi128_si32(_mm_srli_si128(groups, 4));
    const auto third = _mm_cvtsi128_si32(_mm_srli_si128(groups, 8));
    const auto fourth = _mm_cvtsi128_si32(_mm_srli_si128(groups, 12));
    return static_cast<std::int64_t>(first) * 1'000'000'000 + second * 100'000 +
           third * 10 + fourth / 1'000;
}

std::int64_t window_start(std::int64_t time) {
    auto remainder = time % window_ms;
    if (remainder < 0) {
        remainder += window_ms;
    }
    if (time < std::numeric_limits<std::int64_t>::min() + remainder) {
        throw std::runtime_error("Pickup timestamp is outside the window range");
    }
    return time - remainder;
}

void emit_window(std::vector<jlong>& output, std::int64_t window,
                 const std::array<Totals, zone_count + 1>& totals) {
    for (int zone = 1; zone <= zone_count; ++zone) {
        const Totals& group = totals[zone];
        if (group.count != 0) {
            output.push_back(window);
            output.push_back(zone);
            output.push_back(group.count);
            output.push_back(group.fare);
        }
    }
}

template <bool vectorized>
std::vector<jlong> aggregate_csv(const char* input, std::size_t length) {
    const char* const end = input + length;
    const char* row = input;
    using Separators = std::conditional_t<vectorized, VectorSeparators, ScalarSeparators>;
    Separators separators(input, end);
    std::array<Totals, zone_count + 1> totals{};
    std::vector<jlong> output;
    std::int64_t window = 0;
    bool first_row = true;
    while (row != end) {
        const char* first = separators.next();
        const char* second = separators.next();
        const char* newline = separators.next();
        if (first == end || *first != ',' || second == end || *second != ',' ||
            (newline != end && *newline != '\n')) {
            throw std::runtime_error("Expected three CSV fields per row");
        }
        const char* fare_end = newline - (newline > second + 1 && newline[-1] == '\r');
        const auto time = vectorized && first - row == 13 && end - row >= 16
                ? decimal_13(row)
                : scalar_timestamp(row, first);
        const auto zone = signed_decimal(first + 1, second);
        const auto fare = signed_decimal(second + 1, fare_end);
        if (zone < 1 || zone > zone_count) {
            throw std::runtime_error("Pickup zone is outside the prepared TLC range");
        }

        // Most rows are in the active window. Recompute the boundary only
        // when it changes, and use subtraction to avoid an upper-bound overflow.
        if (first_row || time < window ||
            static_cast<std::uint64_t>(time) - static_cast<std::uint64_t>(window) >= window_ms) {
            const auto next_window = window_start(time);
            if (!first_row) {
                if (next_window < window) {
                    throw std::runtime_error("Window subtotals require time-ordered CSV shards");
                }
                emit_window(output, window, totals);
                totals.fill({});
            }
            window = next_window;
            first_row = false;
        }
        Totals& group = totals[zone];
        if (__builtin_add_overflow(group.fare, fare, &group.fare)) {
            throw std::runtime_error("Window fare total exceeds the signed long range");
        }
        ++group.count;
        row = newline == end ? end : newline + 1;
    }
    emit_window(output, window, totals);
    return output;
}

class ByteArrayView {
public:
    ByteArrayView(JNIEnv* env, jbyteArray array)
        : env(env), array(array), bytes(env->GetByteArrayElements(array, nullptr)) {}
    ByteArrayView(const ByteArrayView&) = delete;
    ByteArrayView& operator=(const ByteArrayView&) = delete;

    ~ByteArrayView() {
        if (bytes != nullptr) {
            env->ReleaseByteArrayElements(array, bytes, JNI_ABORT);
        }
    }

    const char* data() const {
        return reinterpret_cast<const char*>(bytes);
    }

private:
    JNIEnv* const env;
    const jbyteArray array;
    jbyte* const bytes;
};

} // namespace

extern "C" JNIEXPORT jlongArray JNICALL Java_TaxiSimd_aggregate(
        JNIEnv* env, jclass, jbyteArray csv, jboolean vectorized) {
    try {
        if (csv == nullptr) {
            throw std::runtime_error("Expected normalized taxi CSV bytes");
        }
        const jsize length = env->GetArrayLength(csv);
        if (length == 0) {
            return env->NewLongArray(0);
        }
        if (vectorized && !(__builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("ssse3"))) {
            throw std::runtime_error("The SIMD reader requires AVX-512BW and SSSE3");
        }

        std::vector<jlong> rows;
        {
            const ByteArrayView input(env, csv);
            if (input.data() == nullptr) {
                return nullptr;
            }
            rows = vectorized ? aggregate_csv<true>(input.data(), length)
                              : aggregate_csv<false>(input.data(), length);
        }
        if (rows.size() > static_cast<std::size_t>(std::numeric_limits<jsize>::max())) {
            throw std::runtime_error("CSV subtotals exceed the Java array size limit");
        }
        const auto size = static_cast<jsize>(rows.size());
        jlongArray result = env->NewLongArray(size);
        if (result != nullptr && size != 0) {
            env->SetLongArrayRegion(result, 0, size, rows.data());
        }
        return result;
    } catch (const std::exception& error) {
        if (!env->ExceptionCheck()) {
            const jclass type = env->FindClass("java/io/IOException");
            if (type != nullptr) {
                env->ThrowNew(type, error.what());
            }
        }
        return nullptr;
    }
}
