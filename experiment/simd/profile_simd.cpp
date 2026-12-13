// Reuse the production scanner and preaggregation directly in this standalone benchmark.
#include "taxi_simd.cpp"

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <utility>

namespace {

using Clock = std::chrono::steady_clock;

struct TimestampSpan {
    std::uint32_t row;
    std::uint32_t comma;
};

struct Shard {
    std::vector<char> bytes;
    std::vector<TimestampSpan> timestamps;
};

using Shards = std::array<Shard, 4>;
using Subtotals = std::array<std::vector<jlong>, 4>;

enum class Stage { delimiters, timestamps, preaggregation };

Shard load_shard(const std::string& path, std::size_t& delimiters, std::size_t& vector_timestamps) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const auto length = input.tellg();
    if (length <= 0 || length > std::numeric_limits<jsize>::max()) {
        throw std::runtime_error("Expected a nonempty JNI-sized CSV shard: " + path);
    }
    Shard shard;
    shard.bytes.resize(static_cast<std::size_t>(length));
    input.seekg(0);
    if (!input.read(shard.bytes.data(), length)) {
        throw std::runtime_error("Cannot read CSV shard: " + path);
    }
    const char* const begin = shard.bytes.data();
    const char* const end = begin + length;
    ScalarSeparators scalar(begin, end);
    VectorSeparators vector(begin, end);
    const auto next = [&] {
        const char* separator = scalar.next();
        if (separator != vector.next()) {
            throw std::runtime_error("Delimiter position differs between scanners: " + path);
        }
        delimiters += separator != end;
        return separator;
    };
    for (const char* row = begin; row != end;) {
        const char* first = next();
        const char* second = next();
        const char* newline = next();
        if (first == end || *first != ',' || second == end || *second != ',' ||
            (newline != end && *newline != '\n')) {
            throw std::runtime_error("Expected three CSV fields per row: " + path);
        }
        if (first - row == 13 && end - row >= 16) {
            if (scalar_timestamp(row, first) != decimal_13(row)) {
                throw std::runtime_error("Timestamp differs between parsers: " + path);
            }
            ++vector_timestamps;
        }
        shard.timestamps.push_back({static_cast<std::uint32_t>(row - begin),
                                    static_cast<std::uint32_t>(first - begin)});
        row = newline == end ? end : newline + 1;
    }
    return shard;
}

template <bool vectorized>
std::uint64_t scan_delimiters(const Shards& shards) {
    std::uint64_t checksum = 0;
    for (const auto& shard : shards) {
        const char* const begin = shard.bytes.data();
        const char* const end = begin + shard.bytes.size();
        using Separators = std::conditional_t<vectorized, VectorSeparators, ScalarSeparators>;
        Separators separators(begin, end);
        for (const char* separator = separators.next(); separator != end; separator = separators.next()) {
            checksum += static_cast<std::uint64_t>(separator - begin);
        }
    }
    return checksum;
}

template <bool vectorized>
std::uint64_t parse_timestamps(const Shards& shards) {
    std::uint64_t checksum = 0;
    for (const auto& shard : shards) {
        const char* const begin = shard.bytes.data();
        const char* const end = begin + shard.bytes.size();
        for (TimestampSpan span : shard.timestamps) {
            const char* row = begin + span.row;
            const char* first = begin + span.comma;
            const auto time = vectorized && first - row == 13 && end - row >= 16
                    ? decimal_13(row)
                    : scalar_timestamp(row, first);
            checksum += static_cast<std::uint64_t>(time);
        }
    }
    return checksum;
}

template <bool vectorized>
Subtotals aggregate_shards(const Shards& shards) {
    Subtotals result;
    for (std::size_t i = 0; i < shards.size(); ++i) {
        const auto& bytes = shards[i].bytes;
        result[i] = aggregate_csv<vectorized>(bytes.data(), bytes.size());
    }
    return result;
}

std::uint64_t subtotal_checksum(const Subtotals& subtotals) {
    std::uint64_t checksum = 0;
    for (const auto& shard : subtotals) {
        for (const auto value : shard) {
            checksum = (checksum ^ static_cast<std::uint64_t>(value)) * 1099511628211ULL;
        }
    }
    return checksum;
}

const char* stage_name(Stage stage) {
    switch (stage) {
        case Stage::delimiters: return "delimiter_scan";
        case Stage::timestamps: return "timestamp_parse";
        case Stage::preaggregation: return "native_preaggregation";
    }
    throw std::logic_error("Unknown benchmark stage");
}

template <typename Result>
double checked_time(const Shards& shards, Result (*work)(const Shards&), const Result& expected) {
    const auto start = Clock::now();
    const auto result = work(shards);
    const auto end = Clock::now();
    if (result != expected) {
        throw std::runtime_error("Timed work produced different output");
    }
    return std::chrono::duration<double, std::milli>(end - start).count();
}

template <typename Result>
void print_pair(const Shards& shards, Stage stage, const char* phase, unsigned round,
                bool vector_first, Result (*scalar)(const Shards&), Result (*vector)(const Shards&),
                const Result& expected) {
    for (unsigned position = 1; position <= 2; ++position) {
        const bool vectorized = (position == 1) == vector_first;
        const double milliseconds = checked_time(shards, vectorized ? vector : scalar, expected);
        std::cout << phase << ',' << round << ',' << stage_name(stage) << ',' << position << ','
                  << (vectorized ? "simd" : "native-scalar") << ',' << milliseconds << '\n';
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 8) {
        std::cerr << "Usage: profile_simd WARMUPS REPEATS SEED SHARD1 SHARD2 SHARD3 SHARD4\n";
        return 2;
    }
    try {
        if (!(__builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("ssse3"))) {
            throw std::runtime_error("The profiling host requires AVX-512BW and SSSE3");
        }
        const auto warmups = static_cast<unsigned>(std::stoul(argv[1]));
        const auto repeats = static_cast<unsigned>(std::stoul(argv[2]));
        const auto seed = static_cast<std::uint32_t>(std::stoul(argv[3]));
        Shards shards;
        std::size_t rows = 0;
        std::size_t bytes = 0;
        std::size_t delimiters = 0;
        std::size_t vector_timestamps = 0;
        for (std::size_t i = 0; i < shards.size(); ++i) {
            shards[i] = load_shard(argv[4 + i], delimiters, vector_timestamps);
            rows += shards[i].timestamps.size();
            bytes += shards[i].bytes.size();
        }
        const auto delimiter_expected = scan_delimiters<false>(shards);
        const auto timestamp_expected = parse_timestamps<false>(shards);
        const auto aggregation_expected = aggregate_shards<false>(shards);
        std::size_t subtotal_rows = 0;
        for (const auto& shard : aggregation_expected) {
            subtotal_rows += shard.size() / 4;
        }
        std::cerr << "rows=" << rows << " bytes=" << bytes << " delimiters=" << delimiters
                  << " timestamp_fast_path_rows=" << vector_timestamps << " subtotal_rows=" << subtotal_rows
                  << " delimiter_checksum=" << delimiter_expected << " timestamp_checksum=" << timestamp_expected
                  << " subtotal_checksum=" << subtotal_checksum(aggregation_expected) << '\n';

        std::mt19937 order(seed);
        std::array<Stage, 3> stages{Stage::delimiters, Stage::timestamps, Stage::preaggregation};
        std::cout << "phase,round,stage,position_in_pair,scanner,elapsed_ms\n"
                  << std::fixed << std::setprecision(6);
        for (unsigned round = 0; round < warmups + repeats; ++round) {
            std::shuffle(stages.begin(), stages.end(), order);
            const char* phase = round < warmups ? "warmup" : "measured";
            const unsigned phase_round = round < warmups ? round + 1 : round + 1 - warmups;
            for (Stage stage : stages) {
                const bool vector_first = (order() & 1) != 0;
                switch (stage) {
                    case Stage::delimiters:
                        print_pair(shards, stage, phase, phase_round, vector_first,
                                   scan_delimiters<false>, scan_delimiters<true>, delimiter_expected);
                        break;
                    case Stage::timestamps:
                        print_pair(shards, stage, phase, phase_round, vector_first,
                                   parse_timestamps<false>, parse_timestamps<true>, timestamp_expected);
                        break;
                    case Stage::preaggregation:
                        print_pair(shards, stage, phase, phase_round, vector_first,
                                   aggregate_shards<false>, aggregate_shards<true>, aggregation_expected);
                        break;
                }
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
