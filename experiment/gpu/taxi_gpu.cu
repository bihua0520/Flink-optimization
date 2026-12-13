#include <cuda_runtime.h>
#include <jni.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int zone_count = 265;
constexpr int window_ms = 900000;
constexpr int max_windows = 31 * 24 * 4;
constexpr int bytes_per_thread = 64;
constexpr int threads_per_block = 256;
constexpr int concurrent_shards = 4;

struct Group {
    unsigned long long sum;
    int sum_high;
    unsigned int count;
};

__host__ __device__ bool parse_number(const char*& cursor, const char* end, long long& value) {
    if (cursor >= end) {
        return false;
    }
    const bool negative = *cursor == '-';
    if (negative || *cursor == '+') {
        ++cursor;
    }
    const char* digits = cursor;
    const unsigned long long limit = static_cast<unsigned long long>(LLONG_MAX) + negative;
    unsigned long long magnitude = 0;
    while (cursor < end) {
        const unsigned int digit = static_cast<unsigned int>(*cursor - '0');
        if (digit > 9) {
            break;
        }
        if (magnitude > limit / 10 || (magnitude == limit / 10 && digit > limit % 10)) {
            return false;
        }
        magnitude = magnitude * 10 + digit;
        ++cursor;
    }
    if (cursor == digits) {
        return false;
    }
    if (negative) {
        value = magnitude == limit ? LLONG_MIN : -static_cast<long long>(magnitude);
    } else {
        value = static_cast<long long>(magnitude);
    }
    return true;
}

__host__ __device__ long long window_number(long long timestamp) {
    const long long quotient = timestamp / window_ms;
    return quotient - (timestamp % window_ms < 0);
}

__device__ bool parse_row(const char*& cursor, const char* end, long long& timestamp,
                          int& zone, long long& fare) {
    long long parsed_zone;
    if (!parse_number(cursor, end, timestamp) || cursor == end || *cursor++ != ',' ||
        !parse_number(cursor, end, parsed_zone) || parsed_zone < 1 || parsed_zone > zone_count ||
        cursor == end || *cursor++ != ',' || !parse_number(cursor, end, fare)) {
        return false;
    }
    if (cursor != end && *cursor == '\r') {
        ++cursor;
    }
    if (cursor != end && *cursor++ != '\n') {
        return false;
    }
    zone = static_cast<int>(parsed_zone);
    return true;
}

__device__ void add_fare(Group& group, long long fare) {
    const auto amount = static_cast<unsigned long long>(fare);
    const auto before = atomicAdd(&group.sum, amount);
    const int high_delta = (before > ULLONG_MAX - amount) - (fare < 0);
    // Keep an extra word to detect fare overflow after parallel additions.
    if (high_delta != 0) {
        atomicAdd(&group.sum_high, high_delta);
    }
    atomicAdd(&group.count, 1U);
}

__global__ void aggregate_csv(const char* input, int length, long long first_window,
                              int windows, Group* groups) {
    const size_t thread = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t chunk_start = thread * bytes_per_thread;
    if (chunk_start >= static_cast<size_t>(length)) {
        return;
    }
    const char* end = input + length;
    const char* cursor = input + chunk_start;
    const char* chunk_end = cursor + min(length - static_cast<int>(chunk_start), bytes_per_thread);
    // Each thread owns the rows starting in its byte interval. A row is
    // parsed in full by its owner even when it crosses an interval boundary.
    while (cursor < chunk_end && cursor != input && cursor[-1] != '\n') {
        ++cursor;
    }
    while (cursor < chunk_end) {
        const char* row = cursor;
        long long timestamp;
        long long fare;
        int zone;
        if (!parse_row(cursor, end, timestamp, zone, fare)) {
            atomicCAS(&groups[0].count, 0U, static_cast<unsigned int>(row - input) + 1U);
            return;
        }
        const long long relative_window = window_number(timestamp) - first_window;
        if (relative_window < 0 || relative_window >= windows) {
            atomicCAS(&groups[0].count, 0U, static_cast<unsigned int>(row - input) + 1U);
            return;
        }
        const size_t group_index = static_cast<size_t>(relative_window) * zone_count + zone;
        add_fare(groups[group_index], fare);
    }
}

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

void throw_io(JNIEnv* env, const char* message) {
    if (!env->ExceptionCheck()) {
        jclass exception = env->FindClass("java/io/IOException");
        if (exception != nullptr) {
            env->ThrowNew(exception, message);
        }
    }
}

struct Buffers {
    char* host_input = nullptr;
    char* device_input = nullptr;
    Group* host_groups = nullptr;
    Group* device_groups = nullptr;
    size_t input_capacity = 0;
    size_t group_capacity = 0;

    void release() {
        if (device_input != nullptr) {
            cudaFree(device_input);
            cudaFreeHost(host_input);
            device_input = nullptr;
            host_input = nullptr;
            input_capacity = 0;
        }
        if (device_groups != nullptr) {
            cudaFree(device_groups);
            cudaFreeHost(host_groups);
            device_groups = nullptr;
            host_groups = nullptr;
            group_capacity = 0;
        }
    }
};

struct TemporaryBuffers : Buffers {
    ~TemporaryBuffers() { release(); }
};

struct Workspace {
    cudaStream_t stream = nullptr;
    Buffers buffers;
    std::array<cudaEvent_t, 5> timing_events{};
    bool busy = false;
};

std::mutex workspace_mutex;
std::condition_variable workspace_available;
std::array<Workspace, concurrent_shards> workspaces;

class WorkspaceLease {
public:
    WorkspaceLease() {
        std::unique_lock<std::mutex> lock(workspace_mutex);
        workspace_available.wait(lock, [this] {
            auto available = std::find_if(workspaces.begin(), workspaces.end(),
                                          [](const Workspace& item) { return !item.busy; });
            if (available == workspaces.end()) {
                return false;
            }
            workspace = &*available;
            return true;
        });
        workspace->busy = true;
    }

    WorkspaceLease(const WorkspaceLease&) = delete;
    WorkspaceLease& operator=(const WorkspaceLease&) = delete;

    ~WorkspaceLease() {
        if (operations_pending) {
            cudaStreamSynchronize(workspace->stream);
        }
        {
            std::lock_guard<std::mutex> lock(workspace_mutex);
            workspace->busy = false;
        }
        workspace_available.notify_one();
    }

    Workspace* workspace = nullptr;
    bool operations_pending = false;
};

template <typename Item>
void reserve_buffers(Item*& host, Item*& device, size_t& capacity, size_t count) {
    if (capacity >= count) {
        return;
    }
    // Round capacity to MiB so near-equal shards can reuse the same storage
    // when a later invocation is served by a different workspace.
    constexpr size_t mib = 1024 * 1024;
    const size_t bytes = ((count * sizeof(Item) + mib - 1) / mib) * mib;
    Item* new_host = nullptr;
    Item* new_device = nullptr;
    check(cudaMallocHost(reinterpret_cast<void**>(&new_host), bytes), "Allocate pinned host buffer");
    const cudaError_t allocated = cudaMalloc(reinterpret_cast<void**>(&new_device), bytes);
    if (allocated != cudaSuccess) {
        cudaFreeHost(new_host);
        check(allocated, "Allocate device buffer");
    }
    if (device != nullptr) {
        cudaFree(device);
        cudaFreeHost(host);
    }
    host = new_host;
    device = new_device;
    capacity = bytes / sizeof(Item);
}

long long read_window(const char* cursor, const char* end) {
    long long timestamp;
    if (!parse_number(cursor, end, timestamp) || cursor == end || *cursor != ',') {
        throw std::runtime_error("Expected a pickup timestamp followed by a comma");
    }
    const long long window = window_number(timestamp);
    if (window < LLONG_MIN / window_ms) {
        throw std::runtime_error("Pickup timestamp is outside the window range");
    }
    return window;
}

int find_windows(const char* input, int length, long long& first_window) {
    const char* end = input + length;
    const char* last_row = end;
    if (last_row[-1] == '\n') {
        --last_row;
    }
    while (last_row != input && last_row[-1] != '\n') {
        --last_row;
    }
    first_window = read_window(input, end);
    const long long windows = read_window(last_row, end) - first_window + 1;
    if (windows < 1 || windows > max_windows) {
        throw std::runtime_error("GPU CSV shard must be time-ordered and span at most 31 days");
    }
    return static_cast<int>(windows);
}

jlongArray make_output(JNIEnv* env, const Group* groups, size_t cells, long long first_window) {
    if (groups[0].count != 0) {
        throw std::runtime_error("Invalid normalized taxi CSV row at byte " +
                                 std::to_string(groups[0].count - 1));
    }
    std::vector<jlong> output;
    output.reserve(cells * 4);
    for (size_t cell = 0; cell < cells; ++cell) {
        const Group& group = groups[cell + 1];
        if (group.count == 0) {
            continue;
        }
        const bool negative = group.sum > static_cast<unsigned long long>(LLONG_MAX);
        if (group.sum_high != (negative ? -1 : 0)) {
            throw std::runtime_error("Window fare total exceeds the signed long range");
        }
        jlong fare;
        static_assert(sizeof(fare) == sizeof(group.sum));
        std::memcpy(&fare, &group.sum, sizeof(fare));
        output.push_back((first_window + static_cast<long long>(cell / zone_count)) * window_ms);
        output.push_back(static_cast<jlong>(cell % zone_count) + 1);
        output.push_back(group.count);
        output.push_back(fare);
    }
    const jsize output_size = static_cast<jsize>(output.size());
    jlongArray array = env->NewLongArray(output_size);
    if (array != nullptr && output_size != 0) {
        env->SetLongArrayRegion(array, 0, output_size, output.data());
    }
    return array;
}

bool profiling_enabled() {
    static const char* const flag = std::getenv("TAXI_GPU_PROFILE");
    return flag != nullptr && std::strcmp(flag, "1") == 0;
}

bool reuse_buffers() {
    const char* const path = std::getenv("TAXI_GPU_PROFILE_MODE_FILE");
    if (path == nullptr) {
        return true;
    }
    std::ifstream mode_file(path);
    std::string mode;
    mode_file >> mode;
    if (mode == "reuse") {
        return true;
    }
    if (mode == "allocate") {
        return false;
    }
    throw std::runtime_error("CUDA profile mode file must contain reuse or allocate");
}

using Clock = std::chrono::steady_clock;

double host_ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

float event_ms(const std::array<cudaEvent_t, 5>& events, size_t stage) {
    float elapsed;
    check(cudaEventElapsedTime(&elapsed, events[stage], events[stage + 1]), "Measure CUDA stage time");
    return elapsed;
}

void record_event(Workspace& workspace, size_t index) {
    check(cudaEventRecord(workspace.timing_events[index], workspace.stream), "Record CUDA stage event");
}

} // namespace

extern "C" JNIEXPORT void JNICALL Java_TaxiGpu_initialize(JNIEnv* env, jclass) {
    try {
        check(cudaSetDevice(0), "Initialize CUDA primary context");
    } catch (const std::exception& error) {
        throw_io(env, error.what());
    }
}

extern "C" JNIEXPORT jlongArray JNICALL Java_TaxiGpu_aggregate(JNIEnv* env, jclass, jbyteArray csv) {
    if (csv == nullptr) {
        throw_io(env, "Expected normalized taxi CSV bytes");
        return nullptr;
    }
    const int length = env->GetArrayLength(csv);
    if (length == 0) {
        return env->NewLongArray(0);
    }
    try {
        const bool profiling = profiling_enabled();
        const bool reuse = !profiling || reuse_buffers();
        const auto timestamp = [profiling] {
            return profiling ? Clock::now() : Clock::time_point{};
        };
        const auto call_start = timestamp();
        // The lease synchronizes any outstanding GPU work before these
        // buffers are destroyed on an exceptional exit.
        TemporaryBuffers scratch;
        check(cudaSetDevice(0), "Select CUDA device");
        WorkspaceLease lease;
        Workspace& slot = *lease.workspace;
        const auto acquired = timestamp();
        if (slot.stream == nullptr) {
            check(cudaStreamCreateWithFlags(&slot.stream, cudaStreamNonBlocking), "Create CUDA stream");
        }
        if (profiling) {
            for (auto& event : slot.timing_events) {
                if (event == nullptr) {
                    check(cudaEventCreate(&event), "Create CUDA stage event");
                }
            }
        }
        Buffers& buffers = reuse ? slot.buffers : scratch;
        const auto input_allocation_start = timestamp();
        const bool allocated_input = buffers.input_capacity < static_cast<size_t>(length);
        reserve_buffers(buffers.host_input, buffers.device_input, buffers.input_capacity, length);
        const auto input_allocation_done = timestamp();
        env->GetByteArrayRegion(csv, 0, length, reinterpret_cast<jbyte*>(buffers.host_input));
        if (env->ExceptionCheck()) {
            return nullptr;
        }
        const auto jni_copy_done = timestamp();
        long long first_window;
        const int windows = find_windows(buffers.host_input, length, first_window);
        const size_t cells = static_cast<size_t>(windows) * zone_count;
        const auto group_allocation_start = timestamp();
        const bool allocated_groups = buffers.group_capacity < cells + 1;
        reserve_buffers(buffers.host_groups, buffers.device_groups, buffers.group_capacity, cells + 1);
        const size_t group_bytes = (cells + 1) * sizeof(Group);
        const auto device_start = timestamp();
        if (profiling) {
            record_event(slot, 0);
            lease.operations_pending = true;
        }
        check(cudaMemcpyAsync(buffers.device_input, buffers.host_input, length, cudaMemcpyHostToDevice, slot.stream),
              "Copy CSV to CUDA device");
        lease.operations_pending = true;
        if (profiling) {
            record_event(slot, 1);
        }
        check(cudaMemsetAsync(buffers.device_groups, 0, group_bytes, slot.stream), "Clear CUDA aggregation state");
        if (profiling) {
            record_event(slot, 2);
        }
        constexpr int bytes_per_block = bytes_per_thread * threads_per_block;
        const int blocks = (length - 1) / bytes_per_block + 1;
        aggregate_csv<<<blocks, threads_per_block, 0, slot.stream>>>(
                buffers.device_input, length, first_window, windows, buffers.device_groups);
        check(cudaGetLastError(), "Launch CUDA CSV aggregation");
        if (profiling) {
            record_event(slot, 3);
        }
        check(cudaMemcpyAsync(buffers.host_groups, buffers.device_groups, group_bytes, cudaMemcpyDeviceToHost, slot.stream),
              "Copy CUDA aggregation result");
        if (profiling) {
            record_event(slot, 4);
        }
        check(cudaStreamSynchronize(slot.stream), "Wait for CUDA CSV aggregation");
        lease.operations_pending = false;
        const auto device_done = timestamp();
        jlongArray output = make_output(env, buffers.host_groups, cells, first_window);
        if (profiling && output != nullptr && !env->ExceptionCheck()) {
            const auto packing_done = timestamp();
            if (!reuse) {
                scratch.release();
            }
            const auto call_done = timestamp();
            const auto& events = slot.timing_events;
            const float upload = event_ms(events, 0);
            const float clear = event_ms(events, 1);
            const float kernel = event_ms(events, 2);
            const float download = event_ms(events, 3);
            std::fprintf(stderr,
                         "TAXI_GPU_PROFILE %s,%d,%zu,%d,%d,%d,%d"
                         ",%.6f,%.6f,%.6f,%.6f"
                         ",%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                         reuse ? "reuse" : "allocate", length, group_bytes, windows, env->GetArrayLength(output) / 4,
                         allocated_input, allocated_groups, upload, clear, kernel, download,
                         host_ms(call_start, acquired), host_ms(acquired, input_allocation_start),
                         host_ms(input_allocation_start, input_allocation_done)
                             + host_ms(group_allocation_start, device_start),
                         host_ms(input_allocation_done, jni_copy_done), host_ms(jni_copy_done, group_allocation_start),
                         host_ms(device_start, device_done), host_ms(device_done, packing_done),
                         host_ms(packing_done, call_done), host_ms(call_start, call_done));
            std::fflush(stderr);
        }
        return output;
    } catch (const std::exception& error) {
        throw_io(env, error.what());
        return nullptr;
    }
}

extern "C" JNIEXPORT void JNICALL JNI_OnUnload(JavaVM*, void*) {
    if (cudaSetDevice(0) != cudaSuccess) {
        return;
    }
    for (Workspace& slot : workspaces) {
        for (auto event : slot.timing_events) {
            if (event != nullptr) {
                cudaEventDestroy(event);
            }
        }
        if (slot.stream != nullptr) {
            cudaStreamDestroy(slot.stream);
        }
        slot.buffers.release();
    }
}
