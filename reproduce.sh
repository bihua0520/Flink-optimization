#!/usr/bin/env bash
set -Eeuo pipefail

usage() {
    cat <<'HELP'
Usage: bash reproduce.sh [--cpu-only] [--smoke] [--output-root DIR]

Default: full reported CPU, CUDA and SIMD experiments and Z3 checks.
--cpu-only    Run CPU experiments and Z3 without CUDA.
--smoke       Exercise each selected path with fewer repetitions, using full input.
--output-root Select the parent of a new run directory (default: ~/flink-taxi-runs).
HELP
}

package_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
experiment="$package_dir/experiment"
mode=full
smoke=0
output_root=${TAXI_OUTPUT_ROOT:-"$HOME/flink-taxi-runs"}
while (($#)); do
    case "$1" in
        --cpu-only) mode=cpu; shift ;;
        --smoke) smoke=1; shift ;;
        --output-root)
            [[ $# -ge 2 && -n $2 ]] || { usage >&2; exit 2; }
            output_root=$2; shift 2 ;;
        -h|--help) usage; exit ;;
        *) usage >&2; exit 2 ;;
    esac
done

say() { printf '\n[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
fail() { printf '%s\n' "$*" >&2; exit 1; }

for command in docker python3 curl; do
    command -v "$command" >/dev/null || fail "Missing prerequisite: $command"
done
[[ $(uname -sm) == 'Linux x86_64' ]] || fail 'Run in x86-64 Linux or WSL2 Ubuntu.'
python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' || fail 'Python 3.10 or newer is required.'
cgroup_version=$(docker info --format '{{.CgroupVersion}}') || fail 'Start Docker and enable WSL integration.'
[[ $cgroup_version == 2 ]] || fail 'The CPU quota experiments require Docker with cgroup v2.'
grep -qw avx2 /proc/cpuinfo || fail 'The Java scanner comparison requires AVX2.'
native=0
if grep -qw avx512f /proc/cpuinfo && grep -qw avx512bw /proc/cpuinfo; then native=1; fi
if [[ $mode == full && $native == 0 ]]; then
    fail 'Full reproduction requires AVX-512F/BW. Use --cpu-only for the AVX2 and software experiments.'
fi

mkdir -p -- "$output_root"
output_root=$(cd -- "$output_root" && pwd)
export TAXI_WORKSPACE
TAXI_WORKSPACE=$(mktemp -d "$output_root/$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
chmod 755 "$TAXI_WORKSPACE"
export TAXI_CONTAINER_PREFIX="taxi-$(basename "$TAXI_WORKSPACE" | tr '[:upper:]' '[:lower:]')"
if [[ -z ${TAXI_FLINK_IMAGE:-} ]] && docker image inspect flink-env:latest >/dev/null 2>&1; then
    known_image=$(docker image inspect --format '{{.Id}}' flink-env:latest)
    if [[ $known_image == 'sha256:bc50eee03c2e3368c891203cff405a5a511de413a6ab4d0cd60906c5e4514d1d' ]]; then
        TAXI_FLINK_IMAGE=flink-env:latest
    fi
fi
export TAXI_FLINK_IMAGE=${TAXI_FLINK_IMAGE:-flink-experiment:local}
export TAXI_FLINK_USER=9999:9999
data="$TAXI_WORKSPACE/experiment/data"
results="$TAXI_WORKSPACE/results"
mkdir -p "$data" "$results/formal"
active_container=''

stop_flink() {
    if [[ -n $active_container ]]; then
        docker stop --timeout 10 "$active_container" >/dev/null || true
        active_container=''
    fi
}

on_exit() {
    status=$?
    if ((status != 0)) && [[ -n $active_container ]]; then
        docker logs "$active_container" > "$results/container-error.log" 2>&1 || true
    fi
    stop_flink
    if ((status != 0)); then printf '\nRun failed. See %s/run.log\n' "$results" >&2; fi
}
trap on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
exec > >(tee -a "$results/run.log") 2>&1
say "Run directory: $TAXI_WORKSPACE"

if ! docker image inspect "$TAXI_FLINK_IMAGE" >/dev/null 2>&1; then
    say 'Build Flink 1.20.6 runtime image'
    docker build --tag "$TAXI_FLINK_IMAGE" --file "$package_dir/Dockerfile" "$package_dir"
fi
if [[ $mode == full ]]; then
    docker run --rm --gpus all --entrypoint nvidia-smi "$TAXI_FLINK_IMAGE" \
        --query-gpu=name,driver_version --format=csv,noheader | tee "$results/gpu.txt"
fi

python_image=${TAXI_PYTHON_IMAGE:-flink-taxi-verify:duckdb1.4.4-z3.4.13.3}
host_python=0
python_cache=${XDG_CACHE_HOME:-"$HOME/.cache"}/flink-taxi-reproduction/python
python_ready() {
    "$@" -B -c 'import duckdb,z3; assert duckdb.__version__ == "1.4.4" and z3.get_version_string() == "4.13.3"' 2>/dev/null
}
python_runner=(python3)
if python_ready "${python_runner[@]}"; then
    host_python=1
elif [[ -d $python_cache ]]; then
    cached_runner=(env "PYTHONPATH=$python_cache/site" "Z3_LIBRARY_PATH=$python_cache/lib" python3)
    if python_ready "${cached_runner[@]}"; then
        host_python=1
        python_runner=("${cached_runner[@]}")
    fi
fi
if ((host_python)); then
    say 'Use local DuckDB 1.4.4 and Z3 4.13.3'
elif ! docker image inspect "$python_image" >/dev/null 2>&1; then
    say 'Build DuckDB and Z3 environment'
    docker build --tag "$python_image" --file "$experiment/Dockerfile.python" "$experiment"
fi

verify_python() {
    if ((host_python)); then
        local -a resolved=()
        local arg
        for arg in "$@"; do
            case "$arg" in
                /src/*) resolved+=("$experiment/${arg#/src/}") ;;
                /data) resolved+=("$data") ;;
                *) resolved+=("$arg") ;;
            esac
        done
        "${python_runner[@]}" -B "${resolved[@]}"
        return
    fi
    docker run --rm --network none --user "$(id -u):$(id -g)" \
        --mount "type=bind,source=$experiment,target=/src,readonly" \
        --mount "type=bind,source=$data,target=/data" "$python_image" "$@"
}

say 'Regenerate and verify replay inputs'
verify_python /src/prepare_data.py --input /src/data/yellow_tripdata_2024-01.parquet --out-dir /data \
    > "$results/prepared-data.json"
python3 -B "$experiment/verify_reproduction.py" data --reference "$experiment/data" --data "$data"

say 'Build the Java, C++ and selected CUDA artifacts'
bash "$experiment/build_all.sh" "$mode"

start_flink() {
    local variant=$1 cpus=$2 vector_option=$3
    shift 3
    local container="$TAXI_CONTAINER_PREFIX-$variant"
    active_container=$(docker run --detach --rm --name "$container" --cpus "$cpus" \
        --memory 4g --memory-swap 4g --publish 127.0.0.1::8081 \
        --mount "type=bind,source=$TAXI_WORKSPACE,target=/opt/flink/workspace" \
        --env 'JDK_JAVA_OPTIONS=--add-modules=jdk.incubator.vector' \
        --env 'FLINK_ENV_JAVA_OPTS_JM=-XX:+UseG1GC -XX:ActiveProcessorCount=4' \
        --env "FLINK_ENV_JAVA_OPTS_TM=-XX:+UseG1GC -XX:ActiveProcessorCount=4 -Xlog:gc $vector_option" \
        "$@" "$TAXI_FLINK_IMAGE")
    local published
    published=$(docker port "$active_container" 8081/tcp)
    rest="http://$published"
    for attempt in {1..45}; do
        if curl -fsS "$rest/overview" 2>/dev/null | python3 -c \
            'import json,sys; raw=sys.stdin.read(); sys.exit(not raw or json.loads(raw)["slots-total"] < 4)'; then
            return
        fi
        sleep 1
    done
    fail "Flink TaskManager did not register in $container"
}

if ((smoke)); then
    scaling=(--warmups 0 --repeats 1)
    java=(--warmups 0 --repeats 1)
    hardware=(--warmups 0 --repeats 1)
    stages=(--warmups 0 --repeats 1)
    native_stages=(--warmups 0 --repeats 2)
    gpu_stages=(--smoke)
    scan=(0 2)
    seeds=(20261213)
else
    scaling=(--warmups 1 --repeats 10)
    java=(--warmups 5 --repeats 12)
    hardware=(--warmups 5 --repeats 20)
    stages=(--warmups 2 --repeats 7)
    native_stages=(--warmups 5 --repeats 30)
    gpu_stages=(--warmups 3 --repeats 12)
    scan=(8 15)
    seeds=(20261213 20261214)
fi

say 'Run buffered, incremental, and combined modes at two CPU quotas'
start_flink scaling 2 ''
python3 -B "$experiment/run_scaling_benchmark.py" "${scaling[@]}"
stop_flink

say 'Check the four shards and run 39 Z3 proof obligations'
verify_python /src/formal/check_input.py --data-dir /data > "$results/formal/input-results.json"
{
    verify_python -c 'import z3; print("Z3 " + z3.get_version_string())'
    for check in aggregation cuda simd; do
        verify_python "/src/formal/verify_$check.py"
    done
} | tee "$results/formal/proof-results.txt"

say 'Measure the Java scanner in memory and inside Flink'
start_flink simd 4 '-XX:UseAVX=2'
mkdir -p "$results/java-scan"
docker exec --user "$TAXI_FLINK_USER" "$active_container" java -XX:UseAVX=2 \
    -cp /opt/flink/workspace/experiment/build/taxi-window-simd.jar TaxiCsvScanBenchmark \
    /opt/flink/workspace/experiment/data/full.csv 2964606 "${scan[@]}" \
    > "$results/java-scan/scanner-trial.csv"
python3 -B "$experiment/run_simd_benchmark.py" "${java[@]}"
stop_flink

if ((native)); then
    simd_mount=(--mount "type=bind,source=$TAXI_WORKSPACE/experiment/build/taxi-simd-bridge.jar,target=/opt/flink/lib/taxi-simd-bridge.jar,readonly"
                --env TAXI_SIMD_LIBRARY=/opt/flink/workspace/experiment/build/libtaxi_simd.so)
    say 'Measure native scalar and AVX-512 with matched Flink jobs'
    for seed in "${seeds[@]}"; do
        start_flink avx512 4 '' "${simd_mount[@]}"
        python3 -B "$experiment/run_gpu_benchmark.py" --comparison avx512 --seed "$seed" "${hardware[@]}"
        stop_flink
    done
    say 'Measure standalone native SIMD stages'
    native_cpu=$(python3 -c 'import os; cpus=os.sched_getaffinity(0); print(2 if 2 in cpus else min(cpus))')
    python3 -B "$experiment/profile_simd.py" --cpu "$native_cpu" --out-dir "$results/taxi-avx512/stage-profile" \
        "${native_stages[@]}"
else
    say 'AVX-512 unavailable. CPU-only run will include the Java AVX2 and software results.'
fi

if [[ $mode == full ]]; then
    gpu_mount=(--mount "type=bind,source=$TAXI_WORKSPACE/experiment/build/taxi-gpu-bridge.jar,target=/opt/flink/lib/taxi-gpu-bridge.jar,readonly"
               --env TAXI_GPU_LIBRARY=/opt/flink/workspace/experiment/build/libtaxi_gpu.so)
    say 'Measure matched Java scalar and CUDA Flink jobs'
    for seed in "${seeds[@]}"; do
        start_flink gpu 4 '' --gpus all "${gpu_mount[@]}"
        python3 -B "$experiment/run_gpu_benchmark.py" --seed "$seed" "${hardware[@]}"
        stop_flink
    done
    say 'Measure CUDA buffer reuse and device stages'
    python3 -B "$experiment/profile_gpu.py" "${gpu_stages[@]}"
fi

say 'Collect and verify Flink operator metrics'
stage_modes=(buffered incremental combined java-scalar java-avx2)
stage_mount=()
stage_jar=experiment/build/taxi-window-scaling.jar
if ((native)); then
    stage_modes+=(native-scalar avx512)
    stage_mount=("${simd_mount[@]}")
    stage_jar=experiment/build/taxi-window-avx512.jar
fi
start_flink stage-profile 4 '-XX:UseAVX=2' "${stage_mount[@]}"
python3 -B "$experiment/profile_flink_stages.py" --rest "$rest" --jar "$stage_jar" \
    --modes "${stage_modes[@]}" --output "$results/taxi-flink-stages/summary.json" "${stages[@]}"
stop_flink

say 'Verify the run inventory'
python3 -B "$experiment/verify_reproduction.py" run --results "$results" --mode "$mode" \
    --native "$native" --smoke "$smoke"
say "Reproduction complete: $results/reproduction.json"
