#!/usr/bin/env bash
set -euo pipefail

source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
workspace=/home/bihua/flink-workspace
build="$workspace/experiment/build"
image=$(docker inspect --format '{{.Image}}' flink)
container=$(docker run --detach --rm --pull never --name taxi-bench-avx512 \
    --cpus 4 --memory 4g --memory-swap 4g \
    --mount "type=bind,source=$workspace,target=/opt/flink/workspace" \
    --mount "type=bind,source=$build/taxi-simd-bridge.jar,target=/opt/flink/lib/taxi-simd-bridge.jar,readonly" \
    --env "TAXI_SIMD_LIBRARY=/opt/flink/workspace/experiment/build/libtaxi_simd.so" \
    --env "JDK_JAVA_OPTIONS=--add-modules=jdk.incubator.vector" \
    --env "FLINK_ENV_JAVA_OPTS_JM=-XX:+UseG1GC -XX:ActiveProcessorCount=4" \
    --env "FLINK_ENV_JAVA_OPTS_TM=-XX:+UseG1GC -XX:ActiveProcessorCount=4 -Xlog:gc" "$image")
trap 'docker stop --timeout 10 "$container" >/dev/null' EXIT

for attempt in {1..20}; do
    if docker exec --user 9999:9999 "$container" /opt/flink/bin/flink list --running >/dev/null 2>&1; then
        python3 -B "$source_dir/run_gpu_benchmark.py" --comparison avx512 "$@"
        exit
    fi
    sleep 1
done
docker logs --tail 50 "$container" >&2
exit 1
