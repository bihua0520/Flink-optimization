#!/usr/bin/env bash
set -euo pipefail

source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
workspace=${TAXI_WORKSPACE:-/home/bihua/flink-workspace}
port=${TAXI_PROFILE_PORT:-18081}
container=taxi-stage-profile
image=$(docker inspect --format '{{.Image}}' flink)
id=$(docker run --detach --rm --name "$container" --cpus 4 --memory 4g --memory-swap 4g \
    -p "127.0.0.1:$port:8081" \
    --mount "type=bind,source=$workspace,target=/opt/flink/workspace" \
    --mount "type=bind,source=$workspace/experiment/build/taxi-simd-bridge.jar,target=/opt/flink/lib/taxi-simd-bridge.jar,readonly" \
    --env TAXI_SIMD_LIBRARY=/opt/flink/workspace/experiment/build/libtaxi_simd.so \
    --env JDK_JAVA_OPTIONS=--add-modules=jdk.incubator.vector \
    --env 'FLINK_ENV_JAVA_OPTS_JM=-XX:+UseG1GC -XX:ActiveProcessorCount=4' \
    --env 'FLINK_ENV_JAVA_OPTS_TM=-XX:+UseG1GC -XX:ActiveProcessorCount=4 -XX:UseAVX=2 -Xlog:gc' \
    "$image")
trap 'docker stop --timeout 5 "$id" >/dev/null' EXIT

rest="http://127.0.0.1:$port"
for attempt in {1..25}; do
    if curl -fsS "$rest/overview" 2>/dev/null | python3 -c \
        'import json,sys; raw=sys.stdin.read(); sys.exit(not raw or json.loads(raw)["slots-total"] < 4)'; then
        python3 -B "$source_dir/profile_flink_stages.py" --workspace "$workspace" \
            --rest "$rest" --container "$container" "$@"
        exit
    fi
    sleep 1
done
docker logs --tail 50 "$container" >&2
exit 1
