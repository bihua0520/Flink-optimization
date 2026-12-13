#!/usr/bin/env bash
set -euo pipefail

mode=${1:-}
case "$mode" in
    cpu|full) ;;
    *) printf 'Usage: bash experiment/build_all.sh cpu|full\n' >&2; exit 2 ;;
esac

source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
package_dir=$(dirname -- "$source_dir")
workspace=${TAXI_WORKSPACE:-$package_dir}
build="$workspace/experiment/build"
mkdir -p -- "$build"
build=$(cd -- "$build" && pwd)

flink_image=${TAXI_FLINK_IMAGE:-flink-experiment:local}
native_image=${TAXI_NATIVE_IMAGE:-flink-experiment-native:local}
cuda_image=${TAXI_CUDA_IMAGE:-flink-experiment-cuda128}
jdk_image=eclipse-temurin:17-jdk-jammy
if docker image inspect flink-experiment-jdk17:latest >/dev/null 2>&1; then
    jdk_image=flink-experiment-jdk17:latest
fi

if ! docker image inspect "$flink_image" >/dev/null 2>&1; then
    docker build --tag "$flink_image" - < "$package_dir/Dockerfile"
fi
if [[ "$mode" == full ]] && ! docker image inspect "$cuda_image" >/dev/null 2>&1; then
    docker build --tag "$cuda_image" --target cuda --build-arg "JDK_IMAGE=$jdk_image" \
        --file "$source_dir/gpu/Toolchain.Dockerfile" "$source_dir/gpu"
fi
if ! docker image inspect "$native_image" >/dev/null 2>&1; then
    if docker image inspect "$cuda_image" >/dev/null 2>&1; then
        docker image tag "$cuda_image" "$native_image"
    else
        docker build --tag "$native_image" --target native --build-arg "JDK_IMAGE=$jdk_image" \
            --file "$source_dir/gpu/Toolchain.Dockerfile" "$source_dir/gpu"
    fi
fi

scratch=$(mktemp -d "$build/.build.XXXXXXXX")
flink_container=''
cleanup() {
    if [[ -n "$flink_container" ]]; then
        docker rm "$flink_container" >/dev/null || true
    fi
    rm -r -- "$scratch"
}
trap cleanup EXIT

mkdir -- "$scratch/src" "$scratch/flink-lib" "$scratch/classes"
cp -- "$source_dir"/src/*.java "$scratch/src/"
cp -- "$source_dir/simd/taxi_simd.cpp" "$scratch/src/"

# Compile against the same Flink distribution that will run the job.
flink_container=$(docker create --pull never "$flink_image")
docker cp "$flink_container:/opt/flink/lib/." "$scratch/flink-lib/"
docker rm "$flink_container" >/dev/null
flink_container=''

tool=(docker run --rm --pull never --network none --user "$(id -u):$(id -g)"
    --mount "type=bind,source=$scratch,target=/build" --workdir /build --entrypoint /bin/bash)
"${tool[@]}" "$native_image" -ec '
    javac --add-modules jdk.incubator.vector -encoding UTF-8 -cp "flink-lib/*" -d classes src/*.java
    stamp=2024-01-01T00:00:00Z
    jar --create --file taxi-simd-bridge.jar --date="$stamp" -C classes TaxiSimd.class
    jar --create --file taxi-gpu-bridge.jar --date="$stamp" -C classes TaxiGpu.class
    rm -- classes/TaxiSimd.class classes/TaxiGpu.class
    jar --create --file taxi-window-job.jar --date="$stamp" -C classes .
    g++ -shared -fPIC -O3 -std=c++17 -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" \
        -o libtaxi_simd.so src/taxi_simd.cpp
'

if [[ "$mode" == full ]]; then
    cp -- "$source_dir/gpu/taxi_gpu.cu" "$scratch/src/"
    "${tool[@]}" "$cuda_image" -ec '
        /usr/local/cuda/bin/nvcc -shared -Xcompiler -fPIC --cudart static -arch="$1" -O3 -std=c++17 \
            -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" -o libtaxi_gpu.so src/taxi_gpu.cu
    ' _ "${TAXI_CUDA_ARCH:-sm_120}"
fi

for name in job scaling simd avx512 gpu; do
    install -m 644 -- "$scratch/taxi-window-job.jar" "$build/taxi-window-$name.jar"
done
install -m 644 -- "$scratch/taxi-simd-bridge.jar" "$scratch/taxi-gpu-bridge.jar" "$scratch/libtaxi_simd.so" "$build/"
if [[ "$mode" == full ]]; then
    install -m 644 -- "$scratch/libtaxi_gpu.so" "$build/"
    install -D -m 644 -- "$scratch/libtaxi_gpu.so" "$build/cuda-profile/libtaxi_gpu.so"
fi
printf 'Build complete (%s): %s\n' "$mode" "$build"
