#!/usr/bin/env bash
set -euo pipefail

source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ $# -gt 0 ]]; then
    export TAXI_WORKSPACE=$1
fi
if [[ -n "${TAXI_CPP_IMAGE:-}" && -z "${TAXI_NATIVE_IMAGE:-}" ]]; then
    export TAXI_NATIVE_IMAGE=$TAXI_CPP_IMAGE
fi
exec bash "$source_dir/build_all.sh" cpu
