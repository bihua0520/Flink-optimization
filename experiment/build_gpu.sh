#!/usr/bin/env bash
set -euo pipefail

source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
if [[ $# -gt 0 ]]; then
    export TAXI_WORKSPACE=$1
fi
exec bash "$source_dir/build_all.sh" full
