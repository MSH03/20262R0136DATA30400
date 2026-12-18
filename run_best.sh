#!/usr/bin/env bash
set -eu
export PYTHONHASHSEED=42

data="$1"
baseline="$2"
out="$3"

bash run_large.sh "$data" "$baseline" "$out" fusion_100 --from-release
