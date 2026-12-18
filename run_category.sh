#!/usr/bin/env bash
set -eu
export PYTHONHASHSEED=42

data="$1"
baseline="$2"
out="$3"
source="${4:-fusion_100}"
run=(bash run_extensions.sh "$data" "$baseline" "$out")
rank="$source/calibrated/uniform/rank_balance/gap_3"

bash run_ranked.sh "$data" "$baseline" "$out" "$source" "${5:---from-release}"
"${run[@]}" taxonomy "$rank"
"${run[@]}" review_graph "$rank/category"
