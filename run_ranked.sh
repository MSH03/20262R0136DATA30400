#!/usr/bin/env bash
set -eu
export PYTHONHASHSEED=42

data="$1"
baseline="$2"
out="$3"
source="${4:-fusion_100}"
run=(bash run_extensions.sh "$data" "$baseline" "$out")

bash run_calibrated.sh "$data" "$baseline" "$out" "$source" "${5:---from-release}"
"${run[@]}" partition "$source"
"${run[@]}" rank_balance "$source/calibrated/uniform"
"${run[@]}" language_gap "$source/calibrated/uniform/rank_balance"
"${run[@]}" companion "$source/calibrated/uniform/rank_balance"
"${run[@]}" companion "$source/calibrated/uniform/rank_balance/gap_3"
