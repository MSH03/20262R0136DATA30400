#!/usr/bin/env bash
set -eu
export PYTHONHASHSEED=42

data="$1"
baseline="$2"
out="$3"
source="${4:-fusion_100}"
folder="$source/calibrated/uniform/rank_balance/gap_3/category"

bash run_category.sh "$data" "$baseline" "$out" "$source" "${5:---from-release}"
bash run_extensions.sh "$data" "$baseline" "$out" large
python large.py --data-dir "$data" --baseline "$baseline" --output-dir "$out" --stage test --epoch 4
for variant in "$folder" "$folder/graph"; do
    python large_fusion.py --data-dir "$data" --baseline "$baseline" --output-dir "$out" --student-id 2022320030 --source "$variant"
done
