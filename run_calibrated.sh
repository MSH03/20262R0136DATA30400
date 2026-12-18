#!/usr/bin/env bash
set -eu
export PYTHONHASHSEED=42

data="$1"
baseline="$2"
out="$3"
source="${4:-fusion_100}"
common=(--data-dir "$data" --baseline "$baseline" --output-dir "$out" --student-id 2022320030)

bash run_research.sh "$data" "$baseline" "$out" "$source" "${5:---from-release}"
if [[ "$source" == "fusion_100" ]]; then
    # 리뷰 비교에 쓸 가중치는 BGE를 더하기 전 점수로 계산
    for split in validation test; do
        python pair_fusion.py "${common[@]}" --split "$split" --retrieval-only
        python robust_profile.py "${common[@]}" --source retrieval_100 --split "$split"
        python joint_fusion.py "${common[@]}" --source retrieval_100 --split "$split"
        python joint_fusion.py "${common[@]}" --source retrieval_100 --split "$split" --stream
    done
fi

python subsets.py --output-dir "$out" --stage prepare
python kernel_profile.py "${common[@]}" --stage prepare
python kernel_profile.py "${common[@]}" --stage fit
bash run_extensions.sh "$data" "$baseline" "$out" attributes "$source"
bash run_extensions.sh "$data" "$baseline" "$out" balance retrieval_100/stream
bash run_extensions.sh "$data" "$baseline" "$out" distribution
bash run_extensions.sh "$data" "$baseline" "$out" ratio "$source"
