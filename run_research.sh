#!/usr/bin/env bash
set -eu
export PYTHONHASHSEED=42

data="$1"
baseline="$2"
out="$3"
source="${4:-fusion_100}"
student=2022320030
args=(--data-dir "$data" --output-dir "$out" --student-id "$student")
old=(--data-dir "$data" --output-dir "$baseline" --student-id "$student")

# 이전 실험 결과가 없는 경우에만 처음부터 학습
if [[ "${5:-}" == "--from-release" ]]; then
    python dense.py "${old[@]}"
    bash run_evidence.sh "$data" "$baseline" "$student"
    bash run_wide.sh "$data" "$baseline" "$student"
    if [[ "$source" != "retrieval_100" ]]; then
        python bge.py --output-dir "$baseline" --stage train --negatives 15
        python bge.py --output-dir "$baseline" --stage validate --negatives 15 --top-k "${source#fusion_}"
    fi
fi

python views.py "${args[@]}"
python profile_features.py "${args[@]}" --baseline "$baseline"
python review_pairs.py "${args[@]}" --stage prepare
python review_pairs.py "${args[@]}" --stage train
python review_pairs.py "${args[@]}" --baseline "$baseline" --stage catalog --limit 100
python pair_score.py "${args[@]}" --baseline "$baseline" --limit 100
python stream.py --output-dir "$out" --baseline "$baseline"

python joint.py "${args[@]}" --baseline "$baseline" --stage prepare
python joint.py "${args[@]}" --baseline "$baseline" --stage fit
for epoch in 2 1; do
    for split in validation test; do
        python joint.py "${args[@]}" --baseline "$baseline" --stage "$split" --epoch "$epoch"
    done
done

limit="${source##*_}"
if [[ "$source" == "retrieval_100" ]]; then
    option=(--retrieval-only)
else
    option=()
    python bank.py --root "$baseline" --output-dir "$out/bank" --limit "$limit"
fi
for split in validation test; do
    python pair_fusion.py "${args[@]}" --baseline "$baseline" --split "$split" --limit "$limit" "${option[@]}"
    python robust_profile.py "${args[@]}" --baseline "$baseline" --source "$source" --split "$split"
    python joint_fusion.py "${args[@]}" --baseline "$baseline" --source "$source" --split "$split"
    python joint_fusion.py "${args[@]}" --baseline "$baseline" --source "$source" --split "$split" --stream
    if [[ "$source" != "retrieval_100" ]]; then
        python joint_fusion.py "${args[@]}" --baseline "$baseline" --source "$source" --split "$split" --margin
    fi
done
