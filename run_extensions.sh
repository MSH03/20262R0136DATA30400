#!/usr/bin/env bash
set -eu
export PYTHONHASHSEED=42

data="$1"
baseline="$2"
out="$3"
method="$4"
common=(--data-dir "$data" --baseline "$baseline")
args=("${common[@]}" --output-dir "$out" --student-id 2022320030)

# run_research.sh에서 만든 중간 결과로 비교 실험 하나씩 실행
case "$method" in
    large)
        for stage in prepare fit; do
            python large.py "${common[@]}" --output-dir "$out" --stage "$stage"
        done
        for epoch in 2 4; do
            python large.py "${common[@]}" --output-dir "$out" --stage validation --epoch "$epoch"
        done
        ;;
    decoder_dense)
        python choice.py "${common[@]}" --output-dir "$out/choice" --stage prepare
        for stage in fit validation; do
            python decoder_dense.py --tokens "$out/choice" --output-dir "$out" --stage "$stage"
        done
        ;;
    balance)
        python mixed_pairs.py --data-dir "$data" --output-dir "$out" --stage prepare
        for stage in prepare fit export; do
            python balance_reviews.py "${args[@]}" --stage "$stage" --source "${5:-fusion_100/attributes}"
        done
        ;;
    distribution)
        for stage in prepare features fit; do
            python match_distribution.py "${args[@]}" --stage "$stage" --source "${5:-retrieval_100/stream}"
        done
        ;;
    ratio)
        python ratio.py --output-dir "$out"
        for split in validation test; do
            python calibrate.py "${args[@]}" --source "${5:-fusion_100}" --split "$split"
        done
        ;;
    partition)
        python mixed_pairs.py --output-dir "$out" --stage score
        python partition_score.py --output-dir "$out"
        python partition_score.py "${args[@]}" --export --source "${5:-fusion_100}"
        ;;
    rank_balance)
        python rank_balance.py --output-dir "$out"
        python rank_balance.py "${args[@]}" --export --source "${5:-fusion_100/calibrated/uniform}"
        ;;
    language_gap)
        python language_gap.py --data-dir "$data" --output-dir "$out"
        python language_gap.py "${args[@]}" --export --source "${5:-fusion_100/calibrated/uniform/rank_balance}"
        ;;
    taxonomy)
        for stage in fit validation test; do
            python taxonomy.py --output-dir "$out" --stage "$stage"
        done
        python category_fusion.py "${args[@]}" --source "${5:-fusion_100/calibrated/uniform/rank_balance/gap_3}"
        ;;
    review_graph)
        python review_graph.py --data-dir "$data" --output-dir "$out"
        python graph_fusion.py "${args[@]}" --source "${5:-fusion_100/calibrated/uniform/rank_balance/gap_3/category}"
        ;;
    large_pool)
        if [[ "${5:-validation}" == "test" ]]; then
            python large.py "${common[@]}" --output-dir "$out" --stage test --epoch 2
        fi
        python large_pool.py --data-dir "$data" --output-dir "$out" --split "${5:-validation}"
        ;;
    wider_rank)
        python wider_rank.py --data-dir "$data" --scores "$out/features" --expanded "$out/expanded" \
            --output-dir "$out/expanded_rank" --student-id 2022320030 --split "${5:-validation}"
        ;;
    expanded)
        split="${5:-validation}"
        if [ "$split" = test ]; then
            python decoder_dense.py --tokens "$out/choice" --output-dir "$out" --stage test
        fi
        python expanded.py --data-dir "$data" --stage base --scores "$out/features" \
            --split "$split" --output-dir "$out/expanded"
        python expanded.py --data-dir "$data" --stage extend --scores "$out/expanded" \
            --split "$split" --output-dir "$out"
        ;;
    companion)
        python companion.py "${args[@]}" --source "${5:-fusion_100/calibrated/uniform}"
        ;;
    attributes)
        for stage in fit validation test; do
            python attributes.py "${common[@]}" --output-dir "$out" --stage "$stage"
        done
        for split in validation test; do
            python refine.py "${args[@]}" --method attributes --source "${5:-fusion_100}" --split "$split"
        done
        ;;
    *)
        echo "Unknown method: $method" >&2
        exit 1
        ;;
esac
