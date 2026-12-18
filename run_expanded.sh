#!/usr/bin/env bash
set -eu
export PYTHONHASHSEED=42

data="$1"
baseline="$2"
out="$3"
qwen="$4"
run=(bash run_extensions.sh "$data" "$baseline" "$out")

bash run_best.sh "$data" "$baseline" "$out"
python score_bank.py --data-dir "$data" --baseline "$baseline" --experiment "$out" \
    --scores "$out/features" --output-dir "$out/public_replay" --student-id 2022320030
"${run[@]}" large_pool

# Qwen을 읽을 때만 별도로 설치한 Transformers를 우선 사용
export PYTHONPATH="$qwen${PYTHONPATH:+:$PYTHONPATH}"
"${run[@]}" decoder_dense
for split in validation test; do
    "${run[@]}" expanded "$split"
    "${run[@]}" wider_rank "$split"
done
