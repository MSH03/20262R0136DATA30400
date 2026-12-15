#!/usr/bin/env bash
set -e

# 처음부터 재현할 때만 기존 검색 모델을 다시 학습
if [ "${4:-}" = "--from-release" ]; then
    bash run_hard.sh "$1" "$2" "$3"
    python hard_negative.py --data-dir "$1" --output-dir "$2" --student-id "$3" --category
fi

python wide.py --data-dir "$1" --output-dir "$2" --student-id "$3"
python bge_data.py --data-dir "$1" --output-dir "$2" --student-id "$3"
python bge.py --stage check --output-dir "$2"
