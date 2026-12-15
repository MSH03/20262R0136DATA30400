#!/usr/bin/env bash
set -e

# 새 폴더에서 이전 최고 모델과 BGE를 같은 분할로 비교
bash run_evidence.sh "$1" "$2" "$3"
bash run_wide.sh "$1" "$2" "$3"

for n in 7 15
do
    python bge.py --output-dir "$2" --stage train --negatives "$n"
    python bge.py --output-dir "$2" --stage validate --negatives "$n" --top-k 300
    python bge_fusion.py --output-dir "$2" --models "$n"
done
python bge_fusion.py --output-dir "$2" --models 7 15
