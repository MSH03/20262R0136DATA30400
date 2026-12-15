#!/usr/bin/env bash
set -e

bash run_ltr.sh "$1" "$2" "$3"
python candidates.py --data-dir "$1" --output-dir "$2" --student-id "$3"
python rerank.py --data-dir "$1" --output-dir "$2" --student-id "$3"
python combine.py --data-dir "$1" --output-dir "$2" --student-id "$3"
