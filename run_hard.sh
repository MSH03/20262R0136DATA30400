#!/usr/bin/env bash
set -e

bash run_rerank.sh "$1" "$2" "$3"
python hard_negative.py --data-dir "$1" --output-dir "$2" --student-id "$3"
