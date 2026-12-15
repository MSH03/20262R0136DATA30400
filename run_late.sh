#!/usr/bin/env bash
set -e

bash run_hard.sh "$1" "$2" "$3"
python late.py --data-dir "$1" --output-dir "$2" --student-id "$3"
