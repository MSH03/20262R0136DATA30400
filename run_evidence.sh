#!/usr/bin/env bash
set -e

bash run_bipartite.sh "$1" "$2" "$3"
python evidence.py --data-dir "$1" --output-dir "$2" --student-id "$3"
