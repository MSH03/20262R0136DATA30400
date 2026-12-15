#!/usr/bin/env bash
set -e

bash run_aspect.sh "$1" "$2" "$3"
python relations.py --data-dir "$1" --output-dir "$2" --student-id "$3"
python graph.py --data-dir "$1" --output-dir "$2" --student-id "$3"
