#!/usr/bin/env bash
set -e

python train.py --data-dir "$1" --output-dir "$2" --student-id "$3"
python hybrid.py --data-dir "$1" --output-dir "$2/ltr" --student-id "$3" --dense-weight 0.75
