#!/usr/bin/env bash
set -e

python dense.py "$@"
python hybrid.py "$@"
