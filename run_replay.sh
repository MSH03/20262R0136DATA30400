#!/usr/bin/env bash
set -eu
export PYTHONHASHSEED=42

data="${1:?course data directory}"
archive="${2:?score archive}"
out="${3:?new output directory}"

# 기존 결과를 덮어쓰지 않도록 새 폴더에서 실행
mkdir "$out"
echo "1abe750d2fcdd7c2a454a105028f911a619007f16939907238e505397b74c57a  $archive" | sha256sum -c -
python -m zipfile -e "$archive" "$out"
python score_bank.py --data-dir "$data" --scores "$out/features" --output-dir "$out" --student-id 2022320030

cd "$out"
sha256sum -c - <<'HASHES'
778184e0be544df3cc49c46d1b6097f6c6daa7968a6e46f9fcd913c479ab3612  2022320030_final.csv
8be10832eb30a5749d5345a94b46b3f70948b3a1e10d0e235865067d75a6e2c7  validation_predictions.csv
HASHES
