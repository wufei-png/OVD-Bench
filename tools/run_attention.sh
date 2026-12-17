#!/usr/bin/env bash
# Use the detector and text features created by make open-padding.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
base=${1:-"$root/.work/open"}
images=${2:-"$root/.work/80/images"}
images=$(realpath "$images")
cd "$base"
export PYTHONPATH="$root/model:$root/model/native${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1
test -s world.onnx && test -s world.npy || { echo "Run make open-padding first" >&2; exit 1; }
out=attention
mkdir -p "$out"
python3 "$root/model/native/attention_control.py" --images "$images" >"$out/control.json.tmp"
mv "$out/control.json.tmp" "$out/control.json"
python3 "$root/model/native/attention.py" --images "$images" --out "$out/attention.csv.tmp"
mv "$out/attention.csv.tmp" "$out/attention.csv"
python3 "$root/model/native/attention_boxes.py" --images "$images" --out "$out/boxes.csv.tmp"
mv "$out/boxes.csv.tmp" "$out/boxes.csv"
python3 "$root/tools/attention_report.py" "$out"
