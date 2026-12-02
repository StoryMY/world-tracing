#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "${SCRIPT_DIR}/.."

python examples/infer_rgba.py \
  --image portrait.png \
  --ckpt r107 \
  --seed 42
