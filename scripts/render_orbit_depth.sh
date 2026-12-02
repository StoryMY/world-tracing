#!/usr/bin/env bash
set -euo pipefail

# Resolve inputs relative to the repository, regardless of the caller's cwd.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "${SCRIPT_DIR}/.."

python examples/render_orbit_depth.py \
  --npz outputs/portrait/geometry.npz \
  --frames 81 \
  --fps 16 \
  --start-angle -20 \
  --end-angle 20 \
  --width 480 \
  --height 832 \
  --mp4
