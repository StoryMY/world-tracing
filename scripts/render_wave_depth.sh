#!/usr/bin/env bash
set -euo pipefail

# 无论从哪个目录运行，都以仓库根目录解析输入、输出路径。
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "${SCRIPT_DIR}/.."

# 波浪式环绕：相机距离中心固定，每帧始终朝向中心（look-at）。
# 命令末尾为轨迹参数（角度单位均为度）：
#   --wave-amplitude：相对原始相机高度角的俯仰振幅；40 表示在 ±40° 间起伏。
#   --wave-cycles：整段轨迹的起伏周期数；3 表示三个周期。
#     完整环绕搭配整数周期时首尾闭合，最后一帧重复起点。
#   --sampling arc：默认沿波浪轨迹等弧长采样，使相邻帧移动距离更均匀。
#     可改为 time，直接按 t=i/(frames-1) 采样：方位角随 t 线性变化，
#     俯仰角为 amplitude*sin(2*pi*cycles*t)，此时移动速度会随位置变化。
#   --frames：整段视频的总帧数，包括起点和终点；更改帧数会重新采样轨迹。
# 最后的 "$@" 允许从命令行覆盖上述默认值，例如：
#   bash scripts/render_wave_depth.sh --wave-amplitude 30 --wave-cycles 2 --out outputs/portrait/wave30
# 输出目录必须尚不存在。修改输入 NPZ 时，请同时设置对应的 --out。
python examples/render_orbit_depth.py \
  --npz outputs/portrait/geometry.npz \
  --out outputs/portrait/wave \
  --frames 158 \
  --fps 24 \
  --start-angle 0 \
  --end-angle 360 \
  --width 768 \
  --height 1344 \
  --mp4 \
  --trajectory wave \
  --wave-amplitude 40 \
  --wave-cycles 3 \
  --sampling arc \
  "$@"
