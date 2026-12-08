#!/usr/bin/env bash
set -euo pipefail

# 无论从哪个目录运行，都以仓库根目录解析输入、输出路径。
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "${SCRIPT_DIR}/.."

# 命令末尾为轨迹参数（角度单位均为度）：
#   --trajectory latitude：固定纬度环绕。
#   --latitude：0 保持原始水平轨道；正值上升后俯视，
#     负值下降后仰视，角度以原始相机高度角为基准。
#     非零值会先在起始方位升降，再以固定纬度完成 start-angle 到 end-angle
#     的环绕；升降占用 frames 的总预算，不额外增加帧数，也不返回赤道。
#     默认按路径长度分配升降间隔，可追加 --transition-intervals 20 手动指定。
#   --sampling time：升降段高度角线性变化，环绕段方位角线性变化。
# 相机到中心的距离固定，每帧朝向中心（look-at）。
# 最后的 "$@" 保留命令行覆盖能力，例如：
#   bash scripts/render_orbit_depth.sh --latitude 50 --out outputs/portrait/upper
# 输出目录必须尚不存在；不同轨迹请使用不同 --out。
python examples/render_orbit_depth.py \
  --npz outputs/portrait/geometry.npz \
  --frames 158 \
  --fps 24 \
  --start-angle 0 \
  --end-angle 360 \
  --width 768 \
  --height 1344 \
  --mp4 \
  --trajectory latitude \
  --latitude 0 \
  --sampling time \
  "$@"
