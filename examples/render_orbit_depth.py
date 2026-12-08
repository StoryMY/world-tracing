"""Render a static World Tracing NPZ into grayscale orbit depth frames/video.

Camera coordinates: right/down/forward. Positive yaw rotates the camera
around the pivot about +Y; positive elevation moves upward (-Y).
Every pose looks at the pivot. Both trajectory endpoints are included.
"""
import argparse
import json
from pathlib import Path
import subprocess
import numpy as np
from PIL import Image
from orbit_trajectory import sample_trajectory


def render(points, K, camera_to_world, height, width, radius):
    R = camera_to_world[:3, :3]
    camera = camera_to_world[:3, 3]
    p = (points - camera) @ R
    p = p[np.isfinite(p).all(1) & (p[:,2] > 1e-6)]
    q = p @ K.T
    uv = q[:,:2] / q[:,2:3]
    keep = (uv[:,0] >= -radius-1) & (uv[:,0] <= width+radius) & (uv[:,1] >= -radius-1) & (uv[:,1] <= height+radius)
    uv, p = uv[keep], p[keep]
    xy = np.floor(uv).astype(np.int64)
    depth = np.full(height*width, np.inf, dtype=np.float32)
    for dy in range(-radius, radius+1):
        for dx in range(-radius, radius+1):
            if dx*dx + dy*dy > radius*radius:
                continue
            x, y = xy[:,0]+dx, xy[:,1]+dy
            m = (x>=0)&(x<width)&(y>=0)&(y<height)
            np.minimum.at(depth, y[m]*width+x[m], p[m,2])
    return depth.reshape(height,width)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--npz', required=True, type=Path)
    p.add_argument('--out', type=Path, default=None, help='Output directory (default: orbit/ beside the input NPZ)')
    p.add_argument('--frames', type=int, default=158)
    p.add_argument('--fps', type=float, default=24)
    p.add_argument('--start-angle', type=float, default=0)
    p.add_argument('--framing', choices=['original', 'model'], default='original',
                   help='Original input composition (requires new NPZ metadata), or model square')
    p.add_argument('--end-angle', type=float, default=360)
    p.add_argument('--trajectory', choices=['latitude', 'wave'], default='latitude')
    p.add_argument('--latitude', type=float, default=0, help='Target elevation relative to the initial camera, degrees')
    p.add_argument('--wave-amplitude', type=float, default=40, help='Wave elevation amplitude, degrees')
    p.add_argument('--wave-cycles', type=float, default=3, help='Wave cycles over normalized time [0,1]')
    p.add_argument('--sampling', choices=['time', 'arc'], default='time', help='Wave parameter sampling')
    p.add_argument('--transition-intervals', type=int, help='Latitude ascent/descent intervals, included in frames; default proportional to path length')
    p.add_argument('--pivot', type=float, nargs=3, help='Override center XYZ')
    p.add_argument('--width', type=int)
    p.add_argument('--height', type=int)
    p.add_argument('--splat-radius', type=int, default=1)
    p.add_argument('--near', type=float, help='Override each frame minimum depth')
    p.add_argument('--far', type=float, help='Override each frame maximum depth')
    p.add_argument('--mp4', action='store_true', help='Encode using ffmpeg')
    args = p.parse_args()
    if args.out is None:
        args.out = args.npz.parent / 'orbit'
    if args.frames < 1 or args.fps <= 0 or args.splat_radius < 0:
        p.error('frames/fps must be positive; splat-radius must be nonnegative')
    with np.load(args.npz, allow_pickle=False) as data:
        xyz, mask, K = data['xyz'], data['mask'].astype(bool), data['K'].astype(float)
        if args.framing == 'original':
            if not {'original_rgb', 'original_rgba', 'original_to_model'}.issubset(data.files):
                p.error('Original framing requires re-exporting NPZ with infer_rgba.py; use --framing model for older NPZ')
            reference_rgba = data['original_rgba'].copy()
            source_rgb = data['original_rgb'].copy()
            original_to_model = data['original_to_model'].copy()
        else:
            reference_rgb = data['rgb'].copy()
            source_rgb = reference_rgb
            reference_rgba = np.concatenate([reference_rgb, np.full(reference_rgb.shape[:2]+(1,),255,np.uint8)], axis=-1)
            original_to_model = np.eye(3)
    if xyz.ndim != 4 or xyz.shape[-1] != 3 or mask.shape != xyz.shape[:-1] or K.shape != (3,3):
        p.error('Expected static xyz [L,H,W,3], mask [L,H,W], K [3,3]')
    valid = mask & np.isfinite(xyz).all(-1) & (xyz[...,2]>0)
    h, w = xyz.shape[1:3]
    yy, xx = np.nonzero(valid[0])
    if not len(xx):
        p.error('Layer 0 has no valid points')
    idx = np.argmin((yy-h//2)**2+(xx-w//2)**2)
    pivot = np.array(args.pivot) if args.pivot else xyz[0,yy[idx],xx[idx]].astype(float)
    ref_h, ref_w = reference_rgba.shape[:2]
    width, height = args.width or ref_w, args.height or ref_h
    if width < 1 or height < 1 or (args.mp4 and (width%2 or height%2)):
        p.error('Dimensions must be positive and even for MP4')
    # Uniform resize and centered framing preserve aspect ratio and geometry.
    scale = min(width/ref_w, height/ref_h)
    A = np.array([[scale,0,(width-scale*ref_w)/2], [0,scale,(height-scale*ref_h)/2], [0,0,1]])
    model_to_output = A @ np.linalg.inv(original_to_model)
    K = model_to_output @ K
    points = xyz[valid]
    try:
        track = sample_trajectory(pivot, args.frames, args.trajectory,
            args.start_angle, args.end_angle, args.latitude, args.wave_amplitude,
            args.wave_cycles, args.sampling, args.transition_intervals)
    except ValueError as exc:
        p.error(str(exc))
    angles = track['azimuth']
    args.out.mkdir(parents=True, exist_ok=False)
    depth_dir = args.out / 'depth'
    depth_npy_dir = args.out / 'depth_npy'
    mask_dir = args.out / 'mask'
    for directory in (depth_dir, depth_npy_dir, mask_dir):
        directory.mkdir()
    # PIL uses pixel-edge coordinates, matching the +0.5 projection convention.
    inverse = np.linalg.inv(A)
    reference = Image.fromarray(reference_rgba).transform((width,height),
        Image.Transform.AFFINE, tuple(inverse[:2].reshape(-1)),
        resample=Image.Resampling.BILINEAR)
    reference.save(args.out / 'reference_rgba.png')
    reference_original = Image.fromarray(source_rgb).transform((width,height),
        Image.Transform.AFFINE, tuple(inverse[:2].reshape(-1)),
        resample=Image.Resampling.BILINEAR)
    reference_original.save(args.out / 'reference_original.png')
    background = Image.new('RGBA', reference.size, (0,0,0,255))
    background.alpha_composite(reference)
    reference_rgb = background.convert('RGB')
    reference_rgb.save(args.out / 'reference.png')
    frame_ranges = []
    for i, pose in enumerate(track['camera_to_world']):
        d = render(points,K,pose,height,width,args.splat_radius)
        good = np.isfinite(d)
        if not good.any():
            p.error(f'Frame {i} has no visible geometry; adjust the camera trajectory')
        np.save(depth_npy_dir / f'depth_{i:04d}.npy', d)
        near = args.near if args.near is not None else float(d[good].min())
        far = args.far if args.far is not None else float(d[good].max())
        if not np.isfinite([near,far]).all() or far < near:
            p.error(f'Invalid near/far in frame {i}: {near}/{far}')
        frame_ranges.append(dict(near=near, far=far))
        gray = np.zeros(d.shape, dtype=np.uint8)
        if far == near:
            gray[good] = 255  # Constant-depth surface; avoid division by zero.
        else:
            gray[good] = (np.clip((far-d[good])/(far-near),0,1)*255).astype(np.uint8)
        Image.fromarray(np.repeat(gray[...,None],3,axis=-1)).save(depth_dir / f'depth_{i:04d}.png')
        Image.fromarray(good.astype(np.uint8)*255).save(mask_dir / f'mask_{i:04d}.png')
        if i == 0:
            Image.blend(reference_rgb, Image.fromarray(np.repeat(gray[...,None],3,axis=-1)),0.5).save(args.out / 'alignment_preview.png')
    (args.out / 'camera.json').write_text(json.dumps(dict(pivot=pivot.tolist(),
        center_pixel=[int(xx[idx]),int(yy[idx])], K=K.tolist(), angles=angles.tolist(),
        fps=args.fps, framing=args.framing, model_to_output=model_to_output.tolist(),
        normalization='per_frame_minmax', frame_ranges=frame_ranges,
        near_override=args.near, far_override=args.far, coordinates='RDF',
        trajectory=args.trajectory, sampling=args.sampling,
        wave_amplitude=args.wave_amplitude, wave_cycles=args.wave_cycles,
        latitude=args.latitude,
        **{key: value.tolist() if isinstance(value, np.ndarray) else value
           for key, value in track.items()},
        camera_rule='camera_to_world columns: right/down/forward/position; camera_points=(points-position)@R; forward=normalize(pivot-position)'), indent=2))
    if args.mp4:
        subprocess.run(['ffmpeg','-n','-framerate',str(args.fps),'-i',str(depth_dir/'depth_%04d.png'),
            '-frames:v',str(args.frames),'-c:v','libx264','-crf','10','-pix_fmt','yuv420p',str(args.out/'orbit_depth.mp4')], check=True)
    print(f'Saved {args.frames} frames to {args.out}; pivot={pivot}; per-frame min/max normalization')


if __name__ == '__main__':
    main()
