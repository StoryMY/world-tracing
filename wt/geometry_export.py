"""Lossless static geometry export and optional binary PLY inspection."""
from pathlib import Path
import numpy as np


def export_geometry(xyz, mask, rgb, K, *, seed, config, npz=None, ply=None, metadata=None):
    valid = mask.astype(bool) & np.isfinite(xyz).all(-1) & (xyz[..., 2] > 0)
    if npz is not None:
        Path(npz).parent.mkdir(parents=True, exist_ok=True)
        with open(npz, 'wb') as f:
            np.savez_compressed(f, xyz=xyz.astype(np.float32), mask=valid,
                                rgb=rgb, K=K, seed=seed, config=config,
                                coordinates='RDF: x right, y down, z forward',
                                **(metadata or {}))
    if ply is not None:
        layer, y, x = np.nonzero(valid)
        points = xyz[valid]
        dtype = [('x','<f4'), ('y','<f4'), ('z','<f4'),
                 ('red','u1'), ('green','u1'), ('blue','u1'),
                 ('layer','<i4'), ('pixel_x','<i4'), ('pixel_y','<i4')]
        vertices = np.empty(len(points), dtype=dtype)
        for i, name in enumerate(('x','y','z')):
            vertices[name] = points[:, i]
        # Hidden-layer colors are source-pixel colors, not predicted texture.
        for i, name in enumerate(('red','green','blue')):
            vertices[name] = rgb[y, x, i]
        vertices['layer'], vertices['pixel_x'], vertices['pixel_y'] = layer, x, y
        header = 'ply\nformat binary_little_endian 1.0\n'
        header += 'comment RGB sampled from source pixels; hidden texture unknown\n'
        header += f'element vertex {len(vertices)}\n'
        for name, typ in dtype:
            header += f"property { {'<f4':'float','u1':'uchar','<i4':'int'}[typ]} {name}\n"
        header += 'end_header\n'
        Path(ply).parent.mkdir(parents=True, exist_ok=True)
        with open(ply, 'wb') as f:
            f.write(header.encode('ascii'))
            f.write(vertices.tobytes())
