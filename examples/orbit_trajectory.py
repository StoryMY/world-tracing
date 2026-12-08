"""Camera positions and RDF look-at poses, independent of depth rendering."""
import numpy as np


def wave_angles(t, start=0., end=360., amplitude=40., cycles=3.):
    """Angles in degrees; t is normalized time (scalar or array)."""
    t = np.asarray(t, dtype=float)
    return start + (end - start) * t, amplitude * np.sin(2 * np.pi * cycles * t)


def look_at(camera, pivot):
    """Camera-to-world rotation with columns right/down/forward; world up is -Y."""
    forward = np.asarray(pivot) - camera
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, [0., -1., 0.])
    if np.linalg.norm(right) < 1e-8:
        raise ValueError('look-at is undefined at the vertical poles')
    right /= np.linalg.norm(right)
    return np.column_stack((right, np.cross(forward, right), forward))


def orbit_positions(pivot, azimuth, elevation):
    """Rotate the original camera offset about +Y, then raise/lower its latitude.

    Elevation is relative to the initial camera latitude. This preserves the
    original camera position at (0, 0), even for an off-axis pivot.
    """
    pivot = np.asarray(pivot, dtype=float)
    if pivot.shape != (3,) or not np.isfinite(pivot).all() or np.linalg.norm(pivot) < 1e-8:
        raise ValueError('pivot must be a finite nonzero XYZ point')
    azimuth, elevation = np.broadcast_arrays(
        np.asarray(azimuth, dtype=float), np.asarray(elevation, dtype=float))
    if not np.isfinite(azimuth).all() or not np.isfinite(elevation).all():
        raise ValueError('trajectory angles must be finite')
    offset = -pivot
    horizontal = np.hypot(offset[0], offset[2])
    if horizontal < 1e-8:
        raise ValueError('initial camera must not be at a vertical pole')
    latitude = np.arctan2(-offset[1], horizontal) + np.deg2rad(elevation)
    if np.any(np.abs(latitude) >= np.pi / 2 - 1e-6):
        raise ValueError('elevation reaches or crosses a vertical pole; reduce the angle')
    a = np.deg2rad(azimuth)
    x, z = offset[0] / horizontal, offset[2] / horizontal
    radius = np.linalg.norm(offset)
    return pivot + radius * np.stack((
        np.cos(latitude) * (np.cos(a) * x + np.sin(a) * z),
        -np.sin(latitude),
        np.cos(latitude) * (-np.sin(a) * x + np.cos(a) * z)), axis=-1)


def sample_trajectory(pivot, frames=158, trajectory='latitude', start=0., end=360.,
                      latitude=0., amplitude=40., cycles=3., sampling='time',
                      transition_intervals=None, angle_function=None):
    """Return normalized time, angles, positions, and camera-to-world matrices.

    angle_function(t) optionally supplies vectorized (azimuth, elevation) in
    degrees for a custom wave. Arc sampling reparameterizes that function.
    """
    if not isinstance(frames, (int, np.integer)) or frames < 1 or not np.isfinite([start, end, latitude, amplitude, cycles]).all():
        raise ValueError('frames must be positive and angles must be finite')
    pivot = np.asarray(pivot, dtype=float)
    orbit_positions(pivot, 0., 0.)  # Validate before indexing or allocating samples.
    if transition_intervals is not None and not isinstance(transition_intervals, (int, np.integer)):
        raise ValueError('transition-intervals must be an integer')
    if trajectory not in ('wave', 'latitude') or sampling not in ('time', 'arc'):
        raise ValueError('unknown trajectory or sampling mode')
    if cycles < 0 or abs(amplitude) >= 90 or abs(latitude) >= 90:
        raise ValueError('cycles must be nonnegative; elevation magnitudes must be below 90 degrees')
    t = np.linspace(0., 1., frames) if frames > 1 else np.zeros(1)
    parameter = t.copy()
    transition = 0
    if trajectory == 'wave':
        if transition_intervals is not None:
            raise ValueError('transition-intervals only applies to latitude trajectories')
        fn = angle_function or (lambda u: wave_angles(u, start, end, amplitude, cycles))
        if sampling == 'arc':
            dense = np.linspace(0., 1., max(20001, frames * 100, int(cycles * 1000) + 1))
            dense_azimuth, dense_elevation = np.broadcast_arrays(*fn(dense), dense)[:2]
            positions = orbit_positions(pivot, dense_azimuth, dense_elevation)
            length = np.r_[0., np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=1))]
            if length[-1] > 1e-12:
                unique, indices = np.unique(length, return_index=True)
                parameter = np.interp(t * length[-1], unique, dense[indices])
        azimuth, elevation = fn(parameter)
        azimuth, elevation = np.broadcast_arrays(azimuth, elevation, t)[:2]
    else:
        if sampling != 'time':
            raise ValueError('arc sampling is only available for wave trajectories')
        if latitude != 0:
            if frames < 3:
                raise ValueError('nonzero latitude requires at least 3 frames')
            # Allocate intervals in proportion to meridian and latitude arc lengths.
            initial = np.arctan2(float(pivot[1]), np.hypot(pivot[0], pivot[2]))
            ring = abs(end - start) * abs(np.cos(initial + np.deg2rad(latitude)))
            transition = (max(1, min(frames - 2, int(np.floor(
                (frames - 1) * abs(latitude) / (abs(latitude) + ring) + .5))))
                if transition_intervals is None else transition_intervals)
            if not 1 <= transition <= frames - 2:
                raise ValueError('transition-intervals must be between 1 and frames-2')
        elif transition_intervals not in (None, 0):
            raise ValueError('zero latitude has no transition intervals')
        i = np.arange(frames)
        if transition:
            elevation = latitude * np.minimum(i / transition, 1.)
            u = np.maximum(i - transition, 0) / (frames - 1 - transition)
        else:
            elevation = np.zeros(frames)
            u = t
        azimuth = start + (end - start) * u
    positions = orbit_positions(pivot, azimuth, elevation)
    poses = np.repeat(np.eye(4)[None], frames, axis=0)
    for i, camera in enumerate(positions):
        poses[i, :3, :3] = look_at(camera, pivot)
        poses[i, :3, 3] = camera
    return dict(t=t, parameter=parameter, azimuth=azimuth, elevation=elevation,
                positions=positions, camera_to_world=poses,
                transition_intervals=transition)
