"""Scene-truth clearance for post-execution evaluation only.

Never supply these values to observations, rewards, mapping or the planner.
The vehicle remains enclosed by its circumscribed sphere. Round, axis-aligned
USD primitives use their surfaces; nonuniform curved shapes retain the enclosing
box lower bound. Distances inside obstacles are negative, never an exit distance.
"""
import numpy as np

PROTOCOL = 'primitive_surface_vehicle_sphere_v1'


def primitive_distance(points, obstacle, *, enclosing_box=False):
    points = np.asarray(points, dtype=float)
    center = np.asarray(obstacle['position_m'], dtype=float)
    half = np.asarray(obstacle['size_m'], dtype=float) / 2
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or center.shape != (3,) or half.shape != (3,)
            or not np.isfinite(points).all() or not np.isfinite(center).all()
            or not np.isfinite(half).all() or np.any(half <= 0)):
        raise ValueError('finite points and positive axis-aligned primitive required')
    # These scene configs have no obstacle rotations. Reject an added transform
    # rather than silently computing distances in the wrong coordinate frame.
    if any(k in obstacle for k in ('rotation', 'orientation', 'orientation_wxyz', 'rotation_deg')):
        raise ValueError('rotated primitive requires explicit transform support')
    delta = points - center
    shape = obstacle.get('shape', 'box')
    if shape not in ('box', 'sphere', 'cylinder'):
        raise ValueError('unsupported scene primitive')
    if not enclosing_box and shape == 'sphere' and np.all(half == half[0]):
        return np.linalg.norm(delta, axis=1) - half[0]
    if not enclosing_box and shape == 'cylinder' and half[0] == half[1]:
        q = np.column_stack((np.linalg.norm(delta[:, :2], axis=1) - half[0],
                             np.abs(delta[:, 2]) - half[2]))
    else:
        q = np.abs(delta) - half
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(np.max(q, axis=1), 0)


def surface_gap_bounds(points, obstacles, vehicle_radius, *, enclosing_box=False):
    points = np.asarray(points, dtype=float)
    if (points.ndim != 2 or points.shape[1] != 3 or not len(points)
            or not np.isfinite(points).all() or not np.isfinite(vehicle_radius) or vehicle_radius <= 0):
        raise ValueError('finite positions and positive vehicle radius required')
    # Infinite ground plane is conservative with respect to the finite fixture.
    gaps = points[:, 2] - vehicle_radius
    for obstacle in obstacles:
        gaps = np.minimum(gaps, primitive_distance(points, obstacle, enclosing_box=enclosing_box) - vehicle_radius)
    return gaps
