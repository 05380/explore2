"""Exact batched map morphology for equal-shape observed voxel maps.

The current Isaac vector environments share one map specification.  Keeping
the batch dimension through these operations avoids four independent Python
passes and provides a narrow, testable CUDA boundary.  No scene-truth tensor
is accepted here: inputs are classified observed-map states only.
"""
from __future__ import annotations

from functools import lru_cache
import math
import numpy as np
import torch
import torch.nn.functional as F

from .exploration_mapping import FREE, UNKNOWN
from .exploration_planning import clearance_offsets


def _states_tensor(states, device=None):
    result = torch.as_tensor(states, dtype=torch.int8, device=device)
    if result.ndim != 4 or any(size < 1 for size in result.shape):
        raise ValueError("states must have shape [world,x,y,z]")
    return result


def batched_frontier_mask(states, device=None):
    """Return the exact six-neighbour FREE/UNKNOWN frontier mask."""
    states = _states_tensor(states, device)
    unknown = states == UNKNOWN
    adjacent = torch.zeros_like(unknown)
    for axis in range(1, 4):
        high = [slice(None)] * 4
        low = [slice(None)] * 4
        high[axis], low[axis] = slice(1, None), slice(None, -1)
        adjacent[tuple(high)] |= unknown[tuple(low)]
        adjacent[tuple(low)] |= unknown[tuple(high)]
    return (states == FREE) & adjacent


@lru_cache(maxsize=128)
def _clearance_kernel_cpu(resolution, clearance_m, mode):
    offsets = clearance_offsets(float(resolution), float(clearance_m), mode)
    radius = int(math.ceil(clearance_m / resolution))
    kernel = torch.zeros((1, 1, 2 * radius + 1, 2 * radius + 1,
                          2 * radius + 1), dtype=torch.float32)
    for dx, dy, dz in offsets:
        kernel[0, 0, dx + radius, dy + radius, dz + radius] = 1.
    return kernel, radius, len(offsets)


def batched_clearance_mask(states, *, resolution, clearance_m, origin,
                           bounds=None, mode="cube", device=None):
    """Match ``clearance_mask`` for a batch, including blocked map exterior.

    ``conv3d`` zero padding has the same conservative meaning as NumPy's
    ``pad(..., False)``.  Bounds constrain voxel centres exactly as the scalar
    implementation does; body/tracking margins remain caller responsibilities.
    """
    if (not math.isfinite(float(resolution)) or resolution <= 0 or
            not math.isfinite(float(clearance_m)) or clearance_m < 0):
        raise ValueError("invalid clearance/resolution")
    states = _states_tensor(states, device)
    origin = np.asarray(origin, dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("finite three-dimensional origin required")
    kernel, radius, required = _clearance_kernel_cpu(
        float(resolution), float(clearance_m), mode)
    kernel = kernel.to(device=states.device)
    # Every coefficient and sum is an exactly representable small integer in
    # float32 for the supported map/clearance sizes.
    counts = F.conv3d((states == FREE).to(torch.float32).unsqueeze(1),
                      kernel, padding=radius).squeeze(1)
    safe = counts == float(required)
    if bounds is not None:
        lower, upper = (np.asarray(value, dtype=float) for value in bounds)
        if (lower.shape != (3,) or upper.shape != (3,) or
                not np.isfinite(np.r_[lower, upper]).all() or
                np.any(lower > upper)):
            raise ValueError("invalid bounds")
        for axis, size in enumerate(states.shape[1:]):
            centers = origin[axis] + (torch.arange(
                size, device=states.device, dtype=torch.float64) + .5) * resolution
            within = (centers >= lower[axis]) & (centers <= upper[axis])
            shape = [1, 1, 1, 1]
            shape[axis + 1] = size
            safe &= within.reshape(shape)
    return safe


def numpy_map_features(snapshots, clearance_m, bounds=None, mode="cube",
                       device=None):
    """Batch compatible snapshots and return immutable NumPy masks per world."""
    snapshots = tuple(snapshots)
    if not snapshots:
        return ()
    first = snapshots[0].spec
    if any((s.spec.shape != first.shape or s.spec.origin != first.origin or
            s.spec.resolution != first.resolution) for s in snapshots):
        raise ValueError("batched maps must share shape, origin and resolution")
    states = np.stack([s.state for s in snapshots])
    frontiers = batched_frontier_mask(states, device=device)
    safe = batched_clearance_mask(states, resolution=first.resolution,
        clearance_m=clearance_m, origin=first.origin, bounds=bounds,
        mode=mode, device=device)
    frontiers = frontiers.cpu().numpy()
    safe = safe.cpu().numpy()
    result = []
    for index in range(len(snapshots)):
        world_safe = safe[index]
        world_frontier = frontiers[index]
        world_safe.setflags(write=False)
        world_frontier.setflags(write=False)
        result.append((world_safe, world_frontier))
    return tuple(result)
