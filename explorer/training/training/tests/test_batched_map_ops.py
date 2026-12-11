import numpy as np
import pytest
import torch

from racer_rmappo.batched_map_ops import (
    batched_clearance_mask, batched_frontier_mask, numpy_map_features)
from racer_rmappo.exploration_mapping import MapSnapshot, MapSpec, FREE, OCCUPIED, UNKNOWN
from racer_rmappo.exploration_planning import clearance_mask


def snapshot(state, episode="one", resolution=.5, origin=(-3., -4., 0.)):
    state = np.asarray(state, dtype=np.int8)
    spec = MapSpec(origin, state.shape, resolution)
    seen = state != UNKNOWN
    return MapSnapshot(spec, episode, 7, 2., state, seen,
                       np.zeros_like(state, dtype=bool))


def scalar_frontier(state):
    unknown = state == UNKNOWN
    result = np.zeros_like(unknown)
    for axis in range(3):
        high, low = [slice(None)] * 3, [slice(None)] * 3
        high[axis], low[axis] = slice(1, None), slice(None, -1)
        result[tuple(high)] |= unknown[tuple(low)]
        result[tuple(low)] |= unknown[tuple(high)]
    return result & (state == FREE)


@pytest.mark.parametrize("mode", ["cube", "whole_voxel_euclidean"])
@pytest.mark.parametrize("clearance", [0., .5, 1., 1.5])
@pytest.mark.parametrize("bounded", [False, True])
def test_batched_map_features_are_voxel_exact(mode, clearance, bounded):
    rng = np.random.default_rng(481)
    states = rng.choice([UNKNOWN, FREE, OCCUPIED], size=(4, 11, 9, 7),
                        p=[.3, .55, .15]).astype(np.int8)
    snaps = [snapshot(state, f"world_{i}") for i, state in enumerate(states)]
    bounds = ((-2.25, -3.25, .75), (1.25, -.25, 2.75)) if bounded else None
    actual_safe = batched_clearance_mask(states, resolution=.5,
        clearance_m=clearance, origin=(-3., -4., 0.), bounds=bounds, mode=mode)
    actual_frontier = batched_frontier_mask(states)
    for index, snap in enumerate(snaps):
        np.testing.assert_array_equal(actual_safe[index].cpu(),
            clearance_mask(snap, clearance, bounds, mode))
        np.testing.assert_array_equal(actual_frontier[index].cpu(),
            scalar_frontier(states[index]))
    exported = numpy_map_features(snaps, clearance, bounds, mode)
    assert len(exported) == 4
    for index, (safe, frontier) in enumerate(exported):
        assert not safe.flags.writeable and not frontier.flags.writeable
        np.testing.assert_array_equal(safe, actual_safe[index])
        np.testing.assert_array_equal(frontier, actual_frontier[index])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_and_cpu_map_features_are_identical():
    rng = np.random.default_rng(982)
    states = rng.choice([UNKNOWN, FREE, OCCUPIED], size=(4, 60, 60, 10),
                        p=[.45, .45, .1]).astype(np.int8)
    kwargs = dict(resolution=.5, clearance_m=1.15, origin=(-15., -15., 0.),
                  bounds=((-14., -14., .5), (14., 14., 4.5)),
                  mode="whole_voxel_euclidean")
    cpu = batched_clearance_mask(states, **kwargs, device="cpu")
    cuda = batched_clearance_mask(states, **kwargs, device="cuda").cpu()
    np.testing.assert_array_equal(cuda, cpu)
    np.testing.assert_array_equal(
        batched_frontier_mask(states, "cuda").cpu(),
        batched_frontier_mask(states, "cpu"))


def test_incompatible_snapshot_geometry_is_rejected():
    a = snapshot(np.full((4, 4, 4), FREE, np.int8))
    b = snapshot(np.full((5, 4, 4), FREE, np.int8))
    with pytest.raises(ValueError, match="share"):
        numpy_map_features([a, b], 1.)
