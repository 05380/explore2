"""Free-only MISS, real-hit occlusion, invalid frames and archived contracts."""
import numpy as np
import pytest
from racer_rmappo.depth_returns import HIT, MISS, INVALID, ISAAC_RTX, classify_depth_returns
from racer_rmappo.exploration_mapping import (
    MapSpec, ObservedVoxelMap, FrameStamp, FREE, OCCUPIED, UNKNOWN,
    project_depth_rays, ray_cells, _ray_cells_mask,
)

CAM = dict(width=3, height=3, fx=2., fy=2., cx=1., cy=1., min_depth_m=.2,
           max_depth_m=10., mount_position_body_m=[0., 0., 0.],
           forward_axis_body=[1., 0., 0.], up_axis_body=[0., 0., 1.],
           depth_return_contract=ISAAC_RTX, render_min_depth_m=.01)
POS, QUAT = [0., .125, .125], [1., 0., 0., 0.]


def make_map():
    return ObservedVoxelMap(MapSpec((0., -4., -4.), (48, 32, 32), .25), 'test')


def frame(value):
    a = np.full((3, 3), np.nan)
    a[1, 1] = value
    return a


def fuse(mapper, depth, seq=0, **kwargs):
    return mapper.fuse(depth, POS, QUAT, CAM, FrameStamp('test', 'a', seq, float(seq)), stride=1, **kwargs)


def test_explicit_contract_and_legacy_replay():
    values = np.array([0., np.nan, -np.inf, np.inf, -.1, .1, .2, 10., 10.1])
    assert classify_depth_returns(values, CAM).tolist() == [0, 0, 0, 2, 0, 0, 1, 1, 2]
    legacy = {k: v for k, v in CAM.items() if k != 'depth_return_contract'}
    assert classify_depth_returns(values, legacy).tolist() == [0, 0, 0, 0, 0, 0, 1, 1, 0]
    with pytest.raises(ValueError, match='contract'):
        classify_depth_returns(values, dict(CAM, depth_return_contract='typo'))
    with pytest.raises(ValueError, match='near clip'):
        classify_depth_returns(values, dict(CAM, render_min_depth_m=.2))


@pytest.mark.parametrize('value', [np.inf, 11.])
def test_miss_clears_only_bounded_ray_and_creates_no_far_obstacle(value):
    mapper = make_map()
    result = fuse(mapper, frame(value))
    snap = mapper.snapshot()
    assert result.valid_rays == 1 and result.occupied_updates == 0
    assert not np.any(snap.state == OCCUPIED)
    for x in (.375, 2.125, 9.875):
        assert snap.state[snap.spec.index([x, .125, .125])] == FREE
    for point in ([10.125, .125, .125], [4.125, 1.125, .125]):
        assert snap.state[snap.spec.index(point)] == UNKNOWN
    assert fuse(mapper, frame(value), seq=1).new_sensor_voxels == 0
    assert not fuse(mapper, frame(value), seq=1).accepted


def test_hit_at_range_limit_is_still_an_obstacle():
    mapper = make_map()
    fuse(mapper, frame(10.))
    snap = mapper.snapshot()
    assert snap.state[snap.spec.index([10., .125, .125])] == OCCUPIED


def test_surface_occludes_and_hit_wins_over_other_miss_ray_in_same_cell():
    mapper = make_map()
    depth = frame(3.1)
    fuse(mapper, depth)
    snap = mapper.snapshot()
    assert snap.state[snap.spec.index([2., .125, .125])] == FREE
    assert snap.state[snap.spec.index([3.1, .125, .125])] == OCCUPIED
    assert snap.state[snap.spec.index([4., .125, .125])] == UNKNOWN
    camera = dict(CAM, fx=1000., fy=1000.)
    mapper = make_map()
    depth[:] = np.inf
    depth[1, 1] = 3.1
    mapper.fuse(depth, POS, QUAT, camera, FrameStamp('test', 'a', 0, 0.), stride=1)
    assert mapper.snapshot().state[mapper.spec.index([3.1, .125, .125])] == OCCUPIED


@pytest.mark.parametrize('value', [0., np.nan, -np.inf, -.2, .1])
def test_invalid_pixel_never_clears(value):
    mapper = make_map()
    assert fuse(mapper, frame(value)).valid_rays == 0
    assert not mapper.sensor_seen.any()


def test_invalid_whole_frame_rejected_without_consuming_stamp():
    mapper = make_map()
    result = fuse(mapper, np.full((3, 3), np.inf), frame_valid=False)
    assert not result.accepted and result.reason == 'invalid_frame'
    assert mapper.revision == 0 and not mapper.sensor_seen.any()
    assert fuse(mapper, frame(np.inf)).accepted


@pytest.mark.parametrize('kind', ['distance_to_image_plane', 'distance_to_camera'])
def test_mixed_rays_preserve_scalar_clipping_rotation_and_range(kind):
    depth = np.array([[np.inf, 3.1, np.nan], [0., 12., 4.1], [.1, 10., -np.inf]])
    q = [np.cos(.3), 0., 0., np.sin(.3)]
    starts, ends, hits = project_depth_rays(depth, POS, q, CAM, kind, 1)
    assert hits.tolist() == [False, True, False, True, True]
    scalar = np.zeros(make_map().spec.shape, bool)
    for a, b in zip(starts, ends):
        for idx in ray_cells(make_map().spec, a, b):
            scalar[idx] = True
    np.testing.assert_array_equal(scalar, _ray_cells_mask(make_map().spec, starts, ends))
    if kind == 'distance_to_camera':
        np.testing.assert_allclose(np.linalg.norm(ends[~hits] - POS, axis=1), 10.)
    else:
        forward = np.array([np.cos(.6), np.sin(.6), 0.])
        np.testing.assert_allclose((ends[~hits] - POS) @ forward, 10.)
