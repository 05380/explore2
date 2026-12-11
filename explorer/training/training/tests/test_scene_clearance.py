import numpy as np
import pytest
from racer_rmappo.scene_clearance import primitive_distance, surface_gap_bounds


def fixture(shape, size=(2., 2., 2.)):
    return dict(shape=shape, position_m=[0., 0., 0.], size_m=list(size))


@pytest.mark.parametrize('shape,points,expected', [
    ('sphere', [[0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 2, 1]], [-1, 0, 1, 2]),
    ('cylinder', [[0, 0, 0], [1, 0, 0], [0, 0, 2], [2, 0, 2]], [-1, 0, 1, np.sqrt(2)]),
    ('box', [[0, 0, 0], [1, 0, 0], [2, 0, 0], [2, 2, 1]], [-1, 0, 1, np.sqrt(2)]),
])
def test_known_surface_and_interior_distances(shape, points, expected):
    assert np.allclose(primitive_distance(points, fixture(shape)), expected)


def test_sphere_box_corner_is_not_sphere_surface():
    p = [[2., 2., 0.]]
    assert primitive_distance(p, fixture('sphere'))[0] == pytest.approx(np.sqrt(8)-1)
    assert primitive_distance(p, fixture('sphere'), enclosing_box=True)[0] == pytest.approx(np.sqrt(2))


@pytest.mark.parametrize('shape,size', [('sphere', (2, 3, 4)), ('cylinder', (2, 3, 4))])
def test_nonuniform_shape_keeps_conservative_box(shape, size):
    points = [[3., 3., 3.], [0., 0., 0.]]
    assert np.array_equal(primitive_distance(points, fixture(shape, size)), primitive_distance(points, fixture('box', size)))


def test_unsafe_clearance_and_ground_remain_failures():
    ob = dict(shape='sphere', size_m=[2, 2, 2], position_m=[0, 0, 3])
    assert surface_gap_bounds([[2.2, 0, 3]], [ob], .3437)[0] < 1
    assert surface_gap_bounds([[20, 0, 1.2]], [ob], .3437)[0] < 1
    assert surface_gap_bounds([[0, 0, 3]], [ob], .3437)[0] < 0


def test_distance_translation_and_random_surface_reference():
    rng = np.random.default_rng(4)
    directions = rng.normal(size=(100, 3));directions /= np.linalg.norm(directions, axis=1)[:, None]
    radii = rng.uniform(1.1, 5, size=100)
    ob = fixture('sphere');ob['position_m'] = [4, -2, 6]
    points = directions*radii[:, None] + ob['position_m']
    assert np.allclose(primitive_distance(points, ob), radii-1)


@pytest.mark.parametrize('bad', ['nan', 'negative_size', 'rotation', 'unknown_shape', 'empty'])
def test_invalid_geometry_fails_closed(bad):
    ob = fixture('sphere');points = [[0, 0, 3]]
    if bad == 'nan': points = [[float('nan'), 0, 3]]
    if bad == 'negative_size': ob['size_m'][0] = -1
    if bad == 'rotation': ob['rotation_deg'] = [0, 0, 45]
    if bad == 'unknown_shape': ob['shape'] = 'mesh'
    if bad == 'empty': points = []
    with pytest.raises(ValueError): primitive_distance(points, ob)


@pytest.mark.parametrize('position,expected', [([1.8, 1.8, 3.], True), ([1.8, 0., 3.], False)])
def test_training_physical_audit_uses_surface_without_relaxing_limit(position, expected):
    from types import SimpleNamespace
    from racer_rmappo.candidate_ppo import _audit_physics
    from racer_rmappo.scene_clearance import PROTOCOL
    physical = dict(position_m=position,velocity_mps=[0.,0.,0.],acceleration_mps2=0.,yaw_rate_rps=0.,tracking_error_m=0.)
    report = dict(trace=[dict(substeps=[physical],episode_id='e',finite=True,collision=False,out_of_bounds=False)],
        episodes=[dict(episode_id='e',initial_position_m=position)],transitions=[],decisions=[dict(observation_wall_s=0.)],checks={})
    cfg = dict(scene=dict(obstacles=[dict(shape='sphere',position_m=[0.,0.,3.],size_m=[2.,2.,2.])]))
    task = dict(map=dict(surveyed_launch_min_m=[-2,-2,0],surveyed_launch_max_m=[2,2,4]),planning=dict(tracking_margin_m=.15))
    limits = SimpleNamespace(radius=.3437,obstacle_gap=1.,speed=2.,ascent=.5,descent=.5,acceleration=2.,yaw_rate=1.)
    probe = SimpleNamespace(physics_dt=1/120,timing=SimpleNamespace(report=lambda:dict(valid=True)))
    _audit_physics(report,cfg,task,limits,probe)
    assert report['checks']['obstacle_gap'] == expected
    assert all(v for k,v in report['checks'].items() if k!='obstacle_gap')
    assert report['clearance_audit_protocol'] == PROTOCOL
    assert report['metrics']['min_enclosing_box_surface_gap_lower_bound_m'] < 1.
