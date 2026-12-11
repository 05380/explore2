"""Lidar geometry, rolling acquisition, unknown-space semantics and policy wiring."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import math

import pytest
import torch

from racer_rmappo.mid360_contract import (configure_native_perception, configure_vehicle_geometry,
    require_sensor_compatibility, validate_mid360)
from racer_rmappo.mid360_sensor import (RollingMid360, LidarSensorHistory, mount_rotation,
    scan_directions, self_blocked, ray_box_distance, spherical_range_image)
from racer_rmappo.gpu_exploration_map import GpuObservedSwarmMap, FREE, UNKNOWN, OCCUPIED
from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config

ROOT = Path(__file__).resolve().parents[2]


def config(dynamic=False):
    # Retain v3 static regression coverage; dynamic integration is exercised in
    # test_pedestrians.py with the current default v4 configuration.
    name = ('exploration_student_mid360_sixteen_agent_50hz.yaml' if dynamic else
            'exploration_student_mid360_sixteen_agent_50hz_v3_static.yaml')
    return load_velocity_exploration_config(ROOT/'configs'/name)


def sensor_config():
    cfg = deepcopy(config()['perception'])
    cfg.update(point_rate_hz=6000, mapping_ray_stride=1)
    return cfg


def state(worlds=2, agents=2):
    s = torch.zeros(worlds, agents, 13)
    s[..., 3] = 1.
    s[..., 2] = 1.5
    s[:, 1, 1] = 3.
    return s


def sensor(cfg=None, raycast=None, worlds=2):
    if raycast is None:
        raycast = lambda start, dirs, far: torch.full(start.shape[:-1], 5.)
    return RollingMid360(cfg or sensor_config(), [20,20], [[] for _ in range(worlds)],
                        [[0,0,0] for _ in range(worlds)], agents_per_world=2,
                        physics_dt=1/150, peer_dimensions_m=[.485,.433,.263], device='cpu', raycast=raycast)


def test_real_airframe_and_camera_free_runtime_contract():
    c = config()
    assert 'camera' not in c
    assert c['vehicle']['dimensions_m'] == [.485,.433,.263]
    assert c['perception']['mount_rpy_deg'] == [0,15,0]
    assert c['perception']['point_rate_hz']/c['perception']['scan_hz'] == 20000
    native = {'camera': {'unused': True}}
    configure_native_perception(native, c)
    assert native['lidar'] == c['perception']
    assert 'camera' not in native
    vehicle = {'geometry': {}}
    configure_vehicle_geometry(vehicle, c)
    assert vehicle['geometry']['height_m'] == .263


def test_camera_checkpoints_and_changed_extrinsics_are_rejected():
    c = config()
    require_sensor_compatibility(c, deepcopy(c))
    with pytest.raises(ValueError, match='lidar contract'):
        require_sensor_compatibility({'perception': {}}, c)
    changed = deepcopy(c)
    changed['perception']['mount_rpy_deg'][1] = 5
    with pytest.raises(ValueError, match='lidar contract'):
        require_sensor_compatibility(c, changed)


def test_mid360_rejects_reward_geometry_different_from_physical_vehicle():
    c=config()
    c['reward']['vehicle_dimensions_m']=[.4,.5,.25]
    with pytest.raises(ValueError,match='reward vehicle dimensions'):
        validate_mid360(c)


@pytest.mark.parametrize('key,value', [('scan_hz', 13), ('no_return_policy','free'), ('min_range_m',50)])
def test_invalid_timing_and_semantics_rejected(key, value):
    c = config(); c['perception'][key] = value
    with pytest.raises(ValueError):
        validate_mid360(c)


def test_lidar_rejects_front_camera_blind_penalty_and_legacy_velocity_teacher():
    c=config()
    assert c['reward']['blind_motion_weight'] == 0
    bad=deepcopy(c); bad['reward']['blind_motion_weight']=.01
    with pytest.raises(ValueError,match='blind-motion'):
        validate_mid360(bad)
    bad=deepcopy(c); bad['training_teacher']['enabled']=True
    with pytest.raises(ValueError,match='velocity teacher'):
        validate_mid360(bad)


def test_positive_pitch_is_nose_down_and_full_azimuth_coverage():
    cfg = sensor_config()
    rot = mount_rotation(cfg)
    front = rot @ torch.tensor([1.,0.,0.])
    torch.testing.assert_close(front, torch.tensor([math.cos(math.pi/12),0.,-math.sin(math.pi/12)]))
    rays = scan_directions(torch.arange(20000), cfg)
    elev = torch.rad2deg(torch.asin(rays[:,2]))
    assert -7 <= elev.min() and elev.max() <= 52
    az = torch.atan2(rays[:,1],rays[:,0])
    assert az.min() < -3.13 and az.max() > 3.13
    # A rotated 360-degree envelope tilts opposite directions at front/back.
    back = rot @ torch.tensor([-1.,0.,0.])
    assert front[2] < 0 and back[2] > 0
    assert not torch.allclose(rays[:600], rays[600:1200])


def test_self_occlusion_and_parallel_box_rays():
    cfg = sensor_config()
    rays = torch.tensor([[0.,0.,-1.], [0.,0.,1.]])
    assert self_blocked(rays,cfg).tolist() == [True,False]
    dist = ray_box_distance(torch.tensor([[-2.,0.,0.],[-2.,2.,0.]]),
                            torch.tensor([[1.,0.,0.],[1.,0.,0.]]), [0,0,0], [2,2,2])
    assert dist[0] == 1 and torch.isinf(dist[1])


def test_range_image_keeps_nearest_return_and_marks_missing_invalid():
    cfg = sensor_config()
    points = torch.tensor([[[2.,0.,0.],[4.,0.,0.],[0.,3.,0.]]])
    image, valid = spherical_range_image(points, torch.tensor([[True,True,False]]),cfg)
    assert valid.sum() == 1
    assert image[valid].item() == pytest.approx(2/40)
    assert torch.all(image[~valid] == 1)


def test_scan_publishes_at_10hz_and_reads_do_not_advance_time():
    lidar = sensor(); s = state()
    assert not lidar.capture()['fresh'].any()
    for _ in range(14):
        lidar.advance(s,s)
        assert not lidar.capture()['fresh'].any()
    lidar.advance(s,s)
    packet = lidar.capture()
    assert packet['fresh'].all() and packet['valid_image'].any()
    torch.testing.assert_close(packet['frame_end_s'],torch.full((2,),.1))
    assert not lidar.capture()['fresh'].any()
    lidar.advance(s,s)
    assert lidar.capture()['frame_age_s'][0] == pytest.approx(1/150)


def test_rolling_origins_use_top_offset_and_acquisition_pose():
    cfg = sensor_config(); cfg['self_occlusion_boxes'] = []
    lidar = sensor(cfg); s = state()
    for _ in range(15):
        after = s.clone(); after[...,0] += .01
        lidar.advance(s,after); s = after
    packet = lidar.capture()
    starts = packet['ray_starts_local'][0,0]
    assert starts[0,0] < .001 and starts[-1,0] > .149
    torch.testing.assert_close(starts[:,2], torch.full_like(starts[:,2],1.62))
    assert starts[:,0].unique().numel() == lidar.points
    times = packet['point_time_offsets_s']
    assert -.1 < times.min() < -.099 and -.001 < times.max() < 0
    assert torch.all(times[1:] > times[:-1])


def test_reset_clears_partial_scan_without_erasing_other_world():
    lidar = sensor(); s = state()
    for _ in range(8): lidar.advance(s,s)
    lidar.reset_indices([0])
    for _ in range(7): lidar.advance(s,s)
    packet = lidar.capture()
    assert packet['fresh'].tolist() == [False,True]
    assert not packet['valid_image'][0].any()
    for _ in range(8): lidar.advance(s,s)
    packet = lidar.capture()
    assert packet['fresh'].tolist() == [True,False]
    lidar.reset_indices([0])
    assert not lidar.capture()['valid_image'][0].any()
    assert torch.isnan(lidar.latest_ranges[0]).all()


def test_missing_returns_and_peers_are_not_permanent_map_obstacles():
    cfg = sensor_config(); cfg['self_occlusion_boxes'] = []
    lidar = sensor(cfg,lambda start,dirs,far: torch.full(start.shape[:-1],torch.inf))
    # A large peer catches rays while static geometry returns nothing.
    lidar.peer_dimensions = [2.,2.,2.]
    s = state()
    for _ in range(15): lidar.advance(s,s)
    p = lidar.capture()
    assert p['valid_image'].any()
    assert torch.isnan(p['ranges']).all()


def make_map(worlds=2):
    return GpuObservedSwarmMap(worlds,2,sensor_config(),size_m=[20,20,5],resolution_m=.5,
        responsibility_grid=[2,1],responsibility_regions=2,device='cpu')


def test_radial_map_hits_invalid_rays_and_no_clearing_behind_surface():
    mapper = make_map()
    starts = torch.tensor([0.,0.,1.25]).expand(2,2,3,3).clone()
    directions = torch.tensor([[1.,0.,0.],[0.,1.,0.],[0.,-1.,0.]]).expand_as(starts).clone()
    ranges = torch.tensor([2.25,torch.nan,torch.inf]).expand(2,2,3).clone()
    result = mapper.fuse_lidar(starts,directions,ranges,world_mask=torch.tensor([True,False]))
    assert result['hit_rays'][0].tolist() == [1,1]
    assert (mapper.state[1] == UNKNOWN).all()
    assert mapper.state[0,2,20,24] == OCCUPIED
    assert mapper.state[0,2,20,22] == FREE
    assert mapper.state[0,2,20,26] == UNKNOWN
    assert mapper.state[0,2,24,20] == UNKNOWN
    assert mapper.state[0,2,16,20] == UNKNOWN
    again = mapper.fuse_lidar(starts,directions,ranges,world_mask=torch.tensor([True,False]))
    assert again['team_unique_new_free_voxels'].sum() == 0


def test_history_only_shifts_on_new_scan_and_resets_validity():
    h = LidarSensorHistory(2,2,4,40,64,device='cpu')
    image = torch.full((2,2,40,64),.25); valid = torch.ones_like(image,dtype=torch.bool)
    h.append_scan(image,valid,torch.tensor([True,False]))
    before = h.depth.clone()
    h.append_scan(image*.5,valid,torch.tensor([False,False]))
    torch.testing.assert_close(h.depth,before)
    assert h.validity[0].sum() == 2*40*64
    h.reset_indices([0])
    assert (h.depth == 1).all() and not h.validity.any()


def test_actor_consumes_masks_age_and_scores_both_actions():
    from test_student_viewpoint_policy import observation
    from racer_rmappo.velocity_exploration_model import make_velocity_actor
    actor = make_velocity_actor(config())
    obs = observation(1,2)
    obs['depth'] = torch.rand(1,2,8,40,64)
    obs['range_validity'] = torch.ones_like(obs['depth'])
    obs['sensor_age'] = torch.zeros(1,2,1)
    obs['scan_metadata'] = torch.zeros(1,2,8,8)
    obs['scan_available'] = torch.ones(1,2,8,dtype=torch.bool)
    obs['goal_status'] = torch.zeros(1,2,3)
    hidden = actor.initial_hidden(1,2,'cpu')
    assert actor.depth_encoder.network[0].in_channels == 2
    action, logp, _, _ = actor.step(obs,hidden)
    rescored, _, _ = actor.evaluate_actions(obs,hidden,action)
    torch.testing.assert_close(logp,rescored,atol=1.e-4,rtol=1.e-4)
    (-rescored.mean()).backward()
    assert torch.isfinite(actor.depth_encoder.network[0].weight.grad).all()


def test_teacher_uses_tilted_full_azimuth_lidar_geometry():
    from racer_rmappo.observed_viewpoint_reference_v3 import ObservedViewpointReferenceV3
    c = config(); mapper = make_map()
    teacher = ObservedViewpointReferenceV3(mapper,c['vehicle'],policy_hz=50,
        settings=c['mapping']['viewpoint_reference'],
        flight_bounds=(torch.tensor([-9.,-9.,.5]),torch.tensor([9.,9.,4.5])))
    assert teacher.camera_max == 40
    assert (teacher.rays[:,0] < 0).any() and (teacher.rays[:,0] > 0).any()
    assert torch.all(teacher.axial == 1)
    gain = teacher.gain(torch.tensor([[0.,0.,2.]]),torch.zeros(1),torch.zeros(1,dtype=torch.long),
                        torch.zeros(1,dtype=torch.long))
    assert torch.isfinite(gain).all()


def test_backend_does_not_fuse_or_push_history_twice_for_one_scan():
    from racer_rmappo.velocity_isaac_backend import VelocityExplorationIsaacBackend
    lidar = sensor(); s = state()
    b = VelocityExplorationIsaacBackend.__new__(VelocityExplorationIsaacBackend)
    b.probe = SimpleNamespace(capture_depth=lambda **kw: lidar.capture(kw.get('world_mask')),state=lambda **kw:s)
    b.mapper = make_map(); b.scheduler = SimpleNamespace(active_region=torch.tensor([[0,1],[0,1]]))
    b.history = LidarSensorHistory(2,2,4,40,64,device='cpu')
    b.sensor_age = torch.zeros(2); b.survivors=None
    b.num_worlds=2; b.num_agents=2; b.device=torch.device('cpu')
    for _ in range(15): lidar.advance(s,s)
    _,first = b._capture_lidar(None)
    score = b.mapper.score.clone(); history = b.history.depth.clone()
    _,second = b._capture_lidar(None)
    torch.testing.assert_close(b.mapper.score,score)
    torch.testing.assert_close(b.history.depth,history)
    assert second['team_unique_new_free_voxels'].sum() == 0
    assert first['hit_rays'].sum() > 0


def test_observation_snapshot_survives_next_scan_and_reset():
    from racer_rmappo.velocity_isaac_backend import VelocityExplorationIsaacBackend
    b = VelocityExplorationIsaacBackend.__new__(VelocityExplorationIsaacBackend)
    b.history = LidarSensorHistory(2,2,4,40,64,device='cpu')
    b.is_lidar=True; b.cfg=config(); b.sensor_age=torch.zeros(2); b.num_agents=2
    b._lidar_now_s=torch.zeros(2)
    b.previous_action=torch.zeros(2,2,4); b.episodes=SimpleNamespace(steps=torch.zeros(2))
    b.observations=SimpleNamespace(build=lambda s,history,*args: ({'depth':history},{},None,{}))
    obs = b._build(state())[0]
    b.history.append_scan(torch.zeros(2,2,40,64),torch.ones(2,2,40,64,dtype=torch.bool),torch.tensor([True,True]))
    assert (obs['depth'] == 1).all() and not obs['range_validity'].any()
    obs = b._build(state())[0]
    b.history.reset_indices([0])
    assert obs['range_validity'][0].any()


def test_real_warp_mesh_intersection_keeps_wall_points_fixed_while_vehicle_moves(tmp_path):
    wp = pytest.importorskip('warp')
    wp.config.kernel_cache_dir = str(tmp_path/'warp_cache')
    cfg = sensor_config(); cfg['self_occlusion_boxes'] = []
    lidar = RollingMid360(cfg, [20,20], [[dict(shape='box',position_m=[4.,0.,2.5],size_m=[.2,20.,5.])]],
        [[0,0,0]], agents_per_world=2, physics_dt=1/150,
        peer_dimensions_m=[.485,.433,.263], device='cpu')
    s = state(1)
    for _ in range(15):
        after = s.clone(); after[...,0] += .01
        lidar.advance(s,after); s = after
    packet = lidar.capture()
    points = packet['ray_starts_local']+packet['ray_directions']*packet['ranges'][...,None]
    valid = torch.isfinite(packet['ranges'])
    wall = valid & (points[...,2] > .02)
    assert wall.sum() > 20
    torch.testing.assert_close(points[...,0][wall],torch.full_like(points[...,0][wall],3.9),atol=2.e-5,rtol=0)
    lidar.close()


def training_backend_fixture():
    """Real CPU observation/teacher/actor code with only physics replaced."""
    from racer_rmappo.gpu_exploration_map import ResponsibilityScheduler
    from racer_rmappo.learned_viewpoint import LearnedViewpointReference
    from racer_rmappo.velocity_observation import VelocityObservationBuilder
    from racer_rmappo.student_viewpoint_backend import StudentViewpointIsaacBackend
    c = config()
    c['mapping']['large_patch_cleanup']['enabled'] = False
    # Small CPU scene/team; keep the actual MID360 and actor feature contracts.
    c['perception'] = sensor_config()
    c['perception']['point_rate_hz'] = 60000
    b = StudentViewpointIsaacBackend.__new__(StudentViewpointIsaacBackend)
    b.cfg=c; b.num_worlds=1; b.num_agents=2; b.device=torch.device('cpu'); b.is_lidar=True
    b.training_mode=True; b._lidar_now_s=torch.zeros(1)
    b.sensor_age=torch.zeros(1); b.survivors=None; b.patch_cleanup=None
    b.mapper=GpuObservedSwarmMap(1,2,c['perception'],size_m=[20,20,5],resolution_m=.5,
        responsibility_grid=[2,1],responsibility_regions=2,device='cpu')
    b.scheduler=ResponsibilityScheduler(1,agents=2,region_centers_xy=b.mapper.region_centers_xy,device='cpu')
    b.flight_lower=torch.tensor([-9.,-9.,.5]); b.flight_upper=torch.tensor([9.,9.,4.5])
    b.viewpoint_reference=LearnedViewpointReference(b.mapper,c['student_viewpoint'],policy_hz=50,
        flight_bounds=(b.flight_lower,b.flight_upper))
    b.observations=VelocityObservationBuilder(b.mapper,b.scheduler,local_shape_zyx=(8,16,16),
        episode_steps=30000,reference_mode='learned_viewpoint_pose_v1',
        viewpoint_reference=b.viewpoint_reference,flight_bounds=(b.flight_lower,b.flight_upper),
        critic_agent_state_dim=40,critic_state_version='normalized_position_v2')
    b.history=LidarSensorHistory(1,2,c['observation']['depth_frame_stack'],40,64,device='cpu')
    from racer_rmappo.explorable_volume import ExplorableVolumeReference
    from racer_rmappo.gpu_scene_clearance import GpuStaticSceneClearance
    b.volume_reference=ExplorableVolumeReference(b.mapper,[[]])
    b.clearance=GpuStaticSceneClearance([[]],c['vehicle']['dimensions_m'],device='cpu')
    b.previous_action=torch.zeros(1,2,4); b.episodes=SimpleNamespace(steps=torch.zeros(1,dtype=torch.long))
    b.control_steps=0; b._global_cache=None; b._global_cache_key=None; b._global_regions=None
    b._lidar_map_changed=False
    lidar=sensor(c['perception'],worlds=1)
    s=state(1); s[...,2]=2.5
    b.probe=SimpleNamespace(capture_depth=lambda **kw:lidar.capture(kw.get('world_mask')),state=lambda **kw:s)
    return b,lidar,s


def test_mid360_training_chain_to_teacher_and_both_action_heads():
    from racer_rmappo.student_pose_teacher import StudentPoseTeacher
    from racer_rmappo.velocity_exploration_model import make_velocity_actor
    from racer_rmappo.learned_viewpoint import pose_supervision_loss
    b,lidar,s=training_backend_fixture()
    # Populate the map through a scripted acquisition history, not by marking
    # unseen voxels free. One stationary scan need not establish a safe goal:
    # a top-mounted lidar has a real below-body blind region.
    for height in (1., 1.5, 2., 2.5):
        for angle in (0.,math.pi/2,math.pi,3*math.pi/2):
            s[...,2]=height
            s[...,3]=math.cos(angle/2); s[...,6]=math.sin(angle/2)
            for _ in range(15): lidar.advance(s,s)
            b._capture_lidar(None)
            b.control_steps+=5; b.episodes.steps+=5
    assert (b.mapper.state == FREE).any() and (b.mapper.state == UNKNOWN).any()
    b.viewpoint_reference.update(s,b.scheduler.active_region,b.episodes.steps)
    obs,critic,_,_=b._build(s)
    assert obs['range_validity'].any()
    assert obs['observed_global'].shape == (1,2,7,4,24,24)
    assert critic['agent_state'].shape == (1,2,40)
    teacher=StudentPoseTeacher(b)
    before=b.viewpoint_reference.positions.clone()
    labels=teacher.labels(obs)
    assert labels['teacher_pose_mask'][...,:3].any(), 'actual lidar map should admit a teacher motion target'
    assert labels['teacher_pose_mask'][...,3].any()
    assert set(labels) == {'teacher_poses','teacher_pose_mask'}
    assert not any('teacher' in key for key in obs)
    torch.testing.assert_close(b.viewpoint_reference.positions,before)
    actor=make_velocity_actor(b.cfg)
    hidden=actor.initial_hidden(1,2,'cpu')
    action,logp,_,_=actor.step(obs,hidden)
    score,_,_,goal_means=actor.evaluate_actions(obs,hidden,action,return_goal_means=True)
    torch.testing.assert_close(logp,score,atol=1.e-4,rtol=1.e-4)
    pose_loss=pose_supervision_loss(goal_means,labels['teacher_poses'],labels['teacher_pose_mask'])
    pose_loss.backward()
    assert actor.goal_mean.weight.grad.abs().sum() > 0
    assert actor.action_mean.weight.grad is None  # No teacher velocity supervision.
    actor.zero_grad(set_to_none=True)
    score=actor.evaluate_actions(obs,hidden,action.detach())[0]
    (-score.mean()).backward()
    assert actor.goal_mean.weight.grad.abs().sum() > 0
    assert actor.action_mean.weight.grad.abs().sum() > 0
    assert actor.depth_encoder.network[0].weight.grad.abs().sum() > 0
    # Holding a goal masks goal likelihood, but leaves the motion head active.
    obs['goal_due'].fill_(False)
    actor.zero_grad(set_to_none=True)
    score=actor.evaluate_actions(obs,hidden,action.detach())[0]
    (-score.mean()).backward()
    assert actor.goal_mean.weight.grad.abs().sum() == 0
    assert actor.action_mean.weight.grad.abs().sum() > 0
    lidar.close()


def test_mid360_empty_map_does_not_supervise_camera_search_spin():
    from racer_rmappo.student_pose_teacher import StudentPoseTeacher
    b,lidar,s=training_backend_fixture()
    b.viewpoint_reference.update(s,b.scheduler.active_region,b.episodes.steps)
    obs,_,_,_=b._build(s)
    teacher=StudentPoseTeacher(b)
    labels=teacher.labels(obs)
    assert not teacher.reference.initialized.any()  # Wait for a real scan.
    assert not labels['teacher_pose_mask'].any()
    b.history.ready.fill_(True)  # A received scan may still contain no usable returns.
    labels=teacher.labels(obs)
    assert teacher.reference.initialized.all()
    assert not teacher.reference.motion_valid.any()
    assert not labels['teacher_pose_mask'].any()
    lidar.close()


def test_lidar_diagnostics_distinguish_no_return_from_clear_distance():
    b,lidar,s=training_backend_fixture()
    b._capture_lidar(None)
    d=b._lidar_diagnostics()
    assert not d['lidar_has_valid_return'].any()
    assert torch.all(d['lidar_minimum_valid_range_m'] == -1)
    assert not d['lidar_frame_fresh'].any()
    for _ in range(15): lidar.advance(s,s)
    b._capture_lidar(None)
    d=b._lidar_diagnostics()
    assert d['lidar_frame_fresh'].all() and d['lidar_has_valid_return'].all()
    assert (d['lidar_valid_bin_fraction'] > 0).all()
    assert (d['lidar_minimum_valid_range_m'] > 0).all()
    assert torch.all(d['lidar_frame_age_s'] == 0)
    lidar.close()
