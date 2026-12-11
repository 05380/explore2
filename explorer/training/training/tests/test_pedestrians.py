"""Sensor -> tracks -> static fusion -> joint PPO policy, without Isaac."""
from copy import deepcopy
from types import SimpleNamespace
import math
import numpy as np
import pytest
import torch

from test_mid360 import config, state, sensor, sensor_config, make_map, training_backend_fixture
from racer_rmappo.pedestrian_scene import PedestrianScene, cylinder_hit
from racer_rmappo.pedestrian_perception import PedestrianPerception, detect_cylinders
from racer_rmappo.mid360_contract import validate_mid360, require_sensor_compatibility
from racer_rmappo.velocity_exploration_model import make_velocity_actor


def settings():
    return config(dynamic=True)['dynamic_pedestrians']


def scene(worlds=1):
    p = PedestrianScene.__new__(PedestrianScene)
    p.cfg = settings(); p.cfg['count'] = 1
    p.worlds, p.count, p.device = worlds, 1, torch.device('cpu')
    p.base = torch.tensor([[[3., 0., .875]]]).expand(worlds, -1, -1).clone()
    p.direction = torch.tensor([[[0., 1., 0.]]]).expand_as(p.base).clone()
    p.speed = torch.full((worlds, 1), .8)
    p.phase = torch.full((worlds, 1), p.cfg['path_half_length_m'])
    p.visual_ops = []
    return p


def cloud(x=3., y=0.):
    angle, z = np.meshgrid(np.linspace(0, 2*np.pi, 80, endpoint=False), np.linspace(.3, 1.7, 15))
    return np.stack((x+.3*np.cos(angle), y+.3*np.sin(angle), z), -1).reshape(-1, 3)


def detection(x, y=0.):
    return (np.array([x, y, .875]), .3, 1.75, np.arange(5))


def test_default_contract_and_incompatible_static_checkpoint():
    c = config(dynamic=True); validate_mid360(c)
    assert c['network']['critic_privileged_agent_dim'] == 38
    with pytest.raises(ValueError, match='pedestrian contract'):
        require_sensor_compatibility(config(), c)
    c['student_viewpoint'].pop('dynamic_obstacle_version')
    with pytest.raises(ValueError, match='enabled together'):
        validate_mid360(c)


@pytest.mark.parametrize('origin,direction,expected', [
    ([3, 0, 0], [-1, 0, 0], 2.), ([0, 0, 3], [0, 0, -1], 2.),
    ([0, 0, 0], [0, 0, 0], 0.), ([3, 0, 0], [1, 0, 0], math.inf),
    ([3, 0, 0], [0, 0, 1], math.inf), ([0, 0, 3], [1, 0, 0], math.inf),
    ([3, 1, 0], [-1, 0, 0], 3.),
])
def test_closed_cylinder_intersection(origin, direction, expected):
    result = cylinder_hit(torch.tensor(origin, dtype=torch.float32), torch.tensor(direction, dtype=torch.float32), torch.zeros(3), 1., 2.)
    assert float(result) == pytest.approx(expected)


def test_scene_path_placement_and_seed_are_reproducible():
    cfg = settings(); cfg['count'] = 2
    p = PedestrianScene(cfg, [[]], [40, 40, 5], [[0, 0, 1.5], [2, 0, 1.5]], device='cpu')
    q = PedestrianScene(cfg, [[]], [40, 40, 5], [[0, 0, 1.5], [2, 0, 1.5]], device='cpu')
    torch.testing.assert_close(p.base, q.base)
    position, velocity = p.state_at(torch.linspace(0, 60, 100)[None])
    assert (position[..., :2].abs() < 20).all() and torch.isfinite(velocity).all()


def test_swept_collision_and_approaching_command_cost():
    p = scene(); s = state(1); s[..., 2] = 1.
    s[0, 0, 0] = 1.
    end = s.clone(); end[0, 0, 0] = 5.
    assert p.collision(s, end, torch.zeros(1), .1, [.485, .433, .263])[0, 0]
    near, toward, _ = p.risks(s, torch.zeros(1), torch.tensor([[[2., .8, 0.], [0., 0., 0.]]]), [.485, .433, .263])
    _, away, _ = p.risks(s, torch.zeros(1), torch.tensor([[[-2., 0., 0.], [0., 0., 0.]]]), [.485, .433, .263])
    assert toward[0, 0] > away[0, 0]
    s[..., 2] = 4.; end[..., 2] = 4.
    assert not p.collision(s, end, torch.zeros(1), .1, [.485, .433, .263]).any()


def test_udepth_seam_3d_validation_and_wall_rejection():
    cfg = settings()['perception']
    for x in (3., -3.):
        d = detect_cylinders(cloud(x), np.zeros(3), cfg)
        assert len(d) == 1 and d[0][1] >= .3 and d[0][2] >= 1.75
    y, z = np.meshgrid(np.linspace(-2, 2, 150), np.linspace(.3, 2., 25))
    wall = np.stack((y*0+3, y, z), -1).reshape(-1, 3)
    assert not detect_cylinders(wall, np.zeros(3), cfg)
    floor = cloud(); floor[:, 2] = 0.
    assert not detect_cylinders(floor, np.zeros(3), cfg)
    d = detect_cylinders(np.concatenate((cloud(y=-1), cloud(y=1))), np.zeros(3), cfg)
    assert len(d) == 2


def test_kalman_velocity_stationary_person_dropout_and_selective_reset():
    p = PedestrianPerception(settings()['perception'], 2, 2, device='cpu')
    p.associate(1, 0, [detection(3)], 0.)
    for frame in range(25):
        p.associate(0, 0, [detection(3+frame*.08)], frame*.1)
    track = p.tracks[0][0][0]
    assert track.x[3] == pytest.approx(.8, abs=.05) and len(p.tracks[0][0]) == 1
    before = track.P.copy()
    obs = p.observation(state(), torch.tensor([2.9, 0.]))
    assert obs['dynamic_obstacle_valid'][0, 0, 0]
    assert track.predicted(2.9, p.cfg)[1].trace() > before.trace()
    # Querying between scans must not advance stored KF state repeatedly.
    np.testing.assert_array_equal(before, track.P)
    assert not p.observation(state(), torch.tensor([3.5, 0.]))['dynamic_obstacle_valid'][0].any()
    # No moving threshold: stationary suspects are never promoted to static.
    for frame in range(10): p.associate(1, 0, [detection(3)], frame*.1)
    assert p.observation(state(), torch.tensor([3.5, .9]))['dynamic_obstacle_valid'][1, 0, 0]
    p.reset_indices([0]); assert not p.tracks[0][0] and p.tracks[1][0]


def test_opposing_tracks_keep_velocities_with_reordered_detections():
    p = PedestrianPerception(settings()['perception'], 1, 2, device='cpu')
    for frame in range(30):
        detections = [detection(2+frame*.05, -.35), detection(5-frame*.05, .35)]
        p.associate(0, 0, detections[::-1] if frame % 2 else detections, frame*.1)
    tracks = sorted(p.tracks[0][0], key=lambda t: t.identity)
    assert len(tracks) == 2
    assert tracks[0].x[3] == pytest.approx(.5, abs=.05)
    assert tracks[1].x[3] == pytest.approx(-.5, abs=.05)


def test_timed_lidar_hits_human_before_wall_without_exporting_truth():
    cfg = sensor_config(); cfg.update(point_rate_hz=60000, self_occlusion_boxes=[])
    lidar = sensor(cfg, worlds=1); lidar.people = scene()
    s = state(1); s[..., 2] = 1.2
    for _ in range(15): lidar.advance(s, s)
    raw = lidar.capture()
    human = torch.isfinite(raw['ranges']) & (raw['ranges'] < 4.)
    assert human.any()
    assert not any('truth' in k or 'pedestrian' in k for k in raw)
    assert raw['point_cloud_local'].shape == (1, 2, 6000, 3)
    assert len(detect_cylinders(raw['point_cloud_local'][0, 0].numpy(), s[0, 0, :3].numpy(), settings()['perception'])) >= 1
    frozen = raw['point_cloud_local'].clone()
    lidar.advance(s, s)
    torch.testing.assert_close(lidar.capture()['point_cloud_local'], frozen, equal_nan=True)
    lidar.reset_indices([0]); assert torch.isnan(lidar.point_cloud_local).all()


def raw_cloud(points, now, worlds=1):
    points = torch.tensor(points, dtype=torch.float32)[None, None].expand(worlds, 2, -1, -1).clone()
    starts = torch.zeros_like(points); starts[..., 2] = 1.
    d = points-starts; ranges = d.norm(dim=-1)
    pose = torch.zeros(worlds, 2, 7); pose[..., 3] = 1.; pose[..., 2] = 1.
    return dict(point_cloud_local=points, frame_pose_local=pose, frame_end_s=torch.full((worlds,), now),
                fresh=torch.ones(worlds, dtype=torch.bool), ranges=ranges, ray_starts_local=starts,
                ray_directions=d/ranges[..., None], point_time_offsets_s=torch.zeros(points.shape[2]))


def test_static_confirmation_and_person_endpoints_never_enter_static_map():
    p = PedestrianPerception(settings()['perception'], 1, 2, device='cpu')
    # Distinct points of a wide wall stay static; pedestrian remains excluded
    # after confirmation and even when its estimated speed is exactly zero.
    y, z = np.meshgrid(np.linspace(-3, 3, 100), np.linspace(.3, 2.2, 20))
    wall = np.stack((y*0+6, y, z), -1).reshape(-1, 3)
    points = np.concatenate((cloud(), wall))
    for frame in range(8):
        raw = raw_cloud(points, frame*.1)
        mask = p.process(raw, .5)
        assert not mask[..., :len(cloud())].any()
        if frame == 0: assert not mask.any()
    assert mask[..., len(cloud()):].all()
    # Repeated reads of a scan cannot add static confirmation votes.
    snapshot = deepcopy(p.snapshot()); raw['fresh'].zero_(); p.process(raw, .5)
    assert p.snapshot() == snapshot


def test_dynamic_ray_frees_foreground_but_never_clears_behind_person():
    m = make_map(worlds=1)
    starts = torch.tensor([[[[0., 0., 1.]], [[0., 0., 1.]]]])
    dirs = torch.tensor([[[[1., 0., 0.]], [[1., 0., 0.]]]])
    ranges = torch.full((1, 2, 1), 3.)
    m.fuse_lidar(starts, dirs, ranges, occupied_endpoints=torch.zeros_like(ranges, dtype=torch.bool))
    from racer_rmappo.gpu_exploration_map import FREE, UNKNOWN, OCCUPIED
    assert not (m.state == OCCUPIED).any()
    cells, _ = m._linear_cells(torch.tensor([[[1., 0., 1.], [4., 0., 1.]]]))
    assert m.state.flatten(1)[0, cells[0, 0]] == FREE
    assert m.state.flatten(1)[0, cells[0, 1]] == UNKNOWN


def dynamic_backend():
    b, lidar, s = training_backend_fixture()
    new = config(dynamic=True)
    b.cfg['student_viewpoint']['dynamic_obstacle_version'] = 'tracked_cylinders_v1'
    b.cfg['dynamic_pedestrians'] = new['dynamic_pedestrians']
    b.cfg['network'] = new['network']
    b.cfg['reset'] = new['reset']
    b.pedestrians = scene(); lidar.people = b.pedestrians
    b.dynamic_perception = PedestrianPerception(settings()['perception'], 1, 2, device='cpu')
    s[..., 2] = 1.2
    b.viewpoint_reference.update(s, b.scheduler.active_region, b.episodes.steps)
    return b, lidar, s


def test_sensor_to_joint_actor_critic_separation_and_replay_gradients():
    b, lidar, s = dynamic_backend()
    for frame in range(4):
        for _ in range(15): lidar.advance(s, s)
        b._capture_lidar(None)
    obs, critic, *_ = b._build(s)
    assert obs['dynamic_obstacle_valid'].any()
    assert critic['privileged_agent'].shape[-1] == 38
    actor = make_velocity_actor(b.cfg)
    hidden = actor.initial_hidden(1, 2, 'cpu')
    action, logp, _, _ = actor.step(obs, hidden)
    replay = actor.evaluate_actions(obs, hidden, action.detach())[0]
    torch.testing.assert_close(logp, replay, atol=1e-5, rtol=1e-5)
    (-replay.mean()).backward()
    assert actor.dynamic_encoder.input[0].weight.grad.abs().sum() > 0
    assert actor.goal_mean.weight.grad.abs().sum() > 0 and actor.action_mean.weight.grad.abs().sum() > 0
    # Scene truth changes only the Critic, never already acquired Actor tracks.
    b.pedestrians.base[..., 0] += 10
    observed2, critic2, *_ = b._build(s)
    for key in obs: torch.testing.assert_close(obs[key], observed2[key])
    assert not torch.equal(critic['privileged_agent'], critic2['privileged_agent'])
    b.training_mode = False
    deployed, ordinary, *_ = b._build(s)
    assert 'privileged_agent' not in ordinary
    for key in obs: torch.testing.assert_close(obs[key], deployed[key])
    # Permuting set slots cannot change the dynamic encoder output.
    reverse = torch.arange(7, -1, -1)
    torch.testing.assert_close(actor.dynamic_encoder(obs['dynamic_obstacles'], obs['dynamic_obstacle_valid']),
        actor.dynamic_encoder(obs['dynamic_obstacles'][..., reverse, :], obs['dynamic_obstacle_valid'][..., reverse]), atol=1e-5, rtol=1e-5)
    obs['dynamic_obstacle_valid'].zero_()
    assert torch.isfinite(actor.step(obs, hidden)[0]).all()


def test_pause_audit_covers_dynamic_filter_and_scene():
    from racer_rmappo.velocity_evaluation_pause import pause_fingerprint
    b, lidar, s = dynamic_backend()
    b.probe.timing = SimpleNamespace(snapshot=lambda: (0, 0))
    first = pause_fingerprint(b, ())
    b.dynamic_perception.associate(0, 0, [detection(3)], 0.)
    second = pause_fingerprint(b, ())
    assert first['dynamic_perception'] != second['dynamic_perception']
    b.pedestrians.phase += 1
    assert second['pedestrians'] != pause_fingerprint(b, ())['pedestrians']


def test_real_backend_reward_and_terminal_reset_with_scripted_physics():
    from racer_rmappo.independent_worlds import IndependentWorldEpisodes
    from racer_rmappo.gpu_scene_clearance import GpuStaticSceneClearance
    from racer_rmappo.velocity_exploration_reward import VelocityExplorationReward
    from racer_rmappo.coverage_completion import FirstCoverageMilestones
    b, lidar, s = dynamic_backend()
    b.pose_teacher = None; b.completion = None; b.diagnostic_observer = None
    b._volume_metrics = None
    b.episodes = IndependentWorldEpisodes(1, 2, 1000)
    b.home_completed = torch.zeros(1, 2, dtype=torch.bool)
    b.team_completed = torch.zeros(1, dtype=torch.bool)
    b.region_area_weights = torch.full((2,), .5)
    b.isaac_cfg = dict(scene=dict(flight_bounds_min_m=[-10, -10, 0], flight_bounds_max_m=[10, 10, 5]), control={})
    b.clearance = GpuStaticSceneClearance([[dict(position_m=[9, 9, 2], size_m=[1, 1, 4])]], b.cfg['vehicle']['dimensions_m'], device='cpu')
    reward_cfg = dict(b.cfg['reward'], max_yaw_rate_rps=1.)
    b.reward = VelocityExplorationReward(reward_cfg, b.cfg['ppo']['gamma_per_second'])
    b.coverage_milestones = FirstCoverageMilestones(1, [t for t, _ in b.reward.coverage_milestone_specs], device='cpu')
    collide = False
    def physics(command):
        for _ in range(3): lidar.advance(s, s)
        flags = torch.tensor([[collide, False]])
        return dict(collision=flags, dynamic_collision=flags.clone(), out_of_bounds=torch.zeros_like(flags),
                    max_contact_force_n=torch.zeros(1, 2), applied_world_velocity=torch.zeros(1, 2, 3))
    b.probe.step_velocity = physics
    b.probe.reset_indices = lidar.reset_indices
    b.reset()
    for _ in range(5):
        obs, critic, reward, done, info = b.step(torch.zeros(1, 2, 8))
    assert obs['dynamic_obstacle_valid'].any() and not done.any()
    assert 'dynamic_ttc' in info['reward_components'] and 'dynamic_track_count' in info
    torch.testing.assert_close(reward, b.cfg['reward']['total_scale']*sum(info['reward_components'].values()))
    # Backend must snapshot terminal diagnostics before clearing scene clock,
    # pending map evidence, histories and per-agent filters for a new episode.
    collide = True
    obs, critic, reward, done, info = b.step(torch.zeros(1, 2, 8))
    assert done.all() and info['dynamic_collision'][0, 0]
    assert not obs['dynamic_obstacle_valid'].any()
    assert not b.dynamic_perception.pending[0] and not b.dynamic_perception.tracks[0][0]
    assert not lidar.ticks.any()
    assert info['dynamic_track_count'].any()  # Terminal diagnostics survived reset.


def test_independent_scene_clocks_and_pending_static_reset():
    p = scene(worlds=2)
    positions, _ = p.state_at(torch.tensor([[0.], [1.]]))
    assert positions[0, 0, 0, 1] == 0.
    assert float(positions[1, 0, 0, 1]) == pytest.approx(.8, abs=1e-6)
    subset, _ = p.state_at(torch.tensor([[1.]]), torch.tensor([1]))
    torch.testing.assert_close(subset, positions[1:])
    perception = PedestrianPerception(settings()['perception'], 2, 2, device='cpu')
    raw = raw_cloud([[6., 0., 0.]], .1, worlds=2)
    perception.process(raw, .5)
    kept = deepcopy(perception.pending[1])
    assert kept
    perception.reset_indices([0])
    assert not perception.pending[0] and perception.pending[1] == kept
    raw['frame_end_s'][:] = .2; raw['fresh'][0] = False
    perception.process(raw, .5)
    assert not perception.pending[0]
    assert next(iter(perception.pending[1].values()))[2] == 2
