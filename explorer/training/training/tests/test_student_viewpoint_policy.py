"""Causal goal actions, pose-only supervision and teacher-free deployment."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import math

import pytest
import torch

from racer_rmappo.learned_viewpoint import (LearnedViewpointReference, decode_pose, encode_pose,
    goal_features, observed_global_features, pose_supervision_loss, pose_supervision_weight)
from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config, validate_velocity_exploration_config
from racer_rmappo.velocity_exploration_model import make_velocity_actor
from racer_rmappo.velocity_ppo import VelocityMAPPOTrainer
from racer_rmappo.gpu_exploration_map import GpuObservedSwarmMap, ResponsibilityScheduler

ROOT = Path(__file__).resolve().parents[2]


def config():
    return load_velocity_exploration_config(ROOT/'configs/exploration_student_viewpoint_two_agent.yaml')


def observation(worlds=2, agents=2):
    lower, upper = torch.tensor([-73.5, -73.5, 1.5]), torch.tensor([73.5, 73.5, 3.5])
    return dict(depth=torch.rand(worlds, agents, 4, 40, 64),
        local_map=torch.rand(worlds, agents, 6, 8, 16, 16),
        observed_global=torch.rand(worlds, agents, 7, 4, 8, 8),
        ego=torch.rand(worlds, agents, 21), task=torch.rand(worlds, agents, 12),
        neighbors=torch.rand(worlds, agents, agents-1, 11),
        neighbor_valid=torch.zeros(worlds, agents, agents-1, dtype=torch.bool),
        policy_pose=torch.tensor([0., 0., 1.5, 0.]).expand(worlds, agents, 4).clone(),
        student_goal=torch.zeros(worlds, agents, 5),
        goal_lower=lower.expand(worlds, agents, 3), goal_upper=upper.expand(worlds, agents, 3),
        goal_due=torch.ones(worlds, agents, dtype=torch.bool))


def test_student_config_keeps_physics_batch_and_disables_velocity_teacher():
    c = config()
    assert c['parallelism']['initial_worlds'] == 48
    assert c['ppo']['num_steps'] == 256 and c['ppo']['num_minibatches'] == 24
    assert c['ppo']['update_epochs'] == 4
    assert c['timing']['episode_seconds'] == 1900
    assert not c['training_teacher']['enabled']
    assert c['student_viewpoint']['teacher']['enabled']
    assert c['policy']['architecture'] == 'student_viewpoint_velocity_v1'


def test_sixteen_agent_config_keeps_balanced_minibatches_and_fifteen_neighbors():
    c = load_velocity_exploration_config(ROOT/'configs/exploration_student_viewpoint_sixteen_agent.yaml')
    worlds, agents, steps = c['parallelism']['initial_worlds'], c['scenario']['agents_per_world'], c['ppo']['num_steps']
    assert (worlds, agents, c['observation']['max_neighbors']) == (6, 16, 15)
    assert worlds*agents*steps/c['ppo']['num_minibatches'] == 1024
    assert c['training']['total_agent_transitions'] == worlds*agents*steps*700
    assert c['mapping']['responsibility_regions'] == 16
    assert c['scenario']['spawn_heading'] == 'responsibility_outward'


def test_central_sixteen_spawn_clearance_and_initial_sector_headings():
    from racer_rmappo.isaac_vector_swarm_probe import sector_aligned_spawn_grid
    import numpy as np
    position, yaw = sector_aligned_spawn_grid(16)
    distances = np.linalg.norm(position[:, None, :]-position[None, :, :], axis=-1)+np.eye(16)*100
    assert distances.min() == pytest.approx(2.)
    assert distances.min()-math.hypot(.4, .5) > 1.
    assert np.abs(position[:, :2]).max() <= 3.
    assert np.all((position[:, :2]*np.stack((np.cos(yaw), np.sin(yaw)), -1)).sum(-1) > 0)
    np.testing.assert_allclose(yaw, np.arange(16)*2*math.pi/16, atol=1.e-6)


def test_sixteen_student_policy_uses_unordered_fifteen_peer_tokens():
    c = load_velocity_exploration_config(ROOT/'configs/exploration_student_viewpoint_sixteen_agent.yaml')
    actor, obs = make_velocity_actor(c).eval(), observation(worlds=1, agents=16)
    obs['neighbor_valid'].fill_(True)
    hidden = actor.initial_hidden(1, 16, 'cpu')
    with torch.no_grad():
        first = actor.step(obs, hidden, deterministic=True)[0]
        order = torch.randperm(15)
        obs['neighbors'] = obs['neighbors'][:, :, order]
        obs['neighbor_valid'] = obs['neighbor_valid'][:, :, order]
        second = actor.step(obs, hidden, deterministic=True)[0]
    assert first.shape == (1, 16, 8) and torch.isfinite(first).all()
    torch.testing.assert_close(first, second, atol=1.e-5, rtol=1.e-5)


@pytest.mark.parametrize('mutation', ['velocity_teacher', 'expert_reference', 'own_goal_reward'])
def test_student_contract_rejects_runtime_expert_or_self_goal_farming(mutation):
    c = config()
    if mutation == 'velocity_teacher': c['training_teacher']['enabled'] = True
    if mutation == 'expert_reference': c['mapping']['reference_mode'] = 'observed_viewpoint_pose_v3'
    if mutation == 'own_goal_reward': c['reward']['potential']['distance_weight'] = 2.
    with pytest.raises(ValueError): validate_velocity_exploration_config(c)


def test_pose_codec_roundtrip_and_periodic_yaw():
    pose = torch.tensor([[[4., -3., 2., 2.8], [0., 0., 1.5, -2.8]]])
    actions = torch.tensor([[[.3, -.2, .4, .2], [-.4, .5, -.7, -.3]]])
    lower, upper = torch.tensor([-73., -73., 1.5]), torch.tensor([73., 73., 3.5])
    position, yaw = decode_pose(actions, pose, lower, upper, 12.)
    encoded, valid = encode_pose(position, yaw, pose, lower, upper, 12.)
    torch.testing.assert_close(encoded, actions)
    assert valid.all() and (yaw.abs() <= math.pi).all()


def test_pose_codec_clamps_only_physical_boundaries():
    pose = torch.tensor([[[73., 73., 2., 0.]]])
    lower, upper = torch.tensor([-73., -73., 1.5]), torch.tensor([73., 73., 3.5])
    position, _ = decode_pose(torch.ones(1, 1, 4), pose, lower, upper, 12.)
    torch.testing.assert_close(position[0, 0], upper)


def test_learned_reference_never_rule_selects_and_resets_only_one_world():
    mapper = SimpleNamespace(device=torch.device('cpu'), worlds=2, agents=2)
    ref = LearnedViewpointReference(mapper, config()['student_viewpoint'], policy_hz=10.,
        flight_bounds=(torch.tensor([-73., -73., 1.5]), torch.tensor([73., 73., 3.5])))
    states = torch.zeros(2, 2, 13); states[..., 2] = 1.5; states[..., 3] = 1.
    regions = torch.tensor([[0, 1], [0, 1]])
    steps = torch.tensor([0, 0])
    ref.update(states, regions, steps)
    assert ref.due(steps).all()
    ref.accept(torch.full((2, 2, 4), .2), states, steps, mask=ref.due(steps))
    held, generations = ref.positions.clone(), ref.generation.clone()
    states[..., :2] += .5
    ref.update(states, regions.flip(-1), torch.tensor([1, 1]))
    torch.testing.assert_close(ref.positions, held)
    torch.testing.assert_close(ref.generation, generations)
    assert not ref.due(torch.tensor([1, 1])).any()
    ref.reset_indices([0]);ref.update(states, regions, torch.tensor([0, 1]), world_mask=torch.tensor([True, False]))
    assert not ref.valid[0].any() and ref.valid[1].all()
    torch.testing.assert_close(ref.positions[1], held[1])
    assert ref.due(torch.tensor([0, 1])).tolist() == [[True, True], [False, False]]


def test_student_joint_sampling_and_recomputed_likelihood_match():
    torch.manual_seed(3)
    actor, obs = make_velocity_actor(config()), observation()
    obs['goal_due'][1] = False
    hidden = actor.initial_hidden(2, 2, 'cpu')
    action, log, entropy, next_hidden = actor.step(obs, hidden)
    new_log, new_entropy, new_hidden = actor.evaluate_actions(obs, hidden, action)
    assert action.shape == (2, 2, 8) and log.shape == (2, 2)
    torch.testing.assert_close(log, new_log, atol=2.e-5, rtol=2.e-5)
    torch.testing.assert_close(entropy, new_entropy)
    torch.testing.assert_close(next_hidden, new_hidden)
    assert torch.isfinite(action).all()


def test_motion_distribution_actually_uses_student_pose_action():
    actor, obs = make_velocity_actor(config()), observation()
    h = actor._next_hidden(obs, actor.initial_hidden(2, 2, 'cpu'))
    first = actor._motion_distribution(h, obs, torch.zeros(2, 2, 4)).mean
    second = actor._motion_distribution(h, obs, torch.full((2, 2, 4), .7)).mean
    assert (first-second).abs().max() > 1.e-5
    obs['goal_due'].zero_()
    first = actor._motion_distribution(h, obs, torch.zeros(2, 2, 4)).mean
    second = actor._motion_distribution(h, obs, torch.full((2, 2, 4), .7)).mean
    torch.testing.assert_close(first, second)


def test_joint_ppo_can_train_goal_head_without_any_teacher_loss():
    actor, obs = make_velocity_actor(config()), observation()
    hidden = actor.initial_hidden(2, 2, 'cpu')
    with torch.no_grad(): action, old_log, _, _ = actor.step(obs, hidden)
    new_log, _, _ = actor.evaluate_actions(obs, hidden, action)
    advantages = torch.tensor([[1., -1.], [-.5, 1.5]])
    loss = -(torch.exp(new_log-old_log)*advantages).mean()
    loss.backward()
    assert actor.goal_mean.weight.grad.abs().sum() > 0
    assert actor.action_mean.weight.grad.abs().sum() > 0


def test_held_goal_steps_do_not_score_inactive_pose_actions():
    actor, obs = make_velocity_actor(config()), observation()
    obs['goal_due'].zero_(); hidden = actor.initial_hidden(2, 2, 'cpu')
    with torch.no_grad(): actions = actor.step(obs, hidden)[0]
    first = actor.evaluate_actions(obs, hidden, actions)[0]
    changed = actions.clone(); changed[..., 4:] = .9
    second = actor.evaluate_actions(obs, hidden, changed)[0]
    torch.testing.assert_close(first, second)
    (-first.mean()).backward()
    assert actor.goal_mean.weight.grad.abs().sum() == 0
    assert actor.action_mean.weight.grad.abs().sum() > 0


def test_teacher_labels_cannot_change_actor_outputs():
    actor, obs = make_velocity_actor(config()), observation()
    hidden = actor.initial_hidden(2, 2, 'cpu')
    first = actor.step(obs, hidden, deterministic=True)[0]
    obs['teacher_poses'] = torch.full((2, 2, 4), 999.)
    obs['teacher_pose_mask'] = torch.ones(2, 2, 4, dtype=torch.bool)
    second = actor.step(obs, hidden, deterministic=True)[0]
    torch.testing.assert_close(first, second)


def test_goal_head_can_locate_itself_in_the_global_observed_map():
    actor, obs = make_velocity_actor(config()), observation()
    hidden = actor.initial_hidden(2, 2, 'cpu')
    first = actor._goal_distribution(actor._next_hidden(obs, hidden)).mean
    obs['policy_pose'][..., 0] = 50.
    second = actor._goal_distribution(actor._next_hidden(obs, hidden)).mean
    assert (first-second).abs().max() > 1.e-6


def test_pose_supervision_is_masked_circular_and_has_no_velocity_dimensions():
    prediction = torch.tensor([[.2, .1, .3, .999]], requires_grad=True)
    target = torch.tensor([[float('nan'), 0., 0., -.999]])
    mask = torch.tensor([[False, False, False, True]])
    loss = pose_supervision_loss(prediction, target, mask)
    assert loss < .0001
    loss.backward()
    assert torch.equal(prediction.grad[0, :3], torch.zeros(3))
    with pytest.raises(ValueError): pose_supervision_loss(torch.zeros(1, 8), torch.zeros(1, 8), torch.ones(1, 8, dtype=torch.bool))
    s = config()['student_viewpoint']['teacher']
    assert pose_supervision_weight(s, 0) == 1.
    assert pose_supervision_weight(s, s['decay_transitions']) == 0.


def test_observed_global_map_uses_measured_states_and_region_masks():
    import yaml
    camera = yaml.safe_load((ROOT/'configs/isaac_single.yaml').read_text())['camera']
    mapper = GpuObservedSwarmMap(2, 2, camera, size_m=[8., 8., 4.], resolution_m=.5,
        responsibility_grid=(1, 2), device='cpu')
    scheduler = ResponsibilityScheduler(2, agents=2, region_centers_xy=mapper.region_centers_xy, device='cpu')
    original = observed_global_features(mapper, scheduler, (4, 4, 4))
    assert original.shape == (2, 2, 7, 4, 4, 4)
    assert (original[:, :, 0] == 1).all() and not original[:, :, 1:4].any()
    mapper.state[0] = 0
    changed = observed_global_features(mapper, scheduler, (4, 4, 4))
    assert (changed[0, :, 1] == 1).all()
    torch.testing.assert_close(original[1], changed[1])


def test_eval_backend_does_not_construct_or_query_pose_expert(monkeypatch):
    from racer_rmappo.student_viewpoint_backend import StudentViewpointIsaacBackend
    from racer_rmappo.velocity_isaac_backend import VelocityExplorationIsaacBackend
    from racer_rmappo.student_pose_teacher import StudentPoseTeacher
    def forbidden(*args, **kwargs): raise AssertionError('expert must not exist at deployment')
    monkeypatch.setattr(StudentPoseTeacher, '__init__', forbidden)
    monkeypatch.setattr(VelocityExplorationIsaacBackend, '__init__', lambda *a, **kw: None)
    backend = StudentViewpointIsaacBackend(config(), {}, {}, None, training=False)
    assert backend.pose_teacher is None
    with pytest.raises(RuntimeError, match='cannot be queried'): backend.pose_supervision({})


def test_student_backend_holds_its_own_goal_and_only_passes_policy_velocity(monkeypatch):
    from racer_rmappo.student_viewpoint_backend import StudentViewpointIsaacBackend
    from racer_rmappo.velocity_isaac_backend import VelocityExplorationIsaacBackend
    backend = StudentViewpointIsaacBackend.__new__(StudentViewpointIsaacBackend)
    backend.cfg = config(); backend.num_worlds = backend.num_agents = 2
    backend.device = torch.device('cpu'); backend.pose_teacher = None
    state = torch.zeros(2, 2, 13); state[..., 2] = 1.5; state[..., 3] = 1.
    backend.probe = SimpleNamespace(state=lambda **kw: state)
    backend.episodes = SimpleNamespace(steps=torch.tensor([0, 1]))
    backend.mapper = SimpleNamespace(device=backend.device, worlds=2, agents=2, resolution=.5,
        origin_xyz=torch.tensor([-75., -75., 0.]), shape_zyx=(10, 300, 300),
        state=torch.full((2, 10, 300, 300), -1, dtype=torch.int8))
    backend.viewpoint_reference = LearnedViewpointReference(backend.mapper, backend.cfg['student_viewpoint'],
        policy_hz=10., flight_bounds=(torch.tensor([-73., -73., 1.5]), torch.tensor([73., 73., 3.5])))
    ref = backend.viewpoint_reference
    ref.positions.copy_(state[..., :3]); ref.valid.fill_(True); ref.initialized.fill_(True)
    backend._build = lambda s: ({}, {}, None, {})
    passed = []
    def physical_step(self, velocity):
        passed.append(velocity.clone()); self.episodes.steps += 1
        return {}, {}, torch.zeros(2, 2), torch.zeros(2, dtype=torch.bool), {'reward_components': {}}
    monkeypatch.setattr(VelocityExplorationIsaacBackend, 'step', physical_step)
    action = torch.full((2, 2, 8), .2); held = ref.positions[1].clone()
    _, _, reward, _, info = backend.step(action)
    torch.testing.assert_close(passed[0], action[..., :4])
    assert info['reference_switched'].tolist() == [[True, True], [False, False]]
    torch.testing.assert_close(ref.positions[1], held)
    torch.testing.assert_close(reward[0], torch.full((2,), -.05))
    assert not reward[1].any()
    action[..., 4:] = -.8
    old_goals = ref.positions.clone()
    _, _, reward, _, info = backend.step(action)
    torch.testing.assert_close(ref.positions, old_goals)
    assert not info['student_goal_selected'].any() and not reward.any()


def test_real_ppo_update_changes_pose_and_motion_heads_and_checkpoint_roundtrip(tmp_path):
    c = config(); c['training'].update(device='cpu', output_dir=str(tmp_path))
    c['ppo'].update(num_steps=4, recurrent_sequence_length=2, num_minibatches=2, update_epochs=1)
    backend = SimpleNamespace(num_worlds=2, num_agents=2, flight_model_contract=None)
    trainer = VelocityMAPPOTrainer(c, backend)
    observations = [observation() for _ in range(4)]
    hidden = trainer.actor.initial_hidden(2, 2, 'cpu')
    actions, logs, hiddens = [], [], []
    for i, obs in enumerate(observations):
        obs['goal_due'].fill_(i % 2 == 0)
        hiddens.append(hidden)
        with torch.no_grad(): action, log, _, hidden = trainer.actor.step(obs, hidden)
        actions.append(action); logs.append(log)
    mask = torch.stack([o['goal_due'][..., None].expand(-1, -1, 4) for o in observations])
    batch = dict(observations={k: torch.stack([o[k] for o in observations]) for k in observations[0]},
        critic=dict(agent_state=torch.rand(4, 2, 2, 40), global_map=torch.rand(4, 2, 4, 4, 8, 8)),
        actions=torch.stack(actions), log_probs=torch.stack(logs), hidden=torch.stack(hiddens),
        episode_starts=torch.zeros(4, 2, 2, dtype=torch.bool), advantages=torch.randn(4, 2, 2),
        values=torch.zeros(4, 2, 2), returns=torch.rand(4, 2, 2),
        teacher_poses=torch.full((4, 2, 2, 4), .3), teacher_pose_mask=mask)
    old_goal = trainer.actor.goal_mean.weight.detach().clone()
    old_motion = trainer.actor.action_mean.weight.detach().clone()
    metrics = trainer.update(batch)
    assert metrics['loss/pose_imitation'] > 0 and metrics['optimization/minibatch_updates'] == 2
    assert not torch.equal(old_goal, trainer.actor.goal_mean.weight)
    assert not torch.equal(old_motion, trainer.actor.action_mean.weight)
    checkpoint = trainer.save('student.pt')
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    assert saved['actor_architecture'] == 'student_viewpoint_velocity_v1'
    fresh = VelocityMAPPOTrainer(c, backend); fresh.load(checkpoint)
    for a, b in zip(trainer.actor.parameters(), fresh.actor.parameters()): torch.testing.assert_close(a, b)


def test_legacy_reference_driven_checkpoint_cannot_silently_resume_as_student(tmp_path):
    c = load_velocity_exploration_config(ROOT/'configs/exploration_velocity_two_agent_fresh700_patch1900_w48_evalsafe.yaml')
    c['training'].update(device='cpu', output_dir=str(tmp_path/'legacy'))
    backend = SimpleNamespace(flight_model_contract=None)
    legacy = VelocityMAPPOTrainer(c, backend)
    checkpoint = legacy.save('old.pt')
    student = config(); student['training'].update(device='cpu', output_dir=str(tmp_path/'student'))
    fresh = VelocityMAPPOTrainer(student, backend)
    with pytest.raises(ValueError, match='reference mode differs'): fresh.load(checkpoint)
