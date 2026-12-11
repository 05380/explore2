from __future__ import annotations

import copy
import json
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from racer_rmappo.curriculum_goals import RandomClearGoalProvider, validate_goal_suite
from racer_rmappo.goal_evaluation import evaluate_goal_suite
from racer_rmappo.isaac_single_backend import IsaacSingleNavigationBackend
from racer_rmappo.trainer import RMAPPOTrainer
from racer_rmappo.config import load_config, apply_curriculum_stage
from test_isaac_single_backend import FakePhysicalProbe, load_isaac_config


def profile():
    return dict(mode='random_clear_path', seed=0, horizontal_distance_m=[.6,1.2],
                height_m=[1.5,1.8], yaw_rad=[-math.pi/4, math.pi/4], path_clearance_m=.5)


def test_reproducible_safe_goals_do_not_use_global_rng():
    isaac = load_isaac_config()
    a = RandomClearGoalProvider(profile(), isaac)
    b = RandomClearGoalProvider(profile(), isaac)
    goals = []
    for _ in range(300):
        random.random()
        left, right = a.reset(), b.reset()
        assert left == right
        x,y,z = left.position_m
        assert .6 <= math.hypot(x,y) <= 1.2 and 1.5 <= z <= 1.8
        assert abs(left.yaw_rad) <= math.pi/4
        goals.append(left)
    assert len({g.goal_id for g in goals}) == 300
    assert any(g.position_m[0] < 0 for g in goals) and any(g.position_m[0] > 0 for g in goals)
    a.restart()
    assert a.reset() == goals[0]


def test_rng_restore_survives_serialization_and_rejects_changed_course():
    cfg = profile()
    a = RandomClearGoalProvider(cfg, load_isaac_config())
    for _ in range(9):
        a.reset()
    state = json.loads(json.dumps(a.state_dict()))
    expected = [a.reset() for _ in range(5)]
    b = RandomClearGoalProvider(cfg, load_isaac_config())
    b.load_state_dict(state)
    assert [b.reset() for _ in range(5)] == expected
    cfg['seed'] = 1
    with pytest.raises(ValueError, match='differs'):
        RandomClearGoalProvider(cfg, load_isaac_config()).load_state_dict(state)


@pytest.mark.parametrize('key,value', [('horizontal_distance_m',[.1,1.]), ('height_m',[.7,1.8]),
    ('yaw_rad',[-4.,0.]), ('seed',True), ('seed',-1), ('max_attempts',0),
    ('path_clearance_m',float('nan')), ('height_m',[1.8,1.5]), ('typo',1)])
def test_invalid_course_rejected(key,value):
    cfg = profile()
    cfg[key] = value
    with pytest.raises(ValueError):
        RandomClearGoalProvider(cfg, load_isaac_config())


def test_blocked_course_fails_instead_of_returning_unsafe_target():
    isaac = load_isaac_config()
    isaac['scene']['obstacles'] = [dict(name='blocked', position_m=[0,0,1.5], size_m=[10,10,5])]
    cfg = dict(profile(), max_attempts=3)
    with pytest.raises(RuntimeError, match='no valid'):
        RandomClearGoalProvider(cfg, isaac).reset()


def setup_trainer(tmp_path, randomized=True):
    cfg = apply_curriculum_stage(load_config(), 'single_agent_open_target')
    cfg['training'].update(device='cpu', num_parallel_swarms=1, output_dir=str(tmp_path), backend='isaac')
    cfg['ppo'].update(recurrent_hidden_size=32, rollout_steps=8, recurrent_sequence_length=4, epochs=1, minibatches=1)
    isaac = load_isaac_config()
    provider = RandomClearGoalProvider(profile(), isaac) if randomized else None
    backend = IsaacSingleNavigationBackend(cfg, isaac, FakePhysicalProbe(isaac), goal_provider=provider)
    backend.max_steps = 3
    trainer = RMAPPOTrainer(cfg, backend=backend)
    if provider:
        provider.restart()
    return trainer


def test_completed_goal_record_precedes_auto_reset_and_training_logs_it(tmp_path):
    trainer = setup_trainer(tmp_path)
    ckpt = trainer.train(8)
    episodes = [json.loads(line) for line in (tmp_path/'episodes.jsonl').read_text().splitlines()]
    assert [r['goal_id'] for r in episodes] == ['random_goal_00000000','random_goal_00000001']
    assert [r['agent_transitions'] for r in episodes] == [3,6]
    assert all(r['timeout'] and not r['success'] for r in episodes)
    expected = trainer.backend.goal_provider.reset()
    resumed = setup_trainer(tmp_path/'resume')
    resumed.load(ckpt)
    assert resumed.agent_transitions == 8
    assert resumed.backend.goal_provider.reset() == expected
    fixed = setup_trainer(tmp_path/'fixed', randomized=False)
    with pytest.raises(ValueError, match='goal curriculum'):
        fixed.load(ckpt)
    fixed.load(ckpt, load_optimizer=False)  # Evaluation must not load the sampler.
    assert fixed.backend.training_state_dict() is None


def test_goal_is_locked_between_resets_and_observation_contains_sampled_target(tmp_path):
    trainer = setup_trainer(tmp_path)
    backend = trainer.backend
    observation, _ = backend.reset()
    goal = backend.local_goal
    expected = torch.tensor(goal.position_m) - torch.tensor([0.,0.,1.5])
    assert torch.allclose(observation['target'][0,0,:3]*20., expected, atol=1e-6)
    backend.step(torch.zeros(1,1,4))
    assert backend.local_goal == goal
    backend.reset()
    assert backend.local_goal != goal


def suite():
    return dict(schema_version=1, cases=[
        dict(id='near', group='near', position_m=[.8,0,1.6], yaw_rad=.2),
        dict(id='transfer', group='transfer', position_m=[-1.8,1,1.8], yaw_rad=1.5)])


def test_suite_rejects_duplicate_ids_and_blocked_paths():
    config = suite()
    config['cases'][1]['id'] = 'near'
    with pytest.raises(ValueError, match='unique'):
        validate_goal_suite(config, load_isaac_config())
    config = suite()
    config['cases'][1]['position_m'] = [6.,0.,1.5]
    with pytest.raises(ValueError, match='inflated'):
        validate_goal_suite(config, load_isaac_config())


def test_suite_uses_full_episodes_terminal_pose_and_fresh_memory(tmp_path):
    trainer = setup_trainer(tmp_path)
    backend = trainer.backend
    backend.max_steps = 2
    provider = backend.goal_provider
    saved = provider.state_dict()
    class Actor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.seen_hidden = []
        def initial_hidden(self, *_):
            return torch.zeros(1,1,1)
        def step(self, obs, hidden, deterministic=False):
            assert deterministic
            self.seen_hidden.append(float(hidden.item()))
            action = torch.zeros(1,1,4)
            action[...,0] = .2
            return action, None, None, hidden+1
    trainer.actor = Actor()
    callback_rows = []
    result = evaluate_goal_suite(trainer, suite(), lambda step, info: callback_rows.append(info['diagnostic_snapshot']))
    assert result['episode_count'] == 2 and result['steps'] == 4
    assert result['timeout_episode_count'] == 2
    assert trainer.actor.seen_hidden == [0.,1.,0.,1.]
    assert [r['goal_id'] for r in callback_rows] == ['near','near','transfer','transfer']
    assert all(r['final']['position_m'][0] > 0 for r in result['cases'])
    assert backend.last_telemetry['position_m'][0] == 0  # Already reset after termination.
    assert provider is backend.goal_provider and provider.state_dict() == saved
    assert trainer.actor.training and not backend.collect_diagnostics


def test_explicit_new_course_keeps_policy_but_restarts_goal_sequence(tmp_path):
    trainer = setup_trainer(tmp_path/'old')
    trainer.train(8)
    saved = trainer.output_dir/'checkpoint_final.pt'
    new = setup_trainer(tmp_path/'new')
    cfg = dict(profile(), seed=4, horizontal_distance_m=[1.2,2.0])
    provider = RandomClearGoalProvider(cfg, new.backend.isaac_cfg)
    new.backend.goal_provider = provider
    with pytest.raises(ValueError, match='differs'):
        new.load(saved)
    new.load(saved, load_backend_state=False)
    assert provider.sample_count == 0 and new.agent_transitions == 8
    for name, weight in trainer.actor.state_dict().items():
        assert torch.equal(weight, new.actor.state_dict()[name])


def test_success_at_horizon_is_not_counted_as_timeout(tmp_path):
    trainer = setup_trainer(tmp_path)
    trainer.backend.max_steps = 2
    class Actor(torch.nn.Module):
        def initial_hidden(self, *_):
            return torch.zeros(1,1,1)
        def step(self, obs, hidden, deterministic=False):
            action = torch.zeros(1,1,4)
            action[...,0] = .2
            return action, None, None, hidden
    trainer.actor = Actor()
    config = dict(schema_version=1, cases=[dict(id='horizon',group='near',position_m=[.53,0,1.5],yaw_rad=0.)])
    result = evaluate_goal_suite(trainer,config)
    assert result['steps'] == 2 and result['success_episode_count'] == 1
    assert result['timeout_episode_count'] == 0
