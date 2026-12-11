"""Minimal-task goals must be balanced, resumable and initially unfinished."""
import copy
import json
import math
import random

import pytest
import torch

from test_curriculum_goals import setup_trainer
from test_isaac_single_backend import load_isaac_config
from racer_rmappo.curriculum_goals import BalancedGoalProvider, make_goal_provider, validate_goal_suite
from racer_rmappo.rule_goals import FixedGoalProvider


def yaw_suite():
    return dict(schema_version=1, allow_yaw_only=True, cases=[
        dict(id='negative', group='yaw', position_m=[0,0,1.5], yaw_rad=-.6),
        dict(id='positive', group='yaw', position_m=[0,0,1.5], yaw_rad=.6)])


def test_yaw_only_explicit_and_never_already_successful():
    cfg = load_isaac_config()
    assert len(validate_goal_suite(yaw_suite(), cfg)['cases']) == 2
    suite = yaw_suite(); suite.pop('allow_yaw_only')
    with pytest.raises(ValueError, match='position success'):
        validate_goal_suite(suite, cfg)
    for yaw in (0., .25, -.25, 2*math.pi):
        suite = yaw_suite(); suite['cases'][0]['yaw_rad'] = yaw
        with pytest.raises(ValueError, match='outside yaw tolerance'):
            validate_goal_suite(suite, cfg)
    suite = yaw_suite(); suite['cases'][0]['position_m'][0] = .1
    with pytest.raises(ValueError, match='equal spawn'):
        validate_goal_suite(suite, cfg)
    suite = yaw_suite(); suite['allow_yaw_only'] = 'yes'
    with pytest.raises(ValueError, match='boolean'):
        validate_goal_suite(suite, cfg)


def test_balanced_sampling_restarts_restores_and_is_rng_independent():
    config = dict(mode='balanced_cases', seed=3, suite=yaw_suite())
    a = make_goal_provider(config, load_isaac_config())
    b = BalancedGoalProvider(config, load_isaac_config())
    state = random.getstate()
    sequence = [a.reset() for _ in range(11)]
    assert random.getstate() == state
    assert sequence == [b.reset() for _ in range(11)]
    for i in range(0,10,2):
        assert {g.yaw_rad for g in sequence[i:i+2]} == {-.6,.6}
    saved = json.loads(json.dumps(a.state_dict()))
    b.load_state_dict(saved)
    assert [a.reset() for _ in range(13)] == [b.reset() for _ in range(13)]
    b.restart(); assert b.reset() == sequence[0]
    for indices in ([0,0], [], [True], [7]):
        bad = copy.deepcopy(saved); bad['remaining_indices'] = indices
        with pytest.raises(ValueError, match='invalid balanced'):
            b.load_state_dict(bad)
    changed = copy.deepcopy(saved); changed['config']['seed'] = 10
    with pytest.raises(ValueError, match='differs'):
        b.load_state_dict(changed)


def test_yaw_only_backend_requires_turning_and_retains_joint_goal_check(tmp_path):
    trainer = setup_trainer(tmp_path, randomized=False)
    backend = trainer.backend
    backend.max_steps = 300
    backend.goal_provider = FixedGoalProvider([0,0,1.5], .6)
    backend.reset()
    _, _, _, done, info = backend.step(torch.zeros(1,1,4))
    assert not done.item() and not info['navigation_pose_reached'].item()
    backend.probe.yaw = .6
    _, _, _, done, info = backend.step(torch.zeros(1,1,4))
    assert done.item() and info['episode_success'].item() == 1


def test_balanced_training_checkpoint_preserves_next_goal(tmp_path):
    trainer = setup_trainer(tmp_path/'start', randomized=False)
    config = dict(mode='balanced_cases', seed=4, suite=yaw_suite())
    trainer.backend.goal_provider = BalancedGoalProvider(config, trainer.backend.isaac_cfg)
    checkpoint = trainer.train(8)
    expected = [trainer.backend.goal_provider.reset() for _ in range(7)]
    resumed = setup_trainer(tmp_path/'resume', randomized=False)
    resumed.backend.goal_provider = BalancedGoalProvider(config, resumed.backend.isaac_cfg)
    resumed.load(checkpoint)
    assert [resumed.backend.goal_provider.reset() for _ in range(7)] == expected
