from copy import deepcopy
import importlib.util
from pathlib import Path

import torch

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/run_viewpoint_teacher_matched.py'
SPEC = importlib.util.spec_from_file_location('viewpoint_matched', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def report():
    return dict(metrics=dict(home_coverage=.1, obstacle_collision_episodes=0,
                peer_collision_episodes=0, out_of_bounds_episodes_per_world=[0] * 8),
                per_agent_metrics={'agents': [dict(mean_body_vx_mps=.2,
                    home_coverage_time_mean=.1, mean_max_radius_m=10.) for _ in range(3)]})


def test_team_improvement_does_not_hide_a_stationary_agent():
    baseline, guided = report(), report()
    guided['metrics']['home_coverage'] = .2
    guided['per_agent_metrics']['agents'][2]['mean_body_vx_mps'] = .007
    guided['per_agent_metrics']['agents'][2]['mean_max_radius_m'] = 1.8
    result = MODULE.comparison(baseline, guided)
    assert result['checks']['coverage_at_least_five_percent_better']
    assert not result['checks']['every_agent_forward_above_005']
    assert not result['eligible_for_larger_budget']


def test_behavior_gate_requires_coverage_and_safety_on_the_same_evaluation():
    baseline, guided = report(), report()
    guided['metrics']['home_coverage'] = .12
    for row in guided['per_agent_metrics']['agents']:
        row['home_coverage_time_mean'] = .12
    assert MODULE.comparison(baseline, guided)['eligible_for_larger_budget']
    guided['metrics']['peer_collision_episodes'] = 1
    assert not MODULE.comparison(baseline, guided)['eligible_for_larger_budget']


def test_checkpoint_comparison_includes_nested_adam_state():
    state = dict(actor={'weight': torch.tensor([1., 2.])}, optimizer={
        'state': {1: {'exp_avg': torch.tensor([.1, .2]), 'step': torch.tensor(30.)}},
        'param_groups': [{'lr': .0001, 'params': [1]}]})
    resumed = deepcopy(state)
    assert MODULE.exact_equal(state, resumed)
    resumed['optimizer']['state'][1]['exp_avg'][0] = 0
    assert not MODULE.exact_equal(state, resumed)
