"""Prevent a positive team mean from hiding a failed drone in the A/B review."""
import importlib.util
from pathlib import Path


spec = importlib.util.spec_from_file_location(
    'velocity_reference_ab', Path(__file__).resolve().parents[1] / 'scripts/run_velocity_reference_ab.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def report(speeds, reverse, coverage, collisions=0):
    return {'metrics': {'obstacle_collision_episodes': collisions, 'peer_collision_episodes': 0,
                        'out_of_bounds_episodes_per_world': [0, 0], 'home_coverage': coverage},
            'per_agent_metrics': {'agents': [dict(agent=i, mean_body_vx_mps=s,
                slow_reverse_fraction_below_minus_0_005=r) for i, (s, r) in enumerate(zip(speeds, reverse))]}}


def test_team_mean_and_coverage_cannot_override_a_reverse_flying_agent():
    baseline = report([-.02, .3, -.01], [.8, .1, .8], .04)
    candidate = report([.1, .6, -.01], [.1, .1, .7], .08)
    result = module.compare_pair(baseline, candidate, full_episode=True)
    assert not result['passed']
    assert not result['checks']['weakest_agent_forward_positive']
    assert not result['checks']['every_agent_slow_reverse_under_20_percent']


def test_coverage_improvement_cannot_override_added_collisions():
    baseline = report([.1]*3, [.1]*3, .04)
    candidate = report([.2]*3, [.05]*3, .08, collisions=1)
    result = module.compare_pair(baseline, candidate, full_episode=True)
    assert not result['passed']
    assert not result['checks']['obstacle_collisions_do_not_increase']
