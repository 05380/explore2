from copy import deepcopy
import importlib.util
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/run_velocity_long_continuation.py'
SPEC = importlib.util.spec_from_file_location('long_continuation', SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def report():
    return dict(passed=True, metrics=dict(home_coverage=.1, peer_collision_episodes=0,
                obstacle_collision_episodes=0, collision_episodes=0,
                out_of_bounds_episodes_per_world=[0] * 8),
                per_agent_metrics={'agents': [dict(mean_body_vx_mps=.3,
                    home_coverage_time_mean=.1, mean_max_radius_m=20.) for _ in range(3)]})


def test_healthy_longer_training_may_continue_with_small_metric_fluctuations():
    baseline, current = report(), report()
    current['metrics'].update(home_coverage=.09, obstacle_collision_episodes=1, collision_episodes=1)
    assert MODULE.continuation_checks(baseline, current)['continue_training']


def test_teacher_like_peer_collision_collapse_stops_further_segments():
    baseline, current = report(), report()
    current['metrics'].update(peer_collision_episodes=146, collision_episodes=147, home_coverage=.019)
    result = MODULE.continuation_checks(baseline, current)
    assert not result['continue_training']
    assert not result['checks']['no_peer_collision']
    assert not result['checks']['coverage_retained']


def test_average_coverage_cannot_hide_reappearance_of_stationary_third_agent():
    baseline, current = report(), report()
    current['metrics']['home_coverage'] = .2
    current['per_agent_metrics']['agents'][2].update(
        mean_body_vx_mps=.007, mean_max_radius_m=1.8, home_coverage_time_mean=.02)
    result = MODULE.continuation_checks(baseline, current)
    assert result['checks']['coverage_retained']
    assert not result['continue_training']
    assert not result['checks']['weakest_region_retained']


def test_out_of_bounds_or_unfinished_report_blocks_continuation():
    for field in ('out_of_bounds', 'unfinished'):
        baseline, current = report(), report()
        if field == 'out_of_bounds':
            current['metrics']['out_of_bounds_episodes_per_world'][0] = 1
        else:
            current['passed'] = False
        assert not MODULE.continuation_checks(baseline, current)['continue_training']
