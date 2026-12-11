from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from racer_rmappo.velocity_long_run import (
    aggregate_single_missions, long_run_learning_rate, segment_budget, single_mission_result,
)
from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config
from racer_rmappo.velocity_exploration_reward import VelocityExplorationReward, ExplorationPotentialState
from racer_rmappo.velocity_ppo import VelocityMAPPOTrainer
from racer_rmappo.velocity_training_diagnostics import VelocityStreamingDiagnostics
from test_velocity_exploration_v1 import THREE_AGENT_CONFIG
from test_velocity_training_diagnostics import info
from test_velocity_coverage_diagnostics import make_mapper


def test_exact_10000_update_budget_and_no_partial_last_evaluation():
    segments = segment_budget(74, 2727936, 10000, 100, 48, 3, 256)
    assert len(segments) == 100 and all(s['updates'] == 100 for s in segments)
    assert segments[0]['global_update'] == 174
    assert segments[-1]['global_update'] == 10074
    assert segments[-1]['agent_transitions'] == 371367936
    assert [s['updates'] for s in segment_budget(0, 0, 205, 100, 1, 3, 256)] == [100, 100, 5]


def schedule():
    return dict(learning_rate_schedule='long_run_warmup_cosine', long_run_schedule=dict(
        origin_update=74, total_updates=10000, warmup_updates=100,
        start_lr=1.81376e-5, peak_lr=1e-4, minimum_lr=1e-5))


def test_learning_rate_warmup_and_decay_do_not_restart_at_eval_boundary(tmp_path):
    cfg = deepcopy(load_velocity_exploration_config(THREE_AGENT_CONFIG))
    cfg['training'].update(device='cpu', output_dir=str(tmp_path/'source'))
    cfg['ppo'].update(schedule())
    assert long_run_learning_rate(cfg['ppo'], 74) == pytest.approx(1.81376e-5)
    assert long_run_learning_rate(cfg['ppo'], 174) == pytest.approx(1e-4)
    assert long_run_learning_rate(cfg['ppo'], 10074) == pytest.approx(1e-5)
    trainer = VelocityMAPPOTrainer(cfg, SimpleNamespace())
    trainer.actor.action_mean.bias.sum().backward()
    trainer.optimizer.step()
    trainer.update_index, trainer.agent_transitions = 174, 6414336
    checkpoint = trainer.save('next.pt')
    cfg['training']['output_dir'] = str(tmp_path/'resumed')
    resumed = VelocityMAPPOTrainer(cfg, SimpleNamespace())
    resumed.load(checkpoint)
    assert resumed.optimizer.param_groups[0]['lr'] == pytest.approx(1e-4)
    old = trainer.optimizer.state[trainer.actor.action_mean.bias]
    new = resumed.optimizer.state[resumed.actor.action_mean.bias]
    torch.testing.assert_close(old['exp_avg'], new['exp_avg'], rtol=0, atol=0)
    torch.testing.assert_close(old['exp_avg_sq'], new['exp_avg_sq'], rtol=0, atol=0)
    assert resumed.update_index == 174


def mission(coverage=.91, collision=False, bounds=False, timeout=False):
    return single_mission_result(coverage=coverage, home_coverage=[.8,.92,.99], collision=collision,
                                 out_of_bounds=bounds, timeout=timeout, steps=3000, policy_hz=10)


def report(m):
    return dict(passed=True, worlds=1, single_mission=True, deterministic=True, checkpoint_update=174,
                mission=m, metrics=dict(obstacle_collision_episodes=int(m['collision']), peer_collision_episodes=0,
                mean_body_vx_mps=1., information_gain=.1, reward=.01, geofence_blocked_fraction=.02,
                minimum_rvo_peer_clearance_m=1.5))


def test_mission_requires_90_percent_and_a_crash_always_overrides_success():
    assert mission()['success']
    assert not mission(.899999)['success']
    assert mission(collision=True)['reason'] == 'collision'
    assert not mission(collision=True)['success']
    assert mission(bounds=True)['reason'] == 'out_of_bounds'
    assert mission(.6, timeout=True)['reason'] == 'timeout'
    assert mission()['time_to_90_s'] == 300
    assert mission(.6)['time_to_90_s'] is None


def test_evaluation_aggregates_independent_maps_without_ignoring_failed_missions():
    result = aggregate_single_missions([report(mission()), report(mission(.2, collision=True)),
                                        report(mission(.6, timeout=True))])
    assert result['success_rate'] == pytest.approx(1/3)
    assert result['collision_free_rate'] == pytest.approx(2/3)
    assert result['final_coverage_mean'] == pytest.approx(.57)
    assert result['collision_missions'] == 1 and result['timeout_missions'] == 1
    invalid = report(mission()); invalid['worlds'] = 8
    with pytest.raises(ValueError, match='single-world'):
        aggregate_single_missions([invalid])
    invalid = report(mission()); invalid['mission']['target_coverage'] = .65
    with pytest.raises(ValueError, match='90%'):
        aggregate_single_missions([invalid])


def test_streaming_diagnostics_keep_terminal_map_before_reset_without_unbounded_arrays(tmp_path):
    mapper = make_mapper()
    measurement = info()
    measurement['whole_map_coverage'] = torch.tensor([.1,.7])
    tracker = VelocityStreamingDiagnostics(tmp_path, 2, 2, 10)
    tracker(mapper, measurement)
    mapper.reset_indices([1])
    assert not hasattr(tracker, 'samples') and not hasattr(tracker, 'map_arrays')
    import json
    event = json.loads(tracker.event_path.read_text())
    assert event['final_whole_map_coverage'] == pytest.approx(.7)
    assert event['reason'] == 'collision' and tracker.event_count == 1


def test_horizontal_area_reward_is_not_paid_again_for_extra_height_voxels():
    cfg = deepcopy(load_velocity_exploration_config(THREE_AGENT_CONFIG))
    cfg['reward'].update(assigned_new_voxel=0., team_unique_new_voxel=0.,
                         assigned_new_area_m2=.64, team_unique_new_area_m2=.0256)
    reward = VelocityExplorationReward(cfg['reward'], .99)
    z = torch.zeros(1, 3)
    potential = ExplorationPotentialState(z, z, z, z)
    kwargs = dict(assigned_new_voxels=torch.full_like(z, 100), team_unique_new_voxels=torch.full_like(z, 200),
                  obstacle_clearance_m=z+10, nearest_peer_center_distance_m=z+10,
                  action=torch.zeros(1,3,4), previous_action=torch.zeros(1,3,4),
                  potential_before=potential, potential_after=potential, elapsed_seconds=.1,
                  collision=z.bool(), out_of_bounds=z.bool(), terminated=z.bool(),
                  team_unique_new_area_m2=z)
    _, parts = reward.transition(**kwargs, assigned_new_area_m2=z+.25)
    assert parts['information_gain'].mean() == pytest.approx(.16)
    _, repeated = reward.transition(**kwargs, assigned_new_area_m2=z)
    assert repeated['information_gain'].sum() == 0
    del kwargs['team_unique_new_area_m2']
    with pytest.raises(ValueError, match='area reward'):
        reward.transition(**kwargs)
