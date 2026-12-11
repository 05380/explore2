from copy import deepcopy
from pathlib import Path

import pytest
import torch

from racer_rmappo.velocity_long_run import (
    aggregate_single_missions, single_mission_result, record_coverage_milestones,
    initialize_fresh_checkpoint, segment_budget, checkpoint_rank,
)
from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config
from test_velocity_periodic_training import report

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT/'configs/exploration_velocity_volume95_fresh600.yaml'


def mission(coverage, collision=False, timeout=False):
    return single_mission_result(coverage=coverage,home_coverage=[coverage]*3,
        collision=collision,out_of_bounds=False,timeout=timeout,steps=15000,policy_hz=10,
        target=.95,milestone_times={.9:1100.1 if coverage>=.9 else None,.95:None})


def test_90_and_94_percent_do_not_complete_a_95_percent_mission():
    assert not mission(.90,timeout=True)['success']
    assert not mission(.94999,timeout=True)['success']
    done=mission(.95001)
    assert done['success'] and done['time_to_target_s']==1500
    assert done['time_to_95_s']==1500 and done['time_to_90_s']==1100.1
    assert not mission(.97,collision=True)['success']
    assert mission(.97,collision=True)['time_to_target_s'] is None


def test_milestone_times_preserve_first_safe_crossing_without_terminal_or_repeat_bonus():
    times={.9:None,.95:None}
    record_coverage_milestones(times,.91,800.)
    assert times=={.9:800.,.95:None}
    record_coverage_milestones(times,.96,900.,healthy=False)
    assert times=={.9:800.,.95:None}
    record_coverage_milestones(times,.96,1000.)
    assert times=={.9:800.,.95:1000.}


def test_95_aggregation_never_calls_a_94_percent_timeout_success_or_mixes_old_targets():
    rows=[report(mission(.95001)),report(mission(.94,timeout=True)),report(mission(.3,collision=True))]
    summary=aggregate_single_missions(rows,expected_target=.95)
    assert summary['success_rate']==pytest.approx(1/3)
    assert summary['collision_missions']==1 and summary['timeout_missions']==1
    assert summary['final_coverage_mean']==pytest.approx((.95001+.94+.3)/3)
    assert summary['time_to_95_mean_s']==1500
    assert summary['time_to_90_mean_s']==1100.1
    rows[0]['mission']['target_coverage']=.9
    with pytest.raises(ValueError,match='95%'):
        aggregate_single_missions(rows,expected_target=.95)


def test_fresh_600_budget_episode_and_physical_clock_match_user_request():
    cfg=load_velocity_exploration_config(CONFIG)
    assert cfg['mapping']['team_completion_coverage']==.95
    assert cfg['timing']['episode_seconds']==1500
    assert cfg['timing']['episode_steps']==cfg['timing']['policy_clock_steps']==15000
    assert cfg['ppo']['update_epochs']==4
    assert cfg['ppo']['long_run_schedule']['origin_update']==0
    assert cfg['training']['total_agent_transitions']==22118400
    segments=segment_budget(0,0,600,20,48,3,256)
    assert len(segments)==30 and segments[-1]['global_update']==600
    assert segments[-1]['agent_transitions']==22118400
    assert cfg['training']['evaluation_interval_updates']==cfg['training']['checkpoint_interval_updates']==20
    assert cfg['training']['evaluation_continuation']=='pause_resident_worlds'
    assert cfg['completion']['mode']=='bounded_cleanup'


def test_fresh_initialization_has_no_old_weights_optimizer_history_or_update_offset(tmp_path):
    cfg=load_velocity_exploration_config(CONFIG)
    original_config=deepcopy(cfg)
    a=initialize_fresh_checkpoint(cfg,tmp_path/'a.pt',{'model':'su17'})
    b=initialize_fresh_checkpoint(cfg,tmp_path/'b.pt',{'model':'su17'})
    first=torch.load(a,map_location='cpu',weights_only=True)
    second=torch.load(b,map_location='cpu',weights_only=True)
    assert first['update_index']==first['agent_transitions']==0
    assert first['optimizer']['state']=={}
    assert first['initialized_from'] is None
    assert cfg==original_config
    for key,value in first['actor'].items():
        torch.testing.assert_close(value,second['actor'][key],rtol=0,atol=0)
    with pytest.raises(FileExistsError):
        initialize_fresh_checkpoint(cfg,a,{'model':'su17'})


def test_best_checkpoint_prioritizes_zero_collision_over_more_successful_survivors():
    safe=dict(collision_free_rate=1.,success_rate=1/3,final_coverage_mean=.94,final_coverage_min=.93)
    crash=dict(collision_free_rate=2/3,success_rate=2/3,final_coverage_mean=.94,final_coverage_min=.2)
    assert checkpoint_rank(safe)>checkpoint_rank(crash)
