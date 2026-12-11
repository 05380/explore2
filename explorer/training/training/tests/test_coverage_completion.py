from copy import deepcopy

import pytest
import torch

from racer_rmappo.coverage_completion import CoverageCompletion
from racer_rmappo.velocity_exploration_reward import VelocityExplorationReward, ExplorationPotentialState
from racer_rmappo.velocity_exploration_contract import load_velocity_exploration_config
from racer_rmappo.velocity_long_run import single_mission_result
from test_velocity_volume95_fresh import CONFIG


def completion(worlds=1):
    return CoverageCompletion(worlds, .95, dict(mode='bounded_cleanup',
        cleanup_seconds=120., stagnation_seconds=30., progress_fraction=.0001))


def advance(tracker, coverage, time, healthy=True, deadline=False):
    return tracker.advance(torch.tensor([coverage]), torch.tensor([float(time)]),
                           torch.tensor([healthy]), torch.tensor([deadline]))


def test_first_95_percent_is_once_and_does_not_end_the_mission():
    tracker=completion()
    assert not advance(tracker,.9499,100)['first_target'].item()
    first=advance(tracker,.95,101)
    assert first['first_target'].item() and not first['success'].item()
    assert not advance(tracker,.95,102)['first_target'].item()
    done=advance(tracker,.95,131)
    assert done['success'].item() and done['finish_code'].item()==3
    assert done['quality'].item()==pytest.approx(0,abs=1e-6)


def test_progress_extends_cleanup_until_hard_limit_and_final_quality_is_monotonic():
    tracker=completion()
    advance(tracker,.95,100)
    for t,c in ((125,.96),(150,.97),(175,.98),(200,.99)):
        assert not advance(tracker,c,t)['success'].item()
    done=advance(tracker,.995,220)
    assert done['success'].item() and done['finish_code'].item()==2
    assert done['quality'].item()==pytest.approx(.9,abs=1e-5)
    tracker=completion()
    advance(tracker,.95,100)
    full=advance(tracker,1.,101)
    assert full['success'].item() and full['finish_code'].item()==1
    assert full['quality'].item()==1


def test_crash_overrides_full_coverage_and_deadline_requires_95_percent():
    tracker=completion()
    crash=advance(tracker,1.,100,healthy=False,deadline=True)
    assert not crash['first_target'].item() and not crash['success'].item()
    assert crash['quality'].item()==0
    assert not advance(tracker,.949,1500,deadline=True)['success'].item()
    done=advance(tracker,.96,1500,deadline=True)
    assert done['success'].item() and done['finish_code'].item()==4


def test_selective_reset_does_not_clear_other_world_cleanup_progress():
    tracker=completion(2)
    tracker.advance(torch.tensor([.96,.97]),torch.tensor([100.,200.]),
                    torch.tensor([True,True]),torch.tensor([False,False]))
    tracker.reset_indices([0])
    assert tracker.first_target_s.tolist()==[-1.,200.]
    assert tracker.progress_anchor[1].item()==pytest.approx(.97)


def test_coverage_regression_does_not_complete_and_small_progress_is_accumulated():
    tracker=completion()
    advance(tracker,.95,100)
    assert not advance(tracker,.949,110)['success'].item()
    advance(tracker,.95006,120)
    assert tracker.last_progress_s.item()==100
    advance(tracker,.95012,125)
    assert tracker.last_progress_s.item()==125
    assert not advance(tracker,.95012,130)['success'].item()


def test_reward_milestone_and_final_bonus_are_scaled_and_not_paid_on_a_crash():
    cfg=deepcopy(load_velocity_exploration_config(CONFIG))
    reward=VelocityExplorationReward(cfg['reward'],.99)
    z=torch.zeros(1,3)
    potential=ExplorationPotentialState(z,z,z,z)
    kwargs=dict(assigned_new_voxels=z,team_unique_new_voxels=z,
        assigned_new_free_volume_m3=z,team_unique_new_free_volume_m3=z,
        obstacle_clearance_m=z+10,nearest_peer_center_distance_m=z+10,
        action=torch.zeros(1,3,4),previous_action=torch.zeros(1,3,4),
        potential_before=potential,potential_after=potential,elapsed_seconds=.1,
        collision=z.bool(),out_of_bounds=z.bool(),terminated=z.bool())
    base,_=reward.transition(**kwargs)
    milestone,parts=reward.transition(**kwargs,team_target_first_reached=~z.bool())
    torch.testing.assert_close(milestone-base,z+1.25)
    assert parts['target_milestone'].mean()==5
    final,_=reward.transition(**kwargs,team_completed=~z.bool(),team_completion_quality=z+.5)
    torch.testing.assert_close(final-base,z+6.25)
    kwargs['collision']=~z.bool()
    _,parts=reward.transition(**kwargs,team_completed=~z.bool(),team_target_first_reached=~z.bool(),
                              team_completion_quality=z+1)
    for key in ('completion','target_milestone','completion_quality'):
        assert not parts[key].any()


def test_eval_logs_first_95_crossing_separately_from_cleanup_end():
    result=single_mission_result(coverage=.98,home_coverage=[.98]*3,collision=False,
        out_of_bounds=False,timeout=False,steps=11200,policy_hz=10,target=.95,
        milestone_times={.9:800.,.95:1000.},completed=True)
    assert result['success'] and result['duration_s']==1120
    assert result['time_to_95_s']==result['time_to_target_s']==1000
    pending=single_mission_result(coverage=.98,home_coverage=[.98]*3,collision=False,
        out_of_bounds=False,timeout=False,steps=10200,policy_hz=10,target=.95,completed=False)
    assert not pending['success'] and pending['reason']=='evaluation_deadline'
