"""Reject claimed outward progress without physical dwell/observation evidence."""
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from summarize_c1b_straight_pilot import east_progress


def fixture(xs):
    rows=[dict(episode_id='one',time_s=float(i),position_m=[x,0.,2.5],substeps=[dict(time_s=float(i),position_m=[x,0.,2.5])]) for i,x in enumerate(xs)]
    return dict(episodes=[dict(episode_id='one')],task_config=dict(map=dict(surveyed_launch_max_m=[2.5,2.5,4.5])),trace=rows),dict(new_cell_goals=[])


def test_short_outside_excursions_do_not_accumulate_as_continuous_dwell():
    r,p=fixture([2.6,2.8,2.4,2.7,2.8,2.9])
    assert east_progress(r,p,3.)['longest_east_of_launch_s']==2.


def test_target_claim_does_not_replace_actual_completion_position():
    r,p=fixture([2.6,2.7,2.8])
    p['new_cell_goals']=[dict(verified_new_cell_goal_completed=True,episode_id='one',end_time_s=2.,goal_index=0,position_m=[3.1,0.,2.5])]
    assert east_progress(r,p,3.)['verified_far_observed_goals']==[]


def test_exact_verified_completion_counts():
    r,p=fixture([2.6,2.8,3.1,3.2])
    p['new_cell_goals']=[dict(verified_new_cell_goal_completed=True,episode_id='one',end_time_s=3.,goal_index=0)]
    result=east_progress(r,p,3.)
    assert result['longest_east_of_launch_s']==3.
    assert result['verified_far_observed_goals'][0]['actual_position_m'][0]==3.2


def test_unverified_goal_does_not_count_even_if_far():
    r,p=fixture([3.2,3.2])
    p['new_cell_goals']=[dict(verified_new_cell_goal_completed=False)]
    assert east_progress(r,p,3.)['verified_far_observed_goals']==[]


def test_missing_exact_completion_telemetry_rejected():
    r,p=fixture([2.6,3.2])
    p['new_cell_goals']=[dict(verified_new_cell_goal_completed=True,episode_id='one',end_time_s=.5,goal_index=0)]
    with pytest.raises(AssertionError):east_progress(r,p,3.)
